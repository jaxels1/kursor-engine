"""Run the Colab notebook's chess policy with NumPy."""

import chess

import numpy as np



ENCODING = "mover-view-4-board-rating-96-action-v2"
HISTORY = 4
PLANES = 12 * HISTORY + 6
CHANNELS = 64
BLOCKS = 6
ACTIONS_PER_SQUARE = 96
PROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
PIECES = {symbol: index for index, symbol in enumerate(".PNBRQKpnbrqk")}


def action_index(move, turn):
    source, destination = move.from_square, move.to_square
    if turn == chess.BLACK:
        source, destination = chess.square_mirror(source), chess.square_mirror(destination)
    channel = destination
    if move.promotion is not None:
        channel = 64 + 8 * PROMOTIONS.index(move.promotion) + chess.square_file(destination)
    return source * ACTIONS_PER_SQUARE + channel


def encode(board, previous_rows, rating):
    snapshots = np.zeros((HISTORY, 8, 8), dtype=np.uint8)
    for square, piece in board.piece_map().items():
        snapshots[0, chess.square_rank(square), chess.square_file(square)] = PIECES[piece.symbol()]
    for index, rows in enumerate(previous_rows[:HISTORY - 1], start=1):
        snapshots[index] = np.array([[PIECES[symbol] for symbol in rank] for rank in rows], dtype=np.uint8)
    if board.turn == chess.BLACK:
        snapshots = snapshots[:, ::-1, :]
        snapshots = np.where(snapshots > 6, snapshots - 6, np.where(snapshots != 0, snapshots + 6, 0))

    features = np.zeros((PLANES, 8, 8), dtype=np.float32)
    pieces = snapshots[:, None, :, :] == np.arange(1, 13)[None, :, None, None]
    features[:HISTORY * 12] = pieces.reshape(HISTORY * 12, 8, 8)
    us, them = board.turn, not board.turn
    for offset, value in enumerate((board.has_kingside_castling_rights(us), board.has_queenside_castling_rights(us),
                                    board.has_kingside_castling_rights(them), board.has_queenside_castling_rights(them))):
        features[HISTORY * 12 + offset].fill(value)
    if board.has_legal_en_passant():
        ep = board.ep_square if us == chess.WHITE else chess.square_mirror(board.ep_square)
        features[-2, chess.square_rank(ep), chess.square_file(ep)] = 1
    features[-1].fill((rating - 1500) / 500)
    return features


class Convolution:
    def __init__(self, archive, name, in_channels, out_channels, size):
        weight = archive[f"{name}_weight"]
        self.bias = archive[f"{name}_bias"]
        self.size = size
        if weight.shape != (out_channels, in_channels, size, size) or self.bias.shape != (out_channels,):
            raise ValueError(f"Invalid model layer {name}.")
        if weight.dtype != np.float32 or self.bias.dtype != np.float32:
            raise ValueError(f"Unsupported model layer type in {name}.")
        if not (np.isfinite(weight).all() and np.isfinite(self.bias).all()):
            raise ValueError(f"Invalid numbers in model layer {name}.")
        self.weights = np.ascontiguousarray(weight.reshape(out_channels, -1))

    def __call__(self, features):
        if self.size == 1:
            columns = features.reshape(len(features), 64).T
        else:
            padded = np.pad(features, ((0, 0), (1, 1), (1, 1)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            columns = windows.transpose(1, 2, 0, 3, 4).reshape(64, -1)
        return (columns @ self.weights.T + self.bias).T.reshape(-1, 8, 8)


class LearnedPolicy:
    def __init__(self, path):
        try:
            with np.load(path, allow_pickle=False) as archive:
                if (archive["encoding"].item() != ENCODING or archive["channels"].item() != CHANNELS
                        or archive["blocks"].item() != BLOCKS):
                    raise ValueError("Use human_chess_model.npz exported by the rating-conditioned notebook.")
                limits = archive["rating_range"].tolist()
                if (len(limits) != 2 or not all(isinstance(limit, int) for limit in limits)
                        or not 800 <= limits[0] < limits[1] <= 2900):
                    raise ValueError("The model has an invalid rating range.")
                self.min_rating, self.max_rating = limits
                self.temperature = float(archive["temperature"].item())
                if not np.isfinite(self.temperature) or not 0.2 <= self.temperature <= 2:
                    raise ValueError("The model has an invalid temperature.")
                self.stem = Convolution(archive, "stem", PLANES, CHANNELS, 3)
                self.blocks = [
                    (Convolution(archive, f"block{index}_a", CHANNELS, CHANNELS, 3),
                     Convolution(archive, f"block{index}_b", CHANNELS, CHANNELS, 3))
                    for index in range(BLOCKS)
                ]
                self.head = Convolution(archive, "head", CHANNELS, ACTIONS_PER_SQUARE, 1)
        except (KeyError, TypeError) as error:
            raise ValueError("The file is missing data from the rating-conditioned notebook.") from error


    def logits(self, board, previous_rows, rating):
        if not self.min_rating <= rating <= self.max_rating:
            raise ValueError(f"Select a rating from {self.min_rating} to {self.max_rating}.")
        x = np.maximum(self.stem(encode(board, previous_rows, rating)), 0)
        for first, second in self.blocks:
            x = np.maximum(x + second(np.maximum(first(x), 0)), 0)
        return self.head(x).transpose(1, 2, 0).reshape(-1)
