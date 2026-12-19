"""Forecast which strategic events will occur in the next ten turns."""
from pathlib import Path
import chess
import numpy as np

GOALS = ('Castle', 'Develop a minor piece', 'Advance a queenside pawn',
         'Break in the center', 'Advance a kingside pawn', 'Occupy an open file',
         'Exchange queens', 'Centralize the king', 'Invade with a rook',
         'Create an advanced pawn', 'Place a knight in enemy territory')
WIDTH = 768 + 4 + 2 * len(GOALS)


def events(board, move):
    us = board.turn
    piece = board.piece_type_at(move.from_square)
    source = move.from_square if us else chess.square_mirror(move.from_square)
    dest = move.to_square if us else chess.square_mirror(move.to_square)
    file, rank = dest % 8, dest // 8
    flags = np.zeros(len(GOALS), dtype=np.float32)
    flags[0] = board.is_castling(move)
    flags[1] = piece in (chess.BISHOP, chess.KNIGHT) and source < 8 and rank > 0
    if piece == chess.PAWN:
        flags[2] = file <= 2
        flags[3] = 2 <= file <= 5 and rank >= 3 and (
            board.is_capture(move) or bool(chess.BB_PAWN_ATTACKS[us][move.to_square] &
                                          board.pieces_mask(chess.PAWN, not us)))
        flags[4] = file >= 5
        flags[9] = rank >= 5
    if piece == chess.ROOK:
        flags[5] = not (board.pawns & chess.BB_FILES[file])
        flags[8] = rank >= 6
    flags[6] = piece == chess.QUEEN and board.piece_type_at(move.to_square) == chess.QUEEN
    flags[7] = piece == chess.KING and 2 <= file <= 5 and 2 <= rank <= 5
    flags[10] = piece == chess.KNIGHT and rank >= 4
    return flags


def encode(board, recent):
    us = board.turn
    x = np.zeros(WIDTH, dtype=np.float32)
    for sq, piece in board.piece_map().items():
        plane = piece.piece_type - 1 + 6 * (piece.color != us)
        x[plane * 64 + (sq if us else chess.square_mirror(sq))] = 1
    x[768:772] = [board.has_kingside_castling_rights(us), board.has_queenside_castling_rights(us),
                  board.has_kingside_castling_rights(not us), board.has_queenside_castling_rights(not us)]
    for i, flags in enumerate(reversed(recent[-12:])):
        start = 772 + (i % 2) * len(GOALS)
        x[start:start + len(GOALS)] += flags * (.85 ** (i // 2))
    return x


class Strategy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if tuple(data['goals']) != GOALS:
                raise ValueError('This file uses a different set of strategic goals.')
            for key, shape in [('w',(WIDTH,96)), ('b',(96,)), ('out',(96,len(GOALS))),
                               ('c',(len(GOALS),)), ('base',(len(GOALS),))]:
                value = data[key]
                if value.shape != shape or value.dtype.kind != 'f' or not np.isfinite(value).all():
                    raise ValueError('Invalid strategy weights.')
                setattr(self, key, value.astype(np.float32))
        if np.any((self.base <= 0) | (self.base >= 1)):
            raise ValueError('Invalid goal frequencies.')

    def forecast(self, board):
        past = board.copy(stack=12)
        recent = []
        while past.move_stack:
            move = past.pop()
            recent.append(events(past, move))
        x = encode(board, recent[::-1])
        hidden = np.maximum(x @ self.w + self.b, 0)
        return 1 / (1 + np.exp(-np.clip(hidden @ self.out + self.c, -16, 16)))

    def alignment(self, board, variations, scores, previous):
        forecast = self.forecast(board)
        if previous is not None and not board.is_check():
            forecast = .65 * forecast + .35 * previous
        # Give credit for goals more likely here than in an average position.
        priorities = np.maximum(forecast - self.base, 0)
        bonuses = {}
        best = max(scores.values())
        for move, entry in variations.items():
            future = board.copy(stack=False)
            progress = np.zeros(len(GOALS))
            for i, action in enumerate(entry['pv'][:9]):
                if i % 2 == 0:
                    progress = np.maximum(progress, events(future, action) * (.83 ** (i // 2)))
                future.push(action)
            gain = float(progress @ priorities)
            # Plans only break close calls. Tactical refutations override them.
            margin = max(0., 1 - (best - scores[move]) / 90)
            bonuses[move] = min(.95, gain * 1.6) * margin
        return forecast, bonuses
