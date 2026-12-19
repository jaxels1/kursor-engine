"""Small learned evaluation in the perspective of the side to move."""
import chess
import numpy as np

WIDTH = 42
VERSION = 'kursor-value-v1'


def features(board):
    sides = []
    for color in (board.turn, not board.turn):
        ours = board.occupied_co[color]
        king = board.king(color)
        pawns = board.pieces_mask(chess.PAWN, color)
        front = 1 if color else -1
        attacks = 0
        pressure = 0
        hanging = 0
        mobility = 0
        center = 0
        rank_sum = 0
        counts = [len(board.pieces(pt, color)) for pt in range(1, 6)]
        material = sum(n * v for n, v in zip(counts, (1, 3, 3, 5, 9)))
        for sq in chess.scan_forward(ours):
            mask = board.attacks_mask(sq)
            attacks |= mask
            mobility += (mask & ~ours).bit_count()
            rank_sum += chess.square_rank(sq if color else chess.square_mirror(sq))
            if mask & chess.BB_CENTER:
                center += 1
            if board.is_attacked_by(not color, sq):
                pressure += 1
                if not board.is_attacked_by(color, sq):
                    hanging += 1
        near = chess.BB_KING_ATTACKS[king]
        opp_ring = chess.BB_KING_ATTACKS[board.king(not color)]
        advanced = pawns & ((chess.BB_RANK_6 | chess.BB_RANK_7) if color else
                            (chess.BB_RANK_2 | chess.BB_RANK_3))
        files = sum(bool(f & pawns) for f in chess.BB_FILES)
        sides.append([material / 10, *counts, counts[2] >= 2, mobility / 10,
                      attacks.bit_count() / 10, center, rank_sum / 10,
                      pressure, hanging, (near & pawns).bit_count(),
                      (opp_ring & attacks).bit_count(), advanced.bit_count(),
                      counts[0] - files, bool(board.has_castling_rights(color)),
                      (chess.square_rank(king) - (0 if color else 7)) * front,
                      board.is_attacked_by(not color, king), (ours & chess.BB_CENTER).bit_count()])
    a,b = np.asarray(sides,dtype=np.float32)
    return np.concatenate([a-b, a+b])


class ValueNet:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as weights:
            if weights['version'].item() != VERSION:
                raise ValueError('Choose a Kursor 2.x value model.')
            for name,shape in [('mean',(WIDTH,)),('scale',(WIDTH,)),('w',(WIDTH,64)),
                               ('b',(64,)),('out',(64,)),('bias',(1,))]:
                x = weights[name].astype(np.float32)
                if x.shape != shape or not np.isfinite(x).all():
                    raise ValueError('Invalid value network weights.')
                setattr(self,name,x)
            if np.any(self.scale <= 0):
                raise ValueError('Invalid feature scales.')

    def predict(self, x):
        z = (x - self.mean) / self.scale
        h = np.maximum(z @ self.w + self.b, 0)
        return np.tanh(h @ self.out + self.bias)
