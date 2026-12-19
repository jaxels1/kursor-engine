"""Learn how evaluation and move characteristics predict human choices."""
import math

import chess
import numpy as np

PIECE_POINTS = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def move_features(board, moves, scores, preferences, rating):
    rows = []
    best = max(scores.values(), default=0)
    material = sum(PIECE_POINTS[p.piece_type] for p in board.piece_map().values())
    endgame = max(0, (48 - material) / 48)
    in_check = board.is_check()
    strength = (rating - 2000) / 400
    for move in moves:
        loss = min(900, max(0, best - scores.get(move, best - 180)))
        capture = board.is_capture(move)
        check = board.gives_check(move)
        source = board.piece_type_at(move.from_square)
        victim = board.piece_type_at(move.to_square)
        recapture = bool(board.move_stack and capture and move.to_square == board.peek().to_square)
        exposed = bool(board.attackers(not board.turn, move.to_square))
        friendly_cover = board.attackers(board.turn, move.to_square) - chess.SquareSet([move.from_square])
        danger = exposed * max(0, PIECE_POINTS.get(source, 0) - PIECE_POINTS.get(victim, 0))
        if friendly_cover:
            danger *= .4
        raw = preferences[move]
        cost = math.log1p(loss / 65)
        rows.append([
            raw, cost, max(0, loss - 150) / 450,
            capture, check, recapture, danger / 6,
            endgame * cost, endgame * capture, endgame * check,
            in_check * cost, strength * cost, strength * raw,
            loss <= 20, loss <= 65,
        ])
    return np.asarray(rows, dtype=float)
