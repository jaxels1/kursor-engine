"""Offline sparring partner. Rating is a training input, not a measured Elo."""
import json
import math

from pathlib import Path
import chess
import numpy as np

from learned_policy import action_index
PIECE_POINTS = dict(enumerate((0, 1, 3, 3, 5, 9, 10)))

FIT = np.asarray(json.loads(Path(__file__).with_name("human_fit_weights.json").read_text()))
BOOK = json.loads(Path(__file__).with_name('openings.json').read_text())
STYLES = {
    'Balanced': 'Mixes development, tactics and trades.',
    'Attacker': 'Looks for checks and pressure around your king.',
    'Builder': 'Develops minor pieces and protects the king.',
    'Trader': 'Looks for exchanges and simpler endgames.',
}


def history(board):
    past = board.copy(stack=3)
    rows = []
    while past.move_stack:
        past.pop()
        pieces = past.piece_map()
        rows.append([''.join(pieces[s].symbol() if s in pieces else '.'
                             for s in range(i, i+8)) for i in range(0,64,8)])
    return rows


def features(board, m, style):
    piece = board.piece_type_at(m.from_square)
    victim = board.piece_type_at(m.to_square)
    after = board.copy(stack=False)
    after.push(m)
    defended = after.is_attacked_by(after.turn, m.to_square)
    loose = defended and not after.is_attacked_by(board.turn, m.to_square)
    cost = PIECE_POINTS[piece] - PIECE_POINTS.get(victim, 0)
    risk = max(0, cost) if loose and not after.is_check() else 0
    bias = 0
    if style == 'Attacker':
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[after.king(after.turn)])
        pressure = len((after.attacks(m.to_square) - board.attacks(m.from_square)) & ring)
        bias = .85*after.is_check() + .42*pressure + .22*bool(victim)
        if board.ply()<4 and m.uci() in ('e2e4','c7c5'):
            bias += .85
    elif style == 'Builder':
        home = 0 if board.turn else 7
        develop = piece in (chess.KNIGHT,chess.BISHOP) and chess.square_rank(m.from_square)==home
        bias = 1.15*board.is_castling(m) + .65*develop - .25*bool(victim)
        if board.ply()<4 and m.uci() in ('d2d4','d7d5'):
            bias += .85
    elif style == 'Trader':
        bias = .35*bool(victim) + .95*bool(victim and defended and cost==0 and piece!=chess.PAWN)
        if piece == chess.QUEEN and after.attacks(m.to_square) & after.pieces(chess.QUEEN, after.turn):
            bias += .65
    return bias, risk


def choose(policy, engine, board, rating, style, rng, planner, allowed):
    legal = list(allowed)
    if len(legal) <= 1:
        return (legal[0] if legal else None), {}
    group = str(int(rating>=1250)+int(rating>=1750))
    book = BOOK.get(group+board.epd(), {}) if board.ply()<10 else {}
    raw = policy.logits(board, history(board), rating)
    pref = {m:float(raw[action_index(m,board.turn)]) for m in legal}
    if book:
        for m in legal:
            pref[m] = .45*pref[m] + .55*math.log(book.get(m.uci(),0)+.15)
    biases = {} if style == "Balanced" else {m: features(board, m, style)[0] for m in legal}
    return planner.select(engine, board, rating, pref, FIT, biases, rng)
