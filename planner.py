"""Per-game search and short strategic plans for Kursor."""
import math
import numpy as np
from value_net import features
import chess
import chess.engine
from human_fit import move_features


class Planner:
    def __init__(self, strategy=None, value=None):
        self.value = value
        self.strategy = strategy
        self.reset()

    def reset(self):
        self.expected = None
        self.line = []
        self.budget = 0
        self.forecast = None

    def continuation(self, board):
        # A plan only belongs to the game in which its first move was played.
        if not self.expected or not self.line or not board.move_stack:
            return {}
        prior = board.copy(stack=1)
        reply = prior.pop()
        if prior.fen() != self.expected:
            return {}
        if reply == self.line[0]:
            return {self.line[1]: .80} if len(self.line) >= 2 else {}
        # A different reply can still allow the planned maneuver. Recheck it
        # in the new position and give it much less weight.
        if board.is_check() or prior.is_capture(reply):
            return {}
        return {move: .28 for move in self.line[1:6:2] if board.is_legal(move)}

    def select(self, engine, board, rating, pref, fit, biases, rng):
        skill = min(1., max(0., (rating - 850) / 1349))
        plans = self.continuation(board)
        if self.forecast is not None:
            prior = board.copy(stack=1)
            if prior.move_stack:
                reply = prior.pop()
                if prior.fen() != self.expected or prior.is_capture(reply):
                    self.forecast = None
            else:
                self.forecast = None
        ranked = sorted(pref, key=pref.get, reverse=True)
        scout = engine.analyse(board, chess.engine.Limit(nodes=int(5500 + 10500 * skill)), multipv=3, root_moves=ranked if len(ranked) < board.legal_moves.count() else None)
        principal = [entry['pv'][0] for entry in scout if entry.get('pv')]
        candidates = list(dict.fromkeys(principal + ranked[:10] + [m for m in plans if m in pref]))
        forcing = sum(board.is_capture(m) or board.gives_check(m) for m in candidates)
        quiet = pref[ranked[0]] - pref[ranked[1]] > 2 and ranked[0] in principal[:1]
        if board.is_check() or forcing >= 3 or ranked[0] not in principal:
            effort = 120000
        elif quiet:
            effort = 24000
        else:
            effort = 58000
        self.budget = int(effort * (.25 + .90 * skill))
        lines = engine.analyse(board, chess.engine.Limit(nodes=self.budget),
                               root_moves=candidates, multipv=len(candidates))
        variations = {entry['pv'][0]:entry for entry in lines if entry.get('pv') and 'score' in entry}
        if not variations:
            self.reset()
            return ranked[0], {}
        moves = list(variations)
        scores = {m:entry['score'].pov(board.turn).score(mate_score=100000)
                  for m,entry in variations.items()}
        best = max(scores.values())
        logits = move_features(board, moves, scores, pref, rating) @ fit
        if self.strategy is not None:
            self.forecast, bonuses = self.strategy.alignment(board, variations, scores, self.forecast)
            for i, move in enumerate(moves):
                logits[i] += bonuses[move]
                # Avoid sacrificing the plan for a move that drops substantial material.
                if rating >= 1750:
                    logits[i] -= min(2., max(0, best - scores[move] - 155) / 310)
        if self.value is not None:
            # Score the immediate position and the short continuation together.
            rows, signs = [], []
            for move in moves:
                child = board.copy(stack=False)
                pv = variations[move]['pv'][:5]
                child.push(move)
                rows.append(features(child))
                signs.append(-1)
                for reply in pv[1:]:
                    child.push(reply)
                rows.append(features(child))
                signs.append(1 if child.turn == board.turn else -1)
            estimates = 2.0 * self.value.predict(np.stack(rows)) * np.array(signs)
            values = estimates.reshape(-1, 2) @ np.array([.35, .65])
            logits += (0.5 + skill) * (values - values.max())
        avoid_draw = best > 100 and board.is_repetition(2)
        for i, move in enumerate(moves):
            loss = best - scores[move]
            if loss <= 45:
                logits[i] += plans.get(move, 0)
            logits[i] += biases.get(move, 0)
            if rating >= 1750 and best > 90000 and scores[move] < 90000:
                logits[i] -= 5
            elif rating < 1750:
                logits[i] += (1750 - rating) / 900 * .65 * math.log1p(min(900, loss) / 65)
            if avoid_draw:
                after = board.copy()
                after.push(move)
                if after.is_repetition(3):
                    logits[i] -= 3
        peak = max(logits)
        chosen = rng.choices(moves, [math.exp(v-peak) for v in logits])[0]
        after = board.copy(stack=False)
        after.push(chosen)
        self.expected = after.fen()
        self.line = variations[chosen]['pv'][1:9]
        return chosen, scores
