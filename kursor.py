#!/usr/bin/env python3
"""Kursor 3.1 alpha 1 UCI interface."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import sys
import random
import copy
import shutil
import threading
from pathlib import Path
import chess
import chess.engine
from learned_policy import LearnedPolicy
from planner import Planner
from goals import GoalPlanner, PairedPlanner
from policy import choose
from strategy import Strategy
from value_net import ValueNet

ROOT = Path(__file__).resolve().parent
policy = LearnedPolicy(ROOT / "human_chess_model.npz")
strategy = Strategy(ROOT / "strategy.npz")
value = ValueNet(ROOT / "value.npz")
board = chess.Board()
experimental = True
explain = True

def new_planner():
    return (PairedPlanner if experimental else Planner)(strategy, value)

planner = new_planner()
rating, style = 2000, "Balanced"
stockfish = (str(Path(sys._MEIPASS)/"stockfish") if getattr(sys, "frozen", False)
             else os.environ.get("STOCKFISH", shutil.which("stockfish") or "stockfish"))
lock = threading.RLock()
active = None
engine = None
engine_lock = threading.Lock()

def emit(line):
    print(line, flush=True)

def finish(task, move=None, error=None):
    global active, planner
    with lock:
        if active is not task:
            return
        if "timer" in task:
            task["timer"].cancel()
        if error:
            emit("info string " + str(error).replace("\n", " ")[:300])
        if move is None:
            move = task["allowed"][0] if task["allowed"] else None
        if task.get("completed") and explain and isinstance(task["planner"], GoalPlanner) and len(task["allowed"])>1:
            for note in task["planner"].goals.trace:
                emit("info string " + note)
        emit("bestmove " + (move.uci() if move else "0000"))
        if task.get("completed"):
            planner = task["planner"]
        else:
            planner = new_planner()
        active = None

def stop_engine():
    with engine_lock:
        if engine is not None:
            try:
                engine.protocol.loop.call_soon_threadsafe(engine.protocol.send_line, "stop")
            except RuntimeError:
                pass

def get_engine(task=None):
    global engine
    with engine_lock:
        if task is not None and task is not active:
            raise InterruptedError("Search stopped")
        if engine is None:
            engine = chess.engine.SimpleEngine.popen_uci(stockfish, timeout=30)
            engine.configure({"Threads": 1, "Hash": 16})
        return engine

def stop():
    with lock:
        task = active
        if task:
            finish(task, task.get("move"))
            stop_engine()

def position(words):
    global board
    if not words:
        raise ValueError("Missing position")
    if words[0] == "startpos":
        new, rest = chess.Board(), words[1:]
    elif words[0] == "fen" and len(words) >= 7:
        new, rest = chess.Board(" ".join(words[1:7])), words[7:]
        if not new.is_valid():
            raise ValueError("Invalid FEN")
    else:
        raise ValueError("Invalid position")
    if rest:
        if rest[0] != "moves":
            raise ValueError("Expected moves")
        for action in rest[1:]:
            new.push_uci(action)
    board = new

class Budget:
    def __init__(self, engine, scale, task):
        self.task = task
        self.engine, self.scale = engine, scale
    def analyse(self, b, limit, **kwargs):
        # These are per-search limits. The whole move uses two searches.
        if active is not self.task:
            raise InterruptedError("Search stopped")
        nodes = max(1, int(limit.nodes * self.scale))
        return self.engine.analyse(b, chess.engine.Limit(nodes=nodes), **kwargs)

def timeout(task):
    with lock:
        if active is task:
            finish(task, task.get("move"))
            stop_engine()

def go(words):
    global active
    stop()
    params, allowed = {}, list(board.legal_moves)
    keys = {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes", "depth", "mate"}
    i = 0
    while i < len(words):
        token = words[i]
        if token == "searchmoves":
            i += 1
            allowed = []
            while i < len(words) and words[i] not in keys | {"infinite", "ponder"}:
                move = chess.Move.from_uci(words[i])
                if move not in board.legal_moves:
                    raise ValueError("Illegal searchmove")
                if move not in allowed:
                    allowed.append(move)
                i += 1
            continue
        if token in keys and i + 1 < len(words):
            params[token] = max(0, int(words[i+1]))
            i += 2
            continue
        params[token] = True
        i += 1
    snapshot = board.copy()
    task = {"allowed": allowed, "planner": copy.deepcopy(planner), "completed": False}
    with lock:
        active = task
    if not allowed:
        finish(task)
        return
    limit = None
    if "movetime" in params:
        limit = params["movetime"] / 1000
    elif ("wtime" if board.turn else "btime") in params:
        remaining = params["wtime" if board.turn else "btime"]
        increment = params.get("winc" if board.turn else "binc", 0)
        limit = min(remaining * .08, remaining / max(1, params.get("movestogo", 30)) + .6 * increment) / 1000
    if limit is not None:
        timer = threading.Timer(max(.01, limit * .9), lambda: timeout(task))
        task["timer"] = timer
        timer.daemon = True
        timer.start()
    scale = min(1.0, params["nodes"] / 140000) if "nodes" in params else 1.0
    if "depth" in params:
        scale = min(scale, max(.01, (params["depth"] / 16) ** 3))
    def run():
        try:
            from policy import history
            from learned_policy import action_index
            raw = policy.logits(snapshot, history(snapshot), rating)
            with lock:
                if active is not task:
                    return
                task["move"] = max(allowed, key=lambda m: raw[action_index(m, snapshot.turn)])
            worker_engine = get_engine(task)
            move, _ = choose(policy, Budget(worker_engine, scale, task), snapshot, rating, style,
                             random, task["planner"], allowed)
            with lock:
                task["move"], task["completed"] = move, True
                if not params.get("infinite") and not params.get("ponder"):
                    finish(task, move)
        except Exception as exc:
            finish(task, error=exc)
    threading.Thread(target=run, daemon=True).start()

def main():
    global rating, style, stockfish, planner, experimental, explain
    for line in sys.stdin:
        words = line.strip().split()
        if not words:
            continue
        cmd = words[0]
        try:
            if cmd == "uci":
                emit("id name Kursor 3.1 alpha 1")
                emit("id author Kursor contributors")
                emit("option name UCI_Elo type spin default 2000 min 850 max 2199")
                emit("option name Style type combo default Balanced var Balanced var Attacker var Builder var Trader")
                emit("option name GoalSearch type check default true")
                emit("option name ExplainPlans type check default true")
                emit("uciok")
            elif cmd == "isready":
                try:
                    if active is None:
                        get_engine().ping()
                except Exception as exc:
                    emit("info string Stockfish unavailable: " + str(exc).replace("\n", " "))
                emit("readyok")
            elif cmd == "setoption" and len(words) >= 4 and words[1] == "name":
                text = " ".join(words[2:]).split(" value ", 1)
                if len(text) == 2:
                    name, setting = text
                    if name == "GoalSearch":
                        stop()
                        experimental = setting.lower() == "true"
                        planner = new_planner()
                    elif name == "ExplainPlans":
                        explain = setting.lower() == "true"
                    elif name == "UCI_Elo": rating = min(2199, max(850, int(setting)))
                    elif name == "Style" and setting in ("Balanced", "Attacker", "Builder", "Trader"): style = setting
            elif cmd == "ucinewgame":
                stop()
                planner = new_planner()
                if engine:
                    engine.configure({"Clear Hash": None})
            elif cmd == "position":
                stop()
                position(words[1:])
            elif cmd == "go":
                go(words[1:])
            elif cmd == "stop":
                stop()
            elif cmd == "quit":
                stop()
                return
        except (ValueError, IndexError) as exc:
            emit("info string " + str(exc).replace("\n", " "))
    stop()

if __name__ == "__main__":
    try:
        main()
    finally:
        stop()
        with engine_lock:
            if engine is not None:
                engine.close()
