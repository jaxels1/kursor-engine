import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
import chess
import chess.engine

ROOT = Path(__file__).resolve().parent

class Protocol(unittest.TestCase):
    def test_game_and_options(self):
        with chess.engine.SimpleEngine.popen_uci([sys.executable, str(ROOT / 'kursor.py')], timeout=30) as engine:
            self.assertIn('UCI_Elo', engine.options)
            engine.configure({'UCI_Elo': 1600, 'Style': 'Builder'})
            board = chess.Board()
            result = engine.play(board, chess.engine.Limit(time=5))
            self.assertIn(result.move, board.legal_moves)
            board.push(result.move)
            forced = list(board.legal_moves)[:1]
            result = engine.play(board, chess.engine.Limit(time=5), root_moves=forced)
            self.assertEqual(result.move, forced[0])
            fen = chess.Board('8/P7/8/8/8/5k2/8/7K w - - 0 1')
            result = engine.play(fen, chess.engine.Limit(time=5), root_moves=[chess.Move.from_uci('a7a8q')])
            self.assertEqual(result.move.uci(), 'a7a8q')
            terminal = chess.Board('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')
            self.assertFalse(engine.play(terminal, chess.engine.Limit(time=1)).move)

    def test_eof_after_ready(self):
        completed = subprocess.run([sys.executable, str(ROOT/'kursor.py')],
                                   input="isready\n", text=True,
                                   capture_output=True, timeout=15, check=True)
        self.assertIn("readyok", completed.stdout)

    def test_stop_infinite(self):
        proc = subprocess.Popen([sys.executable, str(ROOT/'kursor.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            proc.stdin.write('uci\nisready\nposition startpos\ngo infinite\nstop\nquit\n')
            proc.stdin.flush()
            out, _ = proc.communicate(timeout=15)
            self.assertIn('uciok', out)
            self.assertIn('readyok', out)
            lines = [x for x in out.splitlines() if x.startswith('bestmove ')]
            self.assertEqual(len(lines), 1)
            self.assertIn(chess.Move.from_uci(lines[0].split()[1]), chess.Board().legal_moves)
        finally:
            if proc.poll() is None:
                proc.kill()

if __name__ == '__main__':
    unittest.main()
