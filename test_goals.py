import unittest
import chess
import numpy as np
from world import World,describe
from goals import GoalPlanner
from kursor import policy,strategy,value,stockfish
from policy import choose
import random

class GoalsTest(unittest.TestCase):
    def test_perspective_and_shapes(self):
        model=World()
        board=chess.Board()
        board.push_san("e4")
        state,pred,gate=model.predict(board)
        self.assertEqual(pred.shape,(3,32))
        self.assertEqual(gate.shape,(6,))
        self.assertTrue(np.allclose(pred,model.predict(board.mirror())[1]))
        self.assertAlmostEqual(float(gate.sum()),1,places=5)

    def test_actual_line(self):
        planner=GoalPlanner(strategy,value)
        b=chess.Board()
        rng=random.Random(21)
        count=0
        with chess.engine.SimpleEngine.popen_uci(stockfish,timeout=60) as engine:
            for turn in range(6):
                m,_=choose(policy,engine,b,2000,'Balanced',rng,planner,list(b.legal_moves))
                if planner.goals.intent is not None:
                    count+=1
                    line=planner.goals.trace[-2].split()[2:]
                    goal,bonus,loss,pv,step,durable=planner.goals.evidence[m]
                    self.assertEqual(line[0],m.uci())
                    replay=b.copy()
                    for i,u in enumerate(line,1):
                        replay.push_uci(u)
                        if i==step:self.assertTrue(describe(replay,b.turn)[goal])
                    self.assertGreater(bonus,0)
                    self.assertLessEqual(loss,85)
                b.push(m)
                if b.is_game_over():break
                b.push(rng.choice(list(b.legal_moves)))
        self.assertGreater(count,0)
        planner.reset()
        self.assertIsNone(planner.goals.intent)

if __name__=='__main__':unittest.main()
