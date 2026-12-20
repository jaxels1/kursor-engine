import unittest
import chess,chess.engine
import numpy as np
from pathlib import Path
import sys
from world import World
from outcomes import Coordinator
from kursor import new_planner
from goals import GoalPlanner

class Outcomes(unittest.TestCase):
    def test_gate(self):
        b=chess.Board()
        state,forecast,base=World().predict(b)
        new,effects,impact=Coordinator().route(b,state,forecast,base)
        self.assertAlmostEqual(float(new.sum()),1.)
        self.assertFalse(np.allclose(new,base))
        self.assertTrue(np.all(impact>0))
        self.assertEqual(effects.shape,(32,))
        self.assertIsInstance(new_planner(),GoalPlanner)
    def test_interface(self):
        with chess.engine.SimpleEngine.popen_uci([sys.executable,str(Path(__file__).with_name('kursor.py'))],timeout=45) as engine:
            self.assertTrue(engine.options['GoalSearch'].default)
            b=chess.Board()
            b.push_san('d4')
            b.push_san('d5')
            for mode in (True,False):
                engine.configure({'GoalSearch':mode})
                result=engine.play(b,chess.engine.Limit(nodes=50000),info=chess.engine.INFO_ALL)
                self.assertIn(result.move,b.legal_moves)
                self.assertEqual('string' in result.info,mode)
                if mode:self.assertTrue('Reconsider' in result.info['string'] or 'commitment' in result.info['string'])
if __name__=='__main__':unittest.main()
