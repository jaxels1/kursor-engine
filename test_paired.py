import unittest,random
import chess
import numpy as np
from goals import TraceSampler,PairedPlanner
from kursor import new_planner

class TestPaired(unittest.TestCase):
    def test_empty_goals_with_adjustments(self):
        moves=list(chess.Board().legal_moves)[:3]
        planner=new_planner()
        self.assertIsInstance(planner,PairedPlanner)
        goals=planner.goals
        goals.evidence={}
        goals.offsets={moves[1]:.01}
        sampler=TraceSampler(random.Random(31),goals)
        self.assertIn(sampler.choices(moves,[1,1,1])[0],moves)
        self.assertTrue(sampler.note)
    def test_tactical_cutoff(self):
        b=chess.Board()
        a,c,d=list(b.legal_moves)[:3]
        deltas=new_planner().goals.preference.adjust(b,{m:{'pv':[m]} for m in (a,c,d)},{a:55,c:0,d:-46})
        self.assertEqual(deltas[a],0)
        self.assertNotIn(d,deltas)
        self.assertLessEqual(abs(deltas[c]),.6)
