import unittest
from goals import PairedPlanner,GoalPlanner
from kursor import new_planner
class PlanVersion(unittest.TestCase):
    def test_release(self):
        planner=new_planner()
        self.assertIsInstance(planner,PairedPlanner)
        self.assertIsInstance(planner,GoalPlanner)
