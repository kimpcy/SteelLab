import unittest
import numpy as np
from advanced import pareto,utility
from steel import optimize

class AdvancedTests(unittest.TestCase):
    def test_pareto(self):
        np.testing.assert_array_equal(pareto(np.array([[1,1],[2,1],[1,2]])),[False,True,True])
    def test_utility(self):
        self.assertAlmostEqual(utility(np.array([[2000,20]]))[0],1)
    def test_search(self):
        x=np.arange(40).reshape(20,2)
        y=np.arange(20)
        seen,t=optimize(x,y,10,1)
        self.assertEqual(len(set(seen)),10)
        self.assertTrue(np.all(np.diff(np.array(t)[:,1])>=0))
