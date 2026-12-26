import unittest
import numpy as np
from steel import optimize, gp

class TestOptimization(unittest.TestCase):
    def test_budget_and_unique_points(self):
        x=np.arange(40).reshape(20,2)
        y=np.arange(20.)
        seen,trace=optimize(x,y,10,seed=1)
        self.assertEqual(len(seen),10)
        self.assertEqual(len(set(seen)),10)
        self.assertTrue(np.all(np.diff(np.array(trace)[:,1])>=0))
    def test_gp_fit(self):
        x=np.arange(20).reshape(10,2).astype(float)
        y=np.arange(10.)
        self.assertEqual(len(gp().fit(x,y).predict(x)),10)
if __name__=="__main__": unittest.main()
