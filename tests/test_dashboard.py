import unittest
import pandas as pd
from sklearn.dummy import DummyRegressor
from dashboard_core import screen
from steel import FEATURES

class DashboardTest(unittest.TestCase):
    def test_valid(self):
        ref=pd.DataFrame([[0]*len(FEATURES),[1]*len(FEATURES)],columns=FEATURES)
        model=DummyRegressor().fit(ref,[10,20])
        result,distance=screen(ref.iloc[0].to_dict(),ref,{'yield strength':model})
        self.assertEqual(result['yield strength'],15)
        self.assertEqual(distance,0)
    def test_invalid(self):
        ref=pd.DataFrame([[0]*len(FEATURES)],columns=FEATURES)
        with self.assertRaises(ValueError):
            screen(dict.fromkeys(FEATURES,-1),ref,{})
