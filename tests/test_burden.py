import pandas as pd
import unittest
from analyse_primaire_365 import metrics,primary

class TestBurden(unittest.TestCase):
    def test_burden(self):
        t=pd.DataFrame({'day':list(range(1,366))*3,'dest':['ESS']*365+['AGA']*365+['MAR']*365,'P':10.,'collapsed':False})
        t.loc[364,'collapsed']=True
        self.assertAlmostEqual(metrics(t)["B100"],10+90/1095)
        assert metrics(t)['alive']==2
        with self.assertRaises(ValueError):metrics(t.iloc[1:])
        t.loc[360,'collapsed']=True
        with self.assertRaises(ValueError):metrics(t)
    
    def test_float(self):
        assert primary([-.25]*30)['delta_B100']==-.25
        assert primary([0]*30)['p_flip']==1
        with self.assertRaises(ValueError):primary([0]*29)
