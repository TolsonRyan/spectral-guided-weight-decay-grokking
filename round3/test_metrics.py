import unittest
import numpy as np
from .metrics import timing,pair_rows
from .schedule import ARMS
from .verify import replay


class Statistics(unittest.TestCase):
    def test_first_not_confirmed(self):
        r=[{"x":x,"step":50*i} for i,x in enumerate([.99,.96,1,1,1])]
        self.assertEqual(timing(r,"x",.99),(0,100,200))
        self.assertEqual(timing(r[:-1],"x",.99),(0,None,None))
        self.assertEqual(timing(r,"x",.95),(0,0,100))

    def test_paired_sign_and_omission(self):
        rows=[]
        for arm in ARMS:
            for s in range(10,15):
                t=(s-10)*100 if arm=="SGWD" else 200
                rows.append(dict(seed=s,arm=arm,T=t,T95=t,M=0,Delay=None,
                                 seconds=1,wall_G=None,samples_G=None,S_G=None))
        pairs,stats=pair_rows(rows)
        self.assertEqual(pairs[0]["delta_T"],-200)
        self.assertEqual(pairs[0]["omit_mean_T"],50)
        self.assertEqual([stats[0][k] for k in ("wins","ties","losses")],[2,1,2])

    def test_replay_validation_blind(self):
        high=np.ones(401)
        for a,t in zip(ARMS,[None,None,250,350,200]):
            c={"arm":a,"time_step":250}
            train=high.copy()
            train[:2]=0
            x=replay(c,train,high,high,high)
            y=replay(c,train,1-high,high,high)
            self.assertEqual(x[1],t)
            self.assertEqual(x[:2],y[:2])
            np.testing.assert_array_equal(x[2],y[2])
            self.assertNotEqual(x[3],y[3])
