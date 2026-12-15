import unittest
from .analysis import *
from .protocol import common,model


class RoundTwo(unittest.TestCase):
    def test_split(self):
        cfg=read(R/"configs/f30.json")
        a=[common(cfg|{"train_fraction":i/10}) for i in [2,3,4]]
        for part,n in zip(a,[2553,3830,5107]):
            self.assertEqual(part["train"],a[-1]["train"][:n])
            self.assertEqual(part["validation"],a[-1]["validation"])
            self.assertEqual(len(part["validation"]),5109)
            self.assertEqual(part["test"],model.partitions(cfg)["test"])
            self.assertEqual(sorted(sum(part.values(),[])),list(range(12769)))

    def test_crossing(self):
        rows=[dict(step=i*50) for i in range(6)]
        self.assertEqual(crossing(rows,[1,0,1,1,1,0]),(0,200))
        self.assertEqual(crossing(rows,[0]*4+[1,1]),(200,None))
        self.assertEqual(crossing(rows,[0]*6),(None,None))

    def test_score(self):
        rows=[dict(val_acc=.98)]
        self.assertEqual(score(rows,None),(False,20000))
        self.assertEqual(score(rows,800),(False,800))
        self.assertEqual(score([dict(val_acc=1)],500),(True,500))

    def test_budget_and_dips(self):
        c=read(R/"configs/f30.json")
        r=logs(next(base())[0])
        for row in r:
            row["val_acc"]=float(row["step"]>=15000)
        self.assertIsNone(describe([x for x in r if x["samples"]<=CAP],c)["generalization"])
        self.assertTrue(describe(r,c)["grokking"])
        r[-1]["val_acc"]=.5
        self.assertEqual(describe(r,c)["mode"],"regressed")
        self.assertEqual(describe(r,c)["dips"],1)

    def test_timing(self):
        a=[dict(condition="a",generalization=t,k5_30_confirm=t-10,
                k5_40_confirm=t,norm50_confirm=None) for t in (100,200,300)]
        z=timing(a)[0]
        self.assertEqual(z["clock"],100)
        self.assertEqual(z["k5_30"],0)
        self.assertIsNone(z["k5_40"])
