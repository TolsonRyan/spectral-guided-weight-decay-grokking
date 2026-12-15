import inspect
import math
import unittest
from .schedule import ARMS,Policy,State,at_update,set_group
from .design import configuration,rank
from .runner import train_one
import torch


GOOD=State(.99,50.,.4)
MISS=State(.98,51.,.39)


class Checks(unittest.TestCase):
    def test_spectrum_both_windows(self):
        p=Policy("SGWD")
        for i,state in enumerate([MISS,GOOD,GOOD,State(1,49,.39),GOOD,
                                  State(.98,49,.5),GOOD,GOOD,GOOD]):
            p.observe(i*50,state)
            if i<8:
                self.assertIsNone(p.trigger)
        self.assertEqual(p.trigger,400)
        self.assertEqual([p.wd(t) for t in (300,350,400,401)],[1,1,1,1.999])
        p.observe(450,GOOD)
        self.assertEqual(p.trigger,400)

    def test_norm(self):
        p=Policy("Norm-Guided")
        for t in range(0,551,50):
            p.observe(t,State(1,50.01 if t==350 else 50,.01))
        self.assertEqual(p.trigger,500)
        self.assertEqual(p.wd(501),1.999)

    def test_time_blind_and_edges(self):
        p=Policy("Time-Guided",250)
        for t in range(0,301,50):
            p.observe(t,None)
        self.assertEqual([p.wd(t) for t in [250,251,2250,2251,4250,4251]],
                         [1,1.999,1.999,0,0,1])

    def test_cutoff(self):
        for first in (15900,15950,21000):
            p=Policy("SGWD")
            for t in range(0,20001,50):
                p.observe(t,GOOD if t>=first else MISS)
            self.assertEqual(p.candidate,first+100 if first<20000 else None)
            self.assertEqual(p.trigger,16000 if first==15900 else None)
            self.assertEqual(p.wd(20000),0 if first==15900 else 1)

    def test_unchanged_moments(self):
        x=torch.nn.Parameter(torch.tensor([2.]))
        opt=torch.optim.AdamW([x])
        for i,t in enumerate([250,251,2250,2251,4250,4251]):
            state=opt.state[x]
            old=state.get("exp_avg")
            set_group(opt,.001,at_update(t,"SGWD",250))
            self.assertIs(state,opt.state[x])
            x.grad=torch.ones_like(x)
            opt.step()
            if old is not None:
                self.assertIs(old,state["exp_avg"])
            self.assertEqual(state["step"].item(),i+1)
            self.assertAlmostEqual(state["exp_avg"].item(),1-.9**(i+1),places=6)

    def test_multiplicative_equivalence(self):
        for arm in ARMS[2:]:
            for t in (250,7000,16000):
                seq=[at_update(i,arm,t) for i in range(1,20001)]
                self.assertEqual(seq.count(1.999),2000)
                self.assertEqual(seq.count(0.),2000)
                self.assertAlmostEqual(math.fsum(math.log1p(-.001*x) for x in seq),
                                       20000*math.log1p(-.001),places=12)
        for arm,v in zip(ARMS[:2],[1,5]):
            self.assertEqual(at_update(5900,arm,5300),v)

    def test_isolation_and_sampling(self):
        self.assertEqual(list(State.__annotations__),["train_acc","norm","power"])
        self.assertEqual(list(inspect.signature(Policy.observe).parameters),["self","step","state"])
        src=inspect.getsource(train_one)
        self.assertNotIn('["test"]',src)
        self.assertIn('policy.observe(step,State(row["train_acc"],row["norm"],row["map_top5"]))',src)
        p=Policy("SGWD")
        with self.assertRaises(ValueError):
            p.observe(50,GOOD)

    def test_balanced_shared_diagnostics(self):
        cfg=configuration("confirm",4300)
        self.assertEqual(cfg["base"]["eval_every"],50)
        self.assertEqual(len(cfg["runs"]),25)
        for i in range(5):
            self.assertCountEqual([r["arm"] for r in cfg["runs"][i::5]],ARMS)
            self.assertCountEqual([r["arm"] for r in cfg["runs"] if r["seed"]==10+i],ARMS)
        self.assertEqual(inspect.getsource(train_one).count("=measure("),1)
        self.assertIn("diagnostic_s=dt",inspect.getsource(train_one))

    def test_selection(self):
        data=[dict(time_step=t,seed=s,retained=(t!=250),T=800 if t==250 else 1000)
              for t in (250,4300,4500,7000) for s in range(3)]
        self.assertEqual(rank(data)[0]["time_step"],4300)
        data[-1]["T"]=900
        self.assertEqual(rank(data)[0]["time_step"],7000)
