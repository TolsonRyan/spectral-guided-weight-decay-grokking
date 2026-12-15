from .analysis import gridpoint
from .audit import same,digest,SHAPES,prefix
from .predict import signals,fit,forecast
from .final import details,reduce_predictions,ARMS
from .common import *
import unittest,torch
class Tests(unittest.TestCase):
    def test_digest(self):
        d={k:torch.zeros(v) for k,v in SHAPES.items()}
        self.assertEqual(digest(d),hashlib.sha256(bytes(226816*4)).hexdigest())
        a={k:x.clone() for k,x in d.items()}
        same(a,d); a["key"][3,2]=.1
        self.assertNotEqual(digest(d),digest(a))
        with self.assertRaises(AssertionError): same(a,d)
    def test_order(self):
        with self.assertRaises(AssertionError): digest(dict(reversed([(k,torch.zeros(v)) for k,v in SHAPES.items()])))
    def test_prefix(self):
        m=np.zeros(3,dtype=[("acc",float),("seconds",float)])
        n=m.copy(); n["seconds"]+=1; n["acc"][2]=1
        u=np.zeros((100,4)); v=u.copy(); v[50,1]=1
        s=np.zeros(3); t=s.copy(); t[2]=1
        self.assertEqual(prefix((0,m,s,u),(0,n,t,v)),(50,2))
        t[1]=1
        with self.assertRaises(AssertionError): prefix((0,m,s,u),(0,n,t,v))
    def test_plateau(self):
        m=np.array([(0,0.),(50,2.),(100,2.),(150,3.)],dtype=[("step",int),("shrink_log",float)])
        self.assertEqual(gridpoint(m,2)["step"],50)
        self.assertEqual(gridpoint(m,2.01)["step"],150)
        with self.assertRaises(ValueError): gridpoint(m,4)
    def test_online(self):
        m=np.ones(8,dtype=[(k,float) for k in ("map_top5","train_acc","norm","step","val_acc")])
        m["step"]=np.arange(8)*50; m["map_top5"][2]=0
        self.assertEqual(signals(m)["q40"],250)
        self.assertEqual(signals(m)["norm"],350)
        self.assertIsNone(signals(m[:5])["q40"])
        self.assertIsNone(forecast(None,200))
        self.assertEqual(event(m),0)
    def test_development_only(self):
        a=fit()
        self.assertFalse(any("round3" in p for p in a["sources"]))
        self.assertEqual(a["params"],locked("PREDICTION_LOCK")["params"])
    def test_logits(self):
        z=torch.zeros((2,114)); z[1,-1]=3.
        pred,ce=details(z,torch.tensor([0,0]))
        self.assertEqual(pred.tolist(),[0,113])
        self.assertAlmostEqual(float(ce[0]),np.log(114))
        self.assertAlmostEqual(float(ce[1]),np.log(113+np.exp(3)))
    def test_stats(self):
        models=[dict(seed=s,arm=k,val_ce=1,val_acc=1) for k in ARMS for s in range(5)]
        a,b=reduce_predictions(models,[np.array([0,1])]*25,np.arange(25)[:,None]*np.ones((1,2)),np.array([0,0]))
        self.assertEqual(a[0]["acc_gap"],-.5)
        self.assertAlmostEqual(b[0]["ce_sd"],np.sqrt(2.5))
        self.assertEqual(b[1]["ce_min"],5)
