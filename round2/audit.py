"""Audit local checkpoints, or the final-only review archive with --final."""
import sys
import csv
import math
import torch
import numpy as np
import model
from alignment import trajectory
from evaluate import read,logs,restore,diagnose
from train import measure,digest,write
from .protocol import R,OLD,common
from .analysis import allruns,table


def freeze():
    for name,sha in read(R/"freeze.json").items():
        assert digest(R.parent/name)==sha,name


def main(final=False,device="cuda"):
    if not final:
        freeze()
    report=[]
    diags={}
    fits=[]
    old=read(OLD/"s0_wd1"/"split.json")
    for group,p,c in allruns():
        ref=OLD/f"s{c['seed']}_wd1"
        template=read(ref/"config.json")
        assert c==template|dict(wd=c["wd"],train_fraction=c["train_fraction"])
        assert read(p/"config.json")==c
        ids=read(p/"split.json")
        assert ids==(common(c) if group in ("f20","f30","f40") else old)
        assert ids["test"]==old["test"] and sorted(sum(ids.values(),[]))==list(range(12769))
        env=read(p/"environment.json")
        assert env["parameters"]==226816 and env["split_sha256"]==digest(p/"split.json")
        rows=logs(p)
        s=read(p/"summary.json")
        assert s["final"]==rows[-1] and model.events(rows,c).items()<=s.items()
        assert [r["step"] for r in rows]==list(range(0,20001,50))
        spec=np.load(p/"spectra.npy")
        assert spec.shape==(401,2,56) and np.all(spec>=0)
        np.testing.assert_allclose(spec.sum(-1),1)
        for j,k in enumerate(["embed_top5","map_top5"]):
            np.testing.assert_allclose(np.sort(spec[:,j])[:,-5:].sum(1),[r[k] for r in rows])
        for r in rows:
            t=int(r["step"])
            assert all(math.isfinite(v) for v in r.values())
            assert r["samples"]==t*len(ids["train"])
            assert r["lr_used"]==(.001 if t else 0)
            expected=-sum(math.log1p(-.001*c["wd"]*i/10) for i in range(min(10,t)))
            expected-=max(0,t-10)*math.log1p(-.001*c["wd"])
            assert abs(r["shrink_log"]-expected)<1e-9
        if group=="f30":
            for a,b in zip(rows,logs(ref)):
                assert all(a[k]==b[k] for k in a if k not in ("val_acc","val_loss","seconds"))
            assert np.array_equal(spec,np.load(ref/"spectra.npy"))
        data=[model.batch(ids[k],113,device) for k in ("train","validation")]
        steps=[20000] if final else range(0,20001,1000)
        for t in steps:
            net=restore(p,t,device)
            row=rows[t//50]
            new,sp=measure(net,*data,t,row["lr_used"],row["shrink_log"])
            np.testing.assert_allclose(sp,spec[t//50],atol=1e-7,rtol=1e-4)
            for k,v in new.items():
                np.testing.assert_allclose(v,row[k],atol=1e-7,rtol=1e-4)
            if t==0 or group=="f30":
                original=restore(ref,t)
                assert all(torch.equal(a.cpu(),b) for a,b in zip(net.parameters(),original.parameters()))
        label=group+"/"+p.name
        if not final:
            diags[label]=diagnose(p,device)
            fits.extend(dict(group=group,**r) for r in trajectory(p,device))
        report.append(dict(path=p.as_posix(),verified=len(steps),rows=len(rows),
                           replay_exact=group=="f30",final_sha256=digest(p/"step_020000.pt")))
        print(label,"OK",flush=True)
    if not final:
        table(R/"audit.csv",report)
        table(R/"alignment.csv",fits)
        write(R/"diagnostics.json",diags)


if __name__=="__main__":
    main("--final" in sys.argv,"cpu" if "--cpu" in sys.argv else "cuda")
