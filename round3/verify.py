"""Independent vectorized replay of decisions, shrinkage, split and event checks.
Full mode re-evaluates every snapshot and writes diagnostics. --final is read-only.
"""
import argparse
import math
import random
import numpy as np
from .design import ROOT,CFG,check,configuration,entries,load,sha,table,once,now,rank
from .metrics import describe
from train import measure
from evaluate import logs,restore,diagnose
from model import batch,AdditionTransformer
from alignment import trajectory
import torch


def confirm(mask):
    hits=np.flatnonzero(np.convolve(np.asarray(mask,dtype=int),np.ones(3,dtype=int),"valid")==3)
    return None if not len(hits) else (int(hits[0])+2)*50


def replay(c,train,acc,norm,power):
    """Separate implementation, using no validation metrics in decision."""
    arm=c["arm"]
    grid=np.arange(len(train))*50
    if arm=="SGWD":
        candidate=confirm((train>=.99)&(power>=.40))
    elif arm=="Norm-Guided":
        candidate=confirm((train>=.99)&(norm<=50)&(grid>=250))
    elif arm=="Time-Guided":
        candidate=c["time_step"]
    else:
        assert arm in ("Constant-1","Constant-5")
        candidate=None
    trigger=candidate if candidate is not None and candidate<=16000 else None
    wd=np.full(20000,5. if arm=="Constant-5" else 1.)
    if trigger is not None:
        wd[trigger:trigger+2000]=1.999
        wd[trigger+2000:trigger+4000]=0.
    rates=np.full(20000,.001)
    rates[:10]=np.arange(10)/10*.001
    s=np.cumsum(-np.log1p(-rates*wd))
    return candidate,trigger,np.column_stack([rates,wd,s,np.exp(-s)]),confirm(acc>=.99)


def split_check(ids):
    order=list(range(113*113))
    random.Random(0).shuffle(order)
    assert ids==dict(train=order[:3830],validation=order[3830:10216],test=order[10216:])


def state_hash(net):
    import hashlib
    m=hashlib.sha256()
    for p in net.parameters():
        m.update(p.detach().cpu().contiguous().numpy().tobytes())
    return m.hexdigest()


def verify_one(path,c,final,device):
    ids=load(path/"split.json")
    split_check(ids)
    assert load(path/"config.json")==c
    env=load(path/"environment.json")
    assert env["parameters"]==226816 and env["split_sha256"]==sha(path/"split.json")
    rows=logs(path)
    log={k:np.array([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in log.values())
    grid=np.arange(0,20001,50)
    assert np.array_equal(grid,log["step"]) and np.array_equal(grid*3830,log["samples"])
    assert np.all(np.diff(log["seconds"])>0) and min(log["diagnostic_s"])>0
    np.testing.assert_allclose(log["diagnostic_s"].cumsum(),log["diagnostic_total_s"])
    spec=np.load(path/"spectra.npy")
    assert spec.shape==(401,2,56) and (spec>=0).all()
    np.testing.assert_allclose(spec.sum(2),1)
    power=np.sort(spec,axis=2)[:,:,-5:].sum(2)
    np.testing.assert_allclose(power,np.stack([log["embed_top5"],log["map_top5"]],1))
    candidate,t,expected,online=replay(c,log["train_acc"],log["val_acc"],log["norm"],power[:,1])
    actual=np.load(path/"updates.npy")
    assert actual.shape==(20000,4) and np.array_equal(actual[:,:2],expected[:,:2])
    np.testing.assert_allclose(actual[:,2:],expected[:,2:],atol=0,rtol=5e-11)
    np.testing.assert_array_equal(log["wd_used"][1:],actual[49::50,1])
    np.testing.assert_array_equal(log["wd_next"][:-1],actual[::50,1])
    np.testing.assert_array_equal(log["triggered"],grid>=(t if t is not None else 20001))
    for key,j in [("lr_used",0),("shrink_log",2),("P",3)]:
        np.testing.assert_array_equal(log[key][1:],actual[49::50,j])
    target=np.full(20000,5. if c["arm"]=="Constant-5" else 1.)
    control=-np.log1p(-expected[:,0]*target)
    err=actual[-1,2]-math.fsum(control)
    assert abs(err)<1e-9
    if t is not None:
        assert abs(actual[t+3999,2]-math.fsum(control[:t+4000]))<1e-9
    summary=load(path/"summary.json")
    assert (summary["candidate"],summary["trigger"])==(candidate,t)
    assert summary["seconds"]>=rows[-1]["seconds"] and summary["diagnostics_s"]==rows[-1]["diagnostic_total_s"]
    rec=describe(path,c)
    assert rec["online"]==online and rec["online95"]==confirm(log["val_acc"]>=.95)
    assert rec["M_confirm"]==confirm(log["train_acc"]>=.99)
    # Regenerate the initial parameters without ever passing a test batch to the network.
    torch.manual_seed(c["seed"])
    initial=state_hash(AdditionTransformer(c))
    data=[batch(ids[k],113,device) for k in ("train","validation")]
    steps=[20000] if final else range(0,20001,1000)
    for step in steps:
        snap=path/f"step_{step:06d}.pt"
        net=restore(path,step,device)
        if step==0:
            assert state_hash(net)==initial
        observed,energy=measure(net,*data,step,0.,0.)
        j=step//50
        for key in ["train_acc","val_acc","train_loss","val_loss","norm"]:
            np.testing.assert_allclose(observed[key],rows[j][key],atol=1e-7,rtol=1e-4)
        np.testing.assert_allclose(energy,spec[j],atol=1e-7,rtol=1e-4)
    state=torch.load(snap,map_location="cpu",weights_only=True)
    opt=state["optimizer"]
    assert state["trigger"]==t
    assert len(opt["state"])==len(list(net.parameters()))
    assert all(v["step"].item()==20000 for v in opt["state"].values())
    assert opt["param_groups"][0]["weight_decay"]==actual[-1,1]
    if c["stage"]=="confirm" and c["arm"] in ("Time-Guided","Norm-Guided","SGWD"):
        ref=path.parent/f's{c["seed"]}_Constant-1'
        before=401 if t is None else 1+t//50
        assert np.array_equal(spec[:before],np.load(ref/"spectra.npy")[:before])
        for a,b in zip(rows[:before],logs(ref)[:before]):
            for key in ("train_acc","val_acc","train_loss","val_loss","norm"):
                assert a[key]==b[key],(path,key,a["step"])
    return dict(run=path.name,checked_snapshots=len(steps),initial_hash=initial,
                split_sha=env["split_sha256"],final_sha=sha(snap),candidate=candidate,
                trigger=t,wd_boost_steps=int(sum(actual[:,1]==1.999)),
                wd_pause_steps=int(sum(actual[:,1]==0)),S_end=actual[-1,2],P_end=actual[-1,3],
                S_error_vs_matched_constant=err,adam_steps=20000,checked_log_rows=len(rows))


def audit(stage,final,device):
    check(load(ROOT/"development_lock.json")["sources"])
    winner=None
    if stage=="confirm":
        frozen=load(ROOT/"confirmation_lock.json")
        check(frozen["sources"])
        winner=rank([describe(p,c) for p,c in entries("dev")])[0]["time_step"]
        assert winner==frozen["winner"]
    assert load(CFG/f"{stage}.json")==configuration(stage,winner)
    out=ROOT/"results"/stage
    records,fit,ablation=[],[],{}
    initial={}
    for p,c in entries(stage):
        r=verify_one(p,c,final,device)
        assert initial.setdefault(c["seed"],r["initial_hash"])==r["initial_hash"]
        records.append(r)
        if not final:
            fit.extend(trajectory(p,device))
            ablation[p.name]=diagnose(p,device)
        print(p.name,"verified",flush=True)
    assert len({r["split_sha"] for r in records})==1
    assert len(set(initial.values()))==len(initial)
    if not final:
        out.mkdir(exist_ok=True,parents=True)
        table(out/"audit.csv",records)
        table(out/"alignment.csv",fit)
        once(out/"ablation.json",ablation)
        once(out/"verified.json",dict(utc=now(),runs=len(records),all_passed=True,
             snapshots=sum(r["checked_snapshots"] for r in records),device=device))
    else:
        import csv
        with (out/"audit.csv").open() as f:
            archived=list(csv.DictReader(f))
        assert len(archived)==len(records)
        for a,b in zip(archived,records):
            for k in ("run","initial_hash","final_sha","split_sha"):
                assert a[k]==b[k]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["dev","confirm"])
    parser.add_argument("--final",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    args=parser.parse_args()
    audit(args.stage,args.final,"cpu" if args.cpu else "cuda")
