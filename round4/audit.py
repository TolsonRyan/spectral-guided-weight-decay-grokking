"""No forward pass or initialization. Run from project root without -O."""
from .common import *
import sys,itertools,torch
from collections import defaultdict
from round3.verify import replay
from model import partitions,events
SHAPES=dict(embedding=(128,114),position=(3,128),key=(128,128),query=(128,128),
            value=(128,128),output=(128,128),up=(512,128),b_up=(512,),
            down=(128,512),b_down=(128,),readout=(128,114))
def digest(sd):
    assert list(sd)==list(SHAPES)
    h=hashlib.sha256()
    for k,x in sd.items():
        assert tuple(x.shape)==SHAPES[k] and x.dtype==torch.float32 and torch.isfinite(x).all()
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()
def load_state(p,step):
    f=p/f"step_{step:06d}.pt"
    d=torch.load(f,weights_only=True,map_location="cpu")
    assert d["step"]==step and d["config"]==read(p/"config.json") and d["split_sha256"]==sha(p/"split.json")
    return d["model"]
def same(a,b):
    assert list(a)==list(b)
    for k in a: assert torch.equal(a[k],b[k]),k
def prefix(a,b):
    _,m,s,u=a
    _,n,z,v=b
    diff=np.flatnonzero((u[:,:2]!=v[:,:2]).any(axis=1))
    stop=int(diff[0]) if len(diff) else len(u)
    count=stop//50+1
    for k in m.dtype.names:
        if k not in ("wd_next","triggered","diagnostic_s","diagnostic_total_s","seconds"):
            np.testing.assert_array_equal(m[k][:count],n[k][:count])
    np.testing.assert_array_equal(s[:count],z[:count])
    np.testing.assert_array_equal(u[:stop],v[:stop])
    return stop,count
def saved():
    grouped=defaultdict(dict); records=[]; pairs=[]; seeds={}
    for stage in ["dev","confirm"]:
        ref={r["run"]:r for r in rows(H/"results"/stage/"audit.csv")}
        for p,r in runs(stage):
            c=read(p/"config.json"); seed=c["seed"]; a=ref[p.name]
            assert seed==int(r["seed"]) and c["stage"]==stage and c["arm"]==r["arm"]
            assert a["split_sha"]==sha(p/"split.json") and read(p/"split.json")==partitions(c)
            sd=load_state(p,0); h=digest(sd)
            assert h==a["initial_hash"]==seeds.setdefault(seed,h)
            m=log(p); s=np.load(p/"spectra.npy"); u=np.load(p/"updates.npy")
            _,t,v,_=replay(c,m["train_acc"],m["val_acc"],m["norm"],m["map_top5"])
            assert str(t or "")==a["trigger"]==r["trigger"]
            np.testing.assert_array_equal(u[:,:2],v[:,:2])
            np.testing.assert_allclose(u[:,2:],v[:,2:],atol=0,rtol=5e-11)
            np.testing.assert_array_equal(m["shrink_log"][1:],u[49::50,2])
            np.testing.assert_array_equal(m["P"][1:],u[49::50,3])
            assert event(m)==int(r["G"])
            grouped[seed][p.name]=(sd,m,s,u)
            records.append(dict(stage=stage,run=p.name,seed=seed,file_sha256=sha(p/"step_000000.pt"),
                parameters_sha256=h,audit_sha256=a["initial_hash"],equal=True,tensors=len(sd),
                parameters=sum(x.numel() for x in sd.values())))
    assert sorted(seeds)==[0,1,2,10,11,12,13,14] and len(set(seeds.values()))==8
    for seed,g in grouped.items():
        assert len(g)==(4 if seed<3 else 5)
        for i,j in itertools.combinations(g,2):
            same(g[i][0],g[j][0])
            stop,n=prefix(g[i],g[j])
            pairs.append(dict(seed=seed,left=i,right=j,tensors_equal=11,first_different_update=stop+1,
                last_shared_step=stop,log_rows_equal=n,spectra_rows_equal=n))
    assert len(pairs)==68 and len(records)==37
    return records,pairs
def all_runs():
    for r in rows("round2/summary.csv"):
        p=Path(r["path"])
        group="baseline" if p.parts[0]=="runs" else ("fraction" if r["condition"].startswith("f") else "fixed")
        yield p,group,r["condition"]
    for stage in ["dev","confirm"]:
        for p,r in runs(stage): yield p,stage,r["arm"]+("_"+r["time_step"] if stage=="dev" else "")
def finals():
    a={r["path"]:r["final_sha256"] for r in rows("round2/audit.csv")}
    for stage in ("dev","confirm"):
        for r in rows(H/"results"/stage/"audit.csv"):
            a[f'round3/runs/{stage}/'+r["run"]]=r["final_sha"]
    assert len(a)==61
    return a
def index(local=False):
    table=[]; ref=finals()
    for p,kind,arm in all_runs():
        c=read(p/"config.json"); e=read(p/"environment.json"); d=read(p/"summary.json")
        assert c["p"]==113 and c["split_seed"]==0 and c["steps"]==20000 and e["parameters"]==226816
        parts=partitions(c)
        if kind=="fraction":
            full=partitions(c|dict(train_fraction=.4))
            parts.update(validation=full["validation"],unused=full["train"][len(parts["train"]):])
        assert parts==read(p/"split.json") and e["split_sha256"]==sha(p/"split.json")
        m=log(p); s=np.load(p/"spectra.npy")
        assert s.shape==(401,2,56) and np.isfinite(s).all() and (s>=0).all()
        np.testing.assert_allclose(s.sum(2),1)
        for i,k in enumerate(("embed_top5","map_top5")):
            np.testing.assert_allclose(np.sort(s[:,i])[:,-5:].sum(1),m[k])
        np.testing.assert_array_equal(m["step"],np.arange(401)*50)
        np.testing.assert_array_equal(m["samples"],len(parts["train"])*m["step"])
        ev=events(m,c)
        assert all(d[k]==v for k,v in ev.items())
        fh=ref[p.as_posix()]
        if local or kind=="confirm":
            assert sha(p/"step_020000.pt")==fh
            digest(load_state(p,20000))
        if local:
            assert sorted(x.name for x in p.glob("step_*.pt"))==[f"step_{i:06d}.pt" for i in range(0,20001,1000)]
            check(e["source"])
        table.append(dict(path=p.as_posix(),kind=kind,arm=arm,seed=c["seed"],train=len(parts["train"]),
            val=len(parts["validation"]),test=len(parts["test"]),split_sha=e["split_sha256"],config_sha=sha(p/"config.json"),
            final_sha=fh,steps=20000,samples=int(m[-1]["samples"]),seconds=d["seconds"],
            diag_s=d.get("diagnostics_s"),allocated_MiB=d["peak_alloc_mib"],reserved_MiB=d["peak_reserved_mib"],
            M=d["memory"],G=d["generalization"],delay=d["delay"],grokking=d["grokking"],val_acc=m["val_acc"][-1]))
    assert len(table)==len({r["path"] for r in table})==61
    return table
def history():
    files={}
    for p in ["round2/freeze.json","round3/historical.json","round3/development_lock.json",
              "round3/confirmation_lock.json","round3/REVIEW_MANIFEST.json"]:
        d=read(p); d=d.get("sources",d); check(d)
        files[p]=dict(sha=sha(p),entries=len(d))
    z=hashes(["ROUND1_REVIEW.zip","ROUND2_REVIEW.zip","round3/ROUND3_REVIEW.zip"])
    return dict(checked=files,archives=z,verified_final_states=61,checkpoint_inventory=1281)
if __name__=="__main__":
    assert __debug__
    local="--record" in sys.argv
    init,pairs=saved()
    outputs={"initial.csv":init,"prefix.csv":pairs,"index.csv":index(local)}
    if local:
        dump("history.json",history())
        for name,a in outputs.items(): write(name,a)
    else:
        for name,a in outputs.items():
            assert rows(R/name)==[{k:str(v) if v is not None else "" for k,v in d.items()} for d in a],name
    print("PASS 37 saved states, 8 distinct seeds, 68 pairs, 61 logs/spectra/splits,",
          61 if local else 25,"final states")
