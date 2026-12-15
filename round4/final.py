"""One-time locked test inference, plus an offline logit-only verification path."""
from .common import *
from .audit import digest,load_state,finals
from round3.schedule import ARMS
from model import AdditionTransformer,batch,partitions
import torch,sys,platform
NAME="FINAL_EVALUATION_LOCK"
def cohort():
    a=[]; seen=set(); fh=finals()
    for p,r in runs("confirm"):
        c=read(p/"config.json"); s=read(p/"split.json")
        assert c["stage"]=="confirm" and c["seed"]==int(r["seed"]) and c["arm"]==r["arm"]
        assert s==partitions(c) and [len(s[k]) for k in ("train","validation","test")]==[3830,6386,2553]
        assert sha(p/"step_020000.pt")==fh[p.as_posix()]
        seen.add((c["seed"],c["arm"]))
        a.append(dict(path=p.as_posix(),seed=c["seed"],arm=c["arm"],step=20000,
            file_sha=fh[p.as_posix()],parameter_sha=digest(load_state(p,20000)),config_sha=sha(p/"config.json"),
            split_sha=sha(p/"split.json"),val_acc=float(r["final_val_acc"]),val_ce=float(r["final_val_loss"])))
    assert len(a)==25 and seen=={(s,k) for s in range(10,15) for k in ARMS}
    assert len({r["split_sha"] for r in a})==1
    return a
def freeze():
    assert not (R/"opened.json").exists()
    paths=[*R.glob("*.py"),*R.glob("*.csv"),*R.glob("*.png"),R/"PREDICTION_LOCK.json",
           R/"history.json",R/"tests.txt",R/"CONCLUSIONS.md",R/"ROUND4_METHODS.md",R/"protocol.json",
           "requirements.txt","model.py","train.py","evaluate.py","alignment.py",*H.glob("*.py"),
           H/"confirmation_lock.json",H/"configs/confirm.json",H/"results/confirm/runs.csv",
           H/"results/confirm/audit.csv","round2/audit.csv","round3/results/dev/audit.csv"]
    for p,_ in runs("confirm"):
        paths.extend(p/x for x in ("step_020000.pt","split.json","config.json","metrics.csv"))
    lock(NAME,dict(protocol=read(R/"protocol.json"),protocol_sha256=sha(R/"protocol.json"),
                   conclusions_sha256=sha(R/"CONCLUSIONS.md"),models=cohort(),sources=hashes(paths)))
def details(z,y):
    assert z.shape==(len(y),114) and z.dtype==torch.float32 and torch.isfinite(z).all()
    return z.argmax(1),torch.nn.functional.cross_entropy(z.double(),y,reduction="none")
def reduce_predictions(models,pred,ce,y):
    out=[]
    for d,z,loss in zip(models,pred,ce,strict=True):
        n=len(y); correct=int(np.sum(z==y)); acc=correct/n; value=float(np.mean(loss))
        out.append(dict(arm=d["arm"],seed=d["seed"],n=n,correct=correct,accuracy=acc,ce=value,
            val_acc=d["val_acc"],val_ce=d["val_ce"],acc_gap=acc-d["val_acc"],ce_gap=value-d["val_ce"]))
    stats=[]
    for arm in ARMS:
        a=[r for r in out if r["arm"]==arm]
        assert len(a)==5
        row=dict(arm=arm,n_models=5)
        for k in ("accuracy","ce","correct","acc_gap","ce_gap","val_acc","val_ce"):
            v=[x[k] for x in a]
            row.update({k+"_mean":mean(v),k+"_sd":float(np.std(v,ddof=1)),k+"_min":min(v)})
        stats.append(row)
    return out,stats
def preflight():
    d=locked(NAME)
    assert cohort()==d["models"] and d["protocol"]==read(R/"protocol.json")
    return d["models"]
@torch.inference_mode()
def evaluate_once():
    models=preflight()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    nets=[]
    for d in models:
        p=Path(d["path"])
        with torch.device("meta"): net=AdditionTransformer(read(p/"config.json"))
        net.load_state_dict(load_state(p,20000),strict=True,assign=True)
        assert digest(net.state_dict())==d["parameter_sha"]
        nets.append(net.eval())
    dump("opened.json",dict(utc=now(),lock_sha=sha(R/(NAME+".json")),torch=torch.__version__,
                           python=platform.python_version(),cpu=torch.backends.cpu.get_cpu_capability()),"x")
    ids=read(Path(models[0]["path"])/"split.json")["test"]
    x,y=batch(ids,113,"cpu")
    logits=[]; pred=[]; ce=[]
    for net in nets:
        z=net(x)
        k,l=details(z,y)
        logits.append(z.numpy()); pred.append(k.numpy()); ce.append(l.numpy())
    np.savez_compressed(R/"evidence.npz",ids=ids,logits=logits,pred=pred,ce=ce)
    results,stats=reduce_predictions(models,pred,ce,y.numpy())
    write("test_models.csv",results); write("test_strategies.csv",stats)
    dump("closed.json",dict(utc=now(),forwards=len(nets),sources=hashes(R/x for x in
        ("evidence.npz","test_models.csv","test_strategies.csv","opened.json"))),"x")
def verify():
    models=preflight()
    assert read(R/"opened.json")["lock_sha"]==sha(R/(NAME+".json"))
    check(read(R/"closed.json")["sources"])
    with np.load(R/"evidence.npz",allow_pickle=False) as a:
        ids=a["ids"]; z=a["logits"].astype(np.float64)
        assert z.shape==(25,2553,114) and np.isfinite(z).all()
        np.testing.assert_array_equal(ids,read(Path(models[0]["path"])/"split.json")["test"])
        y=(ids//113+ids%113)%113
        pred=z.argmax(2)
        np.testing.assert_array_equal(pred,a["pred"])
        centered=z-z.max(2,keepdims=True)
        ce=np.log(np.exp(centered).sum(2))-centered[:,np.arange(len(y)),y]
        np.testing.assert_allclose(ce,a["ce"],atol=2e-14,rtol=1e-10)
    for file,data in zip(("test_models.csv","test_strategies.csv"),reduce_predictions(models,pred,ce,y)):
        for old,new in zip(rows(R/file),data,strict=True):
            assert old["arm"]==new["arm"]
            for k in new.keys()-{"arm"}:
                np.testing.assert_allclose(float(old[k]),new[k],atol=2e-14,rtol=1e-10)
    print("PASS lock, 25 checkpoints, 63825 archived score vectors, counts, losses and groups. No inference.")
if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    {"freeze":freeze,"evaluate-once":evaluate_once,"verify":verify}[sys.argv[1]]()
