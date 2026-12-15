"""Fit only on original fixed WD=1 and WD=5 development runs. No tuning."""
from .common import *
import sys
SIGNALS=("clock","q30","q40","norm")
def signals(m):
    return dict(clock=0,q30=hit(m,m["map_top5"]>=.3),q40=hit(m,m["map_top5"]>=.4),
        norm=hit(m,(m["step"]>=250)&(m["norm"]<=50)&(m["train_acc"]>=.99)))
def features(m,t):
    return {k:float(m[k][t//50]) for k in ("map_top5","norm")}
def fit():
    paths=[R/"predict.py",R/"common.py",Path("round2/summary.csv")]
    params={}
    for wd in (1,5):
        dev=[]
        for r in rows(paths[2]):
            if r["condition"]!="wd"+str(wd): continue
            p=Path(r["path"])
            paths.append(p/"metrics.csv")
            m=log(p)
            g=event(m)
            assert g==float(r["generalization"])
            dev.append(dict(seed=int(r["seed"]),G=g,signals=signals(m),path=str(p.as_posix())))
        dev.sort(key=lambda d:d["seed"])
        assert [d["seed"] for d in dev]==[0,1,2]
        landmarks=[min(d["G"] for d in dev)*i//150*50 for i in (1,2)]
        for d in dev:
            d["values"]={str(t):features(log(Path(d["path"])),t) for t in landmarks}
        remaining={}
        for k in SIGNALS:
            remaining[k]=mean([d["G"]-d["signals"][k] for d in dev
                if d["signals"][k] is not None and d["signals"][k]<d["G"]])
        params[str(wd)]=dict(dev=dev,landmarks=landmarks,remaining=remaining)
    return dict(params=params,sources=hashes(paths),grid=list(range(2,21,2)),
        match="first recorded S >= target, earliest on plateau, no interpolation",
        scope="post hoc, R3 Constant-1/5 seeds 10-14, no feedback",
        target="first of 3 val_acc >= .99, every 50. Report signed error prediction minus G, MAE, coverage and G minus confirmation",
        signal="clock at zero or third consecutive threshold observation. q30/q40 current W_L top5 >= .30/.40. norm <=50 with train acc >=.99 from step 250",
        estimate="confirmation + WD-specific mean positive dev lead. No event forecast if missing/no calibration. Late or tied signals excluded from valid MAE. No replacement of G",
        landmark="1/3,2/3 earliest dev G floor to 50. Compare before G only. If no forecast, use WD clock mean. Floor predictions at landmark. Also nearest current feature dev G (lowest seed breaks ties).")
def forecast(t,remaining):
    return None if t is None or remaining is None else t+remaining
def evaluate():
    cfg=locked("PREDICTION_LOCK")
    assert fit()=={k:v for k,v in cfg.items() if k!="utc"}
    out=[]; common=[]
    for p,r in runs("confirm"):
        if not r["arm"].startswith("Constant"): continue
        wd=r["arm"][-1]; a=cfg["params"][wd]; m=log(p); g=event(m)
        assert g==int(r["G"])
        base=dict(wd=wd,seed=r["seed"],G=g)
        for k,t in signals(m).items():
            pred=forecast(t,a["remaining"][k])
            status="missing" if t is None else "late" if t>g else "tie" if t==g else "uncalibrated" if pred is None else "valid"
            out.append(dict(**base,signal=k,t=t,lead=g-t if t is not None else None,
                status=status,estimate=pred,error=pred-g if status=="valid" else None))
        for t in a["landmarks"]:
            preds={}
            for k,u in signals(m[:t//50+1]).items():
                v=forecast(u,a["remaining"][k])
                preds[k]=(a["remaining"]["clock"] if v is None else v,v is None)
            for k,x in features(m,t).items():
                nearest=min(a["dev"],key=lambda d:abs(d["values"][str(t)][k]-x))
                preds["nearest_"+k]=(nearest["G"],False)
            for k,(v,f) in preds.items():
                common.append(dict(**base,at=t,signal=k,fallback=f,estimate=max(t,v),
                    error=max(t,v)-g if t<g else None))
    assert len(out)==40 and len(common)==120
    for name,data in [("forecast",out),("landmark",common)]:
        write(name+".csv",data)
        summary=[]
        for wd,t,k in sorted(set((d["wd"],d.get("at",0),d["signal"]) for d in data)):
            sub=[d for d in data if (d["wd"],d.get("at",0),d["signal"])==(wd,t,k)]
            e=[d["error"] for d in sub if d["error"] is not None]
            summary.append(dict(wd=wd,at=t or None,signal=k,n=len(sub),valid=len(e),
                **(dict(observed=sum(d["t"] is not None for d in sub),
                late=sum(d["status"]=="late" for d in sub),tie=sum(d["status"]=="tie" for d in sub),
                lead=mean([d["lead"] for d in sub if d["lead"] is not None]),
                valid_lead=mean([d["lead"] for d in sub if d["status"]=="valid"])) if not t
                else dict(fallback=sum(d["fallback"] for d in sub))),
                bias=mean(e),MAE=mean(list(map(abs,e)))))
        write(name+"_summary.csv",summary)
if __name__=="__main__":
    if sys.argv[1]=="freeze": lock("PREDICTION_LOCK",fit())
    elif sys.argv[1]=="score": evaluate()
