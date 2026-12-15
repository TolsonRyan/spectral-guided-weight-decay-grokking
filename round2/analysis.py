"""Development summaries. No fitted model or test examples."""
import csv
import math
import numpy as np
from model import events
from evaluate import logs,read
from train import write
from .protocol import R,base,paths,ranking,score

CAP = 51060000


def table(path,rows):
    with path.open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def crossing(rows,mask):
    first=next((r["step"] for r,m in zip(rows,mask) if m),None)
    confirm=next((rows[i]["step"] for i in range(2,len(mask)) if all(mask[i-2:i+1])),None)
    return first,confirm


def describe(rows,c):
    ev=events(rows,c)
    g,m=ev["generalization"],ev["memory"]
    stable,t=score(rows,g)
    dips=sum(r["val_acc"]<.99 for r in rows if g is not None and r["step"]>g)
    mode=("censored" if g is None else "regressed" if not stable else
          "grokking" if ev["grokking"] else "near_joint" if m is not None and abs(m-g)<1000
          else "other")
    at=next((r for r in rows if r["step"]==g),{})
    return dict(**ev,mode=mode,end_success=stable,utility_steps=t,dips=dips,
                samples_G=at.get("samples"),seconds_G=at.get("seconds"),
                S_G=at.get("shrink_log"),P_G=math.exp(-at["shrink_log"]) if at else None,
                norm_G=at.get("norm"),power_G=at.get("map_top5"),
                P_end=math.exp(-rows[-1]["shrink_log"]),**rows[-1])


def signals(rows,powers,g):
    result={}
    def add(key,mask):
        first,confirm=crossing(rows,mask)
        result[key+"_first"]=first
        result[key+"_confirm"]=confirm
        result[key+"_lead"]=g-confirm if g is not None and confirm is not None else None
        result[key+"_first_lead"]=g-first if g is not None and first is not None else None
        result[key+"_val"]=next((r["val_acc"] for r in rows if r["step"]==confirm),None)
    for k in [3,5,8]:
        power=np.sort(powers)[:,-k:].sum(1)
        for level in (30,40):
            add(f"k{k}_{level}",power>=level/100)
    add("norm50",[r["step"]>=250 and r["norm"]<=50 and r["train_acc"]>=.99 for r in rows])
    result["max5"]=max(r["map_top5"] for r in rows)
    result["n90"]=int(np.searchsorted(np.cumsum(np.sort(powers[-1])[::-1]),.9)+1)
    return result


def groups():
    return ["fixed"]+(["boundary"] if (R/"runs/boundary").exists() else [])


def allruns():
    for p,c in base():
        yield "base",p,c
    for group in groups()+["f20","f30","f40"]:
        for p,c in paths(group):
            yield group,p,c


def aggregate(rows):
    out=[]
    for name in dict.fromkeys(r["condition"] for r in rows):
        a=[r for r in rows if r["condition"]==name]
        out.append(dict(condition=name,**{k:sum(int(r[k]) for r in a)
                   for k in ["end_success","grokking","validation_censored","dips"]},
                   **{"mean_"+k:np.mean([r[k] for r in a]) for k in
                      ["utility_steps","val_acc","val_loss","norm","map_top5","seconds"]}))
    return out


def timing(dev):
    # Within-condition leave-one-out MAE on the SAME eligible observations.
    output=[]
    keys=["k5_30","k5_40","norm50"]
    for name in dict.fromkeys(r["condition"] for r in dev):
        a=[r for r in dev if r["condition"]==name]
        if any(r["generalization"] is None for r in a):
            continue
        y=np.array([r["generalization"] for r in a])
        def error(x):
            return np.abs(x-(x.sum()-x)/2).mean()
        rec=dict(condition=name,clock=error(y))
        for k in keys:
            ts=[r[k+"_confirm"] for r in a]
            rec[k]=error(y-ts) if None not in ts and all(y>ts) else None
        output.append(rec)
    return output


def main():
    full,limited,dev=[],[],[]
    for group,p,c in allruns():
        tag=group if group.startswith("f") and group!="fixed" else "wd"+str(c["wd"])
        info=dict(condition=tag,seed=c["seed"],path=p.as_posix())
        rows=logs(p)
        s=read(p/"summary.json")
        stats=describe(rows,c)
        full.append(info|stats|dict(total_seconds=s["seconds"],peak_mib=s["peak_alloc_mib"]))
        dev.append(info|dict(generalization=stats["generalization"])|
                   signals(rows,np.load(p/"spectra.npy")[:,1],stats["generalization"]))
        if tag.startswith("f"):
            sub=[r for r in rows if r["samples"]<=CAP]
            limited.append(info|describe(sub,c)|dict(unspent=CAP-sub[-1]["samples"]))
    for name,data in [("summary",full),("budget",limited),("signals",dev),("timing",timing(dev)),
                      ("conditions",aggregate(full)),("budget_conditions",aggregate(limited))]:
        table(R/(name+".csv"),data)
    write(R/"ranking.json",ranking(["base"]+groups()))


if __name__=="__main__":
    main()
