from .common import *
from .audit import all_runs
from collections import defaultdict
def gridpoint(m,target):
    i=np.flatnonzero(m["shrink_log"]>=target)
    if not len(i): raise ValueError(target)
    return m[i[0]]
def obs(x):
    return dict(step=int(x["step"]),S=x["shrink_log"],P=x["P"],acc=x["val_acc"],power=x["map_top5"],norm=x["norm"])
def shrinkage():
    grid=locked("PREDICTION_LOCK")["grid"]
    points=[]; milestones=[]; paired=[]; cases=[]
    for seed in range(10,15):
        arms={r["arm"]:(log(p),int(r["trigger"])) for p,r in runs("confirm")
              if int(r["seed"])==seed and r["arm"] in ("SGWD","Time-Guided")}
        edges={}
        for arm,(m,t) in arms.items():
            g=event(m)
            edges[arm]=obs(m[g//50])
            for label,step in zip(["trigger","boost_end","pause_end","G","final"],[t,t+2000,t+4000,g,20000]):
                milestones.append(dict(seed=seed,arm=arm,event=label,**obs(m[step//50])))
            if seed in (11,13):
                for x in m:
                    cases.append(dict(seed=seed,arm=arm,relative_step=int(x["step"])-t,**obs(x)))
        a,b=edges["SGWD"],edges["Time-Guided"]
        paired.append(dict(seed=seed,G_SG=a["step"],G_time=b["step"],delta_G=a["step"]-b["step"],
                         S_SG=a["S"],S_time=b["S"],delta_S=a["S"]-b["S"]))
        for target in grid:
            row=dict(seed=seed,target=target)
            for label,arm in [("SG","SGWD"),("time","Time-Guided")]:
                vals=obs(gridpoint(arms[arm][0],target))
                vals["overshoot"]=vals["S"]-target
                row.update({k+"_"+label:v for k,v in vals.items()})
            for k in vals:
                row["delta_"+k]=row[k+"_SG"]-row[k+"_time"]
            points.append(row)
    def avg(seq):
        return {k:mean([r[k] for r in seq]) for k in seq[0] if k not in ("seed","target")}
    write("matched.csv",points)
    write("matched_mean.csv",[dict(target=t,**avg([r for r in points if r["target"]==t])) for t in grid])
    write("milestones.csv",milestones)
    write("milestones_mean.csv",[dict(arm=a,event=e,**avg([{k:v for k,v in d.items() if k not in ("arm","event")}
        for d in milestones if (d["arm"],d["event"])==(a,e)]))
        for a,e in dict.fromkeys((d["arm"],d["event"]) for d in milestones)])
    write("paired_G.csv",paired+[dict(seed="mean",**avg(paired))])
    write("cases.csv",cases)
def mechanisms():
    history={}; data=[]; final=[]
    for key,folder in [("old",Path("round2")),("dev",H/"results/dev"),("confirm",H/"results/confirm")]:
        for r in rows(folder/"alignment.csv"):
            history[r.get("group",key),r["run"],int(r["step"])]=r
    old=read("round2/diagnostics.json")
    for p,kind,arm in all_runs():
        m=log(p); s=np.load(p/"spectra.npy")
        group="base" if kind=="baseline" else p.parent.name
        d=old[group+"/"+p.name] if kind not in ("dev","confirm") else read(H/"results"/kind/"ablation.json")[p.name]
        for j in range(0,401,20):
            a=history[group,p.name,j*50]
            keys=[" ".join(map(str,np.argsort(-v)[:5]+1)) for v in s[j]]
            assert a["frequencies"]==keys[1]
            data.append(dict(path=p.as_posix(),kind=kind,arm=arm,seed=read(p/"config.json")["seed"],
                step=j*50,acc=m["val_acc"][j],norm=m["norm"][j],embed5=m["embed_top5"][j],map5=m["map_top5"][j],
                embed_keys=keys[0],map_keys=keys[1],train_r2=a["train_r2"],val_r2=a["val_r2"],shuffled_r2=a["shuffled_r2"]))
        assert list(map(int,keys[1].split()))==d["top5"] and abs(d["original"]["acc"]-data[-1]["acc"])<1e-12
        controls=[v["acc"] for v in d["remove_other5"]]
        assert len(controls)==20
        final.append(dict(**data[-1],keep=d["keep_top5"]["acc"],remove=d["remove_top5"]["acc"],
                          other_mean=mean(controls),other_min=min(controls)))
    assert len(data)==1281
    write("trajectories.csv",data); write("functional.csv",final)
    groups=defaultdict(list)
    for r in final: groups[r["kind"],r["arm"]].append(r)
    write("functional_mean.csv",[dict(kind=k,arm=a,n=len(v),**{f:mean([float(x[f]) for x in v])
        for f in ("norm","acc","embed5","map5","val_r2","shuffled_r2","keep","remove","other_mean")})
        for (k,a),v in groups.items()])
def resources():
    out=[]
    for group in ["baseline","fixed","fraction","dev","confirm","all"]:
        a=[r for r in rows(R/"index.csv") if group in ("all",r["kind"])]
        diag=[float(r["diag_s"]) for r in a if r["diag_s"]]
        out.append(dict(group=group,n=len(a),steps=sum(int(r["steps"]) for r in a),
            samples=sum(int(r["samples"]) for r in a),seconds=sum(float(r["seconds"]) for r in a),
            diag_measured_n=len(diag),diag_known_s=sum(diag) if diag else None,
            peak_allocated=max(float(r["allocated_MiB"]) for r in a),peak_reserved=max(float(r["reserved_MiB"]) for r in a)))
    write("resources.csv",out)
if __name__=="__main__":
    shrinkage(); mechanisms(); resources()
