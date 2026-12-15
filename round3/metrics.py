"""Frozen, deterministic estimands for development and confirmation."""
import sys
from statistics import mean,median
from evaluate import logs
from model import events
from .design import ROOT,entries,load,rank,table
from .schedule import ARMS

COMPARATORS=("Time-Guided","Constant-1","Constant-5","Norm-Guided")


def timing(rows,key,threshold):
    first=None
    count=0
    for row in rows:
        if row[key]>=threshold:
            if first is None:
                first=int(row["step"])
            count+=1
            if count==3:
                return first,int(row["step"])-100,int(row["step"])
        else:
            count=0
    return first,None,None


def describe(folder,c):
    rows=logs(folder)
    s=load(folder/"summary.json")
    by={int(r["step"]):r for r in rows}
    assert len(rows)==len(by)==401 and rows[-1]==s["final"]
    e=events(rows,c)
    assert e.items()<=s.items()
    m_first,m,mc=timing(rows,"train_acc",.99)
    assert m==e["memory"]
    arm=c["arm"]
    trigger=s["trigger"]
    active=trigger is not None
    flag=("constant" if arm.startswith("Constant") else "triggered" if active else
          "late" if s["candidate"] is not None else "never")
    decision=by.get(trigger,{})
    end=rows[-1]
    rec=dict(stage=c["stage"],order=c["order"],run=folder.name,arm=arm,seed=c["seed"],
             time_step=c["time_step"],M_first=m_first,M=m,M_confirm=mc,
             plateau=e["plateau"],grokking=e["grokking"],status=flag,
             candidate=s["candidate"],trigger=trigger,start=trigger+1 if active else None,
             val_at_trigger=decision.get("val_acc"),
             near_or_at_95=active and decision["val_acc"]>=.95,
             power_at_trigger=decision.get("map_top5"),norm_at_trigger=decision.get("norm"),
             samples=end["samples"],seconds=s["seconds"],diagnostics_s=s["diagnostics_s"],
             diagnostics_pct=100*s["diagnostics_s"]/s["seconds"],save_s=s["save_s"],
             peak_mib=s["peak_alloc_mib"],peak_reserved_mib=s["peak_reserved_mib"])
    for key in ["train_loss","train_acc","val_loss","val_acc","norm","embed_top5","map_top5"]:
        rec["final_"+key]=end[key]
    for q in (99,95):
        threshold=q/100
        first,g,online=timing(rows,"val_acc",threshold)
        if q==99:
            assert e["generalization"]==g
        ok=g is not None
        failures=[int(r["step"]) for r in rows if ok and r["step"]>online
                  and r["val_acc"]<threshold]
        values=dict(first=first,G=g,online=online,T=g if ok else 20000,success=ok,
                    Delay=g-m if ok and m is not None else None,
                    retained=ok and end["val_acc"]>=threshold,below_count=len(failures) if ok else None,
                    first_dip=failures[0] if failures else None,
                    min_after=min(r["val_acc"] for r in rows if r["step"]>=online) if ok else None,
                    samples_G=by.get(g,{}).get("samples"),wall_G=by.get(g,{}).get("seconds"),
                    samples_online=by.get(online,{}).get("samples"),
                    wall_online=by.get(online,{}).get("seconds"))
        rec.update({k+("" if q==99 else "95"):v for k,v in values.items()})
    g=rec["G"]
    rec.update(trigger_to_G=g-trigger if active and g is not None else None,
               triggered_after_G=active and g is not None and trigger>=g,
               triggered_after_online=active and rec["online"] is not None and trigger>=rec["online"])
    for key,t in [("trigger",trigger),("boost_end",trigger+2000 if active else None),
                  ("window_end",trigger+4000 if active else None),
                  ("G",g),("online",rec["online"]),("end",20000)]:
        rec["S_"+key]=by.get(t,{}).get("shrink_log")
        rec["P_"+key]=by.get(t,{}).get("P")
    return rec


def pair_rows(rows):
    """Delta is SGWD minus the comparator. Negative favors SGWD."""
    pairs=[]
    stats=[]
    lookup={(r["arm"],r["seed"]):r for r in rows}
    assert len(lookup)==len(rows)==25
    for comparator in COMPARATORS:
        sub=[]
        for seed in range(10,15):
            sg,other=lookup["SGWD",seed],lookup[comparator,seed]
            data=dict(comparator=comparator,seed=seed)
            for key in ("T","T95","M","Delay","wall_G","samples_G","seconds","S_G"):
                a,b=sg[key],other[key]
                data.update({f"sg_{key}":a,f"other_{key}":b,
                             f"delta_{key}":a-b if None not in (a,b) else None})
            sub.append(data)
        for key in ("T","T95"):
            dif=[r["delta_"+key] for r in sub]
            for i,r in enumerate(sub):
                r["omit_mean_"+key]=mean(dif[:i]+dif[i+1:])
                r["omit_median_"+key]=median(dif[:i]+dif[i+1:])
            stats.append(dict(comparator=comparator,threshold=99 if key=="T" else 95,
                              mean_delta=mean(dif),median_delta=median(dif),
                              wins=sum(x<0 for x in dif),losses=sum(x>0 for x in dif),
                              ties=dif.count(0)))
        pairs.extend(sub)
    return pairs,stats


def summarize(stage):
    rows=[describe(p,c) for p,c in entries(stage)]
    out=ROOT/"results"/stage
    out.mkdir(parents=True,exist_ok=True)
    table(out/"runs.csv",rows)
    if stage=="dev":
        table(out/"selection.csv",rank(rows))
        return rank(rows)
    pairs,stats=pair_rows(rows)
    table(out/"pairs.csv",pairs)
    table(out/"paired_stats.csv",stats)
    groups=[]
    for arm in ARMS:
        sub=[r for r in rows if r["arm"]==arm]
        groups.append(dict(arm=arm,n=len(sub),**{k:sum(r[k] for r in sub) for k in
                   ["success","retained","success95","retained95","grokking","near_or_at_95"]},
                   triggered=sum(r["status"]=="triggered" for r in sub),
                   late=sum(r["status"]=="late" for r in sub),
                   never=sum(r["status"]=="never" for r in sub),
                   regressed=sum(bool(r["below_count"]) for r in sub),
                   median_T=median(r["T"] for r in sub),
                   **{"mean_"+k:mean(r[k] for r in sub) for k in
                      ["T","T95","M","final_val_acc","final_val_loss","seconds","diagnostics_s",
                       "diagnostics_pct","S_end","P_end"]}))
    table(out/"arms.csv",groups)
    return stats


if __name__=="__main__":
    print(summarize(sys.argv[1]))
