from .common import *
import os
os.environ["MPLCONFIGDIR"]=str((R/"cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                     "grid.alpha":.18,"axes.titleweight":"bold","font.size":10})
blue="#12687a"; orange="#ca5625"
def series(a,key):
    return np.array([float(r[key]) for r in a])
def finish(fig,name):
    fig.savefig(R/(name+".png"),dpi=170,bbox_inches="tight"); plt.close(fig)
def plot():
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    pairs=rows(R/"paired_G.csv")[:-1]
    for a,key,title in zip(ax[0,:2],["delta_G","delta_S"],["Steps to G","S at G"]):
        y=series(pairs,key)
        a.bar(series(pairs,"seed"),y,color=[blue if v<0 else orange for v in y])
        a.axhline(0,color="black",lw=.7); a.set(xlabel="Seed",title=title+"  ·  SGWD minus Time")
    grid=rows(R/"matched.csv")
    for a,key,title in zip(ax.flat[2:],["step","acc","power","norm"],["Observed step","Validation accuracy","Readout top-five share","Parameter L2 norm"]):
        for suffix,c in (("SG",blue),("time",orange)):
            for i in range(10,15):
                d=[r for r in grid if int(r["seed"])==i]
                a.plot(series(d,"target"),series(d,key+"_"+suffix),color=c,alpha=.15,lw=1)
            d=rows(R/"matched_mean.csv")
            a.plot(series(d,"target"),series(d,key+"_"+suffix),".-",color=c,lw=2,label="SGWD" if suffix=="SG" else "Time")
        a.set(xlabel="Target S  ·  first observed crossing",title=title,xticks=[2,6,10,14,18,20])
    ax[1,0].legend(); fig.suptitle("Matched decay targets   /   faint lines show individual seeds",fontsize=15)
    finish(fig,"decay")
    fig,ax=plt.subplots(2,2,figsize=(11,6),layout="constrained")
    for col,(seed,t,lo,hi) in enumerate([(11,500,0,4700),(13,8800,8000,14600)]):
        for a,key,title in zip(ax[:,col],["acc","power"],["Validation accuracy","Readout top-five share"]):
            a.axvspan(t,t+2000,color=blue,alpha=.10,label="SGWD boost")
            a.axvspan(t+2000,t+4000,color="#888888",alpha=.13,label="SGWD pause")
            for arm,c in [("Time-Guided",orange),("SGWD",blue)]:
                d=[r for r in rows(R/"cases.csv") if r["arm"]==arm and int(r["seed"])==seed]
                a.plot(series(d,"step"),series(d,key),color=c,label=arm,lw=2)
            a.set(xlim=(lo,hi),ylim=(0,1.04),title=f"Seed {seed}  /  {title}",xlabel="Update")
    ax[0,1].legend(fontsize=8)
    finish(fig,"failures")
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    data=rows(R/"trajectories.csv")
    for a,k,title in zip(ax.flat,["norm","embed5","map5","val_r2","shuffled_r2","acc"],
          ["Parameter L2","Embedding top five","Readout top five","Cosine validation R²","Shuffled R²","Validation accuracy"]):
        for arm,c in [("wd0","#888888"),("Constant-5","#6548a2"),("SGWD",blue),("Time-Guided",orange)]:
            v=np.array([series([r for r in data if r["arm"]==arm and int(r["step"])==t],k).mean()
                         for t in range(0,20001,1000)])
            a.plot(range(21),v,color=c,label=arm,lw=1.9)
        a.set(title=title,xlabel="Updates (thousands)")
    ax[0,0].legend(fontsize=8)
    fig.suptitle("Validation mechanisms   /   WD 0 development (n=3), confirmation arms (n=5 each)",fontsize=14)
    finish(fig,"mechanisms")
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for a,wd in zip(ax,["1","5"]):
        a.set_title("WD "+wd+"   /   MAE in steps")
        for i,(data,t) in enumerate([("forecast",0)]+[("landmark",t) for t in read(R/"PREDICTION_LOCK.json")["params"][wd]["landmarks"]]):
            d={r["signal"]:r for r in rows(R/(data+"_summary.csv")) if r["wd"]==wd and int(r["at"] or 0)==t}
            a.bar(np.arange(4)+.25*(i-1),[float(d[k]["MAE"]) for k in ["clock","q30","q40","norm"]],.24,
                  label=("At signal" if not t else "Step "+str(t))+" (n="+d["clock"]["valid"]+")",color=[blue,orange,"#8873ac"][i])
        a.set_xticks(range(4),["Clock","30%","40%","Norm"]); a.legend(fontsize=8); a.set_ylim(0,a.get_ylim()[1]*1.35)
    fig.suptitle("Post hoc forecasts   /   landmark estimates fall back to the clock",fontsize=14)
    finish(fig,"prediction")
if __name__=="__main__": plot()
