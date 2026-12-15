"""Rebuild the four vector figures from archived observations. No model calls."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent.parent
out=root/"report/figures"
def read(file):
    with (root/file).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))
def col(rows,key):
    return np.array([float(r[key]) for r in rows])
def curve(path):
    return np.genfromtxt(root/path/"metrics.csv",names=True,delimiter=",")
index=read("round4/index.csv")
teal="#00675e"; brick="#be4826"; blue="#37588b"; gold="#946409"; grey="#505965"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":9.7,
 "axes.titleweight":"bold","axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.edgecolor":"#80929b","ytick.major.size":0,
 "xtick.major.size":2,"axes.axisbelow":True,"lines.linewidth":1.6,"pdf.fonttype":42,
 "legend.fontsize":8.5,"legend.frameon":False,"legend.handlelength":1.35,
 "legend.handletextpad":.4,"legend.borderpad":.2,"legend.labelspacing":.22,
 "pdf.compression":9,"savefig.transparent":False})
def panels(titles,h=2.12):
    fig,axes=plt.subplots(1,len(titles),figsize=(7,h),layout="constrained")
    fig.get_layout_engine().set(w_pad=.025,h_pad=.025,wspace=.05)
    for a,t in zip(axes,titles):
        a.set_title(t,loc="left",pad=6)
        a.grid(axis="y",lw=.65,color="#d7dfe3")
    return fig,axes
def save(f,s):
    f.savefig(out/(s+".pdf"),metadata={"CreationDate":None,"ModDate":None});plt.close(f)
def unit(a):
    a.set(ylim=(-.03,1.04),yticks=[0,.5,1])
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
def thousands(a):
    a.set(xticks=[0,5,10,15,20],xlim=(-.3,20.3),xlabel="Updates (thousands)")
def baseline():
    f,(a,b,c)=panels(["A   Memorization gap","B   Fixed decay","C   Training fraction"])
    for arm,k,label,color,ls in [("wd1","train_acc","Train, 1",grey,"--"),("wd1","val_acc","Val., 1",teal,"-"),
                                  ("wd0","val_acc","Val., 0",brick,":")]:
        y=np.stack([curve(r["path"])[k] for r in index if r["arm"]==arm])
        x=curve("runs/round1/s0_wd1")["step"]/1000
        a.plot(x,y.mean(0),ls,color=color,label=label)
    a.legend(loc="center right"); unit(a); thousands(a)
    for wd,color,ls in zip(["0","0.3","1","3","5"],[grey,brick,teal,gold,blue],[":","--","-","-.",(0,(4,1))]):
        y=np.stack([curve(r["path"])["val_acc"] for r in index if r["arm"]=="wd"+wd])
        b.plot(x,y.mean(0),ls=ls,color=color,label=wd)
    b.legend(loc="center",bbox_to_anchor=(.675,.56)); unit(b); thousands(b)
    for n,color,ls in zip([20,30,40],[brick,teal,blue],["--","-","-."]):
        logs=[curve(r["path"]) for r in index if r["arm"]=="f"+str(n)]
        keep=logs[0]["samples"]<=51060000
        c.plot(logs[0]["samples"][keep]/1e6,np.mean([u["val_acc"][keep] for u in logs],axis=0),
               ls,color=color,label=str(n)+"%")
    c.set(xlim=(-1,52),xticks=[0,10,20,30,40,50],xlabel="Examples (millions)")
    c.legend(loc="center right"); unit(c); save(f,"controls")
def time():
    f,(a,b,c)=panels(["A   Decay in seed 13","B   Seed 11 accuracy","C   Seed 13 accuracy"])
    for arm,label,color,ls in [("Time-Guided","Time",brick,"--"),("SGWD","SGWD",teal,"-")]:
        folder="round3/runs/confirm/s13_"+arm
        u=np.load(root/folder/"updates.npy")
        a.step(np.arange(1,15001)/1000,u[:15000,1],where="post",ls=ls,color=color,label=label)
        for seed,ax in [(11,b),(13,c)]:
            m=curve("round3/runs/confirm/s"+str(seed)+"_"+arm)
            ax.plot(m["step"]/1000,m["val_acc"],ls,color=color,label=label)
    a.set(ylim=(-.12,2.14),yticks=[0,1,1.999],yticklabels=["0","1","1.999"],xlim=(-.2,15))
    a.legend(loc="lower center",bbox_to_anchor=(.48,.06))
    for ax,seed,lim in [(b,11,(0,2.5)),(c,13,(8,14.5))]:
        t=next(int(r["trigger"]) for r in read("round3/results/confirm/runs.csv") if r["arm"]=="SGWD" and int(r["seed"])==seed)/1000
        ax.axvspan(t,t+2,color=teal,alpha=.09);ax.axvspan(t+2,t+4,color=grey,alpha=.14)
        ax.set_xlim(*lim);unit(ax)
    b.set_xticks([0,1,2]);c.set_xticks([8,10,12,14])
    for ax in (a,b,c): ax.set_xlabel("Updates (thousands)")
    save(f,"timing")
def decay():
    f,(a,b,c)=panels(["A   Arrival difference","B   Decay difference","C   Matched targets"])
    data=read("round4/paired_G.csv")[:-1]
    for ax,key,label in [(a,"delta_G","Updates to G"),(b,"delta_S","S at G")]:
        vals=col(data,key)
        ax.bar(col(data,"seed"),vals,color=[teal if x<0 else brick for x in vals],width=.66)
        ax.set(xticks=range(10,15),xlabel="Initialization seed",ylabel=label)
        ax.axhline(0,color=grey,lw=.75)
    a.set_yticks([-1000,-500,0,500]);b.set_yticks([0,.5,1])
    m=read("round4/matched_mean.csv")
    for k,label,color,style in [("time","Time",brick,"s--"),("SG","SGWD",teal,"o-")]:
        c.plot(col(m,"target"),col(m,"acc_"+k),style,color=color,ms=4,label=label)
    c.set(xlabel="Target S",xticks=[2,6,10,14,18]);c.legend(loc="lower right");unit(c)
    save(f,"decay")
def mechanism():
    f,(a,b,c)=panels(["A   Parameter norm","B   Top-five share","C   Template fit"])
    d=[r for r in read("round4/trajectories.csv") if r["arm"]=="SGWD"]
    x=sorted({int(r["step"]) for r in d})
    for ax,k,label,color,style in [(a,"norm","L2",blue,"-"),(b,"embed5","Embedding",gold,"--"),
             (b,"map5","Readout",teal,"-"),(c,"val_r2","Validation",teal,"-"),(c,"shuffled_r2","Shuffled",grey,"--")]:
        y=np.stack([col([r for r in d if int(r["step"])==s],k) for s in x])
        if ax is a: ax.fill_between(np.array(x)/1000,y.min(1),y.max(1),color=blue,alpha=.14)
        ax.plot(np.array(x)/1000,y.mean(1),style,color=color,label=label,marker=".",ms=3)
    unit(b); b.legend(loc="lower right")
    c.legend(loc="center right"); c.set(ylim=(-1.09,1.08),yticks=[-1,0,1])
    for ax in (a,b,c): thousands(ax)
    save(f,"mechanism")
if __name__=="__main__":
    baseline(); time(); decay(); mechanism()
