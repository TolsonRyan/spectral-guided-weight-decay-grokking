"""Render only measured trajectories. A paused decay yields a vertical segment on S."""
import csv
import os
from .design import ROOT,entries,load
os.environ["MPLCONFIGDIR"]=str((ROOT/"cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,PercentFormatter
import numpy as np
from .schedule import ARMS
from .metrics import COMPARATORS
from evaluate import logs

INK="#18344A"
COLORS=dict(zip(ARMS,["#63768B","#7754AB","#C2541E","#2369A2","#00826D"]))
F=ROOT/"figures"
R=ROOT/"results"/"confirm"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                     "axes.axisbelow":True,"axes.edgecolor":"#ACBAC2","text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "grid.color":"#E4EAEF","axes.titleweight":"bold","font.size":10})


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(F/(name+".png"),dpi=150,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def label(fig,title,subtitle):
    fig.text(.055,.965,title,fontsize=18,weight="bold")
    fig.text(.055,.926,subtitle,fontsize=10,color="#52677C")


def curves(data,axis):
    key,unit,name=axis
    fig,axes=plt.subplots(4,5,figsize=(17,10),sharey="row",sharex="col")
    fig.subplots_adjust(top=.83,left=.073,bottom=.095,right=.98,wspace=.13,hspace=.22)
    label(fig,"Generalization and training state by "+name.lower(),
          "Five held-out initializations per arm. Thin lines show individual seeds. Solid curves show medians at the same optimizer step.")
    metrics=[("val_acc","Validation accuracy"),("val_loss","Validation CE"),("norm","Parameter L2"),("map_top5","Readout top-five share")]
    for col,a in enumerate(ARMS):
        color=COLORS[a]
        axes[0,col].set_title(a,color=color,pad=9)
        xs=np.array([d[key]/unit for d in data[a]])
        for i,(metric,title) in enumerate(metrics):
            ax=axes[i,col]
            ys=np.array([d[metric] for d in data[a]])
            for x,y in zip(xs,ys):
                ax.plot(x,y,lw=.9,color=color,alpha=.38)
            ax.plot(np.median(xs,0),np.median(ys,0),color=color,lw=2)
            if i<2:
                train=np.median([d[metric.replace("val","train")] for d in data[a]],0)
                ax.plot(np.median(xs,0),train,ls="--",color=INK,lw=1.1)
            if i==1:
                ax.set_yscale("log")
            if i in (0,3):
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_ylim(-.04,1.05)
            if col==0:
                ax.set_ylabel(title)
            if i==3:
                ax.set_xlabel(name)
            ax.set_xlim(0,xs.max()*1.02)
    msg="Dashed lines show training medians. Cross-entropy uses a logarithmic scale."
    if key=="shrink_log":
        msg+="   Each panel has its own S range. Vertical segments occur during zero decay. Median points use median S at each step."
    fig.text(.055,.018,msg,fontsize=9)
    save(fig,key)


def paired():
    rows=records(R/"pairs.csv")
    fig,axes=plt.subplots(1,4,figsize=(14,5),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,wspace=.1,left=.08,bottom=.2)
    label(fig,"Paired time to generalization","SGWD minus comparator in optimizer steps. Negative differences favor SGWD.")
    lim=max(abs(float(r[k])) for r in rows for k in ("delta_T","delta_T95"))*1.16+1
    for ax,a in zip(axes,COMPARATORS):
        sub=[r for r in rows if r["comparator"]==a]
        ax.set_title(a,color=COLORS[a],pad=12)
        ax.axvline(0,color=INK,lw=1)
        for r in sub:
            d=float(r["delta_T"])
            y=int(r["seed"])
            ax.barh(y,d,height=.43,color=COLORS["SGWD"] if d<0 else "#C2541E")
            ax.scatter(float(r["delta_T95"]),y,color=INK,s=20,marker="D")
            ax.text(d,y-.31,f"{d:+,.0f}",va="center",ha="center",fontsize=8)
        ax.set_xlim(-lim,lim)
        ax.set_yticks(range(10,15))
        ax.set_ylim(14.6,9.35)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:g}k" if x else "0"))
    axes[0].set_ylabel("Initialization seed")
    fig.text(.08,.06,"Bars and labels use sustained 99% accuracy. Diamonds use 95%. Unconfirmed outcomes cost the full 20,000 steps only for this comparison.")
    save(fig,"paired")


def mechanism():
    fit=records(R/"alignment.csv")
    ab=load(R/"ablation.json")
    fig,axes=plt.subplots(1,3,figsize=(15,5.6))
    fig.subplots_adjust(top=.79,bottom=.23,wspace=.31,left=.07,right=.98)
    label(fig,"Cosine alignment and output interventions","Each fit uses training logits only. Ablations act on validation logits at the final checkpoint.")
    for j,a in enumerate(ARMS):
        color=COLORS[a]
        for ax,key in zip(axes[:2],["val_r2","shuffled_r2"]):
            mat=[[float(r[key]) for r in fit if r["run"]==f"s{s}_{a}"] for s in range(10,15)]
            ax.plot(np.arange(0,21),np.median(mat,0),label=a,color=color,marker=".",ms=4)
            ax.set_xlabel("Steps (thousands)")
        for i,k in enumerate(["original","keep_top5","remove_top5","remove_other5"]):
            ys=[]
            for s in range(10,15):
                item=ab[f"s{s}_{a}"][k]
                ys.append(np.mean([z["acc"] for z in item]) if isinstance(item,list) else item["acc"])
            axes[2].scatter(np.arange(5)*.018+i+(j-2)*.13-.035,ys,color=color,s=13,alpha=.8)
    axes[0].set_title("Median validation R²")
    axes[1].set_title("Median R² with shuffled targets")
    axes[2].set_title("Validation accuracy by seed")
    axes[2].set_xticks(range(4),["Full","Keep 5","Drop 5","Other 5"])
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    save(fig,"mechanism")


def development():
    rows=records(ROOT/"results/dev/runs.csv")
    fig,ax=plt.subplots(figsize=(9,4.8))
    for s,col in enumerate(["#00826D","#C2541E","#7754AB"]):
        sub=sorted([r for r in rows if int(r["seed"])==s],key=lambda r:int(r["time_step"]))
        ax.plot(range(4),[int(r["T"]) for r in sub],label=f"Seed {s}",marker="o",color=col)
    ax.set_xticks(range(4),[r["time_step"] for r in sub])
    ax.set_xlabel("Fixed confirmation step (categorical)")
    ax.set_ylabel("Truncated validation arrival (steps)")
    ax.set_title("Fixed-time development runs",loc="left",pad=12)
    ax.legend(frameon=False)
    save(fig,"development")


def main():
    F.mkdir(exist_ok=True)
    data={a:[] for a in ARMS}
    for path,c in entries("confirm"):
        rows=logs(path)
        data[c["arm"]].append({k:np.array([r[k] for r in rows]) for k in rows[0]})
    for axis in [("step",1000,"Steps (thousands)"),("samples",1e6,"Million samples"),
                 ("shrink_log",1,"Cumulative decay S")]:
        curves(data,axis)
    paired()
    mechanism()
    development()


if __name__=="__main__":
    main()
