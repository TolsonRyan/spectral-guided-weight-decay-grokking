import os
from .analysis import R,CAP,logs,csv
os.environ["MPLCONFIGDIR"]=str(R.resolve()/"cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

F=R/"figures"
colors=["#06746D","#B74A21","#5A54A4","#1673B0","#86531B"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                     "grid.alpha":.18,"font.size":10,"axes.titleweight":"bold"})
def save(fig,name):
    fig.savefig(F/(name+".png"),dpi=160,bbox_inches="tight")
    plt.close(fig)

def curves(rows,tags,name,title,samples=False):
    fig,axes=plt.subplots(2,len(tags),figsize=(3.45*len(tags),6),sharex=True,sharey="row")
    for col,tag in enumerate(tags):
        top,bot=axes[:,col]
        top.set_title(tag)
        for r in rows:
            if r["condition"]!=tag:
                continue
            z=logs(Path(r["path"]))
            if samples:
                z=[a for a in z if a["samples"]<=CAP]
            x=[a["samples"]/1e6 if samples else a["step"]/1000 for a in z]
            for ax,k in [(top,"acc"),(bot,"loss")]:
                for part,ls in [("train","--"),("val","-")]:
                    ax.plot(x,[a[part+"_"+k] for a in z],ls,color=colors[int(r["seed"])],lw=1.5)
        bot.set_yscale("log")
        bot.set_xlabel("Million training examples" if samples else "Steps (thousands)")
    axes[0,0].set_ylabel("Accuracy")
    axes[1,0].set_ylabel("Cross-entropy")
    fig.suptitle(title,fontsize=15,weight="bold")
    handles=[Line2D([],[],color=colors[i],label=f"Seed {i}") for i in range(3)]
    handles.extend(Line2D([],[],color="black",ls=l,label=t) for l,t in [("--","Train"),("-","Validation")])
    fig.legend(handles=handles,ncol=5,loc="upper center",bbox_to_anchor=(.5,.935),frameon=False)
    fig.subplots_adjust(top=.78,wspace=.12)
    save(fig,name)


def main():
    F.mkdir(exist_ok=True)
    rows=list(csv.DictReader(open(R/"summary.csv")))
    tags=["wd0","wd0.3","wd1","wd3","wd5","f20","f30","f40"]
    curves(rows,tags[:5],"fixed","Fixed weight decay at 30% training data")
    curves(rows,tags[5:],"steps","Common validation set  /  20,000 updates")
    curves(rows,tags[5:],"samples","Common validation set  /  51.06 million example cap",True)
    dev=list(csv.DictReader(open(R/"signals.csv")))
    fig,ax=plt.subplots(figsize=(11,9))
    marks=[("k5_30_confirm","o","30% power"),("k5_40_confirm","s","40% power"),
           ("norm50_confirm","^","Norm ≤ 50"),("generalization","D","G (backdated)")]
    for j,(k,m,title) in enumerate(marks):
        ax.scatter([],[],color=colors[j],marker=m,label=title)
    labels=[]
    for i,tag in enumerate(tags):
        for a in sorted([r for r in dev if r["condition"]==tag],key=lambda x:x["seed"]):
            y=len(labels)
            labels.append(tag+"   /   "+a["seed"])
            if i%2==0: ax.axhspan(y-.5,y+.5,color="#EFF4F7",zorder=-1)
            for j,(k,m,_) in enumerate(marks):
                if a[k]:
                    ax.scatter(float(a[k]),y+.16*(j-1.5),color=colors[j],s=30,marker=m)
            if not a["generalization"]:
                ax.text(20000,y,"no G",ha="right",va="center",color="#93441C")
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.65)
    ax.set_xscale("log")
    ticks=[250,500,1000,2000,4000,8000,12000,20000]
    ax.set_xticks(ticks,[str(t) for t in ticks])
    ax.set_xlim(220,21500)
    ax.set_xlabel("Optimizer steps (log scale)   /   Missing markers indicate no confirmation")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=4,frameon=False)
    ax.set_title("Online confirmations and sustained validation accuracy by condition and seed",pad=42)
    save(fig,"events")


if __name__=="__main__":
    main()
