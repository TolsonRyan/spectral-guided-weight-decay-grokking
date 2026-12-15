"""Plot measured points for every completed run. No smoothing or seed selection."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/mpl").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

COLORS = ["#006B76", "#C35321", "#6455A5", "#315787", "#82782D"]
INK = "#152E40"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#A1B1BE","xtick.color":"#445D70","ytick.color":"#445D70",
                     "axes.titleweight":"bold","axes.titlesize":12, "font.size":10})


def read(path):
    return json.loads(path.read_text())


def load(root):
    groups = {}
    summary_rows = []
    for path in sorted(root.glob("*/summary.json")):
        c,s = read(path.parent/"config.json"),read(path)
        data = np.genfromtxt(path.parent/"metrics.csv",delimiter=",",names=True)
        groups.setdefault(c["wd"],{})[c["seed"]] = (data,s)
        final = s.pop("final")
        summary_rows.append(dict(run=path.parent.name,seed=c["seed"],wd=c["wd"],
                                 **s,**{"end_"+k:v for k,v in final.items()}))
    with (root/"summary.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=summary_rows[0].keys())
        w.writeheader()
        w.writerows(summary_rows)
    return groups


def draw(root,out,mechanism):
    groups = load(root)
    wds = sorted(groups,reverse=True)
    seeds = sorted(set().union(*groups.values()))
    colors = dict(zip(seeds,COLORS))
    if mechanism:
        with (root/"alignment.csv").open() as f:
            fits = list(csv.DictReader(f))
    title = "Parameter norms and Fourier structure" if mechanism else "Memorization and delayed generalization"
    subtitle = ("Top five frequencies at each step, excluding DC. Dots show held-out cosine fits every 1,000 steps."
                if mechanism else "Modular addition (p = 113)     /     30% training data     /     Each line follows one initialization")
    fig,axes = plt.subplots(2,len(wds),figsize=(12,7.6),squeeze=False)
    fig.subplots_adjust(top=.80,bottom=.115,left=.085,right=.974,wspace=.23,hspace=.39)
    fig.text(.042,.94,title,fontsize=19,weight="bold")
    fig.text(.043,.898,subtitle,fontsize=10,color="#465F71")
    handles = [Line2D([],[],lw=2.5,color=colors[s],label=f"Seed {s}") for s in seeds]
    if mechanism:
        handles += [Line2D([],[],color=INK,ls="-",label="Readout map"),
                    Line2D([],[],color=INK,ls="--",label="Embedding"),
                    Line2D([],[],color=INK,ls=":",marker="o",ms=4,label="Validation R²")]
    else:
        handles += [Line2D([],[],color=INK,ls="-",label="Validation"),
                    Line2D([],[],color=INK,ls="--",label="Training")]
    fig.legend(handles=handles,ncol=len(handles),bbox_to_anchor=(.034,.883),
               loc="upper left",frameon=False,fontsize=9)
    for col,wd in enumerate(wds):
        top,bottom = axes[:,col]
        top.set_title(f"Weight decay = {wd}",loc="left",pad=9)
        for seed,(data,s) in groups[wd].items():
            color = colors[seed]
            x = data["step"]
            if mechanism:
                top.plot(x,data["norm"],lw=1.7,color=color)
                bottom.plot(x,data["map_top5"],lw=1.6,color=color)
                bottom.plot(x,data["embed_top5"],lw=1.4,ls="--",color=color)
                series = [r for r in fits if r["run"]==f"s{seed}_wd{wd}"]
                bottom.plot([int(r["step"]) for r in series],[float(r["val_r2"]) for r in series],
                            ls=":",lw=1,marker="o",ms=3,color=color)
            else:
                for a,metric in [(top,"acc"),(bottom,"loss")]:
                    for prefix,style in [("train","--"),("val","-")]:
                        a.plot(x,data[prefix+"_"+metric],lw=1.55,ls=style,color=color,alpha=.9)
        if mechanism:
            top.set_ylabel("Parameter L2 norm")
            bottom.set_ylabel("Power share or R²")
            bottom.set_ylim(-.05,1.05)
        else:
            top.set_ylabel("Accuracy")
            top.yaxis.set_major_formatter(PercentFormatter(1))
            top.set_ylim(-.04,1.05)
            bottom.set_ylabel("Cross-entropy (log scale)")
            bottom.set_yscale("log")
        bottom.set_xlabel("Optimizer steps")
        for a in (top,bottom):
            a.set_axisbelow(True)
            a.grid(axis="y",color="#E1E9EF",lw=.85)
            a.set_xlim(0,x[-1])
            a.set_xticks(np.linspace(0,x[-1],6))
            a.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:,.0f}"))
    for row in axes:
        low,high = zip(*(a.get_ylim() for a in row))
        for a in row:
            a.set_ylim(min(low),max(high))
    fig.text(.043,.026,"All completed seeds shown. Overlapping curves may coincide. Final test split excluded.",
             fontsize=9,color="#465F71")
    filename = "mechanism" if mechanism else "learning"
    fig.savefig(out/f"{filename}.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    draw(args.root,args.out,False)
    if (args.root/"alignment.csv").exists():
        draw(args.root,args.out,True)
