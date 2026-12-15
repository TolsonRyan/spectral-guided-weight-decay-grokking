"""Read-only reproduction of frozen summaries; supplemental figure and packaging.
Written after confirmation. This script does not train, select or change a policy.
"""
import csv
import io
import sys
import zipfile
from pathlib import Path
from .design import ROOT,entries,load,sha,manifest,once,check,rank
from .metrics import describe,pair_rows
from .verify import split_check
import numpy as np

ZIP=ROOT/"ROUND3_REVIEW.zip"
INDEX=ROOT/"REVIEW_MANIFEST.json"


def compare(path,records):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=records[0])
    w.writeheader()
    w.writerows(records)
    with path.open() as f:
        assert list(csv.reader(f))==list(csv.reader(io.StringIO(buf.getvalue()))),path


def calculations():
    lock=load(ROOT/"confirmation_lock.json")
    check(lock["sources"])
    for stage in ("dev","confirm"):
        out=ROOT/"results"/stage
        rec=[describe(p,c) for p,c in entries(stage)]
        compare(out/"runs.csv",rec)
        with (out/"alignment.csv").open() as f:
            fits=list(csv.DictReader(f))
        assert len(fits)==21*len(rec)
        assert len(load(out/"ablation.json"))==len(rec)
        with (out/"audit.csv").open() as f:
            audit={item["run"]:item for item in csv.DictReader(f)}
        for p,c in entries(stage):
            split_check(load(p/"split.json"))
            assert sha(p/"step_020000.pt")==audit[p.name]["final_sha"]
            assert sorted(int(x["step"]) for x in fits if x["run"]==p.name)==list(range(0,20001,1000))
            if stage=="confirm":
                assert load(p/"environment.json")["start_utc"]>lock["utc"]
            else:
                assert load(p/"summary.json")["end_utc"]<lock["utc"]
        if stage=="dev":
            compare(out/"selection.csv",rank(rec))
            assert rank(rec)==lock["ranked"]
        else:
            pairs,stats=pair_rows(rec)
            compare(out/"pairs.csv",pairs)
            compare(out/"paired_stats.csv",stats)
    print("Locked hashes, chronology, 37 final hashes, 777 alignment records, selection and paired statistics matched.")
    return [r for r in pairs if r["comparator"]=="Time-Guided"]


def figure(pairs):
    from .charts import plt,INK,save
    fig,axes=plt.subplots(1,2,figsize=(11,4.9))
    fig.subplots_adjust(left=.10,right=.91,wspace=.33,top=.73,bottom=.18)
    fig.text(.055,.92,"SGWD versus the tuned fixed trigger",weight="bold",fontsize=17)
    fig.text(.055,.85,"Each row compares one initialization. Both schedules finish at S = 20.0045.",fontsize=10)
    for ax,key,title,bounds in zip(axes,["delta_T","delta_S_G"],
                                  ["Difference in steps to G","Difference in cumulative decay at G"],
                                  [(-1200,700),(-.16,1.36)]):
        ax.set_title(title,fontsize=11,pad=10)
        ax.set_xlim(*bounds)
        ax.axvline(0,color=INK,lw=1)
        ax.set_yticks(range(10,15))
        ax.set_ylim(14.6,9.4)
        for r in pairs:
            value=r[key]
            color="#087369" if key=="delta_T" and value<0 else "#BE5228" if key=="delta_T" else "#49619B"
            ax.barh(r["seed"],value,height=.42,color=color)
            ax.annotate(f"{value:+,d}" if key=="delta_T" else f"{value:+.3f}",
                        (value,r["seed"]),ha="right" if value<0 else "left",va="center",
                        xytext=(-5 if value<0 else 5,0),textcoords="offset points")
    axes[0].set_ylabel("Seed")
    fig.text(.055,.035,"Differences are SGWD minus Time-Guided. G is the first of three consecutive validation scores at or above 99%.",fontsize=9)
    save(fig,"primary")


def example():
    """Descriptive post-run example. Select the largest primary loss for SGWD."""
    from .charts import plt,COLORS,save
    from evaluate import logs
    import csv
    with (ROOT/"results/confirm/pairs.csv").open() as f:
        seed=max((r for r in csv.DictReader(f) if r["comparator"]=="Time-Guided"),
                 key=lambda r:int(r["delta_T"]))["seed"]
    root=ROOT/"runs/confirm"
    c=load(root/f"s{seed}_SGWD"/"summary.json")["trigger"]
    fig,axes=plt.subplots(3,1,figsize=(10,7.5),sharex=True)
    fig.subplots_adjust(top=.78,hspace=.15)
    fig.text(.12,.94,f"Seed {seed}   /   Largest SGWD delay relative to the fixed trigger",
             fontsize=15,weight="bold")
    fig.text(.12,.89,"Shading marks the boost and pause in the SGWD schedule. Lines connect measured points.")
    for a in ["Constant-1","Time-Guided","Norm-Guided","SGWD"]:
        rows=logs(root/f"s{seed}_{a}")
        for ax,key in zip(axes,["val_acc","map_top5","norm"]):
            ax.plot([r["step"] for r in rows],[r[key] for r in rows],
                    color=COLORS[a],label=a,lw=2 if a=="SGWD" else 1.4)
    for ax,title in zip(axes,["Validation accuracy","Top-five share","Parameter L2"]):
        ax.set_ylabel(title)
        ax.axvspan(c,c+2000,color="#9EDBC0",alpha=.28,lw=0)
        ax.axvspan(c+2000,c+4000,color="#FFCC84",alpha=.24,lw=0)
        ax.set_xlim(c-1600,c+6200)
    axes[0].text(c+1000,.84,"WD 1.999",ha="center")
    axes[0].text(c+3000,.84,"WD 0",ha="center")
    axes[-1].set_xlabel("Optimizer steps")
    axes[0].legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=4,frameon=False)
    save(fig,"case")


def package():
    check(load(ROOT/"historical.json"))
    assert not ZIP.exists() and not INDEX.exists()
    sources=load(ROOT/"confirmation_lock.json")["sources"]
    files={Path(k) for k in sources}|{Path("configs/pilot.json"),Path("PROVENANCE.md"),Path("ROUND1_METHODS.md"),
           Path("round2/RESEARCH_PLAN.md"),Path("round2/ROUND2_RESULTS.md")}
    for p in ROOT.rglob("*"):
        if not p.is_file() or {"cache","__pycache__",".venv"}.intersection(p.parts):
            continue
        if p.suffix==".pt" and p.name!="step_020000.pt":
            continue
        if p.suffix in {".json",".csv",".py",".md",".png",".npy",".txt",".pt"}:
            files.add(p)
    assert all(p.name=="step_020000.pt" for p in files if p.suffix==".pt")
    assert len([p for p in files if p.suffix==".pt"])==37
    once(INDEX,manifest(files))
    files.add(INDEX)
    with zipfile.ZipFile(ZIP,"x",compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):
            archive.write(p,p.as_posix())
    with zipfile.ZipFile(ZIP) as archive:
        assert len(archive.namelist())==len(files)
        assert all(archive.read(p.as_posix())==p.read_bytes() for p in files)
    print(len(files),ZIP.stat().st_size,sha(ZIP))


if __name__=="__main__":
    rows=calculations()
    if "--figure" in sys.argv:
        figure(rows)
        example()
    if "--pack" in sys.argv:
        package()
    if INDEX.exists():
        check(load(INDEX))
        print("Review manifest passed.")
