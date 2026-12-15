"""Configuration shared by the two stages. Invoke from the project root."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from .schedule import ARMS

ROOT = Path("round3")
CFG = ROOT/"configs"
CANDIDATES = [250,4300,4500,7000]
BASE = ["train.py","model.py","alignment.py","evaluate.py","test_model.py",
        "configs/round1.json","requirements.txt"]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def once(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def table(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def manifest(paths):
    return {Path(p).as_posix():sha(p) for p in sorted(map(Path,paths))}


def check(hashes):
    for path,h in hashes.items():
        if sha(path)!=h:
            raise RuntimeError(f"Hash mismatch in {path}")


def configuration(stage,winner=None):
    base=load("configs/round1.json")
    del base["runs"]
    assert base["steps"]==20000 and base["eval_every"]==50 and base["save_every"]==1000
    runs=[]
    if stage=="dev":
        for s in range(3):
            for t in CANDIDATES[s:]+CANDIDATES[:s]:
                runs.append(dict(seed=s,arm="Time-Guided",time_step=t))
    else:
        assert stage=="confirm" and winner in CANDIDATES
        for i,s in enumerate(range(10,15)):
            for a in ARMS[i:]+ARMS[:i]:
                runs.append(dict(seed=s,arm=a,time_step=winner if a=="Time-Guided" else None))
    return dict(stage=stage,base=base,runs=runs)


def entries(stage):
    config=load(CFG/f"{stage}.json")
    for order,item in enumerate(config["runs"],1):
        c=config["base"] | item | dict(order=order,stage=stage)
        name=f's{c["seed"]}_{c["arm"]}'
        if stage=="dev":
            name+=f'_{c["time_step"]}'
        yield ROOT/"runs"/stage/name,c


def rank(results):
    ranking=[]
    for t in CANDIDATES:
        group=[r for r in results if r["time_step"]==t]
        assert sorted(r["seed"] for r in group)==[0,1,2]
        ranking.append(dict(time_step=t,retained=sum(r["retained"] for r in group),
                            mean_T=sum(r["T"] for r in group)/3))
    return sorted(ranking,key=lambda r:(-r["retained"],r["mean_T"],r["time_step"]))


if __name__=="__main__":
    history=[p for p in Path(".").iterdir() if p.is_file()]
    for folder in ["configs","runs","figures","round2"]:
        history.extend(p for p in Path(folder).rglob("*") if p.is_file() and
                       not {"__pycache__","cache"}.intersection(p.parts))
    once(ROOT/"historical.json",manifest(history))
    once(CFG/"dev.json",configuration("dev"))
    sources=BASE+[CFG/"dev.json",ROOT/"schedule.py",ROOT/"design.py",ROOT/"runner.py",
                  ROOT/"test_round3.py",ROOT/"historical.json"]
    once(ROOT/"development_lock.json",dict(utc=now(),fixed_times=CANDIDATES,
         selection=["max confirmed G99 and final accuracy >= 0.99 count",
                    "min mean T99 with missing G cost 20000","earlier time"],
         sources=manifest(sources)))
