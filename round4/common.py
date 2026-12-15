from pathlib import Path
import csv,json,hashlib,datetime
import numpy as np
R=Path("round4")
H=Path("round3")
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def log(p):
    return np.genfromtxt(p/"metrics.csv",delimiter=",",names=True)
def write(p,items):
    with (R/p).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator="\n")
        w.writeheader()
        w.writerows(items)
def dump(p,obj,mode="w"):
    with (R/p).open(mode,encoding="utf8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
def hashes(paths):
    return {Path(p).as_posix():sha(p) for p in sorted(set(map(Path,paths)))}
def check(d):
    for p,h in d.items():
        if sha(p)!=h: raise ValueError(p)
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def lock(name,data):
    p=R/(name+".json")
    dump(p.name,dict(utc=now(),**data),"x")
    (R/(name+".sha256")).open("x").write(sha(p)+"  "+p.name+"\n")
def locked(name):
    p=R/(name+".json")
    assert sha(p)==(R/(name+".sha256")).read_text().split()[0]
    d=read(p)
    check(d["sources"])
    return d
def runs(stage):
    for r in rows(H/"results"/stage/"runs.csv"):
        yield H/"runs"/stage/r["run"],r
def hit(m,flag):
    i=np.flatnonzero(flag[:-2]&flag[1:-1]&flag[2:])
    return int(m["step"][i[0]+2]) if len(i) else None
def event(m):
    t=hit(m,m["val_acc"]>=.99)
    return t-100 if t is not None else None
def mean(x):
    return float(np.mean(x)) if len(x) else None
