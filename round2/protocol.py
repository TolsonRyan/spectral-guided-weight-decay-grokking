"""Run from project root with python -B -m round2.protocol."""
from pathlib import Path
from collections import defaultdict
import sys
import train
import torch
import model
from evaluate import read, logs

R = Path("round2")
OLD = Path("runs/round1")


def common(c):
    parts = model.partitions(c)
    full = model.partitions(c | {"train_fraction":.4})
    n = len(parts["train"])
    assert parts["train"] == full["train"][:n]
    return dict(train=parts["train"], validation=full["validation"],
                test=full["test"], unused=full["train"][n:])


def paths(group):
    cfg = read(R/"configs"/(group+".json"))
    for params in cfg.pop("runs"):
        yield R/"runs"/group/"s{seed}_wd{wd}".format(**params), cfg | params


def score(rows, g):
    return (g is not None and rows[-1]["val_acc"] >= .99,
            20000 if g is None else g)


def ranking(groups):
    results = defaultdict(list)
    for group in groups:
        for path,c in (base() if group=="base" else paths(group)):
            rows = logs(path)
            assert rows[-1]["step"] == 20000
            g = model.events(rows,c)["generalization"]
            results[c["wd"]].append(score(rows,g))
    assert all(len(v)==3 for v in results.values())
    return sorted([(-sum(a for a,b in v),sum(b for a,b in v)/3,w)
                   for w,v in results.items()])


def base():
    for p in sorted(OLD.glob("*/summary.json")):
        yield p.parent,read(p.parent/"config.json")



def run(group):
    if group.startswith("f") and group!="fixed":
        train.partitions = common
    else:
        train.partitions = model.partitions
    for folder,c in paths(group):
        train.run(c,folder)


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if "fixed" in sys.argv:
        run("fixed")
    # rank all 12 runs only after all files are present
    rank = ranking(["base","fixed"])
    train.write(R/"decision.json",rank)
    print(rank,flush=True)
    if rank[0][0]==-3 and rank[0][2]==3:
        run("boundary")
    for g in ["f30","f20","f40"]:
        run(g)
