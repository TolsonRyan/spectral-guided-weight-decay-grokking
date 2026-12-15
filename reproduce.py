"""Optional fresh training, strictly separated from immutable results and test evaluation."""
import argparse
from pathlib import Path
import csv, hashlib, json
import train
import torch
from model import partitions
from round2.protocol import common
from round3.runner import train_one
from round3.design import entries
from evaluate import diagnose
from alignment import trajectory

def read(file):
    return json.loads(Path(file).read_text(encoding="utf8"))

def plan():
    for name in ("dev","confirm"):
        for path,cfg in entries(name):
            assert cfg==read(path/"config.json")
    with open("round4/index.csv",encoding="utf8") as f:
        runs=list(csv.DictReader(f))
    assert len(runs)==len({r["path"] for r in runs})==61
    result=[]
    for r in runs:
        path=Path(r["path"])
        assert path.parts[0] in ("runs","round2","round3") and ".." not in path.parts
        file=path/"config.json"
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r["config_sha"]
        c=read(file)
        split=common if r["kind"]=="fraction" else partitions
        assert split(c)==read(path/"split.json")
        result.append((path,c,split))
    return result

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",help="Exact path from round4/index.csv, or all")
    parser.add_argument("--train",action="store_true",help="Explicitly opt into new CUDA training")
    parser.add_argument("--out",type=Path,help="A new output directory outside the checkout")
    args=parser.parse_args()
    runs=plan()
    if args.run and args.run!="all":
        runs=[item for item in runs if item[0].as_posix()==args.run]
    if not runs: parser.error("Unknown run")
    if not args.train:
        print("Verified configuration and split plan. No training.")
        for p,c,_ in runs: print(p.as_posix(), "seed", c["seed"])
        return
    if not args.run or not args.out: parser.error("Training requires --run and --out")
    dest=args.out.resolve()
    if dest.is_relative_to(Path.cwd().resolve()) or dest.exists():
        parser.error("Use a new directory outside this checkout")
    if not torch.cuda.is_available(): parser.error("CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    dest.mkdir(parents=True)
    events=[]
    for p,c,split in runs:
        d=dest/p
        if "stage" in c:
            train_one(d,c)
        else:
            train.partitions=split
            try:
                train.run(c,d)
            finally:
                train.partitions=partitions
        assert read(d/"split.json")==split(c)
        summary=read(d/"summary.json")
        g=summary["generalization"]
        events.append(dict(path=p.as_posix(),M=summary["memory"],G=g,T=g if g is not None else 20000,
                           strict=summary["grokking"],final=summary["final"]["val_acc"]))
        train.write(d/"validation_ablation.json",diagnose(d,"cuda"))
        train.write(d/"alignment.json",list(trajectory(d,"cuda")))
        train.write(dest/"events.json",events)
    print("Completed validation-only reproduction in",dest)

if __name__=="__main__":
    run()
