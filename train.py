"""Run a fixed-budget paired experiment, never evaluating the test partition."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from model import AdditionTransformer, batch, evaluate, events, loss, partitions


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    free, total = torch.cuda.mem_get_info()
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                free_mib=free/2**20, total_mib=total/2**20,
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).strip(),
                source={f:digest(Path(f)) for f in ("model.py", "train.py")},
                start_utc=datetime.now(timezone.utc).isoformat())


@torch.no_grad()
def spectrum(matrix):
    # First axis indexes residues only. Exclude DC and negative frequencies.
    power = np.abs(np.fft.rfft(matrix.cpu().numpy().astype(float), axis=0)[1:]) ** 2
    power = power.sum(axis=1)
    return power / power.sum()


@torch.no_grad()
def measure(model, train, val, step, lr, decay):
    tl, ta = evaluate(model, train)
    vl, va = evaluate(model, val)
    sq = sum(p.square().sum() for p in model.parameters()).item()
    e = spectrum(model.embedding[:, :-1].T)
    w = spectrum(model.readout[:, :-1].T @ model.down)
    return dict(step=step, samples=step*len(train[1]), train_loss=tl, train_acc=ta,
                val_loss=vl, val_acc=va, norm=sq**0.5, norm_sq=sq,
                embed_top5=np.sort(e)[-5:].sum(), map_top5=np.sort(w)[-5:].sum(),
                lr_used=lr, shrink_log=decay), np.stack((e, w))


def run(c, folder):
    folder.mkdir(parents=True, exist_ok=False)
    torch.cuda.empty_cache()
    env = environment()
    torch.manual_seed(c["seed"])
    ids = partitions(c)
    write(folder/"config.json", c)
    write(folder/"split.json", ids)
    env["split_sha256"] = digest(folder/"split.json")
    net = AdditionTransformer(c).cuda()
    env["parameters"] = sum(p.numel() for p in net.parameters())
    write(folder/"environment.json", env)
    train, val = (batch(ids[k], c["p"], "cuda") for k in ("train", "validation"))
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], betas=tuple(c["betas"]),
                            eps=c["eps"], weight_decay=c["wd"], fused=True)
    rows, spectra = [], []
    lr = decay = 0.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (folder/"metrics.csv").open("w", newline="") as log:
        for step in range(c["steps"] + 1):
            if step:
                # Match LambdaLR with scheduler.step() after optimizer.step().
                lr = c["lr"] * min((step-1)/c["warmup"], 1.)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss(net(train[0]), train[1]).backward()
                opt.step()
                decay -= math.log1p(-lr*c["wd"])
            if step % c["eval_every"] == 0:
                row, spec = measure(net, train, val, step, lr, decay)
                torch.cuda.synchronize()
                row["seconds"] = time.perf_counter() - start
                if not rows:
                    writer = csv.DictWriter(log, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                rows.append(row)
                spectra.append(spec)
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError(f"non-finite metric at {step}")
            if step % c["save_every"] == 0 or step == c["steps"]:
                state = dict(step=step, model=net.state_dict(), config=c,
                             split_sha256=env["split_sha256"])
                if step == c["steps"]:
                    state["optimizer"] = opt.state_dict()
                torch.save(state, folder/f"step_{step:06d}.pt")
                print(folder, step, round(row["train_acc"],5), round(row["val_acc"],5),
                      round(row["seconds"],2), flush=True)
    np.save(folder/"spectra.npy", np.stack(spectra))
    torch.cuda.synchronize()
    summary = dict(**events(rows,c), final=rows[-1], seconds=time.perf_counter()-start,
                   peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(folder/"summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    assert cfg["steps"] % cfg["eval_every"] == cfg["save_every"] % cfg["eval_every"] == 0
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    for setting in cfg.pop("runs"):
        run(cfg | setting, args.out / "s{seed}_wd{wd}".format(**setting))
