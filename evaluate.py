"""Reload local checkpoints, audit logs, and run validation-only diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train import digest, spectrum, write
from model import AdditionTransformer, batch, evaluate, events, partitions


def read(path):
    return json.loads(path.read_text())


def logs(folder):
    with (folder/"metrics.csv").open() as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]


def restore(folder, step, device="cpu"):
    c = read(folder/"config.json")
    state = torch.load(folder/f"step_{step:06d}.pt", map_location="cpu", weights_only=True)
    assert state["config"] == c and state["step"] == step
    assert state["split_sha256"] == digest(folder/"split.json")
    model = AdditionTransformer(c)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def audit(folder, device):
    c, ids = read(folder/"config.json"), read(folder/"split.json")
    assert ids == partitions(c)
    assert sorted(sum(ids.values(), [])) == list(range(c["p"]**2))
    summary, rows = read(folder/"summary.json"), logs(folder)
    assert [r["step"] for r in rows] == list(range(0,c["steps"]+1,c["eval_every"]))
    assert all(r["samples"] == r["step"] * len(ids["train"]) for r in rows)
    assert all(np.isfinite(list(r.values())).all() for r in rows)
    assert summary["final"] == rows[-1]
    assert events(rows,c).items() <= summary.items()
    spectra = np.load(folder/"spectra.npy")
    assert spectra.shape == (len(rows),2,c["p"]//2)
    np.testing.assert_allclose(spectra.sum(-1), 1)
    for j,key in enumerate(("embed_top5","map_top5")):
        np.testing.assert_allclose(np.sort(spectra[:,j])[:,-5:].sum(-1),[r[key] for r in rows])
    checkpoints = sorted(set(range(0,c["steps"]+1,c["save_every"])) | {c["steps"]})
    for step in checkpoints:
        net = restore(folder,step,device)
        row = rows[step//c["eval_every"]]
        for part,prefix in [("train","train"),("validation","val")]:
            actual = evaluate(net,batch(ids[part],c["p"],device))
            np.testing.assert_allclose(actual, [row[prefix+"_loss"], row[prefix+"_acc"]],
                                       rtol=1e-4, atol=1e-8)
    print(folder, len(checkpoints), "checkpoints matched", flush=True)


@torch.no_grad()
def diagnose(folder, device):
    """Post-hoc output-axis projections. No test examples or grid evaluation."""
    c, ids = read(folder/"config.json"), read(folder/"split.json")
    p = c["p"]
    assert p % 2 == 1
    net = restore(folder,c["steps"],device)
    x,y = batch(ids["validation"],p,device)
    z = net(x).double()
    seen = set(ids["train"])
    swapped = torch.tensor([(i%p)*p + i//p in seen for i in ids["validation"]],device=device)
    correct = (z.argmax(1)==y).double()

    def stats(logits):
        return dict(acc=(logits.argmax(1)==y).double().mean().item(),
                    ce=torch.nn.functional.cross_entropy(logits,y).item())

    energy = spectrum(net.readout[:,:p].T @ net.down)
    top = np.argsort(-energy)[:5]+1
    coeff = torch.fft.rfft(z[:,:p],dim=1)

    def project(freqs, keep=False):
        mask = torch.zeros_like(coeff[0].real)
        mask[list(map(int,freqs))] = 1
        if keep:
            mask[0] = 1
        else:
            mask = 1-mask
        residues = torch.fft.irfft(coeff*mask, n=p,dim=1)
        return stats(torch.cat([residues,z[:,p:]],dim=1))

    rng = np.random.default_rng(2026)
    rest = np.setdiff1d(np.arange(1,p//2+1),top)
    controls = [project(rng.choice(rest,5,replace=False)) for _ in range(20)]
    return dict(original=stats(z), top5=top.tolist(), remove_top5=project(top),
                keep_top5=project(top,True), remove_other5=controls,
                swapped_seen=int(swapped.sum()), acc_seen=correct[swapped].mean().item(),
                acc_unseen=correct[~swapped].mean().item())


def verify_group(root,config,device):
    cfg = read(config)
    settings = cfg.pop("runs")
    initial, splits, diagnostics = {}, set(), {}
    for setting in settings:
        folder = root / "s{seed}_wd{wd}".format(**setting)
        assert read(folder/"config.json") == cfg | setting
        audit(folder,device)
        splits.add(digest(folder/"split.json"))
        seed = setting["seed"]
        current = restore(folder,0).state_dict()
        if seed in initial:
            for key in current:
                assert torch.equal(current[key],initial[seed][key])
        initial[seed] = current
        diagnostics[folder.name] = diagnose(folder,device)
    assert len(splits) == 1
    write(root/"diagnostics.json",diagnostics)
    print("Group checks passed. No final test evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, help="verify entire group")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--final-test", action="store_true",
                        help="Only AFTER freezing all choices. One final checkpoint.")
    args = parser.parse_args()
    if args.final_test and args.config:
        parser.error("select a single frozen run for final evaluation")
    if args.final_test:
        c = read(args.path/"config.json")
        net = restore(args.path,c["steps"],args.device)
        indices = read(args.path/"split.json")["test"]
        print("Final test CE and accuracy", evaluate(net,batch(indices,c["p"],args.device)))
    elif args.config:
        verify_group(args.path,args.config,args.device)
    else:
        audit(args.path,args.device)
