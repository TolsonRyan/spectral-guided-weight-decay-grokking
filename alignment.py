"""Does a sum-of-cosines template fitted on train logits predict validation logits?"""
import argparse
import csv
from pathlib import Path
import math

import numpy as np
import torch

from evaluate import read, restore
from model import batch
from train import spectrum


def features(labels, frequencies, p):
    # Each (example,frequency) row is a cosine shifted by the known sum.
    offset = labels[:,None,None] - torch.arange(p,device=labels.device)
    angles = (offset * frequencies[None,:,None]) % p
    return (angles.double() * (2*math.pi/p)).cos()


def fit(z, basis):
    # Orthogonal over all p output classes for each input. One coefficient
    # per frequency, shared across examples. DC has already been removed.
    return (z[:,None,:] * basis).sum((0,2)) / basis.square().sum((0,2))


def explained(z, basis, beta):
    pred = (basis * beta[None,:,None]).sum(1)
    return (1 - (z-pred).square().sum() / z.square().sum()).item()


@torch.no_grad()
def trajectory(folder, device):
    c = read(folder/"config.json")
    p = c["p"]
    ids = read(folder/"split.json")
    train, val = (batch(ids[k],p,device) for k in ("train","validation"))
    order = np.random.default_rng(2026).permutation(len(val[1]))
    shuffled = val[1][torch.tensor(order,device=device)]
    for step in sorted(set(range(0,c["steps"]+1,c["save_every"])) | {c["steps"]}):
        model = restore(folder,step,device)
        energy = spectrum(model.readout[:,:p].T @ model.down)
        top = torch.tensor(np.argsort(-energy)[:5]+1,device=device)

        def centered(tokens):
            z = model(tokens)[:,:p].double()
            return z - z.mean(1,keepdim=True)

        a, b = centered(train[0]), centered(val[0])
        basis = features(train[1],top,p)
        beta = fit(a,basis)
        yield dict(run=folder.name,step=step,
                   train_r2=explained(a,basis,beta),
                   val_r2=explained(b,features(val[1],top,p),beta),
                   shuffled_r2=explained(b,features(shuffled,top,p),beta),
                   frequencies=" ".join(map(str,top.tolist())),
                   coefficients=" ".join(map(str,beta.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    rows = [r for path in sorted(args.root.glob("*/summary.json"))
            for r in trajectory(path.parent,args.device)]
    with (args.root/"alignment.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
