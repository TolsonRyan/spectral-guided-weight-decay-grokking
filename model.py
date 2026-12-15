"""Independent implementation of the one-layer modular addition model.
See ROUND1_METHODS.md for source comparison. Inputs are row-major pair IDs.
"""
import random
import torch
from torch import nn
import torch.nn.functional as F


def partitions(c):
    n = c["p"] ** 2
    ids = list(range(n))
    random.Random(c["split_seed"]).shuffle(ids)
    a, b = int(c["train_fraction"] * n), n - int(c["test_fraction"] * n)
    assert 0 < a < b < n
    return dict(train=ids[:a], validation=ids[a:b], test=ids[b:])


def batch(ids, p, device):
    i = torch.tensor(ids, device=device)
    a, b = i // p, i % p
    tokens = torch.stack((a, b, torch.full_like(a, p)), dim=1)
    return tokens, (a + b) % p


class AdditionTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, m, v = c["width"], c["hidden"], c["p"] + 1
        self.h = c["heads"]
        assert d % self.h == 0
        self.r = d // self.h

        def matrix(*shape, scale=d):
            return nn.Parameter(torch.randn(*shape) / scale**0.5)

        self.embedding = matrix(d, v)
        self.position = matrix(3, d)
        self.key, self.query, self.value = [matrix(d, d) for _ in range(3)]
        self.output = matrix(d, d)
        self.up = matrix(m, d)
        self.b_up = nn.Parameter(torch.zeros(m))
        self.down = matrix(d, m)
        self.b_down = nn.Parameter(torch.zeros(d))
        self.readout = matrix(d, v, scale=v)

    def forward(self, tokens):
        x = F.embedding(tokens, self.embedding.T) + self.position
        # The last causal query sees all three positions. Earlier query outputs
        # cannot affect the answer in a single block with a pointwise MLP.
        last = x[:, -1]
        q = F.linear(last, self.query).view(-1, 1, self.h, self.r)
        k = F.linear(x, self.key).view(-1, 3, self.h, self.r)
        v = F.linear(x, self.value).view_as(k)
        prob = ((q * k).sum(-1) / self.r**0.5).softmax(dim=1)
        context = (v * prob.unsqueeze(-1)).sum(1).flatten(1)
        h = last + F.linear(context, self.output)
        z = F.relu(F.linear(h, self.up, self.b_up))
        return (h + F.linear(z, self.down, self.b_down)) @ self.readout


def loss(logits, target):
    return F.cross_entropy(logits.double(), target)


@torch.no_grad()
def evaluate(model, data):
    tokens, y = data
    z = model(tokens)
    return loss(z, y).item(), (z.argmax(1) == y).sum().item() / len(y)


def events(rows, c):
    """First sample in a sustained crossing. Never impute censored delays."""
    n = c["consecutive"]

    def hit(key, threshold):
        for i in range(len(rows) - n + 1):
            if all(r[key] >= threshold for r in rows[i:i+n]):
                return rows[i]["step"]

    m = hit("train_acc", c["train_threshold"])
    g = hit("val_acc", c["val_threshold"])
    delta = None if m is None or g is None else g - m
    plateau = m is not None and rows[-1]["step"] >= m + c["plateau_steps"] and all(
        r["val_acc"] <= c["low_val"] and r["train_acc"] >= c["train_threshold"]
        for r in rows if m <= r["step"] <= m + c["plateau_steps"])
    return dict(memory=m, generalization=g, delay=delta, plateau=plateau,
                grokking=plateau and delta is not None and delta >= c["min_delay"],
                validation_censored=g is None)
