"""Small CPU checks including an independent, full causal reference."""
import json
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from model import AdditionTransformer, batch, events, partitions, loss
from alignment import features, fit, explained
from train import spectrum

C = json.loads(Path("configs/pilot.json").read_text())


def reference(m, tokens):
    x = m.embedding.T[tokens] + m.position
    def project(weight):
        return (x @ weight.T).unflatten(-1, (m.h, m.r)).transpose(1, 2)
    q, k, v = map(project, (m.query, m.key, m.value))
    context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    h = x + context.transpose(1, 2).flatten(2) @ m.output.T
    z = (h @ m.up.T + m.b_up).relu()
    return ((h + (z @ m.down.T + m.b_down)) @ m.readout)[:, 2]


class Checks(unittest.TestCase):
    def test_known_frequencies(self):
        p = 113
        labels = torch.arange(p)
        frequencies = torch.tensor([12, 42])
        basis = features(labels, frequencies, p)
        beta = torch.tensor([1.5, 2.], dtype=torch.float64)
        logits = (basis * beta[None,:,None]).sum(1)
        torch.testing.assert_close(fit(logits,basis), beta)
        self.assertAlmostEqual(explained(logits,basis,beta),1.)
        self.assertLess(explained(logits,basis.roll(1,0),beta),0.)
        self.assertAlmostEqual(spectrum(logits.T)[41],4/6.25)

    def test_data(self):
        a = partitions(C)
        self.assertEqual([len(v) for v in a.values()], [3830, 6386, 2553])
        self.assertEqual(sorted(sum(a.values(), [])), list(range(113**2)))
        self.assertEqual(a["test"], partitions(C | {"train_fraction": .5})["test"])
        x, y = batch([0, 112, 113, 113**2 - 1], 113, "cpu")
        self.assertEqual(y.tolist(), [0,112,1,111])
        self.assertEqual(x[2].tolist(), [1,0,113])

    def test_model_and_gradients(self):
        torch.manual_seed(7)
        m = AdditionTransformer(C).double()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 226816)
        x,y = batch(partitions(C)["train"][:17], C["p"], "cpu")
        actual, expected = m(x), reference(m,x)
        self.assertEqual(actual.shape, (17,114))
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
        g1,g2 = (torch.autograd.grad(loss(z,y), tuple(m.parameters()))
                 for z in (actual,expected))
        for a,b in zip(g1,g2):
            torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-10)

    def test_criteria(self):
        rows = [dict(step=s,train_acc=float(s>=100),val_acc=float(s>=1100))
                for s in range(0,1250,50)]
        self.assertTrue(events(rows,C)["grokking"])
        self.assertIsNone(events(rows[:-1],C)["delay"])
        rows[3]["val_acc"] = .5
        self.assertFalse(events(rows,C)["grokking"])
        for r in rows:
            r["val_acc"] = r["train_acc"]
        self.assertEqual(events(rows,C)["delay"], 0)
        self.assertFalse(events(rows,C)["grokking"])


if __name__ == "__main__":
    unittest.main()
