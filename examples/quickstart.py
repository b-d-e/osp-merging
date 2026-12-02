"""CPU quickstart (~30 s): three experts of a small MLP, merged with each OSP flavour.

Mirrors the paper's setting in miniature: an MLP is "pretrained" on an unrelated task; each of K = 3 synthetic
classification tasks gets a fixed head trained briefly on the frozen base; each expert then fine-tunes only the
hidden layer ``fc2`` under its fixed head. The experts are merged at ``fc2`` and scored on held-out data of every
task through that task's head. Numbers are from one seed (``--seed``); see the README for the real settings.

    uv run python examples/quickstart.py [--seed 0]
"""

import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import osp

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
torch.set_num_threads(8)
torch.manual_seed(ap.parse_args().seed)
K, D_IN, D_H, C, N = 3, 20, 64, 5, 2000


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(D_IN, D_H), nn.Linear(D_H, D_H)
        self.heads = nn.ModuleList([nn.Linear(D_H, C) for _ in range(K)])

    def forward(self, x, k):
        return self.heads[k](F.gelu(self.fc2(F.gelu(self.fc1(x)))))


def make_task():
    teacher = nn.Sequential(nn.Linear(D_IN, 32), nn.Tanh(), nn.Linear(32, C))
    x = torch.randn(2 * N, D_IN)
    with torch.no_grad():
        y = teacher(x).argmax(1)
    return (x[:N], y[:N]), (x[N:], y[N:])


def fit(model, params, data, steps=300, lr=3e-3):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = sum(F.cross_entropy(model(x, k), y) for k, (x, y) in data) / len(data)
        opt.zero_grad()
        loss.backward()
        opt.step()


def accuracy(model, k, x, y):
    with torch.no_grad():
        return float((model(x, k).argmax(1) == y).float().mean())


tasks = [make_task() for _ in range(K)]
base = Net()
(px, py), _ = make_task()  # "pretraining" on an unrelated task, through head 0
fit(base, base.parameters(), [(0, (px, py))])
nn.init.normal_(base.heads[0].weight, std=0.1)
for k, ((x, y), _) in enumerate(tasks):  # fixed heads: briefly trained on the frozen base
    fit(base, base.heads[k].parameters(), [(k, (x, y))], steps=50, lr=1e-2)
experts = []
for k, (train, _) in enumerate(tasks):
    e = copy.deepcopy(base)
    fit(e, [e.fc2.weight], [(k, train)])  # fine-tune only the merge site
    experts.append(e)
for p in base.parameters():
    p.requires_grad_(False)

deltas = {"fc2": osp.DenseDelta.from_models(base, experts, "fc2")}
cal = [x[:100] for (x, _), _ in tasks]  # 100 unlabelled inputs per task
train, val = osp.split_calibration(cal, 0.25, torch.Generator().manual_seed(0))


def forward_fn(model, batch, k):
    return model(batch, k)


def score(coefs=None, per_task=None):
    accs = []
    for k, (_, (x, y)) in enumerate(tasks):
        c = per_task(k) if per_task else coefs
        if c is None:
            accs.append(accuracy(base, k, x, y))
        else:
            with osp.apply_merge(base, deltas, c):
                accs.append(accuracy(base, k, x, y))
    return float(np.mean(accs))


print(f"{'Fine-tuned':<22} {score(per_task=lambda k: osp.expert_coefs(deltas, k)):.3f}")
print(f"{'Base':<22} {score():.3f}")
print(f"{'Model Soup':<22} {score(osp.uniform_coefs(deltas, 1 / K)):.3f}")
for name, kw in {
    "OSP KL": dict(loss="kl"),
    "OSP MSE": dict(loss="mse"),
    "OSP KL linearised": dict(loss="kl", linearised=True),
    "OSP MSE linearised": dict(loss="mse", linearised=True),
}.items():
    res = osp.osp_merge(base, deltas, train, forward_fn, val=val, log=None, **kw)
    print(f"{name:<22} {score(res.coefs):.3f}   (held-out selected step {res.step})")
