"""Train the ViT experts (and, optionally, regenerate the fixed heads).

Experts (paper recipe): for each task, fine-tune ONLY the merge sites (``blocks[l].mlp.fc2`` of the last
``--depth`` blocks) on top of the frozen fixed head: AdamW, lr 5e-5, weight decay 1e-4, batch 64, 15 epochs,
cosine schedule stepped per epoch, augmented training images. Only the site weights are saved
(``<out>/experts/seed<s>/depth<d>/<task>.pt``), ~38 MB per site and task. Tasks already on disk are skipped,
so an interrupted run resumes at the next task.

Fixed heads (``--heads``; the shipped ``heads.pt`` is the paper's): the timm head initialisation after
``torch.manual_seed(42)``, trained alone for 100 AdamW steps (constant lr 5e-5, batch 64, wd 1e-4) on the
frozen base's pre-logit features of the full, un-augmented train sets. Deliberately under-trained so the
experts have headroom (base test acc ~0.62 on average).

Usage:
    uv run python examples/vit_clip/train.py --depth 4 --seed 42 [--data-root data] [--out results/vit_clip]
    uv run python examples/vit_clip/train.py --heads            # rewrites examples/vit_clip/heads.pt
"""

import argparse
import copy
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vit as V  # noqa: E402
from common import dump, provenance, seed_everything  # noqa: E402

EPOCHS, LR, WD, BATCH = 15, 5e-5, 1e-4, 64


def train_expert(base, train_set, head, site_names, workers):
    model = copy.deepcopy(base)
    V.install_head(model, *head)
    params = [model.get_submodule(s).weight for s in site_names]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=workers)
    model.train()
    for ep in range(EPOCHS):
        t0, tot, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(V.DEVICE), y.to(V.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            tot, n = tot + float(loss.detach()) * len(y), n + len(y)
        sched.step()
        print(f"    epoch {ep + 1}/{EPOCHS} loss {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {s: model.get_submodule(s).weight.detach().cpu() for s in site_names}


@torch.no_grad()
def train_heads(args):
    seed_everything(42)
    base = V.load_base()
    W0, b0 = base.head.weight.clone(), base.head.bias.clone()
    train, test = V.datasets(args.data_root, train_augment=False)
    heads = {}
    for t, tr, te in zip(V.TASKS, train, test, strict=True):
        X, y = _features(base, tr)
        with torch.enable_grad():
            W, b = _fit_head(X, y, W0, b0, steps=100, lr=LR, batch=BATCH, seed=42)
        heads[t] = {"weight": W.cpu(), "bias": b.cpu()}
        Xt, yt = _features(base, te)
        print(f"{t:<10} base test acc {((Xt @ W.T + b).argmax(1) == yt).float().mean():.4f}", flush=True)
    torch.save(heads, V.HEADS)
    dump(V.HEADS.replace(".pt", "_provenance.json"), provenance(args))
    print(f"wrote {V.HEADS}")


def _features(model, ds):
    out, ys = [], []
    for x, y in DataLoader(ds, batch_size=256, num_workers=8):
        out.append(model.forward_head(model.forward_features(x.to(V.DEVICE)), pre_logits=True).float())
        ys.append(y.to(V.DEVICE))
    return torch.cat(out), torch.cat(ys)


def _fit_head(X, y, W0, b0, steps, lr, batch, seed):
    """AdamW on CE(X W^T + b, y); minibatches from a seeded reshuffle each epoch."""
    W, b = W0.clone().float().requires_grad_(True), b0.clone().float().requires_grad_(True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=WD)
    g, order = torch.Generator().manual_seed(seed), torch.empty(0, dtype=torch.long)
    for _ in range(steps):
        if len(order) < batch:
            order = torch.randperm(len(y), generator=g)
        idx, order = order[:batch].to(X.device), order[batch:]
        opt.zero_grad()
        F.cross_entropy(X[idx] @ W.T + b, y[idx]).backward()
        opt.step()
    return W.detach(), b.detach()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, choices=sorted(V.BLOCKS), default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results/vit_clip")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--heads", action="store_true", help="regenerate the fixed heads instead")
    args = ap.parse_args()
    if args.heads:
        return train_heads(args)

    seed_everything(args.seed)
    base = V.load_base()
    heads = V.load_heads()
    train, _test = V.datasets(args.data_root)
    site_names = V.sites(args.depth)
    for t, tr in zip(V.TASKS, train, strict=True):
        path = V.expert_path(args.out, args.seed, args.depth, t)
        if os.path.exists(path):
            print(f"[{t}] exists: {path}", flush=True)
            continue
        print(f"[{t}] fine-tuning {site_names} ({len(tr)} images)", flush=True)
        weights = train_expert(base, tr, heads[t], site_names, args.workers)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(weights, path + ".tmp")
        os.replace(path + ".tmp", path)
        dump(path.replace(".pt", "_provenance.json"), provenance(args, task=t))
    print("done", flush=True)


if __name__ == "__main__":
    main()
