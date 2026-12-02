"""Merge the four ViT experts with OSP and evaluate on the test sets.

Calibration: ``--n-cal`` (200) images per task from its TRAIN split, drawn with the run seed. As in the paper's
code, they pass through the training transform (RandomResizedCrop + flip; ``--no-cal-augment`` for test-time
preprocessing). Only inputs are used: OSP's targets are the experts' logits.

Methods (``--methods``; each an ``osp.osp_merge`` call):
    kl       OSP, KL(expert || merged), exact forward
    mse      OSP, squared logit error, exact forward
    lin-kl   OSP, KL, linearised about the base
    lin-mse  OSP, MSE, linearised
plus the references Base (pretrained, fixed heads), Model Soup (c = 1/K) and Fine-tuned (each expert on its
own task).

Protocol (``--protocol paper``, default): depth 4 / 12 -- Adam lr 1e-2 from 1/K, clamp to [0, 1], 150 steps,
merge = lowest held-out loss on a seeded 25% of the calibration set (evaluated every 10 steps). Depth 1 -- the
paper's single-site protocol: exact variants 500 Adam steps on all calibration data, last iterate; linearised
variants solved to the global optimum by L-BFGS-B. ``--protocol joint`` uses the depth-4/12 protocol at every
depth.

Usage:
    uv run python examples/vit_clip/merge.py --depth 4 --seed 42 [--data-root data] [--out results/vit_clip]
Output: <out>/merge_depth<d>_seed<s>/{results.json, provenance.json, coefs_<method>.pt}.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import osp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vit as V  # noqa: E402
from common import dump, provenance, run_dir, seed_everything  # noqa: E402

METHODS = {  # name -> osp_merge kwargs
    "kl": dict(loss="kl"),
    "mse": dict(loss="mse"),
    "lin-kl": dict(loss="kl", linearised=True),
    "lin-mse": dict(loss="mse", linearised=True),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, choices=sorted(V.BLOCKS), default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--protocol", choices=["paper", "joint"], default="paper")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=100, help="images per forward (memory only)")
    ap.add_argument("--no-cal-augment", dest="cal_augment", action="store_false")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results/vit_clip")
    args = ap.parse_args()
    run = run_dir(args.out, f"merge_depth{args.depth}_seed{args.seed}")
    dump(os.path.join(run, "provenance.json"), provenance(args))
    t0 = time.time()

    seed_everything(args.seed)
    base = V.load_base()
    heads = [V.load_heads()[t] for t in V.TASKS]
    site_names = V.sites(args.depth)
    experts = [torch.load(V.expert_path(args.out, args.seed, args.depth, t)) for t in V.TASKS]
    deltas = {
        s: osp.DenseDelta(torch.stack([e[s] for e in experts]).to(V.DEVICE) - base.get_submodule(s).weight.float())
        for s in site_names
    }
    train_sets, test_sets = V.datasets(args.data_root, train_augment=args.cal_augment)

    # calibration inputs: seeded draw of n_cal training images per task
    g = torch.Generator().manual_seed(args.seed)
    cal = []
    for ds in train_sets:
        idx = torch.randperm(len(ds), generator=g)[: args.n_cal].tolist()
        cal.append(torch.stack([ds[i][0] for i in idx]).to(V.DEVICE))

    def forward_fn(model, x, k):  # task k's head applied functionally (in-place edits break torch.func.jvp)
        return V.logits(model, x, heads[k])

    def evaluate(name, coefs=None, per_task_coefs=None):
        accs = []
        for k, ds in enumerate(test_sets):
            c = per_task_coefs(k) if per_task_coefs else coefs
            if c is None:
                accs.append(V.accuracy(base, ds, heads[k]))
            else:
                with osp.apply_merge(base, deltas, c):
                    accs.append(V.accuracy(base, ds, heads[k]))
        results[name] = {"test_acc": dict(zip(V.TASKS, accs, strict=True)), "avg_acc": float(np.mean(accs))}
        print(
            f"  {name:<16} avg test acc {results[name]['avg_acc']:.4f}  {np.round(accs, 4).tolist()} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        dump(os.path.join(run, "results.json"), results)

    res_path = os.path.join(run, "results.json")  # a rerun of some methods keeps the others' results
    results: dict = json.load(open(res_path)) if os.path.exists(res_path) else {}
    evaluate("Fine-tuned", per_task_coefs=lambda k: osp.expert_coefs(deltas, k, V.DEVICE))
    evaluate("Base")
    evaluate("Model Soup", osp.uniform_coefs(deltas, 1.0 / len(V.TASKS), V.DEVICE))

    single = args.protocol == "paper" and args.depth == 1
    if single or args.val_frac == 0:
        train, val = cal, None
    else:
        train, val = osp.split_calibration(cal, args.val_frac, torch.Generator().manual_seed(1000 + args.seed))
    for m in args.methods:
        kw = dict(METHODS[m])
        if single and kw.get("linearised"):
            kw["optimizer"] = "lbfgsb"
        elif single:
            kw["steps"] = 500
        kw.setdefault("steps", args.steps)
        print(f"[{m}] {kw}", flush=True)
        res = osp.osp_merge(base, deltas, train, forward_fn, val=val, chunk=args.chunk, **kw)
        torch.save(
            {"coefs": {s: c.cpu() for s, c in res.coefs.items()}, "step": res.step}, os.path.join(run, f"coefs_{m}.pt")
        )
        evaluate(f"OSP {m}", res.coefs)
        results[f"OSP {m}"].update(step=res.step, history=res.history, config=kw)
        dump(os.path.join(run, "results.json"), results)
    print(f"wrote {run} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
