"""Merge K public LoRA adapters (Mistral-7B-Instruct-v0.2, Lots-of-LoRAs) with OSP; evaluate on test.

No training: the experts are public adapters. Per task, ``--n-cal`` (200) calibration prompts are drawn from the
TRAIN split (seeded), and each prompt is continued with the EXPERT's own predicted label, so calibration needs
no labels. OSP's output space is the next-token logit vector over the full vocabulary at every position that
predicts a continuation token (several rows per example, summed).

OSP: one coefficient per (site, task, output row) on all 96 q/k/v sites, applied by hooks (the full-size
update is never formed); Adam lr 1e-2 from 1/K with clamp to [0, 1], 150 steps, merge = lowest held-out loss on a
seeded 25% of the calibration prompts (evaluated every 10 steps). References: Base, Model Soup (c = 1/K),
Fine-tuned (each adapter on its own task).

Usage:
    uv run --extra lora python examples/lots_of_loras/merge.py --tasks k8 --seed 42 --losses kl mse
Output: <out>/merge_<tasks>_seed<s>/{results.json, provenance.json, coefs_<loss>.pt}.
Cost (H100, K = 8): about 4 GPU-hours per OSP objective; reference evaluations a few minutes each.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import osp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lol as L  # noqa: E402
from common import dump, provenance, run_dir, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["k8"], help=f"a set in {list(L.TASK_SETS)} or task names")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--losses", nargs="+", choices=["kl", "mse"], default=["kl", "mse"])
    ap.add_argument("--granularity", choices=["row", "layer", "rank"], default="row")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=4, help="sequences per forward (memory only)")
    ap.add_argument("--skip-reference", action="store_true", help="skip Base / Model Soup")
    ap.add_argument("--out", default="results/lots_of_loras")
    args = ap.parse_args()
    names = L.TASK_SETS[args.tasks[0]] if len(args.tasks) == 1 and args.tasks[0] in L.TASK_SETS else args.tasks
    tag = args.tasks[0] if args.tasks[0] in L.TASK_SETS else f"custom{len(names)}"
    run = run_dir(args.out, f"merge_{tag}_seed{args.seed}")
    t0 = time.time()

    from datasets import load_dataset

    seed_everything(args.seed)
    model, tok = L.load_base()
    adapters, shas, tasks = [], {}, []
    scales = set()
    for n in names:
        ads, scale, shas[n] = L.load_adapter(L.adapter_repo(n))
        scales.add(scale)
        adapters.append(ads)
        ds = load_dataset(f"Lots-of-LoRAs/{n}")
        tr = ds["train"].shuffle(seed=args.seed).select(range(min(args.n_cal, len(ds["train"]))))
        tasks.append(
            {
                "name": n,
                "labels": L.LABELS[n],
                "cal": L.prompts(tok, tr["input"]),
                "test": L.prompts(tok, ds["test"]["input"]),
                "test_gold": [o[0].strip() for o in ds["test"]["output"]],
            }
        )
    assert len(scales) == 1, f"adapters disagree on alpha / r: {scales}"
    deltas = L.lora_deltas(adapters, scales.pop())
    K = len(tasks)
    dump(os.path.join(run, "provenance.json"), provenance(args, tasks=names, base=L.BASE, adapter_sha=shas))
    print(f"[setup] K={K} {len(deltas)} sites ({time.time() - t0:.0f}s)", flush=True)

    def scores(k, P, coefs):
        if coefs is None:
            return L.label_scores(model, tok, P, tasks[k]["labels"])
        with osp.apply_merge(model, deltas, **coefs):
            return L.label_scores(model, tok, P, tasks[k]["labels"])

    res_path = os.path.join(run, "results.json")  # a rerun of some methods keeps the others' results
    results: dict = json.load(open(res_path)) if os.path.exists(res_path) else {}

    def evaluate(name, coefs=None, per_task=None, **extra):
        accs = [
            L.accuracy(scores(k, t["test"], per_task(k) if per_task else coefs), t["test_gold"], t["labels"])
            for k, t in enumerate(tasks)
        ]
        results[name] = {"test_acc": dict(zip(names, accs, strict=True)), "avg_acc": float(np.mean(accs)), **extra}
        print(
            f"  {name:<14} avg test acc {results[name]['avg_acc']:.4f} {np.round(accs, 3).tolist()} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        dump(os.path.join(run, "results.json"), results)

    def expert(k):
        return {"coefs": osp.expert_coefs(deltas, k, L.DEVICE)}

    # label-free calibration: each prompt continued with its expert's predicted label
    for k, t in enumerate(tasks):
        sc = scores(k, t["cal"], expert(k))
        t["cal_pairs"] = [(p, t["labels"][i]) for p, i in zip(t["cal"], sc.argmax(1).tolist(), strict=True)]
    evaluate("Fine-tuned", per_task=expert)
    if not args.skip_reference:
        evaluate("Base")
        evaluate("Model Soup", {"coefs": osp.uniform_coefs(deltas, 1.0 / K, L.DEVICE)})

    # seeded held-out split, one generator per task (as in the paper's runs)
    train, val = [], []
    for t in tasks:
        perm = torch.randperm(len(t["cal_pairs"]), generator=torch.Generator().manual_seed(1000 + args.seed)).tolist()
        nv = round(args.val_frac * len(perm))
        val.append([t["cal_pairs"][j] for j in perm[:nv]])
        train.append([t["cal_pairs"][j] for j in perm[nv:]])

    def forward_fn(m, pairs, _k):  # the LM head is shared, so the task index is unused
        return L.label_position_logits(m, tok, pairs)

    for loss in args.losses:
        print(f"[OSP {loss}]", flush=True)
        res = osp.osp_merge(
            model,
            deltas,
            train,
            forward_fn,
            val=val,
            loss=loss,
            granularity=args.granularity,
            steps=args.steps,
            chunk=args.chunk,
        )
        torch.save(
            {
                "coefs": {s: c.cpu() for s, c in res.coefs.items()},
                "step": res.step,
                "rank_coefs": None if res.rank_coefs is None else {s: c.cpu() for s, c in res.rank_coefs.items()},
            },
            os.path.join(run, f"coefs_{loss}.pt"),
        )
        evaluate(f"OSP {loss}", res.hooks_kwargs(), step=res.step, history=res.history)
        torch.cuda.empty_cache()
    print(f"wrote {run} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
