"""OSP: optimise the merge coefficients so the merged model reproduces each expert's outputs.

Objective (task-balanced, label-free; targets are the experts' own outputs):

    J(c) = (1/K) sum_k (1/|K_k|) sum_{j in K_k} sum_{rows i of example j} loss( f_i(x_j; c), y_i(x_j) )

    loss = "kl" :  KL( softmax(y) || softmax(f) )          (expert || merged)
    loss = "mse":  || f - y ||^2   (summed over the output dimension)

f(x; c) is either the exact merged network ("exact"), or its first-order expansion about the base
model, f(x; 0) + J(x) c with J = df/dc at c = 0 computed exactly by a forward-mode JVP through the
whole network ("linearised"). Optionally (``damping`` lambda < 1), MSE can be trained on the damped target
f(x; 0) + lambda (y - f(x; 0)), which closes only part of the base-to-expert gap; the paper uses lambda = 1.

Coefficients c in [0, 1] (the constraint set C), one per (site, expert, output row) by default.
Two optimisers:
  * "adam" (the paper's default): Adam (lr 1e-2) from c = 1/K, clamped to [0, 1] after each step,
    150 steps; the merge returned is the iterate with the lowest held-out loss (evaluated every
    ``eval_every`` steps, always on the EXACT network, undamped). Without a held-out set, the last
    iterate is returned.
  * "lbfgsb" (linearised only): the linearised objective is convex on the box, so L-BFGS-B solves it
    to the global optimum (used in the paper for the single-merge-site ViT setting).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .deltas import Delta, LoRADelta, MergeHooks, expert_coefs

ForwardFn = Callable[[torch.nn.Module, Any, int], Tensor]
LOSSES = ("kl", "mse")


def sample_loss(logits: Tensor, targets: Tensor, kind: str) -> Tensor:
    """Per-row loss (rows,) between merged logits and target logits, both (rows, C)."""
    if kind == "mse":
        return (logits - targets).pow(2).sum(-1)
    if kind == "kl":
        log_q = F.log_softmax(targets, -1)
        return (log_q.exp() * (log_q - F.log_softmax(logits, -1))).sum(-1)
    raise ValueError(f"loss {kind!r} not in {LOSSES}")


def split_calibration(
    examples: Sequence[Sequence], val_frac: float = 0.25, generator: torch.Generator | None = None
) -> tuple[list, list]:
    """Seeded split of each task's calibration examples into (train, held-out) lists.

    A single generator is consumed task after task (pass ``torch.Generator().manual_seed(s)``).
    Tensors are indexed; anything else is turned into a list.
    """
    g = generator if generator is not None else torch.Generator().manual_seed(0)
    train, val = [], []
    for ex in examples:
        perm = torch.randperm(len(ex), generator=g)
        nv = round(val_frac * len(ex))
        train.append(_take(ex, perm[nv:]))
        val.append(_take(ex, perm[:nv]))
    return train, val


def _take(ex, idx: Tensor):
    if isinstance(ex, Tensor):
        return ex[idx.to(ex.device)]
    return [ex[int(i)] for i in idx]


@dataclass
class OSPResult:
    coefs: dict[str, Tensor]  # row coefficients (K, out) per site, of the selected merge
    rank_coefs: dict[str, Tensor] | None  # (K, r) per site for granularity="rank", else None
    params: dict[str, Tensor]  # raw optimised parameters (shape depends on granularity)
    step: int  # step of the selected merge
    history: list[dict] = field(default_factory=list)
    last_params: dict[str, Tensor] | None = None

    def hooks_kwargs(self) -> dict:
        return {"coefs": self.coefs, "rank_coefs": self.rank_coefs}


class _Problem:
    """Calibration chunks, cached targets, and the loss of a coefficient setting."""

    def __init__(
        self, model, deltas, forward_fn, train, val, loss, linearised, damping, granularity, chunk, target_fn, device
    ):
        self.model, self.deltas, self.fwd = model, deltas, forward_fn
        self.loss, self.linearised, self.damping = loss, linearised, damping
        self.granularity, self.device = granularity, device
        self.sites = list(deltas)
        self.K = next(iter(deltas.values())).K
        if any(d.K != self.K for d in deltas.values()):
            raise ValueError("every site needs the same number of experts")
        if len(train) != self.K:
            raise ValueError(f"{len(train)} calibration sets for {self.K} experts")
        self.hooks = MergeHooks(model, deltas)
        self.train = [self._chunks(k, X, chunk, target_fn, base=damping != 1.0) for k, X in enumerate(train)]
        self.val = (
            None if val is None else [self._chunks(k, X, chunk, target_fn, base=False) for k, X in enumerate(val)]
        )

    # -- coefficient parameterisation ------------------------------------------------------------
    def init_params(self) -> dict[str, Tensor]:
        def shape(d: Delta):
            if self.granularity == "row":
                return (self.K, d.out_features)
            if self.granularity == "layer":
                return (self.K, 1)
            if not isinstance(d, LoRADelta):
                raise ValueError('granularity="rank" needs LoRA updates')
            return (self.K, d.rank)

        return {s: torch.full(shape(d), 1.0 / self.K, device=self.device) for s, d in self.deltas.items()}

    def expand(self, P: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        """Raw parameters -> (row coefficients, rank coefficients or None)."""
        if self.granularity == "rank":
            ones = {s: torch.ones((self.K, d.out_features), device=self.device) for s, d in self.deltas.items()}
            return ones, P
        if self.granularity == "layer":
            return {s: P[s].expand(self.K, self.deltas[s].out_features) for s in self.sites}, None
        return P, None

    # -- forwards ---------------------------------------------------------------------------------
    def _set(self, coefs, rank_coefs):
        self.hooks.coefs, self.hooks.rank_coefs = coefs, rank_coefs

    def _logits(self, batch, k) -> Tensor:
        return self.fwd(self.model, batch, k).float()

    @torch.no_grad()
    def _chunks(self, k, X, chunk, target_fn, base):
        """[(batch, target logits, base logits or None)] for task k; n_k = number of examples."""
        out = []
        with self.hooks:
            for i in range(0, len(X), chunk):
                b = X[i : i + chunk]
                if target_fn is None:
                    self._set(expert_coefs(self.deltas, k, self.device), None)
                    y = self._logits(b, k)
                else:
                    y = target_fn(b, k).float()
                z0 = None
                if base:
                    self._set(None, None)
                    z0 = self._logits(b, k)
                out.append((b, y, z0))
        self._set(None, None)
        return out, len(X)

    def _merged_logits(self, b, k, P, linearised):
        if not linearised:
            self._set(*self.expand(P))
            return self._logits(b, k)
        keys = list(P)

        def f(*ps):
            self._set(*self.expand(dict(zip(keys, ps, strict=True))))
            return self._logits(b, k)

        zeros = tuple(torch.zeros_like(P[s]) for s in keys)
        z0, jd = torch.func.jvp(f, zeros, tuple(P[s] for s in keys))  # ty: ignore[invalid-assignment]
        return z0 + jd

    def loss_on(self, split, P, grad: bool, linearised: bool | None = None) -> float:
        """J on ``split`` ("train" | "val"); backpropagates into P when grad. Held-out is undamped."""
        lin = self.linearised if linearised is None else linearised
        data = self.train if split == "train" else self.val
        assert data is not None, "no held-out set"
        total = 0.0
        with self.hooks, torch.set_grad_enabled(grad):
            for k, (chunks, n) in enumerate(data):
                for b, y, z0 in chunks:
                    logits = self._merged_logits(b, k, P, lin)
                    tgt = y if (z0 is None or split != "train") else z0 + self.damping * (y - z0)
                    loss = sample_loss(logits, tgt, self.loss).sum() / n / self.K
                    if grad:
                        loss.backward()
                    total += float(loss.detach())
        self._set(None, None)
        return total


def osp_merge(
    model: torch.nn.Module,
    deltas: dict[str, Delta],
    train: Sequence[Sequence],
    forward_fn: ForwardFn,
    *,
    val: Sequence[Sequence] | None = None,
    loss: Literal["kl", "mse"] = "kl",
    linearised: bool = False,
    damping: float = 1.0,
    granularity: Literal["row", "layer", "rank"] = "row",
    optimizer: Literal["adam", "lbfgsb"] = "adam",
    steps: int = 150,
    lr: float = 1e-2,
    eval_every: int = 10,
    maxiter: int = 2000,
    chunk: int = 64,
    target_fn: Callable[[Any, int], Tensor] | None = None,
    device: torch.device | str | None = None,
    log: Callable[[str], None] | None = print,
) -> OSPResult:
    """Output-space merge of K experts.

    model       the PRETRAINED model, frozen (requires_grad False). OSP adds hooks at the sites and
                removes them before returning; weights are never modified.
    deltas      {module name: DenseDelta | LoRADelta}, the merge sites (linear modules) and the K
                experts' updates there.
    train       per task k, a sliceable sequence of calibration examples (a tensor or a list). Only
                inputs are needed: targets are the experts' outputs.
    forward_fn  forward_fn(model, batch, k) -> logits (rows, C) for a slice of task k's examples
                through task k's head. Several rows per example (e.g. token positions) are summed.
    val         per task, held-out calibration examples for model selection (see ``split_calibration``);
                None -> no selection, the last iterate is returned.
    loss        "kl" (KL(expert || merged)) or "mse" (squared logit error).
    linearised  optimise the first-order expansion about the base. Runs ``forward_fn`` inside
                ``torch.func.jvp``: the model must support forward-mode AD (e.g. disable fused attention
                kernels) and ``forward_fn`` must not modify tensors in place (e.g. copy head weights).
    damping     MSE only: train on target z0 + damping (y - z0), z0 the base model's logits. Default 1 (the
                expert's logits, as in the paper); < 1 is a trust-region-like variant.
    granularity "row" (paper: one coefficient per site, expert and output row), "layer" (one per
                site and expert), "rank" (LoRA: one per site, expert and rank component).
    optimizer   "adam" (steps, lr, eval_every) or "lbfgsb" (linearised only; maxiter).
    chunk       examples per forward (memory only; the objective is unchanged).
    target_fn   optional target_fn(batch, k) -> expert logits; default: the model with expert k's
                update alone (one-hot coefficients), exact when the experts differ from the base only
                at the sites (heads aside, which forward_fn handles).
    """
    if loss not in LOSSES:
        raise ValueError(f"loss {loss!r} not in {LOSSES}")
    if damping != 1.0 and loss != "mse":
        raise ValueError("damping applies to the MSE objective only")
    if optimizer == "lbfgsb" and not linearised:
        raise ValueError("lbfgsb is for the convex linearised objective; use adam for the exact one")
    if log is print:  # flush, so progress shows when stdout is piped (e.g. through tee)
        log = partial(print, flush=True)
    say = log or (lambda _s: None)
    if device is None:
        device = next(model.parameters()).device
    for d in deltas.values():
        d.to(device)
    t0 = time.time()
    pb = _Problem(
        model, deltas, forward_fn, train, val, loss, linearised, damping, granularity, chunk, target_fn, device
    )
    say(
        f"[osp] K={pb.K} sites={len(pb.sites)} loss={loss} linearised={linearised} damping={damping} "
        f"granularity={granularity} optimizer={optimizer} ({time.time() - t0:.0f}s setup)"
    )
    if optimizer == "adam":
        return _adam(pb, steps, lr, eval_every, say, t0)
    return _lbfgsb(pb, maxiter, say, t0)


def _result(pb: _Problem, P, step, history, last=None) -> OSPResult:
    coefs, rank_coefs = pb.expand({s: p.detach().clone() for s, p in P.items()})
    coefs = {s: c.contiguous() for s, c in coefs.items()}
    return OSPResult(coefs, rank_coefs, {s: p.detach().clone() for s, p in P.items()}, step, history, last)


def _adam(pb: _Problem, steps, lr, eval_every, say, t0) -> OSPResult:
    P = {s: p.requires_grad_(True) for s, p in pb.init_params().items()}
    opt = torch.optim.Adam(list(P.values()), lr=lr)
    history: list[dict] = []
    best: dict = {"val": float("inf"), "step": steps, "P": None}

    def record(step, train):
        rec = {
            "step": step,
            "train": train,
            "seconds": time.time() - t0,
            "c_mean": float(np.mean([p.detach().mean().item() for p in P.values()])),
        }
        if pb.val is not None:
            with torch.no_grad():
                rec["val"] = pb.loss_on("val", {s: p.detach() for s, p in P.items()}, False, linearised=False)
            if rec["val"] < best["val"]:
                best.update(val=rec["val"], step=step, P={s: p.detach().clone() for s, p in P.items()})
        history.append(rec)
        say(
            f"  step {step:4d} train {train:.5f} val {rec.get('val', float('nan')):.5f} "
            f"c_mean {rec['c_mean']:.3f} ({rec['seconds']:.0f}s)"
        )

    record(0, float("nan"))
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        train = pb.loss_on("train", P, True)
        opt.step()
        with torch.no_grad():
            for p in P.values():
                p.clamp_(0.0, 1.0)
        if st % eval_every == 0 or st == steps:
            record(st, train)
    last = {s: p.detach().clone() for s, p in P.items()}
    if best["P"] is None:  # no held-out set: last iterate
        return _result(pb, last, steps, history, last)
    say(f"[osp] selected step {best['step']} (held-out loss {best['val']:.5f})")
    return _result(pb, best["P"], best["step"], history, last)


def _lbfgsb(pb: _Problem, maxiter, say, t0) -> OSPResult:
    from scipy.optimize import minimize

    P0 = pb.init_params()
    keys, shapes = list(P0), [P0[s].shape for s in P0]
    sizes = [int(np.prod(s)) for s in shapes]

    def unflat(x):
        out, i = {}, 0
        for s, shp, n in zip(keys, shapes, sizes, strict=True):
            out[s] = torch.tensor(x[i : i + n], dtype=P0[s].dtype, device=pb.device).view(shp).requires_grad_(True)
            i += n
        return out

    n_eval = [0]

    def fg(x):
        P = unflat(x)
        f = pb.loss_on("train", P, True)
        n_eval[0] += 1
        return f, np.concatenate([P[s].grad.double().cpu().numpy().ravel() for s in keys])

    x0 = np.concatenate([P0[s].double().cpu().numpy().ravel() for s in keys])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(x0), options={"maxiter": maxiter})
    say(f"[osp] L-BFGS-B: J={res.fun:.6f} iters={res.nit} evals={n_eval[0]} {res.message} ({time.time() - t0:.0f}s)")
    P = {s: p.detach() for s, p in unflat(res.x).items()}
    rec = {"step": int(res.nit), "train": float(res.fun), "evals": n_eval[0], "message": str(res.message)}
    if pb.val is not None:
        with torch.no_grad():
            rec["val"] = pb.loss_on("val", P, False, linearised=False)
    return _result(pb, P, int(res.nit), [rec], P)
