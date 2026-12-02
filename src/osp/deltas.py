"""Task updates at one merge site, and the forward hooks that apply a merged update.

A merge site is a linear module ``y = W x (+ b)`` of the pretrained model. Expert k changed its
weight to ``W + delta_k``. OSP's merged update at the site is

    delta(c) = sum_k diag(c_k) delta_k,        c_k in [0, 1]^{out}   (one coefficient per output row)

and is applied by a forward hook, ``y <- y + delta(c) x``, so the pretrained weights are never
modified during optimisation (``osp.bake`` writes the final merge into the weights).

Two update types:
  * ``DenseDelta``: delta_k given as full (out, in) matrices (sparse full fine-tuning).
  * ``LoRADelta``: delta_k = s B_k A_k (LoRA); the full-size matrix is never formed. LoRA also
    supports one coefficient per rank component, delta = s sum_k B_k diag(rho_k) A_k.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def _weight(model: torch.nn.Module, site: str) -> Tensor:
    W = model.get_submodule(site).weight
    if not isinstance(W, Tensor):
        raise TypeError(f"{site} has no weight tensor")
    return W


class DenseDelta:
    """K dense updates (K, out, in) at one site."""

    def __init__(self, deltas: Tensor | Sequence[Tensor]):
        self.D = deltas if isinstance(deltas, Tensor) else torch.stack(list(deltas))
        if self.D.ndim != 3:
            raise ValueError(f"expected (K, out, in) deltas, got shape {tuple(self.D.shape)}")
        self.K, self.out_features, self.in_features = self.D.shape
        self.rank = None

    @classmethod
    def from_models(
        cls, base: torch.nn.Module, experts: Sequence[torch.nn.Module], site: str, dtype: torch.dtype = torch.float32
    ) -> DenseDelta:
        """delta_k = W_expert_k - W_base at module ``site`` (computed in ``dtype``)."""
        W0 = _weight(base, site).detach().to(dtype)
        return cls(torch.stack([_weight(e, site).detach().to(dtype) - W0 for e in experts]))

    def output(self, x: Tensor, coef: Tensor, rank_coef: Tensor | None = None) -> Tensor:
        """delta(c) x for coef (K, out); computed in the deltas' dtype."""
        if rank_coef is not None:
            raise ValueError("rank coefficients are defined for LoRA updates only")
        merged = (coef.unsqueeze(-1) * self.D).sum(0)  # (out, in)
        return x.to(merged.dtype) @ merged.T

    def merged(self, coef: Tensor, rank_coef: Tensor | None = None) -> Tensor:
        if rank_coef is not None:
            raise ValueError("rank coefficients are defined for LoRA updates only")
        return (coef.unsqueeze(-1).to(self.D.dtype) * self.D).sum(0)

    def to(self, device) -> DenseDelta:
        self.D = self.D.to(device)
        return self


class LoRADelta:
    """K LoRA updates s B_k A_k at one site: A_k (r, in), B_k (out, r), common scale s."""

    def __init__(self, A: Sequence[Tensor], B: Sequence[Tensor], scale: float):
        self.A, self.B, self.scale = list(A), list(B), float(scale)
        if len(self.A) != len(self.B):
            raise ValueError("need one (A, B) pair per expert")
        self.K = len(self.A)
        self.out_features, self.rank = self.B[0].shape
        self.in_features = self.A[0].shape[1]

    def output(self, x: Tensor, coef: Tensor, rank_coef: Tensor | None = None) -> Tensor:
        """s sum_k c_k * (B_k diag(rho_k) A_k x), in the adapters' dtype, coefficients in fp32."""
        add = None
        for k in range(self.K):
            h = x.to(self.A[k].dtype) @ self.A[k].T  # (..., r)
            if rank_coef is not None:
                h = h * rank_coef[k]
            y = (h @ self.B[k].T) * coef[k]  # (..., out)
            add = y if add is None else add + y
        assert add is not None
        return self.scale * add

    def merged(self, coef: Tensor, rank_coef: Tensor | None = None) -> Tensor:
        """The dense merged update s sum_k diag(c_k) B_k diag(rho_k) A_k (at least fp32), e.g. for ``bake``."""
        dt = torch.promote_types(self.A[0].dtype, torch.float32)
        out = torch.zeros((self.out_features, self.in_features), dtype=dt, device=self.A[0].device)
        for k in range(self.K):
            Bk = self.B[k].to(dt) * coef[k].to(dt).unsqueeze(-1)
            if rank_coef is not None:
                Bk = Bk * rank_coef[k].to(dt)
            out = out + Bk @ self.A[k].to(dt)
        return self.scale * out

    def to(self, device) -> LoRADelta:
        self.A = [a.to(device) for a in self.A]
        self.B = [b.to(device) for b in self.B]
        return self


Delta = DenseDelta | LoRADelta


class MergeHooks:
    """Forward hooks adding delta(c) x at every site. ``coefs`` is read at call time, so it can be
    swapped between forwards (used inside ``torch.func.jvp``).

    coefs: {site: (K, out) row coefficients}; rank_coefs: optional {site: (K, r)} (LoRA only).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        deltas: dict[str, Delta],
        coefs: dict[str, Tensor] | None = None,
        rank_coefs: dict[str, Tensor] | None = None,
    ):
        self.model, self.deltas = model, deltas
        self.coefs, self.rank_coefs = coefs, rank_coefs
        self.handles = []

    def __enter__(self) -> MergeHooks:
        for site, delta in self.deltas.items():

            def hook(_m, inp, out, site=site, delta=delta):
                if self.coefs is None:
                    return out
                rc = None if self.rank_coefs is None else self.rank_coefs[site]
                return out + delta.output(inp[0], self.coefs[site], rc).to(out.dtype)

            self.handles.append(self.model.get_submodule(site).register_forward_hook(hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


def apply_merge(
    model: torch.nn.Module,
    deltas: dict[str, Delta],
    coefs: dict[str, Tensor],
    rank_coefs: dict[str, Tensor] | None = None,
) -> MergeHooks:
    """Context manager: the merged model, via hooks, without changing the pretrained weights.

    with osp.apply_merge(model, deltas, result.coefs):
        logits = model(x)
    """
    return MergeHooks(model, deltas, coefs, rank_coefs)


def uniform_coefs(deltas: dict[str, Delta], value: float, device=None) -> dict[str, Tensor]:
    """Every row coefficient equal to ``value``: Model Soup at 1/K, Task Arithmetic at lambda."""
    return {s: torch.full((d.K, d.out_features), float(value), device=device) for s, d in deltas.items()}


def expert_coefs(deltas: dict[str, Delta], k: int, device=None) -> dict[str, Tensor]:
    """One-hot coefficients selecting expert k alone (base + delta_k at every site)."""
    out = {}
    for s, d in deltas.items():
        c = torch.zeros((d.K, d.out_features), device=device)
        c[k] = 1.0
        out[s] = c
    return out


@torch.no_grad()
def bake(
    model: torch.nn.Module,
    deltas: dict[str, Delta],
    coefs: dict[str, Tensor],
    rank_coefs: dict[str, Tensor] | None = None,
) -> torch.nn.Module:
    """Write the merged update into the site weights IN PLACE (W <- W + delta(c)); returns ``model``.

    The result is an ordinary model with no hooks. Use a copy if the pretrained weights are still needed.
    """
    for s, d in deltas.items():
        W = _weight(model, s)
        rc = None if rank_coefs is None else rank_coefs[s]
        W.add_(d.merged(coefs[s].to(W.device), None if rc is None else rc.to(W.device)).to(W.dtype))
    return model
