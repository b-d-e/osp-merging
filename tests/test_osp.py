"""Correctness tests for osp on small CPU models (float64 where exactness is asserted)."""

import copy

import pytest
import torch
import torch.nn as nn

import osp
from osp.merge import _Problem

torch.set_default_dtype(torch.float64)
K, D_IN, D_H, C = 3, 6, 8, 5


class Net(nn.Module):
    """x -> fc1 -> tanh -> fc2 (merge site) -> tanh -> per-task head."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_H)
        self.fc2 = nn.Linear(D_H, D_H)
        self.heads = nn.ModuleList([nn.Linear(D_H, C) for _ in range(K)])

    def forward(self, x, k):
        return self.heads[k](torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def fwd(model, batch, k):
    return model(batch, k)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    base = Net()
    for p in base.parameters():
        p.requires_grad_(False)
    experts = []
    for _ in range(K):
        e = copy.deepcopy(base)
        with torch.no_grad():
            e.fc1.weight.add_(0.3 * torch.randn_like(e.fc1.weight))
            e.fc2.weight.add_(0.5 * torch.randn_like(e.fc2.weight))
        experts.append(e)
    sites = ["fc1", "fc2"]
    deltas = {s: osp.DenseDelta.from_models(base, experts, s, dtype=torch.float64) for s in sites}
    cal = [torch.randn(40, D_IN) for _ in range(K)]
    return base, experts, deltas, cal


def test_one_hot_is_expert(setup):
    base, experts, deltas, cal = setup
    for k in range(K):
        with osp.apply_merge(base, deltas, osp.expert_coefs(deltas, k)):
            got = base(cal[k], k)
        torch.testing.assert_close(got, experts[k](cal[k], k))


def test_hooks_equal_baked_weights(setup):
    base, _e, deltas, cal = setup
    torch.manual_seed(1)
    coefs = {s: torch.rand(K, d.out_features) for s, d in deltas.items()}
    with osp.apply_merge(base, deltas, coefs):
        hooked = base(cal[0], 0)
    baked = osp.bake(copy.deepcopy(base), deltas, coefs)
    torch.testing.assert_close(baked(cal[0], 0), hooked)


def test_lora_matches_dense():
    torch.manual_seed(2)
    r, s = 3, 2.0
    A = [torch.randn(r, D_IN) for _ in range(K)]
    B = [torch.randn(D_H, r) for _ in range(K)]
    lora = osp.LoRADelta(A, B, s)
    dense = osp.DenseDelta(torch.stack([s * b @ a for a, b in zip(A, B, strict=True)]))
    x, c = torch.randn(7, D_IN), torch.rand(K, D_H)
    torch.testing.assert_close(lora.output(x, c), dense.output(x, c))
    torch.testing.assert_close(lora.merged(c), dense.merged(c))
    rho = torch.rand(K, r)
    want = sum(s * (B[k] @ torch.diag(rho[k]) @ A[k]) * c[k].unsqueeze(-1) for k in range(K))
    torch.testing.assert_close(lora.merged(c, rho), want)
    torch.testing.assert_close(lora.output(x, c, rho), x @ want.T)


def _problem(setup, **kw):
    base, _e, deltas, cal = setup
    args = dict(
        val=None, loss="mse", linearised=False, damping=1.0, granularity="row", chunk=16, target_fn=None, device="cpu"
    )
    args.update(kw)
    return _Problem(
        base,
        deltas,
        fwd,
        cal,
        args.pop("val"),
        args.pop("loss"),
        args.pop("linearised"),
        args.pop("damping"),
        args.pop("granularity"),
        args.pop("chunk"),
        args.pop("target_fn"),
        args.pop("device"),
    )


def test_linearisation_is_first_order(setup):
    pb = _problem(setup)
    b = setup[3][0][:10]
    torch.manual_seed(3)
    P = {s: torch.rand(K, D_H) for s in pb.sites}
    with pb.hooks:
        z0 = pb._merged_logits(b, 0, {s: 0 * p for s, p in P.items()}, False)
        lin1 = pb._merged_logits(b, 0, P, True)
        lin2 = pb._merged_logits(b, 0, {s: 2 * p for s, p in P.items()}, True)
        errs = []
        for eps in (1e-2, 1e-3):
            ex = pb._merged_logits(b, 0, {s: eps * p for s, p in P.items()}, False)
            errs.append((ex - (z0 + eps * (lin1 - z0))).abs().max().item())
    torch.testing.assert_close(lin2 - z0, 2 * (lin1 - z0))  # affine in c
    assert errs[1] < errs[0] / 50  # error O(eps^2)


def test_loss_task_balanced(setup):
    pb = _problem(setup, loss="kl")
    P = {s: torch.zeros(K, D_H) for s in pb.sites}
    got = pb.loss_on("train", P, False)
    base, experts, _d, cal = setup
    want = sum(osp.sample_loss(base(cal[k], k), experts[k](cal[k], k), "kl").mean() for k in range(K)) / K
    assert abs(got - float(want)) < 1e-6 * float(want)  # logits are cast to fp32


def _jacobian_qp(setup, damping):
    """Explicit H, g of the linearised MSE (all tasks, normalised as in osp) for coefficients c."""
    base, experts, deltas, cal = setup
    pb = _problem(setup, linearised=True, damping=damping)
    n_par = len(pb.sites) * K * D_H

    rows_A, rows_b = [], []
    for k in range(K):
        X = cal[k]

        def f(v, X=X, k=k):
            P = {s: v[i * K * D_H : (i + 1) * K * D_H].view(K, D_H) for i, s in enumerate(pb.sites)}
            with pb.hooks:
                pb._set(P, None)
                return base(X, k).reshape(-1)

        A = torch.autograd.functional.jacobian(f, torch.zeros(n_par))
        z0 = f(torch.zeros(n_par)).detach()
        y = experts[k](X, k).reshape(-1)
        w = (1.0 / (len(X) * K)) ** 0.5
        rows_A.append(w * A)
        rows_b.append(w * (z0 + damping * (y - z0) - z0))
    A, t = torch.cat(rows_A), torch.cat(rows_b)
    return pb, A, t


@pytest.mark.parametrize("damping", [1.0, 0.5])
def test_lbfgsb_solves_linearised_box_qp(setup, damping):
    """Linearised MSE = ||A c - t||^2; check the KKT conditions of the box QP at the L-BFGS-B solution."""
    base, _e, deltas, cal = setup
    _pb, A, t = _jacobian_qp(setup, damping)
    res = osp.osp_merge(
        base, deltas, cal, fwd, loss="mse", linearised=True, damping=damping, optimizer="lbfgsb", chunk=16, log=None
    )
    c = torch.cat([res.coefs[s].reshape(-1) for s in deltas])
    grad = 2 * A.T @ (A @ c - t)
    free = (c > 1e-6) & (c < 1 - 1e-6)
    scale = grad.abs().max()
    assert grad[free].abs().max() < 1e-3 * scale  # stationary in the interior
    assert (grad[c <= 1e-6] > -1e-3 * scale).all()  # at 0: gradient >= 0
    assert (grad[c >= 1 - 1e-6] < 1e-3 * scale).all()  # at 1: gradient <= 0


def test_adam_reduces_loss_and_selects_best(setup):
    base, _e, deltas, cal = setup
    train, val = osp.split_calibration(cal, 0.25, torch.Generator().manual_seed(0))
    for loss in ("kl", "mse"):
        res = osp.osp_merge(base, deltas, train, fwd, val=val, loss=loss, steps=60, eval_every=10, log=None)
        vals = [h["val"] for h in res.history]
        assert min(vals) < vals[0]  # improves on Model Soup (step 0)
        assert res.step == res.history[vals.index(min(vals))]["step"]  # earliest best held-out iterate
        assert all(((c >= 0) & (c <= 1)).all() for c in res.coefs.values())


def test_no_val_returns_last(setup):
    base, _e, deltas, cal = setup
    res = osp.osp_merge(base, deltas, cal, fwd, steps=20, log=None)
    assert res.step == 20
    for s in deltas:
        torch.testing.assert_close(res.params[s], res.last_params[s])


def test_granularities(setup):
    base, _e, deltas, cal = setup
    res = osp.osp_merge(base, deltas, cal, fwd, granularity="layer", steps=5, log=None)
    for c in res.coefs.values():
        assert c.shape == (K, D_H) and torch.allclose(c, c[:, :1].expand_as(c))
    with pytest.raises(ValueError):
        osp.osp_merge(base, deltas, cal, fwd, granularity="rank", steps=1, log=None)


def test_rank_granularity_lora():
    torch.manual_seed(4)
    base = Net()
    for p in base.parameters():
        p.requires_grad_(False)
    A = [0.3 * torch.randn(2, D_H) for _ in range(K)]
    B = [0.3 * torch.randn(D_H, 2) for _ in range(K)]
    deltas = {"fc2": osp.LoRADelta(A, B, 2.0)}
    cal = [torch.randn(20, D_IN) for _ in range(K)]
    res = osp.osp_merge(base, deltas, cal, fwd, granularity="rank", steps=5, log=None)
    assert res.rank_coefs["fc2"].shape == (K, 2)
    assert torch.equal(res.coefs["fc2"], torch.ones(K, D_H))


def test_split_is_seeded_partition():
    ex = [torch.arange(20), list(range(8))]
    a = osp.split_calibration(ex, 0.25, torch.Generator().manual_seed(5))
    b = osp.split_calibration(ex, 0.25, torch.Generator().manual_seed(5))
    assert torch.equal(a[0][0], b[0][0]) and a[1][1] == b[1][1]
    assert sorted(a[0][0].tolist() + a[1][0].tolist()) == list(range(20))
    assert len(a[1][0]) == 5 and len(a[1][1]) == 2


def test_input_validation(setup):
    base, _e, deltas, cal = setup
    with pytest.raises(ValueError):
        osp.osp_merge(base, deltas, cal, fwd, loss="kl", damping=0.5, log=None)
    with pytest.raises(ValueError):
        osp.osp_merge(base, deltas, cal, fwd, optimizer="lbfgsb", log=None)
    with pytest.raises(ValueError):
        osp.osp_merge(base, deltas, cal[:2], fwd, log=None)
