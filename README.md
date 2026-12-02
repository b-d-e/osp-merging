# OSP Merging

Reference implementation of OSP from [*Model Merging by Output Space Projection* (Evans, Etheridge, Roberts, Tanner; 2026)](https://arxiv.org/pdf/2605.29101).

<p align="center">
  <img src="docs/osp_merging.gif" alt="Output-Space Projection (OSP) model merging overview" width="100%">
</p>

OSP merges $K$ experts fine-tuned from one pretrained model. At each merge site (a linear map $W_\ell$) the merged
update is a per-row mixture of the experts' updates $\delta_\ell^{(k)} = W_\ell^{(k)} - W_\ell$,

$$\delta_\ell(d) = \sum_{k=1}^{K} \operatorname{diag}(d_{\ell,k})\,\delta_\ell^{(k)}, \qquad d \in [0,1]^{K \sum_\ell p_\ell},$$

and the coefficients $d$ are chosen so that the merged model reproduces each expert's **outputs** on a small,
unlabelled calibration set:

$$\min_{d \in [0,1]} \; \frac1K \sum_{k=1}^{K} \frac{1}{|\mathcal K_k|} \sum_{j \in \mathcal K_k}
\ell\big(f(x_j;\theta_0 + \delta(d)),\; f(x_j;\theta_k)\big), \qquad \ell \in \{\mathrm{KL}(\text{expert}\,\|\,\text{merged}),\ \lVert\cdot\rVert_2^2\}.$$

The forward is either **exact** or **linearised** about the base, $f(x;\theta_0) + A(x)\,d$ with
$A(x) = \partial f / \partial d\,|_{d=0}$ computed exactly by forward-mode AD. Calibration needs inputs only.

## Install

```bash
uv sync                      
uv sync --extra vit          # + timm, torchvision for the ViT example
uv sync --extra lora         # + transformers, datasets, ... for the public-LoRA example
uv run pytest              
```

`pyproject.toml` pins PyTorch's CUDA 12.6 wheels; `uv.lock` pins the exact environment used for the reported
runs (Python 3.13, PyTorch 2.11).

## Use

`osp` works on any `torch.nn.Module`: it adds forward hooks at the merge sites (the pretrained weights are never
modified during optimisation) and needs a function giving task $k$'s logits for a slice of calibration examples.

```python
import osp

# experts that differ from `base` only at `sites` (full fine-tuning of those linear maps) ...
deltas = {s: osp.DenseDelta.from_models(base, experts, s) for s in sites}
# ... or LoRA experts: delta = scale * B @ A, never materialised
deltas = {s: osp.LoRADelta(A=[A_k[s] for A_k in As], B=[B_k[s] for B_k in Bs], scale=alpha / r) for s in sites}


def forward_fn(model, batch, k):  # logits (rows, C) of task k on a slice of its calibration examples
    model.head = heads[k]  # e.g. per-task heads; several rows per example are summed
    return model(batch)


cal = [inputs_task_0, inputs_task_1, ...]  # per task: a tensor or list of inputs (no labels)
train, val = osp.split_calibration(cal, val_frac=0.25, generator=torch.Generator().manual_seed(0))
res = osp.osp_merge(base, deltas, train, forward_fn, val=val, loss="kl")  # base frozen

with osp.apply_merge(base, deltas, res.coefs):  # the merged model, via hooks
    logits = forward_fn(base, x_test, k)
osp.bake(base, deltas, res.coefs)  # or write delta(d) into the weights (in place)
```

The expert targets default to the base with expert $k$'s update alone (one-hot coefficients), which equals
expert $k$ whenever the experts differ from the base only at the merge sites (per-task heads are handled by
`forward_fn`). Otherwise pass `target_fn(batch, k)` returning the expert's logits.

### Flavours

| `osp_merge(...)` | objective | paper name |
|---|---|---|
| `loss="kl"` | KL(expert ‖ merged), exact forward | OSP (KL) by GD |
| `loss="mse"` | squared logit error, exact forward | OSP (MSE) by GD |
| `loss="kl", linearised=True` | KL, linearised forward (convex) | OSP (KL), linearised |
| `loss="mse", linearised=True` | squared logit error, linearised forward (a convex QP) | OSP (MSE), linearised |

| option | default (paper) | alternatives |
|---|---|---|
| `granularity` | `"row"`: one coefficient per (site, expert, output row) | `"layer"`: per (site, expert) (AdaMerging granularity); `"rank"`: per LoRA rank component |
| `optimizer` | `"adam"`: lr `1e-2`, init $1/K$, clamp to $[0,1]$ after each step, `steps=150`; the merge is the iterate with the lowest held-out loss (every `eval_every=10` steps, exact network, undamped); with `val=None` the last iterate | `"lbfgsb"` (linearised only): the global optimum of the convex linearised problem |
| `damping` | 1: MSE target = the expert's logits | $\lambda < 1$: train on $z_0 + \lambda(y - z_0)$, $z_0$ the base logits (closes part of the gap) |
| `chunk` | 64 | examples per forward; memory only, the objective is a sum over chunks |

Linearised OSP needs forward-mode AD through the model (`torch.func.jvp`): disable fused attention kernels
(timm: `module.fused_attn = False`; transformers: `attn_implementation="eager"`), and `forward_fn` must not modify
tensors in place (apply per-task heads functionally, e.g. `F.linear(features, W_k, b_k)`, rather than copying
them into the model).

## Quickstart

```bash
uv run python examples/quickstart.py --seed 0
```

A miniature of the paper's setting (synthetic tasks, fixed per-task heads, experts fine-tune one hidden layer;
$K=3$). 

## Examples (replicating the paper)

Each run writes its results, merge coefficients and a `provenance.json` (arguments, git SHA, package versions,
GPU) to `<out>/<setting>_seed<s>/`; rerunning overwrites it.

### 1. CLIP ViT-B/32, four vision tasks (`examples/vit_clip/`)

CIFAR-10, STL-10, Imagenette and EuroSAT ($K=4$); fine-tune only `blocks[l].mlp.fc2` in the last 1, 4
or 12 blocks, on top of fixed per-task heads:

```bash
uv sync --extra vit
uv run python examples/vit_clip/train.py --depth 4 --seed 42     
uv run python examples/vit_clip/merge.py --depth 4 --seed 42    
```

### 2. Public LoRA adapters on Mistral-7B-Instruct-v0.2 (`examples/lots_of_loras/`)

Eight Lots-of-LoRAs adapters (rank 16 on q/k/v, Super-NaturalInstructions tasks), no training. 

```bash
uv sync --extra lora
uv run python examples/lots_of_loras/merge.py --tasks k8 --seed 42 --losses kl mse   # ~4 H100-hours per loss
```

`--tasks k8-swapped` (task496 replaced by task512) and `k4` are the paper's other task sets. 

## Development

CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`, `ty check src` and `pytest` on every push
to `main` and every pull request, with the tool versions pinned in `uv.lock`. Run the same checks locally before
each commit with `uvx pre-commit install`.

## Citation

If you use this codebase or paper in your work, please cite:

```bibtex
@article{evans2026osp,
  title   = {Model Merging by Output Space Projection},
  author  = {Evans and Etheridge and Roberts and Tanner},
  journal = {arXiv preprint arXiv:2605.29101},
  year    = {2026}
}
```
