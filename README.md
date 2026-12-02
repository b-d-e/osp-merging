# Output Space Projection Merging

Reference implementation of OSP Merging from [*Model Merging by Output Space Projection* (Evans, Etheridge, Roberts, Tanner; 2026)](https://arxiv.org/pdf/2605.29101).

<p align="center">
  <a href="docs/osp_merging.gif#gh-dark-mode-only">
    <img src="docs/osp_merging.gif#gh-dark-mode-only" alt="Output-Space Projection (OSP) model merging overview" width="864" height="486">
  </a>
  <a href="docs/osp_merging_light.gif#gh-light-mode-only">
    <img src="docs/osp_merging_light.gif#gh-light-mode-only" alt="Output-Space Projection (OSP) model merging overview" width="864" height="486">
  </a>
</p>

<!-- OSP merges $K$ experts fine-tuned from one pretrained model. At each merge site (a linear map $W_\ell$) the merged
update is a per-row mixture of the experts' updates $\delta_\ell^{(k)} = W_\ell^{(k)} - W_\ell$,

$$\delta_\ell(d) = \sum_{k=1}^{K} \mathrm{diag}(d_{\ell,k})\,\delta_\ell^{(k)}, \qquad d \in [0,1]^{K \sum_\ell p_\ell},$$

and the coefficients $d$ are chosen so that the merged model reproduces each expert's **outputs** on a small,
unlabelled calibration set:

$$\min_{d \in [0,1]} \; \frac1K \sum_{k=1}^{K} \frac{1}{|\mathcal K_k|} \sum_{j \in \mathcal K_k}
\ell\big(f(x_j;\theta_0 + \delta(d)),\; f(x_j;\theta_k)\big), \qquad \ell \in \{\mathrm{KL}(\text{expert}\,\|\,\text{merged}),\ \lVert\cdot\rVert_2^2\}.$$

The forward is either **exact** or **linearised** about the base, $f(x;\theta_0) + A(x)\,d$ with
$A(x) = \partial f / \partial d\,|_{d=0}$ computed exactly by forward-mode AD. Calibration needs inputs only. -->

## Install

```bash
uv sync                      
uv sync --extra vit          # + timm, torchvision for the ViT example
uv sync --extra lora         # + transformers, datasets, ... for the public-LoRA example
uv run pytest              
```

`pyproject.toml` pins PyTorch's CUDA 12.6 wheels; `uv.lock` pins the exact environment used for the reported
runs (Python 3.13, PyTorch 2.11).

## Usage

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


### Flavours

| `osp_merge(...)` | objective | paper name |
|---|---|---|
| `loss="kl"` | KL(expert ‖ merged), exact forward | OSP (KL) by GD |
| `loss="mse"` | squared logit error, exact forward | OSP (MSE) by GD |
| `loss="kl", linearised=True` | KL, linearised forward (convex) | OSP (KL), linearised |
| `loss="mse", linearised=True` | squared logit error, linearised forward (a convex QP) | OSP (MSE), linearised |


## Quickstart

```bash
uv run python examples/quickstart.py --seed 0
```

A miniature of the paper's setting (synthetic tasks, fixed per-task heads, experts fine-tune one hidden layer;
$K=3$). 

## Examples 

### 1. CLIP ViT-B/32

$K=4$: CIFAR-10, STL-10, Imagenette, and EuroSAT 

```bash
uv sync --extra vit
uv run python examples/vit_clip/train.py --depth 4 --seed 42     
uv run python examples/vit_clip/merge.py --depth 4 --seed 42    
```

### 2. Public LoRA adapters on Mistral-7B-Instruct-v0.2 (`examples/lots_of_loras/`)

Eight Lots-of-LoRAs adapters (rank 16 on q/k/v, Super-NaturalInstructions tasks), no training. 

```bash
uv sync --extra lora
uv run python examples/lots_of_loras/merge.py --tasks k8 --seed 42 --losses kl mse 
```


## Citation

If you use this codebase or paper in your work, please cite:

```bibtex
@article{evans2026osp,
  title={Model Merging by Output Space Projection},
  author={Evans, Bethan and Etheridge, Benjamin and Roberts, Stephen and Tanner, Jared},
  journal={arXiv preprint arXiv:2605.29101},
  year={2026}
}
```
