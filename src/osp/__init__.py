"""Output-space merging (OSP).

import osp
deltas = {site: osp.DenseDelta.from_models(base, experts, site) for site in sites}
train, val = osp.split_calibration(cal_inputs_per_task, val_frac=0.25, generator=g)
res = osp.osp_merge(base, deltas, train, forward_fn, val=val, loss="kl")
with osp.apply_merge(base, deltas, res.coefs):   # merged model via hooks
    ...
osp.bake(base, deltas, res.coefs)                # or: write it into the weights
"""

from .deltas import DenseDelta, LoRADelta, MergeHooks, apply_merge, bake, expert_coefs, uniform_coefs
from .merge import OSPResult, osp_merge, sample_loss, split_calibration

__all__ = [
    "DenseDelta",
    "LoRADelta",
    "MergeHooks",
    "OSPResult",
    "apply_merge",
    "bake",
    "expert_coefs",
    "osp_merge",
    "sample_loss",
    "split_calibration",
    "uniform_coefs",
]
__version__ = "0.1.0"
