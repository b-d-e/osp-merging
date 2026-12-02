"""Run-directory and provenance helpers shared by the examples."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    try:
        return subprocess.check_output(["git", "-C", REPO, *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def provenance(args, **extra):
    lock = os.path.join(REPO, "uv.lock")
    lock_sha = hashlib.sha256(open(lock, "rb").read()).hexdigest()[:16] if os.path.exists(lock) else None
    return {
        "git_sha": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "uv_lock_sha256_16": lock_sha,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hostname": platform.node(),
        "cmdline": " ".join(sys.argv),
        "utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        **extra,
    }


def run_dir(root, name):
    """<root>/<name>/, created if needed; a rerun overwrites its files."""
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    return path


def dump(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def seed_everything(seed):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
