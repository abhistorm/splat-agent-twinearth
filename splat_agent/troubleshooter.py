"""Automatic troubleshooting: map known failure signatures to remediations.

The Troubleshooter Agent scans tool logs, classifies the failure, and
returns a concrete config/command change the Orchestrator can apply and
retry with -- no human in the loop for known problems.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Remediation:
    problem: str
    action: str
    config_patch: dict
    retry_stage: str


_RULES: list[tuple[str, Remediation]] = [
    (r"CUDA out of memory|OutOfMemoryError",
     Remediation("GPU VRAM exhausted during training",
                 "halve image resolution, move source images to CPU, "
                 "raise densify threshold so fewer Gaussians spawn",
                 {"resolution": 2, "data_device": "cpu",
                  "densify_grad_threshold": 0.0004}, "training")),
    (r"No good initial image pair|failed to create sparse model|"
     r"colmap.*mapper.*error",
     Remediation("COLMAP could not initialise the sparse model",
                 "switch to sequential matcher (video-like capture), "
                 "extract more SIFT features, relax matching ratio",
                 {"matcher": "sequential", "max_features": 16384}, "sfm")),
    (r"loss.*nan|NaN|inf.*loss",
     Remediation("training diverged (NaN loss)",
                 "restart from last checkpoint with halved position LR "
                 "and gradient clipping",
                 {"position_lr_init": 0.00008}, "training")),
    (r"ModuleNotFoundError: No module named '(diff_gaussian_rasterization|"
     r"simple_knn|fused_ssim)'",
     Remediation("CUDA extension submodule not built",
                 "git submodule update --init --recursive, then pip install "
                 "the three submodules against the matching CUDA toolkit",
                 {}, "config")),
    (r"No module named 'torch'|CUDA.*not available|no CUDA-capable device",
     Remediation("no CUDA GPU / PyTorch in this environment",
                 "route the job to a GPU worker (Compute Capability >= 7.0); "
                 "3DGS rasterisation cannot run on CPU",
                 {"requires_gpu": True}, "config")),
    (r"registered images.*low|only \d+ images registered",
     Remediation("too few images registered by SfM",
                 "screen blurry frames, add overlap, re-run with exhaustive "
                 "matching and single-camera model",
                 {"matcher": "exhaustive", "max_features": 16384}, "data_prep")),
]


def diagnose(log: str) -> Remediation | None:
    for pattern, fix in _RULES:
        if re.search(pattern, log, re.I):
            return fix
    return None
