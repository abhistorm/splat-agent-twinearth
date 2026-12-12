"""Persistent job state for the agentic Gaussian Splatting pipeline."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path


class Stage(str, Enum):
    INTAKE = "intake"            # validate uploaded images / video frames
    DATA_PREP = "data_prep"      # resize, de-duplicate, blur screening
    SFM = "sfm"                  # COLMAP feature extraction + matching + mapping
    CONFIG = "config"            # choose training hyper-parameters
    TRAINING = "training"        # 3DGS optimisation with live monitoring
    EVALUATION = "evaluation"    # render held-out views, PSNR / SSIM / LPIPS
    REFINEMENT = "refinement"    # agent decides: accept, retrain, or escalate
    PUBLISH = "publish"          # export PLY / 3D Tiles, register in digital twin
    DONE = "done"
    FAILED = "failed"


@dataclass
class Decision:
    stage: str
    action: str
    reason: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class JobState:
    job_id: str
    dataset_path: str
    output_path: str
    stage: Stage = Stage.INTAKE
    attempts: dict = field(default_factory=dict)      # stage -> retry count
    metrics: dict = field(default_factory=dict)       # psnr / ssim / lpips / gaussians
    config: dict = field(default_factory=dict)        # chosen training config
    decisions: list = field(default_factory=list)     # list[Decision] as dicts
    errors: list = field(default_factory=list)

    def log_decision(self, action: str, reason: str) -> None:
        self.decisions.append(asdict(Decision(self.stage.value, action, reason)))

    def bump_attempt(self) -> int:
        key = self.stage.value
        self.attempts[key] = self.attempts.get(key, 0) + 1
        return self.attempts[key]

    def save(self, path: str | Path) -> None:
        data = asdict(self)
        data["stage"] = self.stage.value
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "JobState":
        data = json.loads(Path(path).read_text())
        data["stage"] = Stage(data["stage"])
        return cls(**data)
