"""Tool layer: every external program the agents can call.

Each tool is a thin, testable wrapper around a real command line
(COLMAP, the official gaussian-splatting repo, ffmpeg).  In dry-run
mode the exact command is recorded instead of executed, which is how
the pipeline is unit-tested on machines without a CUDA GPU.
"""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field


@dataclass
class ToolResult:
    command: list
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def combined_log(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()


@dataclass
class ToolRunner:
    dry_run: bool = False
    timeout_s: int = 6 * 3600
    history: list = field(default_factory=list)

    def run(self, command: list[str]) -> ToolResult:
        start = time.time()
        if self.dry_run:
            result = ToolResult(command, 0, stdout="[dry-run] " + " ".join(command),
                                dry_run=True)
        else:
            proc = subprocess.run(command, capture_output=True, text=True,
                                  timeout=self.timeout_s)
            result = ToolResult(command, proc.returncode, proc.stdout, proc.stderr,
                                duration_s=time.time() - start)
        self.history.append(result)
        return result


# ---------------------------------------------------------------- COLMAP
def colmap_commands(dataset: str, matcher: str = "exhaustive",
                    max_features: int = 8192) -> list[list[str]]:
    """SfM steps equivalent to the official repo's convert.py."""
    db = f"{dataset}/distorted/database.db"
    return [
        ["colmap", "feature_extractor", "--database_path", db,
         "--image_path", f"{dataset}/input",
         "--ImageReader.single_camera", "1",
         "--SiftExtraction.use_gpu", "1",
         "--SiftExtraction.max_num_features", str(max_features)],
        ["colmap", f"{matcher}_matcher", "--database_path", db,
         "--SiftMatching.use_gpu", "1"],
        ["colmap", "mapper", "--database_path", db,
         "--image_path", f"{dataset}/input",
         "--output_path", f"{dataset}/distorted/sparse"],
        ["colmap", "image_undistorter", "--image_path", f"{dataset}/input",
         "--input_path", f"{dataset}/distorted/sparse/0",
         "--output_path", dataset, "--output_type", "COLMAP"],
    ]


# ------------------------------------------------- official 3DGS repo CLI
def train_command(repo: str, dataset: str, model: str, cfg: dict) -> list[str]:
    cmd = ["python", f"{repo}/train.py", "-s", dataset, "-m", model,
           "--iterations", str(cfg.get("iterations", 30000)),
           "--position_lr_init", str(cfg.get("position_lr_init", 0.00016)),
           "--densify_grad_threshold", str(cfg.get("densify_grad_threshold", 0.0002)),
           "--resolution", str(cfg.get("resolution", -1)),
           "--eval"]
    if cfg.get("data_device") == "cpu":
        cmd += ["--data_device", "cpu"]
    return cmd


def render_command(repo: str, dataset: str, model: str) -> list[str]:
    return ["python", f"{repo}/render.py", "-s", dataset, "-m", model,
            "--skip_train"]


def metrics_command(repo: str, model: str) -> list[str]:
    return ["python", f"{repo}/metrics.py", "-m", model]


_METRIC_RE = re.compile(r"(PSNR|SSIM|LPIPS)\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.I)


def parse_metrics(log: str) -> dict:
    """Extract PSNR / SSIM / LPIPS from metrics.py output."""
    found = {}
    for name, value in _METRIC_RE.findall(log):
        found[name.lower()] = float(value)
    return found


_LOSS_RE = re.compile(r"Loss\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.I)


def parse_loss_curve(log: str) -> list[float]:
    return [float(v) for v in _LOSS_RE.findall(log)]
