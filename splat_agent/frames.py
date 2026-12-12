"""Video -> training frames agent.

Extracts frames with ffmpeg, then keeps the sharpest frame in each
time bucket (Laplacian variance) so COLMAP gets crisp, well-spread
views instead of blurry near-duplicates.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .qa import blur_score


def extract_frames(video: str, out_dir: str, fps: float = 2.0) -> list[str]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", video, "-vf", f"fps={fps}",
                    f"{out_dir}/frame_%05d.jpg"],
                   check=True, capture_output=True)
    return sorted(str(p) for p in Path(out_dir).glob("frame_*.jpg"))


def select_sharpest(frames: list[str], bucket: int = 3,
                    min_score: float = 40.0) -> list[str]:
    """Keep the sharpest frame per bucket; drop buckets that are all blurry."""
    kept = []
    for i in range(0, len(frames), bucket):
        group = frames[i:i + bucket]
        scored = [(blur_score(f), f) for f in group]
        best_score, best = max(scored)
        if best_score >= min_score:
            kept.append(best)
    return kept
