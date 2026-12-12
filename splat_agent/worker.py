"""GPU worker entrypoint: pull planned jobs, run the orchestrator.

On a GPU node this executes COLMAP + official train.py for real.
With --dry-run it records the exact commands (used in CI / CPU dev).
"""
from __future__ import annotations

import argparse
import json

from .orchestrator import Orchestrator
from .state import JobState
from .store import JobStore
from .tools import ToolRunner


def process_next(store: JobStore, repo: str, dry_run: bool = False) -> dict | None:
    planned = [j for j in store.list() if j["stage"] == "planned"]
    if not planned:
        return None
    job = planned[-1]                       # oldest first
    state = JobState(job_id=job["id"], dataset_path=f"data/{job['id']}",
                     output_path=f"out/{job['id']}")
    state.config = job.get("config", {})
    orch = Orchestrator(repo=repo, runner=ToolRunner(dry_run=dry_run),
                        scene_type=job["scene_type"])
    final = orch.run(state)
    return store.update(job["id"], stage=final.stage.value,
                        decisions=final.decisions,
                        metrics={**job.get("metrics", {}), **final.metrics})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="official-repo")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    result = process_next(JobStore(), args.repo, args.dry_run)
    print(json.dumps(result, indent=2) if result else "no planned jobs")
