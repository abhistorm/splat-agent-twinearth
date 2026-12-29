#!/usr/bin/env python3
"""TwinEarth.ai CLI.

Examples:
  python cli.py plan --images 240 --megapixels 12 --vram 16 --scene aerial
  python cli.py run --dataset data/site1 --output out/site1 --dry-run
  python cli.py diagnose logs/train.log
"""
import argparse
import json

from splat_agent import JobState, Orchestrator
from splat_agent import planner, troubleshooter
from splat_agent.tools import ToolRunner


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--images", type=int, default=150)
    p.add_argument("--megapixels", type=float, default=8.0)
    p.add_argument("--vram", type=float, default=16.0)
    p.add_argument("--scene", default="outdoor")

    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--repo", default="official-repo")
    r.add_argument("--vram", type=float, default=16.0)
    r.add_argument("--scene", default="outdoor")
    r.add_argument("--dry-run", action="store_true")

    d = sub.add_parser("diagnose")
    d.add_argument("logfile")

    args = ap.parse_args()
    if args.cmd == "plan":
        print(json.dumps(planner.plan_config(args.images, args.megapixels,
                                             args.vram, args.scene), indent=2))
    elif args.cmd == "run":
        state = JobState(job_id="job-001", dataset_path=args.dataset,
                         output_path=args.output)
        orch = Orchestrator(repo=args.repo,
                            runner=ToolRunner(dry_run=args.dry_run),
                            vram_gb=args.vram, scene_type=args.scene)
        final = orch.run(state)
        print(json.dumps({"stage": final.stage.value, "config": final.config,
                          "decisions": final.decisions}, indent=2))
    elif args.cmd == "diagnose":
        log = open(args.logfile).read()
        fix = troubleshooter.diagnose(log)
        print(json.dumps(fix.__dict__ if fix else
                         {"problem": "unknown", "action": "escalate to human"},
                         indent=2))


if __name__ == "__main__":
    main()
