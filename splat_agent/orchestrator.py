"""Orchestrator Agent: the state machine that runs the whole pipeline.

Loop per stage: execute tools -> check result -> on failure ask the
Troubleshooter (rules first, LLM second) -> apply remediation -> retry
within a budget -> escalate to a human only when the budget is spent.
Every decision is written to the job state for auditability.
"""
from __future__ import annotations

from . import llm_advisor, planner, qa, tools, troubleshooter
from .state import JobState, Stage

MAX_RETRIES = 3
_ORDER = [Stage.INTAKE, Stage.DATA_PREP, Stage.SFM, Stage.CONFIG,
          Stage.TRAINING, Stage.EVALUATION, Stage.REFINEMENT, Stage.PUBLISH]


class Orchestrator:
    def __init__(self, repo: str, runner: tools.ToolRunner | None = None,
                 vram_gb: float = 16.0, scene_type: str = "outdoor"):
        self.repo = repo
        self.runner = runner or tools.ToolRunner()
        self.vram_gb = vram_gb
        self.scene_type = scene_type

    # ---------------------------------------------------------- stages
    def _stage_commands(self, state: JobState) -> list[list[str]]:
        cfg = state.config
        if state.stage is Stage.SFM:
            return tools.colmap_commands(
                state.dataset_path,
                matcher=cfg.get("matcher", "exhaustive"),
                max_features=cfg.get("max_features", 8192))
        if state.stage is Stage.TRAINING:
            return [tools.train_command(self.repo, state.dataset_path,
                                        state.output_path, cfg)]
        if state.stage is Stage.EVALUATION:
            return [tools.render_command(self.repo, state.dataset_path,
                                         state.output_path),
                    tools.metrics_command(self.repo, state.output_path)]
        return []  # intake / data_prep / config / refinement / publish: in-process

    def _run_in_process_stage(self, state: JobState) -> None:
        if state.stage is Stage.INTAKE:
            report = qa.screen_dataset(f"{state.dataset_path}/input") \
                if not self.runner.dry_run else {"usable": True,
                                                 "image_count": 150,
                                                 "recommendation": "proceed"}
            state.metrics["intake"] = report
            state.log_decision("screen_dataset", report["recommendation"])
            if not report["usable"]:
                raise RuntimeError("dataset not usable: " + report["recommendation"])
        elif state.stage is Stage.CONFIG:
            count = state.metrics.get("intake", {}).get("image_count", 150)
            state.config = planner.plan_config(count, megapixels=8.0,
                                               vram_gb=self.vram_gb,
                                               scene_type=self.scene_type)
            state.log_decision("plan_config", state.config["rationale"])
        elif state.stage is Stage.REFINEMENT:
            verdict = qa.judge_result(state.metrics)
            state.log_decision(verdict["verdict"], verdict["reason"])
            if verdict["verdict"] == "refine" and state.bump_attempt() <= 1:
                state.config["iterations"] = int(
                    state.config.get("iterations", 30000) * 1.5)
                state.config["densify_grad_threshold"] *= 0.75
                state.stage = Stage.TRAINING   # loop back for a longer run
        elif state.stage is Stage.PUBLISH:
            state.log_decision("publish",
                               "export point_cloud.ply, build 3D Tiles LODs, "
                               "register asset + CRS metadata in TwinEarth")

    # ------------------------------------------------------------ main
    def run(self, state: JobState) -> JobState:
        while state.stage not in (Stage.DONE, Stage.FAILED):
            try:
                self._run_in_process_stage(state)
                for cmd in self._stage_commands(state):
                    result = self.runner.run(cmd)
                    if not result.ok:
                        raise RuntimeError(result.combined_log[-3000:])
                    if state.stage is Stage.EVALUATION:
                        state.metrics.update(tools.parse_metrics(result.stdout))
                state.log_decision("stage_complete", state.stage.value)
                idx = _ORDER.index(state.stage)
                state.stage = _ORDER[idx + 1] if idx + 1 < len(_ORDER) else Stage.DONE
            except Exception as exc:  # noqa: BLE001 - agent must survive tool failures
                if not self._recover(state, str(exc)):
                    state.stage = Stage.FAILED
                    state.errors.append(str(exc))
        return state

    def _recover(self, state: JobState, log: str) -> bool:
        if state.bump_attempt() > MAX_RETRIES:
            state.log_decision("escalate",
                               f"retry budget spent at {state.stage.value}")
            return False
        fix = troubleshooter.diagnose(log)
        if fix is None:
            advice = llm_advisor.advise(log, {"stage": state.stage.value,
                                              "config": state.config})
            if advice is None:
                state.log_decision("escalate", "unknown failure, no advisor")
                return False
            state.config.update(advice["config_patch"])
            state.log_decision("llm_remediation",
                               f"{advice['problem']}: {advice['action']}")
            return True
        state.config.update(fix.config_patch)
        state.log_decision("auto_remediation", f"{fix.problem} -> {fix.action}")
        state.stage = Stage(fix.retry_stage)
        return True
