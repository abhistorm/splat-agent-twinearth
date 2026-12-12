"""Unit tests: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splat_agent import JobState, Orchestrator, Stage
from splat_agent import planner, qa, tools, troubleshooter
from splat_agent.tools import ToolRunner


class TestPlanner(unittest.TestCase):
    def test_aerial_uses_sequential_matching(self):
        cfg = planner.plan_config(400, 12, 16, scene_type="aerial")
        self.assertEqual(cfg["matcher"], "sequential")
        self.assertEqual(cfg["iterations"], 40000)

    def test_low_vram_reduces_resolution(self):
        cfg = planner.plan_config(150, 8, 8)
        self.assertEqual(cfg["resolution"], 2)
        self.assertEqual(cfg["data_device"], "cpu")


class TestTroubleshooter(unittest.TestCase):
    def test_oom_remediation(self):
        fix = troubleshooter.diagnose("RuntimeError: CUDA out of memory")
        self.assertIsNotNone(fix)
        self.assertEqual(fix.retry_stage, "training")
        self.assertEqual(fix.config_patch["resolution"], 2)

    def test_no_gpu_remediation(self):
        fix = troubleshooter.diagnose("ModuleNotFoundError: No module named 'torch'")
        self.assertTrue(fix.config_patch["requires_gpu"])

    def test_unknown_returns_none(self):
        self.assertIsNone(troubleshooter.diagnose("everything is fine"))


class TestQA(unittest.TestCase):
    def test_accept_good_metrics(self):
        v = qa.judge_result({"psnr": 27.1, "ssim": 0.88, "lpips": 0.18})
        self.assertEqual(v["verdict"], "accept")

    def test_refine_mediocre_metrics(self):
        v = qa.judge_result({"psnr": 21.5, "ssim": 0.75, "lpips": 0.32})
        self.assertEqual(v["verdict"], "refine")

    def test_escalate_bad_metrics(self):
        v = qa.judge_result({"psnr": 14.0, "ssim": 0.5, "lpips": 0.6})
        self.assertEqual(v["verdict"], "escalate")


class TestTools(unittest.TestCase):
    def test_parse_metrics(self):
        log = "Scene: truck\nPSNR : 25.34\nSSIM : 0.871\nLPIPS: 0.192"
        m = tools.parse_metrics(log)
        self.assertAlmostEqual(m["psnr"], 25.34)
        self.assertAlmostEqual(m["lpips"], 0.192)

    def test_train_command_shape(self):
        cmd = tools.train_command("repo", "data", "out", {"iterations": 7000})
        self.assertIn("--iterations", cmd)
        self.assertIn("7000", cmd)


class TestOrchestratorDryRun(unittest.TestCase):
    def test_full_pipeline_completes(self):
        state = JobState("job-t", "data/site", "out/site")
        orch = Orchestrator(repo="official-repo",
                            runner=ToolRunner(dry_run=True),
                            scene_type="aerial")
        final = orch.run(state)
        self.assertEqual(final.stage, Stage.DONE)
        stages = [d["stage"] for d in final.decisions]
        self.assertIn("sfm", stages)
        self.assertIn("training", stages)
        # COLMAP + train + render + metrics commands were all issued
        self.assertGreaterEqual(len(orch.runner.history), 7)


if __name__ == "__main__":
    unittest.main()
