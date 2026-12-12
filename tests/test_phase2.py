"""Phase 2-5 tests: frames, masking, mesh, predict, semantic, flight,
auth, catalogue, report, worker."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splat_agent import auth, flightplan, masking, mesh, predict, semantic
from splat_agent.catalogue import Catalogue
from splat_agent.frames import extract_frames, select_sharpest
from splat_agent.store import JobStore
from splat_agent.worker import process_next

BASE = Path(__file__).resolve().parents[1]


class TestMaskingSemantic(unittest.TestCase):
    def setUp(self):
        self.img = np.asarray(Image.open(BASE / "results" / "render.png"))

    def test_mask_stats(self):
        stats = masking.mask_stats(self.img)
        self.assertGreater(stats["trainable_fraction"], 0.5)

    def test_semantic_fractions_and_count(self):
        result = semantic.classify(self.img)
        self.assertAlmostEqual(sum(result["fractions"].values()), 1.0, places=2)
        self.assertGreaterEqual(
            semantic.count_objects(result["labels"], "building"), 1)


class TestMeshPredictFlight(unittest.TestCase):
    def test_heightfield_and_lod(self):
        with tempfile.TemporaryDirectory() as d:
            obj = Path(d) / "m.obj"
            info = mesh.heightfield_obj(BASE / "results" / "render.png", obj)
            self.assertGreater(info["faces"], 1000)
            kept = mesh.downsample_ply(BASE / "results" / "scene.ply",
                                       Path(d) / "lod.ply", 0.25)
            self.assertLess(kept, 12544)

    def test_predict_verdicts(self):
        good = predict.predict_psnr(300, 12, 0.05, overlap=0.85)
        bad = predict.predict_psnr(25, 2, 0.6, overlap=0.5)
        self.assertEqual(good["verdict"], "train")
        self.assertEqual(bad["verdict"], "recapture")

    def test_flightplan(self):
        plan = flightplan.survey_plan(23.2869, 77.2708, 500, 500)
        self.assertGreater(plan["photo_count"], 50)
        self.assertGreater(plan["gsd_cm_per_px"], 0)


class TestAuthCatalogueWorker(unittest.TestCase):
    def test_api_key_roundtrip(self):
        key, stored = auth.new_api_key()
        self.assertTrue(auth.verify_key(key, stored))
        self.assertFalse(auth.verify_key(key + "x", stored))

    def test_catalogue_spatial_search(self):
        with tempfile.TemporaryDirectory() as d:
            cat = Catalogue(Path(d) / "c.db")
            cat.publish("campus", 23.2869, 77.2708, 250, 27.5, "s3://t.json")
            cat.publish("far", 28.6, 77.2, 250, 29.0, "s3://f.json")
            hits = cat.search_bbox(23.2, 77.2, 23.35, 77.35, min_psnr=26)
            self.assertEqual([h["name"] for h in hits], ["campus"])

    def test_worker_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            store = JobStore(Path(d) / "j.db")
            job = store.create("site", "aerial")
            store.update(job["id"], stage="planned", config={})
            result = process_next(store, "official-repo", dry_run=True)
            self.assertEqual(result["stage"], "done")


class TestFramesReport(unittest.TestCase):
    def test_video_frames_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "clip.mp4"
            # synthetic 2s clip via ffmpeg test source with moving pattern
            import subprocess
            subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                            "testsrc=duration=2:size=160x120:rate=10",
                            str(video)], check=True, capture_output=True)
            frames = extract_frames(str(video), str(Path(d) / "frames"), fps=5)
            self.assertGreaterEqual(len(frames), 8)
            kept = select_sharpest(frames, bucket=3, min_score=1.0)
            self.assertGreaterEqual(len(kept), 1)

    def test_scene_report_pdf(self):
        from splat_agent.report import scene_report
        with tempfile.TemporaryDirectory() as d:
            out = scene_report({"id": "x1", "name": "campus",
                                "scene_type": "aerial", "stage": "done",
                                "metrics": {"psnr": 27.5}},
                               Path(d) / "r.pdf")
            self.assertGreater(Path(out).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
