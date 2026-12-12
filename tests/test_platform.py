"""Phase-1 platform tests: store, geo, cost, API, export."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splat_agent import cost, geo
from splat_agent.export import image_to_ply
from splat_agent.store import JobStore


class TestStore(unittest.TestCase):
    def test_create_update_list(self):
        with tempfile.TemporaryDirectory() as d:
            store = JobStore(Path(d) / "t.db")
            job = store.create("campus", "aerial")
            store.update(job["id"], stage="planned",
                         config={"iterations": 40000})
            got = store.get(job["id"])
            self.assertEqual(got["stage"], "planned")
            self.assertEqual(got["config"]["iterations"], 40000)
            self.assertEqual(len(store.list()), 1)


class TestGeo(unittest.TestCase):
    def test_footprint_area_positive(self):
        ring = geo.footprint_polygon(23.2869, 77.2708, radius_m=250)
        area = geo.polygon_area_m2(ring)
        self.assertGreater(area, 150_000)          # ~pi*250^2 = 196k
        self.assertLess(area, 210_000)

    def test_tileset_shape(self):
        ts = geo.tileset_json(23.2869, 77.2708, 60, 250)
        self.assertEqual(ts["asset"]["version"], "1.1")
        self.assertEqual(len(ts["root"]["boundingVolume"]["region"]), 6)

    def test_change_detection(self):
        a = np.zeros((10, 10, 3)); b = a.copy(); b[:5] = 1.0
        result = geo.change_detection(a, b)
        self.assertAlmostEqual(result["changed_fraction"], 0.5)


class TestCost(unittest.TestCase):
    def test_quote_has_recommendation(self):
        q = cost.estimate(240, 12, 40000, "aerial")
        self.assertIsNotNone(q["recommended"])
        self.assertGreater(q["recommended"]["minutes"], 0)
        self.assertGreater(q["recommended"]["usd"], 0)

    def test_bigger_job_costs_more(self):
        small = cost.estimate(60, 4)["recommended"]["usd"]
        big = cost.estimate(800, 20, 40000, "aerial")["recommended"]["usd"]
        self.assertGreater(big, small)


class TestExport(unittest.TestCase):
    def test_image_to_ply(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            img = Path(d) / "t.png"; ply = Path(d) / "t.ply"
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(img)
            self.assertEqual(image_to_ply(img, ply), 64)
            self.assertIn("element vertex 64", ply.read_text())


class TestAPI(unittest.TestCase):
    def test_job_flow(self):
        from fastapi.testclient import TestClient
        from splat_agent.api import app
        client = TestClient(app)
        self.assertEqual(client.get("/health").json()["status"], "ok")
        r = client.post("/jobs", json={
            "name": "test campus", "scene_type": "aerial",
            "image_count": 240, "megapixels": 12,
            "lat": 23.2869, "lon": 77.2708})
        self.assertEqual(r.status_code, 200)
        job = r.json()
        self.assertEqual(job["stage"], "planned")
        self.assertIn("tileset", job["metrics"])
        self.assertIsNotNone(job["metrics"]["quote"]["recommended"])
        diag = client.post("/diagnose",
                           json={"log": "CUDA out of memory"}).json()
        self.assertEqual(diag["retry_stage"], "training")


if __name__ == "__main__":
    unittest.main()
