"""Tests for the v0.3 advanced modules (SfM, products, sharing, tiling)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from splat_agent import geo, orthomosaic, sfm, sharing


class TestSfmPlanner(unittest.TestCase):
    def test_rtk_strong_priors(self):
        plan = sfm.plan_sfm(240, "aerial", gps_accuracy_m=0.03, has_rtk=True)
        self.assertEqual(plan["gps_mode"], "strong_priors")
        self.assertEqual(plan["alignment"], "rtk")
        self.assertTrue(any("model_aligner" in c for c in plan["commands"]))

    def test_large_capture_uses_glomap(self):
        plan = sfm.plan_sfm(2000, "aerial")
        self.assertEqual(plan["engine"], "glomap")
        self.assertEqual(plan["gps_mode"], "none")

    def test_small_capture_exhaustive(self):
        self.assertEqual(sfm.plan_sfm(40, "outdoor")["matcher"], "exhaustive")

    def test_phone_gps_weak_priors(self):
        plan = sfm.plan_sfm(300, "aerial", gps_accuracy_m=2.5)
        self.assertEqual(plan["gps_mode"], "weak_priors")

    def test_dms_conversion(self):
        self.assertAlmostEqual(
            sfm._dms_to_degrees((23, 17, 12.84), "N"), 23.2869, places=4)
        self.assertLess(sfm._dms_to_degrees((33, 51, 0), "S"), 0)

    def test_capture_gap_detection(self):
        points = [{"lat": 23.0 + i * 0.0001, "lon": 77.0} for i in range(10)]
        points.append({"lat": 23.01, "lon": 77.0})  # ~1 km jump
        result = sfm.assess_capture(points)
        self.assertEqual(result["verdict"], "recapture_gap")
        self.assertEqual(len(result["gaps"]), 1)

    def test_capture_ok(self):
        points = [{"lat": 23.0 + i * 0.0001, "lon": 77.0} for i in range(10)]
        self.assertEqual(sfm.assess_capture(points)["verdict"], "coverage_ok")


class TestOrthomosaicDem(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.xyz = np.column_stack([
            rng.uniform(-50, 50, 4000), rng.uniform(0, 8, 4000),
            rng.uniform(-50, 50, 4000)])
        self.rgb = rng.integers(0, 255, (4000, 3), dtype=np.uint8)

    def test_rasterize_shapes_and_coverage(self):
        result = orthomosaic.rasterize(self.xyz, self.rgb, grid=64)
        self.assertEqual(result["dem"].shape, (64, 64))
        self.assertEqual(result["ortho"].shape, (64, 64, 3))
        self.assertGreater(result["coverage"], 0.5)
        self.assertTrue(np.isfinite(result["dem"]).all())

    def test_highest_point_wins(self):
        xyz = np.array([[0.0, 1.0, 0.0], [0.0, 9.0, 0.0],
                        [10.0, 2.0, 10.0]])
        result = orthomosaic.rasterize(xyz, grid=4)
        self.assertEqual(result["elevation_max"], 9.0)
        self.assertEqual(float(result["dem"].max()), 9.0)

    def test_save_products_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = orthomosaic.save_products(self.xyz, self.rgb, tmp,
                                                grid=32)
            for name in summary["files"]:
                self.assertTrue((Path(tmp) / name).exists(), name)

    def test_hillshade_range(self):
        shade = orthomosaic.hillshade(np.random.default_rng(1).random((20, 20)))
        self.assertEqual(shade.dtype, np.uint8)
        self.assertLessEqual(int(shade.max()), 255)


class TestSharing(unittest.TestCase):
    def test_token_roundtrip(self):
        token = sharing.make_share_token("job123", "secret", now=1000.0)
        self.assertEqual(
            sharing.verify_share_token(token, "secret", now=2000.0), "job123")

    def test_forged_token_rejected(self):
        token = sharing.make_share_token("job123", "secret", now=1000.0)
        self.assertIsNone(
            sharing.verify_share_token(token, "wrong", now=2000.0))
        self.assertIsNone(
            sharing.verify_share_token("job123.9999999999.deadbeef",
                                       "secret", now=2000.0))

    def test_expired_token_rejected(self):
        token = sharing.make_share_token("job123", "secret", ttl_days=1,
                                         now=1000.0)
        self.assertIsNone(
            sharing.verify_share_token(token, "secret", now=1000.0 + 2 * 86400))

    def test_annotation_validation(self):
        note = sharing.make_annotation(1, 2, 3, "Crack in wall", "damage")
        self.assertEqual(note["category"], "damage")
        with self.assertRaises(ValueError):
            sharing.make_annotation(1, 2, 3, "x", "not-a-category")
        with self.assertRaises(ValueError):
            sharing.make_annotation(1, 2, 3, "   ", "note")


class TestTiling(unittest.TestCase):
    def test_merge_tilesets_union(self):
        merged = geo.merge_tilesets([
            geo.tileset_json(23.28, 77.27, 60, 250),
            geo.tileset_json(23.30, 77.29, 80, 250)])
        self.assertEqual(merged["root"]["extras"]["scenes"], 2)
        self.assertEqual(len(merged["root"]["children"]), 2)
        region = merged["root"]["boundingVolume"]["region"]
        self.assertLess(region[0], region[2])
        self.assertEqual(region[5], 80)

    def test_incremental_update_diff(self):
        old = geo.tile_manifest({"a": {"v": 1}, "b": {"v": 1}, "c": {"v": 1}})
        new = geo.tile_manifest({"a": {"v": 1}, "b": {"v": 2}, "d": {"v": 1}})
        diff = geo.incremental_update(old, new)
        self.assertEqual(diff["added"], ["d"])
        self.assertEqual(diff["changed"], ["b"])
        self.assertEqual(diff["removed"], ["c"])
        self.assertEqual(diff["unchanged"], ["a"])
        self.assertAlmostEqual(diff["rebuild_fraction"], 2 / 3, places=3)


class TestAdvancedAPI(unittest.TestCase):
    def test_job_share_annotation_flow(self):
        from fastapi.testclient import TestClient

        from splat_agent.api import app
        client = TestClient(app)
        job = client.post("/jobs", json={
            "name": "test campus", "scene_type": "aerial", "image_count": 240,
            "megapixels": 12, "lat": 23.2869, "lon": 77.2708,
            "gps_accuracy_m": 0.03, "has_rtk": True}).json()
        self.assertEqual(job["metrics"]["sfm"]["gps_mode"], "strong_priors")
        self.assertTrue(job["decisions"])
        share = client.post(f"/jobs/{job['id']}/share").json()
        opened = client.get(share["share_path"])
        self.assertEqual(opened.status_code, 200)
        self.assertEqual(opened.json()["name"], "test campus")
        self.assertEqual(client.get("/share/forged.token.here").status_code, 403)
        note = client.post(f"/jobs/{job['id']}/annotations", json={
            "x": 1, "y": 2, "z": 3, "label": "Main gate",
            "category": "building"})
        self.assertEqual(note.status_code, 200)
        listed = client.get(f"/jobs/{job['id']}/annotations").json()
        self.assertEqual(len(listed), 1)

    def test_demo_products_and_sfm_endpoint(self):
        from fastapi.testclient import TestClient

        from splat_agent.api import app
        client = TestClient(app)
        self.assertEqual(client.get("/health").json()["version"], "1.0.0")
        self.assertEqual(
            client.post("/sfm/plan", json={"image_count": 2000}).json()["engine"],
            "glomap")
        products = client.get("/demo/products").json()
        self.assertIn("orthomosaic_url", products)
        self.assertEqual(client.get("/results/orthomosaic.png").status_code, 200)


if __name__ == "__main__":
    unittest.main()


class TestRealWorld(unittest.TestCase):
    def test_tile_roundtrip(self):
        from splat_agent import realworld
        x, y = realworld.latlon_to_tile(23.2886, 77.2757, 17)
        lat, lon = realworld.tile_to_latlon(x, y, 17)
        self.assertAlmostEqual(lat, 23.2886, places=4)
        self.assertAlmostEqual(lon, 77.2757, places=4)

    def test_ground_resolution(self):
        from splat_agent import realworld
        self.assertAlmostEqual(
            realworld.ground_resolution_m(23.2886, 17), 1.1, places=1)

    def test_terrarium_decode(self):
        from splat_agent import realworld
        # 518 m -> R=130, G=6, B=0  (130*256+6-32768 = 518)
        rgb = np.array([[[130, 6, 0]]], dtype=np.uint8)
        self.assertEqual(float(realworld.decode_terrarium(rgb)[0, 0]), 518.0)

    def test_build_3d_ply_with_building(self):
        from PIL import Image

        from splat_agent import realworld
        bbox = {"north": 23.292, "south": 23.284, "west": 77.272,
                "east": 77.281}
        satellite = Image.new("RGB", (64, 64), (80, 120, 60))
        dem = np.full((32, 32), 530.0)
        buildings = [{"id": 1, "height_m": 12.0, "footprint": [
            [77.275, 23.288], [77.276, 23.288], [77.276, 23.289],
            [77.275, 23.289], [77.275, 23.288]]}]
        ply, stats = realworld.build_3d_ply(satellite, dem, buildings,
                                            bbox, grid=16)
        self.assertTrue(ply.startswith("ply"))
        self.assertEqual(stats["buildings"], 1)
        self.assertGreater(stats["building_points"], 0)
        self.assertEqual(stats["elevation_min_m"], 530.0)

    def test_realworld_endpoint(self):
        from fastapi.testclient import TestClient

        from splat_agent.api import app
        client = TestClient(app)
        data = client.get("/demo/realworld").json()
        self.assertEqual(data["name"], "TwinEarth example site")
        self.assertGreater(data["buildings"], 0)
        self.assertEqual(
            client.get(data["orthomosaic_url"]).status_code, 200)


class TestMapBuildAgent(unittest.TestCase):
    def test_build_endpoint_with_mocked_fetch(self):
        import json as jsonlib
        import tempfile
        from pathlib import Path
        from unittest import mock

        from fastapi.testclient import TestClient

        from splat_agent import api

        def fake_build(lat, lon, name, out_dir, zoom=17, **kw):
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            summary = {"name": name, "lat": lat, "lon": lon, "zoom": zoom,
                       "buildings": 3, "points": 100, "width_m": 843,
                       "depth_m": 843, "elevation_min_m": 10.0,
                       "elevation_max_m": 40.0, "ground_resolution_m": 1.1}
            for fname in ("orthomosaic_real.png", "dem_real.png",
                          "preview_3d_real.png", "scene_real.ply",
                          "orthomosaic_real.jpg", "dem_real.jpg",
                          "preview_3d_real.jpg"):
                (out / fname).write_bytes(b"fake")
            (out / "realworld_summary.json").write_text(
                jsonlib.dumps(summary))
            return summary

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(api, "GENERATED", Path(tmp)), \
                mock.patch.object(api.realworld, "build_realworld_twin",
                                  fake_build):
            client = TestClient(api.app)
            r = client.post("/realworld/build", json={
                "lat": 25.535, "lon": 84.851, "name": "TwinEarth"})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["buildings"], 3)
            self.assertFalse(data["cached"])
            # Images travel inline (data URLs) so serverless instance
            # switches can never break them; PLY travels gzipped.
            self.assertTrue(data["orthomosaic_url"].startswith(
                "data:image/jpeg;base64,"))
            self.assertIn("ply_gzip_b64", data)
            self.assertIn("lat=25.535", data["viewer_url"])
            # Second build of same place is cached.
            r2 = client.post("/realworld/build", json={
                "lat": 25.535, "lon": 84.851, "name": "TwinEarth"})
            self.assertTrue(r2.json()["cached"])
            # Path traversal / unknown files are refused.
            self.assertEqual(client.get(
                "/realworld/files/x/..%2fapi.py").status_code, 404)
            self.assertEqual(client.post("/realworld/build", json={
                "lat": 999, "lon": 0}).status_code, 422)

    def test_dashboard_has_map(self):
        from fastapi.testclient import TestClient

        from splat_agent.api import app
        html = TestClient(app).get("/").text
        self.assertIn("leaflet", html)
        self.assertIn("id=map", html)
        self.assertIn("buildTwin", html)
        self.assertIn("/realworld/build", html)
        self.assertIn("Whole-world map", html)
        self.assertIn("Download everything", html)
        self.assertIn("dlPly", html)
        self.assertIn("jszip", html)


class TestDashboardScriptSyntax(unittest.TestCase):
    def test_inline_script_parses(self):
        """A stray apostrophe once killed every dashboard button."""
        import re
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        from splat_agent.api import DASHBOARD

        if not shutil.which("node"):
            self.skipTest("node not available")
        scripts = re.findall(r"<script>(.*?)</script>", DASHBOARD, re.S)
        with tempfile.NamedTemporaryFile(
                "w", suffix=".js", delete=False) as fh:
            fh.write(scripts[-1])
            path = fh.name
        result = subprocess.run(["node", "--check", path],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestUploadAndAI(unittest.TestCase):
    def test_upload_pipeline(self):
        import io

        import numpy as np
        from fastapi.testclient import TestClient
        from PIL import Image

        from splat_agent.api import app

        rng = np.random.default_rng(2)
        files = []
        for i in range(4):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(
                0, 255, (500, 700, 3), dtype=np.uint8)).save(buf, "JPEG")
            files.append(("files", (f"p{i}.jpg", buf.getvalue(),
                                    "image/jpeg")))
        files.append(files[0])  # duplicate must be rejected
        client = TestClient(app)
        r = client.post("/upload/analyze", files=files,
                        data={"scene_type": "aerial"})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["kept"], 4)
        self.assertEqual(data["rejected"], 1)
        agents = [d["agent"] for d in data["decisions"]]
        self.assertIn("Planner", agents)
        self.assertIn("ai_summary", data)

    def test_ai_ask_fallback_or_ai(self):
        from fastapi.testclient import TestClient

        from splat_agent.api import app
        r = TestClient(app).post("/agent/ask", json={
            "question": "What do you do?",
            "context": {"name": "Taj Mahal", "buildings": 27,
                        "width_m": 843, "depth_m": 843,
                        "elevation_min_m": 145, "elevation_max_m": 177}})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["answer"])


class TestPhotoTo3D(unittest.TestCase):
    def test_upload_model(self):
        import base64
        import gzip
        import io

        import numpy as np
        from fastapi.testclient import TestClient
        from PIL import Image

        from splat_agent.api import app

        rng = np.random.default_rng(4)
        buf = io.BytesIO()
        Image.fromarray(rng.integers(
            0, 255, (600, 800, 3), dtype=np.uint8)).save(buf, "JPEG")
        client = TestClient(app)
        r = client.post("/upload/model", files=[
            ("files", ("front.jpg", buf.getvalue(), "image/jpeg"))])
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertGreater(data["points"], 10000)
        self.assertTrue(data["preview_url"].startswith(
            "data:image/jpeg;base64,"))
        ply = gzip.decompress(base64.b64decode(
            data["ply_gzip_b64"])).decode()
        self.assertIn("element vertex", ply)
