"""Agentic Chat + 12 sample 3D models (29 Dec 2026, Sir's direction)."""
import json
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from splat_agent import agent_chat
from splat_agent.api import app

ROOT = Path(__file__).resolve().parents[1]


class TestAgentChat(unittest.TestCase):
    def test_height_by_text(self):
        r = agent_chat.chat("What is the height of this building?")
        self.assertEqual(r["intent"], "building_height")
        self.assertGreater(r["data"]["height_m"], 0)
        r = agent_chat.chat("12 floors building height")
        self.assertAlmostEqual(r["data"]["height_m"], 37.2, places=1)

    def test_points_polygon_excel(self):
        r = agent_chat.chat(
            "Points (0,0) (40,0) (40,30) (0,30) to polygon height 10 excel")
        self.assertEqual(r["intent"], "points_polygon_3d")
        self.assertEqual(r["data"]["area_m2"], 1200.0)
        self.assertIn("area_m2,1200.00", r["data"]["csv"])

    def test_rain_chain_updates_parameters(self):
        r = agent_chat.chat("Rain 180 mm in Nepal slope 35 soil 70%")
        self.assertEqual(r["intent"], "rain_landslide_flood")
        self.assertGreater(r["data"]["soil_after_pct"],
                           r["data"]["soil_before_pct"])
        self.assertEqual(len(r["data"]["frames"]), 13)

    def test_import_opens_dialog(self):
        r = agent_chat.chat("import image and make 3d model")
        self.assertIn("open_import", r["actions"])

    def test_parameter_update_and_repair_approval(self):
        self.assertEqual(agent_chat.chat("photo too dark")["intent"],
                         "parameter_update")
        r = agent_chat.chat("output galat hai fix karo")
        self.assertFalse(r["data"]["applied"])
        self.assertTrue(agent_chat.chat("apply")["data"]["applied"])

    def test_models12_and_endpoints(self):
        client = TestClient(app)
        r = client.get("/agent/models12")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 12)
        page = client.get("/home/agent/")
        self.assertEqual(page.status_code, 200)
        for marker in ("id=agentChat", "id=models12Grid", "id=agViewer",
                       "Agentic AI Chat"):
            self.assertIn(marker, page.text)
        chat = client.post("/agent/chat",
                           json={"message": "building height"})
        self.assertEqual(chat.json()["intent"], "building_height")

    def test_12_glb_files_are_real_geometry(self):
        manifest = json.loads(
            (ROOT / "results/models12/manifest.json").read_text())
        self.assertEqual(manifest["count"], 12)
        for model in manifest["models"]:
            data = (ROOT / "results/models12"
                    / f"{model['slug']}.glb").read_bytes()
            magic, _ver, total = struct.unpack("<III", data[:12])
            self.assertEqual(magic, 0x46546C67)
            self.assertEqual(total, len(data))
            self.assertGreater(model["vertices"], 50)
            self.assertGreater(model["faces"], 50)


if __name__ == "__main__":
    unittest.main()
