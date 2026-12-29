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
        # Nothing pre-made: without user input it asks, never invents.
        r = agent_chat.chat("What is the height of this building?")
        self.assertEqual(r["intent"], "building_height")
        self.assertIn("needs_input", r["actions"])
        self.assertNotIn("height_m", r["data"])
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
        self.assertIn("needs_input", r["actions"])
        r = agent_chat.chat("output shifted 2.4 m east, fix karo")
        self.assertFalse(r["data"]["applied"])
        hist = [{"intent": r["intent"], "data": r["data"]}]
        self.assertTrue(agent_chat.chat("apply", history=hist)
                        ["data"]["applied"])

    def test_models12_and_endpoints(self):
        client = TestClient(app)
        r = client.get("/agent/models12")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 12)
        page = client.get("/home/agent/")
        self.assertEqual(page.status_code, 200)
        for marker in ("id=agentChat", "id=liveBuilder", "id=lbGrid",
                       "data-lbtype=building", "data-lbtype=field",
                       "id=agViewer", "Agentic AI Chat",
                       "nothing pre-made",
                       "Chat Me Jo Bolo Wahi Banega"):
            self.assertIn(marker, page.text)
        # Dimensions are never asked from the user.
        for banned in ("id=lbWidth", "id=lbDepth", "id=lbHeight",
                       "id=lbFloors", "Width (m)", "Floors (optional)"):
            self.assertNotIn(banned, page.text)
        chat = client.post("/agent/chat",
                           json={"message": "building height"})
        self.assertEqual(chat.json()["intent"], "building_height")
        self.assertIn("needs_input", chat.json()["actions"])

    def test_advanced_builder_one_tap_no_dimensions_asked(self):
        client = TestClient(app)
        # No type at all is refused; type alone builds advanced model.
        r = client.post("/agent/build3d", json={})
        self.assertEqual(r.status_code, 422)
        for kind in ("building", "house", "field", "street", "tree",
                     "plant", "terrain", "chair"):
            r = client.post("/agent/build3d",
                            json={"type": kind, "seed": 11})
            self.assertEqual(r.status_code, 200, kind)
            j = r.json()
            self.assertEqual(j["detail_level"], "advanced", kind)
            self.assertGreater(j["vertices"], 600, kind)
            self.assertIn("chosen by TwinEarth.ai",
                          j["dimensions_source"], kind)
        # A size stated voluntarily is still respected.
        r = client.post("/agent/build3d", json={"type": "field"})
        self.assertGreater(r.json()["vertices"], 20000)
        r = client.post("/agent/build3d", json={
            "type": "building", "width": 20, "depth": 15,
            "height": 30, "floors": 10})
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertTrue(j["generated_live"])
        self.assertFalse(j["pre_made"])
        self.assertEqual(j["input"]["width_m"], 20)
        self.assertGreater(j["vertices"], 50)
        import base64
        glb = base64.b64decode(j["glb_b64"])
        self.assertEqual(struct.unpack("<I", glb[:4])[0], 0x46546C67)
        # Different user dimensions give a different model.
        r2 = client.post("/agent/build3d", json={
            "type": "tree", "width": 6, "depth": 6, "height": 9})
        self.assertNotEqual(r2.json()["glb_b64"], j["glb_b64"])
        chat = agent_chat.chat(
            "build building width 20 depth 15 height 30 floors 10")
        self.assertIn("run_live_builder", chat["actions"])
        self.assertEqual(chat["data"]["spec"]["height"], 30.0)
        # No description yet: chat asks what to build, selected models
        # are never substituted for the user's words.
        chat = agent_chat.chat("build 3d from my description")
        self.assertIn("needs_input", chat["actions"])
        # One line, no dimensions: builds immediately, never asks.
        for msg, kind in (("building banao", "building"),
                          ("Make a field crop 3D", "field"),
                          ("ghar banao", "house")):
            chat = agent_chat.chat(msg)
            self.assertIn("run_live_builder", chat["actions"], msg)
            self.assertNotIn("needs_input", chat["actions"], msg)
            self.assertEqual(chat["data"]["spec"]["type"], kind, msg)

    def test_no_pre_made_defaults_anywhere(self):
        for msg in ("points to polygon excel", "rain flood risk",
                    "compare rain scenarios", "drone survey plan",
                    "check capture quality", "earthwork volume",
                    "vegetation health"):
            r = agent_chat.chat(msg)
            self.assertIn("needs_input", r["actions"], msg)
            self.assertFalse(r["data"]["pre_made"], msg)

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


class TestAgentAdvanced(unittest.TestCase):
    def test_compare_drone_capture_earthwork_ndvi(self):
        r = agent_chat.chat("Compare rain 100 mm vs 250 mm in Nepal")
        self.assertEqual(r["intent"], "compare_scenarios")
        self.assertGreater(r["data"]["delta_b_minus_a"]["flood_risk_pct"], 0)
        r = agent_chat.chat("Drone plan for 5 hectares at 80 m")
        self.assertEqual(r["intent"], "drone_plan")
        self.assertGreater(r["data"]["total_images"], 50)
        r = agent_chat.chat("Check capture quality: 180 photos, overlap 80%, daylight, GPS yes")
        self.assertEqual(r["data"]["verdict"], "READY")
        r = agent_chat.chat("Earthwork 1000 m2 depth 1.5 m")
        self.assertEqual(r["data"]["bank_volume_m3"], 1500.0)
        r = agent_chat.chat("NDVI 0.35 crop health")
        self.assertEqual(r["data"]["health_class"], "STRESSED")

    def test_compound_memory_verifier_trace(self):
        r = agent_chat.chat(
            "Height of 12 floors building and rain 180 mm in Nepal flood risk")
        self.assertEqual(r["intent"], "compound")
        self.assertEqual(len(r["data"]["parts"]), 2)
        self.assertTrue(r["verifier"]["passed"])
        self.assertIn("tool", r["trace"])
        hist = [{"intent": "rain_landslide_flood",
                 "data": agent_chat.chat("Rain 100 mm in Nepal")["data"]}]
        self.assertEqual(agent_chat.chat("double karo", history=hist)
                         ["data"]["rain_mm"], 200.0)
        self.assertEqual(agent_chat.chat("ab 250 mm karo", history=hist)
                         ["data"]["rain_mm"], 250.0)
        hp = [{"intent": "parameter_update",
               "data": agent_chat.chat("photo too dark")["data"]}]
        self.assertEqual(agent_chat.chat("apply", history=hp)["intent"],
                         "parameter_applied")
        client = TestClient(app)
        page = client.get("/home/agent/")
        for marker in ("id=agMic", "id=agReport", "Advanced:"):
            self.assertIn(marker, page.text)
        # Dimensions are never asked from the user.
        for banned in ("id=lbWidth", "id=lbDepth", "id=lbHeight",
                       "id=lbFloors", "Width (m)", "Floors (optional)"):
            self.assertNotIn(banned, page.text)
        r = client.post("/agent/chat", json={
            "message": "double karo", "history": hist})
        self.assertEqual(r.json()["data"]["rain_mm"], 200.0)


class AgentUiIndexOfRegressionTest(unittest.TestCase):
    def test_acts_declared_before_first_indexof(self):
        from splat_agent.agent_ui import AGENT_SECTION
        show = AGENT_SECTION.index("function showOut(r)")
        decl = AGENT_SECTION.index("var acts=Array.isArray", show)
        first_use = AGENT_SECTION.index("acts.indexOf", show)
        self.assertLess(decl, first_use)
