"""Chat me jo bolo wahi bane: free-form agentic 3D (29 Dec 2026)."""
import base64
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from splat_agent import agent_chat, freeform
from splat_agent.api import app


class TestFreeformChat(unittest.TestCase):
    def test_anything_described_builds_not_selected(self):
        cases = {
            "ek school banao": ["school"],
            "red car banao": ["car"],
            "hospital ka 3d model banao": ["hospital"],
            "bridge bana do": ["bridge"],
            "ek bada mandir banao jisme do ped aur ek car ho":
                ["temple", "tree", "car"],
            "make a helicopter": ["helicopter"],
            "village banao nadi aur pul ke saath":
                ["village", "river", "bridge"],
            "mera ghar banao swimming pool ke saath": ["house", "pool"],
            "build a castle on a mountain near a lake":
                ["castle", "mountain", "lake"],
            "ek robot banao": ["robot"],
            "train station banao": ["station"],
            "blue sofa banao": ["sofa"],
        }
        for msg, kinds in cases.items():
            r = agent_chat.chat(msg)
            self.assertEqual(r["intent"], "live_builder", msg)
            self.assertIn("run_live_builder", r["actions"], msg)
            spec = r["data"]["spec"]
            self.assertEqual(spec["type"], "scene", msg)
            self.assertEqual([o["kind"] for o in spec["objects"]], kinds, msg)
        r = agent_chat.chat("ek bada mandir banao jisme do ped aur ek car ho")
        objs = {o["kind"]: o for o in r["data"]["spec"]["objects"]}
        self.assertEqual(objs["tree"]["count"], 2)
        self.assertGreater(objs["temple"]["scale"], 1.0)
        r = agent_chat.chat("red car banao")
        self.assertEqual(r["data"]["spec"]["objects"][0]["color"], "c0392b")

    def test_scene_endpoint_builds_described_objects(self):
        client = TestClient(app)
        chat = client.post("/agent/chat", json={
            "message": "ek school banao ped aur car ke saath"}).json()
        spec = chat["data"]["spec"]
        r = client.post("/agent/build3d", json=spec)
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertEqual([o["kind"] for o in j["objects"]],
                         ["school", "tree", "car"])
        self.assertGreater(j["vertices"], 5000)
        glb = base64.b64decode(j["glb_b64"])
        self.assertEqual(struct.unpack("<I", glb[:4])[0], 0x46546C67)
        # Direct description and direct new kind also build.
        for body in ({"description": "red helicopter banao"},
                     {"type": "temple"}, {"type": "robot"}):
            r = client.post("/agent/build3d", json=body)
            self.assertEqual(r.status_code, 200, body)
            self.assertGreater(r.json()["vertices"], 500, body)

    def test_chat_edits_last_model(self):
        r = agent_chat.chat("ek school banao ped ke saath")
        hist = [{"intent": r["intent"], "data": r["data"]}]
        r = agent_chat.chat("aur do car add karo", history=hist)
        kinds = {o["kind"]: o["count"] for o in r["data"]["spec"]["objects"]}
        self.assertEqual(kinds["car"], 2)
        r = agent_chat.chat("ped hata do", history=hist)
        self.assertNotIn("tree",
                         [o["kind"] for o in r["data"]["spec"]["objects"]])
        r = agent_chat.chat("isko red kar do", history=hist)
        self.assertTrue(all(o["color"] == "c0392b"
                            for o in r["data"]["spec"]["objects"]))
        r = agent_chat.chat("ek aur variation banao", history=hist)
        self.assertIn("run_live_builder", r["actions"])

    def test_naming_a_thing_also_builds(self):
        for msg in ("castle on a mountain near a lake", "ek bada mandir",
                    "red helicopter"):
            r = agent_chat.chat(msg)
            self.assertIn("run_live_builder", r["actions"], msg)

    def test_other_tools_still_route(self):
        self.assertEqual(agent_chat.chat(
            "import image and make 3d model")["intent"], "import_photo")
        self.assertEqual(agent_chat.chat(
            "What is the height of this building?")["intent"],
            "building_height")
        r = agent_chat.chat("building banao and rain 180 mm in Nepal")
        self.assertEqual(r["intent"], "compound")
        self.assertIsNotNone(r["data"]["spec"])
        self.assertIn("run_live_builder", r["actions"])
        # Vague request asks in chat, never substitutes a selected model.
        r = agent_chat.chat("build 3d from my description")
        self.assertIn("needs_input", r["actions"])

    def test_every_vocabulary_kind_builds(self):
        for kind, _names in freeform.SYNONYMS:
            r = freeform.build_scene(
                {"objects": [{"kind": kind, "count": 1}], "seed": 7})
            self.assertGreater(r["vertices"], 300, kind)
            self.assertTrue(r["generated_live"], kind)


if __name__ == "__main__":
    unittest.main()
