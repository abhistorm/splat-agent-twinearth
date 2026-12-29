"""Regression 29 Dec 2026: cake could not be created in Agentic AI chat,
and at 70 percent confidence it stopped with no model.

Root cause: unknown named things fell through chat routing to a general
answer with confidence 70 and no build action. Now cake and broad world
categories have detailed builders, any unknown thing builds through the
universal fallback, and confidence never blocks completion.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splat_agent import agent_chat, freeform


def _built_vertices(prompt):
    reply = agent_chat.chat(prompt)
    spec = (reply.get("data") or {}).get("spec")
    assert spec, (prompt, reply["intent"], reply["answer"][:160])
    assert "run_live_builder" in reply["actions"], prompt
    if spec.get("type") != "scene":
        return reply, None
    return reply, freeform.build_scene(spec)["vertices"]


class TestEverydayWorld(unittest.TestCase):
    def test_cake_by_name_and_by_command(self):
        for prompt in ("cake", "chocolate birthday cake banao",
                       "strawberry cake", "janamdin cake banao"):
            reply, verts = _built_vertices(prompt)
            self.assertGreater(verts, 5000, prompt)
            self.assertEqual(reply["confidence"], 95, prompt)

    def test_broad_categories_build(self):
        for prompt in ("pizza banao", "laptop", "guitar banao", "bicycle",
                       "elephant", "sofa", "rocket", "cat", "umbrella",
                       "tractor", "snowman", "microscope"):
            _reply, verts = _built_vertices(prompt)
            self.assertGreater(verts, 1000, prompt)

    def test_every_known_kind_builds(self):
        for kind, _names in freeform.SYNONYMS:
            built = freeform.build_scene({
                "type": "scene", "label": kind,
                "objects": [{"kind": kind, "label": kind, "count": 1,
                             "color": None, "scale": 1.0}]})
            self.assertGreater(built["vertices"], 200, kind)

    def test_unknown_thing_builds_at_70_and_completes(self):
        reply, verts = _built_vertices("zorblax quantum harmonizer")
        self.assertEqual(reply["confidence"], 70)
        self.assertTrue(reply["data"]["completed"])
        self.assertGreater(verts, 3000)
        self.assertIn("pura bana diya", reply["answer"])

    def test_mixed_known_and_unknown_scene(self):
        reply, verts = _built_vertices("school and a zorblax")
        self.assertEqual(reply["confidence"], 70)
        self.assertGreater(verts, 10000)

    def test_multi_object_food_scene(self):
        _reply, verts = _built_vertices("table par cake aur pizza")
        self.assertGreater(verts, 8000)

    def test_greeting_does_not_build(self):
        reply = agent_chat.chat("hello")
        self.assertNotIn("run_live_builder", reply["actions"])


if __name__ == "__main__":
    unittest.main()
