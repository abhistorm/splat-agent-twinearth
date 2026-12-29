"""Separate /home/ page per feature (29 Dec 2026)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from splat_agent.api import PAGES, app


class TestHomePages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_and_home(self):
        for path in ("/", "/home", "/home/"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            self.assertIn("main>#start,main>#allFeatures", r.text)

    def test_every_feature_page(self):
        for slug, (title, show, _focus, _hero) in PAGES.items():
            if slug == "home":
                continue
            for path in (f"/home/{slug}", f"/home/{slug}/"):
                r = self.client.get(path)
                self.assertEqual(r.status_code, 200, path)
                self.assertIn(f"<title>{title} · TwinEarth.ai</title>", r.text)
                for section in show:
                    self.assertIn(f"main>#{section}", r.text)

    def test_old_anchors_rewritten_to_pages(self):
        r = self.client.get("/home/features/")
        self.assertIn('href="/home/map/"', r.text)
        self.assertIn('href="/home/analysis/"', r.text)
        self.assertNotIn('href="#lowlightDemo"', r.text)
        self.assertNotIn('href="#mapSection"', r.text)

    def test_unknown_page_404_and_viewer_redirect(self):
        self.assertEqual(self.client.get("/home/nope/").status_code, 404)
        r = self.client.get("/home/viewer/", follow_redirects=False)
        self.assertEqual(r.status_code, 307)
        self.assertEqual(r.headers["location"], "/web/viewer.html")


if __name__ == "__main__":
    unittest.main()
