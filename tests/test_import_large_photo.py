"""Regression 29 Dec 2026: agent Import uploaded the raw phone photo.

A large photo exceeds the hosting payload limit and returns plain text
"Request Entity Too Large" before the app runs; runImport JSON-parsed it
and showed: Import failed: Unexpected token 'R', "Request En"... is not
valid JSON. Every import path must shrink in the browser first and parse
responses safely, and the server must answer JSON errors.
"""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from PIL import Image

from splat_agent.api import app


def _jpeg(width=320, height=240):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (70, 130, 90)).save(buf, "JPEG")
    return buf.getvalue()


class TestImportLargePhoto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app, raise_server_exceptions=False)
        cls.agent_html = cls.client.get("/home/agent/").text

    def test_helpers_defined_before_agent_section(self):
        html = self.agent_html
        self.assertLess(html.index("window.shrinkPhotoForUpload"),
                        html.index("id=agentChat"))
        self.assertLess(html.index("window.fetchJsonSafe"),
                        html.index("id=agentChat"))
        self.assertIn("window.cleanUploadError", html)

    def test_agent_import_shrinks_and_parses_safely(self):
        html = self.agent_html
        self.assertIn("await window.shrinkPhotoForUpload(chosen[i],per",
                      html)
        self.assertIn("window.fetchJsonSafe(", html)
        self.assertNotIn("fd.append('files',list[i])", html)
        self.assertNotIn("r.json()", html)
        self.assertIn("resizing large", html)
        self.assertIn("cleanUploadError(e)", html)

    def test_no_raw_json_parse_anywhere_on_pages(self):
        for slug in ("home", "agent", "photo", "ai-models", "map"):
            html = self.client.get(f"/home/{slug}/").text
            self.assertNotIn(".json()", html, slug)

    def test_oversized_upload_gets_json_413(self):
        big = b"x" * 4_500_000
        r = self.client.post(
            "/upload/model",
            files={"files": ("big.jpg", big, "image/jpeg")})
        self.assertEqual(r.status_code, 413)
        self.assertIn("application/json", r.headers["content-type"])
        self.assertIn("too large", r.json()["detail"])

    def test_unreadable_photo_gets_json_422(self):
        r = self.client.post(
            "/upload/model",
            files={"files": ("x.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(r.status_code, 422)
        self.assertIn("detail", r.json())

    def test_normal_photo_model_still_works(self):
        r = self.client.post(
            "/upload/model",
            files={"files": ("photo.jpg", _jpeg(), "image/jpeg")})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertGreater(body["points"], 0)
        self.assertTrue(body["preview_url"].startswith("data:image/"))


if __name__ == "__main__":
    unittest.main()
