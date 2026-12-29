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
            self.assertIn("main>#agentChat,main>#start,main>#allFeatures", r.text)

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

    def test_ai_studio_every_model_runnable_on_page(self):
        r = self.client.get("/home/ai-models/")
        self.assertEqual(r.status_code, 200)
        for marker in ("id=aiStudio", "id=studioFile", "id=studioViewer",
                       "Run All Live Models", "runStudio('depth')",
                       "runStudio('multicue')", "runStudio('routes')",
                       "runStudio('bg')", "runStudio('dino')",
                       "runStudio('llm')", "Depth Anything V2",
                       "Grounding DINO", "BiRefNet", "COLMAP"):
            self.assertIn(marker, r.text)

    def test_10_models_show_photo_converted_and_3d(self):
        # Regression: Run All 10 Models gave text votes only, no photo,
        # no converted image, no 3D. Models page was table only.
        for path in ("/home/ai-models/", "/home/models/"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            for marker in ("Converted outputs from your photo (8 of 8)",
                           "1. RGB Converted Image",
                           "2. NIR Proxy (simulated)",
                           "3. RGB+NIR Fusion",
                           "4. Texture / Edge Map",
                           "5. Point Cloud Preview",
                           "6. Retinex Reflectance",
                           "7. Retinex Illumination",
                           "8. NDVI Vegetation Mask", "routes3d",
                           "Generating 3D model from your photo",
                           "All 10 models completed (10 of 10)",
                           "id=studioFile", "id=studioViewer"):
                self.assertIn(marker, r.text, path)
        r = self.client.get("/home/models/")
        self.assertIn("main>#aiModels,main>#lowlight", r.text)


    def test_no_script_code_leaks_as_visible_text(self):
        # Regression 29 Dec 2026: render_page inserted its script at the
        # FIRST "</body>", which sits inside the agent JS session-report
        # string, so the rest of that JS rendered as visible page text
        # on home and every focus page. Visible text = text outside
        # <script>/<style>; it must contain no code markers, any page.
        from html.parser import HTMLParser

        class Visible(HTMLParser):
            def __init__(self):
                super().__init__()
                self.skip = 0
                self.parts = []

            def handle_starttag(self, tag, attrs):
                if tag in ("script", "style"):
                    self.skip += 1

            def handle_endtag(self, tag):
                if tag in ("script", "style") and self.skip:
                    self.skip -= 1

            def handle_data(self, data):
                if not self.skip:
                    self.parts.append(data)

        markers = ("document.getElementById", "document.createElement",
                   "var drop=", "runImport", "addEventListener",
                   "URL.createObjectURL", "function(")
        for slug in PAGES:
            r = self.client.get(f"/home/{slug}/")
            self.assertEqual(r.status_code, 200, slug)
            parser = Visible()
            parser.feed(r.text)
            visible = " ".join(parser.parts)
            for marker in markers:
                self.assertNotIn(marker, visible, f"{slug}: {marker}")
            # Page scripts sit at the real end of body, not mid-JS.
            self.assertTrue(r.text.rstrip().endswith("</html>"), slug)


if __name__ == "__main__":
    unittest.main()


class TestMapTenModelsVisual(unittest.TestCase):
    """Regression 29 Dec 2026: on /home/map/ the 10 models showed text
    percentages only. Card CSS was .paper-only (invisible on the dark map
    page), the 8 converted outputs rendered into the hidden low-light
    section, and the input was a fake green canvas, not the place."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.map_html = cls.client.get("/home/map/").text

    def test_map_page_has_visual_output_containers(self):
        for marker in ("id=mapConverted", "id=mapModelResult",
                       "Run 10 Models on Selected Place",
                       "real satellite image"):
            self.assertIn(marker, self.map_html)

    def test_model_card_css_is_global_not_paper_only(self):
        # Global rules (no .paper prefix) so cards/bars show on dark pages.
        for marker in (".modelgrid{display:grid",
                       ".modelcard{background:linear-gradient",
                       ".modelcard img.modelout",
                       ".track{height:.55rem", ".fill{height:100%",
                       ".vote{display:flex", ".decision{background:linear"):
            self.assertIn(marker, self.map_html)

    def test_map_run_uses_real_satellite_and_per_model_visuals(self):
        for marker in ("World_Imagery/MapServer/tile/",
                       "llModelVisual", "modelout",
                       "Satellite input used by all 10 models",
                       "Converted outputs from current input (8 of 8)",
                       "mapConverted"):
            self.assertIn(marker, self.map_html)
        # The fake estimate canvas is now only an honest offline fallback.
        self.assertIn("satellite tiles unavailable on this network",
                      self.map_html)

    def test_satellite_endpoint_serves_centred_jpeg(self):
        from unittest.mock import patch
        from PIL import Image
        import splat_agent.api as api
        fake = Image.new("RGB", (768, 768), (40, 90, 50))
        with patch.object(api.realworld, "fetch_satellite",
                          return_value=(fake, {})):
            r = self.client.get(
                "/map/satellite?lat=23.2599&lon=77.4126&zoom=17")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/jpeg")
        self.assertTrue(r.content.startswith(b"\xff\xd8"))
        self.assertIn("Esri", r.headers["x-twinearth-source"])
        bad = self.client.get("/map/satellite?lat=999&lon=0")
        self.assertEqual(bad.status_code, 422)
