import io
import unittest

import numpy as np
from PIL import Image

from splat_agent import photo3d


def _noisy_photo():
    rng = np.random.default_rng(3)
    arr = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    return buf.getvalue()


class Photo3DQualityTest(unittest.TestCase):
    def test_no_spikes_or_curtains(self):
        out = photo3d.photo_to_3d(_noisy_photo(), "noise")
        depth = out["depth"]
        self.assertLess(np.abs(np.diff(depth, axis=1)).max(), 0.08)
        self.assertLess(np.abs(np.diff(depth, axis=0)).max(), 0.08)
        zs = [float(line.split()[2]) for line in out["ply"].splitlines()
              if line and line[0] in "-0123456789"]
        self.assertLessEqual(max(zs), 13.0)
        # Borders taper to the base so the model never hangs in curtains.
        self.assertLess(float(np.percentile(zs, 2)), 1.0)

    def test_preview_is_dark_and_solid(self):
        out = photo3d.photo_to_3d(_noisy_photo(), "noise")
        img = Image.open(io.BytesIO(out["preview_jpeg"])).convert("RGB")
        corner = np.asarray(img)[5, 5].astype(int)
        self.assertLess(int(corner.sum()), 120)  # dark studio background


if __name__ == "__main__":
    unittest.main()
