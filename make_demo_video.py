#!/usr/bin/env python3
"""Short demo video (50s, 720p) with voiceover, rendered frame by frame."""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).parent
RES = BASE / "results"
W, H, FPS = 1280, 720, 24
DURATION = 50.6
BG = (13, 21, 18)
GREEN = (127, 214, 164)
WHITE = (230, 242, 234)
DIM = (150, 175, 160)

F = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
title_f = ImageFont.truetype(F.format("-Bold"), 72)
h_f = ImageFont.truetype(F.format("-Bold"), 44)
body_f = ImageFont.truetype(F.format(""), 30)
small_f = ImageFont.truetype(F.format(""), 24)
mono_f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 25)

poc = json.loads((RES / "poc_summary.json").read_text())
hist = poc["history"]
arch = Image.open(RES / "architecture.png").convert("RGB")
target = Image.open(RES / "target.png").convert("RGB")
render = Image.open(RES / "render.png").convert("RGB")
curve = Image.open(RES / "loss_curve.png").convert("RGB")


def canvas():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 8, W, H], fill=(26, 107, 60))
    return img, d


def centre(d, text, y, font, fill=WHITE):
    w = d.textlength(text, font=font)
    d.text(((W - w) / 2, y), text, font=font, fill=fill)


def fade(img, t, t0, t1):
    """Fade in/out alpha multiplier for a scene window."""
    a = min(1.0, max(0.0, (t - t0) / 0.6), max(0.0, (t1 - t) / 0.6))
    if a >= 1.0:
        return img
    black = Image.new("RGB", img.size, BG)
    return Image.blend(black, img, a)


def frame(t: float) -> Image.Image:
    if t < 6:                                            # title
        img, d = canvas()
        centre(d, "SplatAgent", 230, title_f, GREEN)
        centre(d, "Agentic AI for 3D Gaussian Splatting", 330, h_f)
        centre(d, "From drone photos to a living digital twin — autonomously",
               410, body_f, DIM)
        centre(d, "Abhinav Gupta · IIT Patna", 500, small_f, DIM)
        return fade(img, t, 0, 6)

    if t < 16:                                           # architecture
        img, d = canvas()
        centre(d, "A team of specialised agents", 40, h_f, GREEN)
        a = arch.resize((1120, int(1120 * arch.height / arch.width)))
        img.paste(a, ((W - a.width) // 2, 130))
        centre(d, "Data → COLMAP → Planner → Training → QA → Publish",
               600, body_f)
        centre(d, "Known failures are fixed automatically. Humans only on escalation.",
               650, small_f, DIM)
        return fade(img, t, 6, 16)

    if t < 30:                                           # training proof
        img, d = canvas()
        centre(d, "Optimisation core — trained for real on CPU", 36, h_f, GREEN)
        p = (t - 16) / 14.0
        step = int(p * 500)
        psnr = float(np.interp(step, [h["step"] for h in hist],
                               [h["psnr"] for h in hist]))
        blend = Image.blend(target, render, min(1.0, p * 1.15))
        big = blend.resize((440, 440), Image.NEAREST)
        img.paste(big, (90, 150))
        d.text((90, 610), "800 Gaussians · aerial tile", font=small_f, fill=DIM)
        c = curve.resize((560, int(560 * curve.height / curve.width)))
        img.paste(c, (620, 150))
        centre_x = 620 + 280
        txt = f"step {step}/500   PSNR {psnr:.2f} dB"
        d.text((centre_x - d.textlength(txt, font=h_f) / 2, 560),
               txt, font=h_f, fill=GREEN)
        d.text((620, 640), "15.88 dB → 38.72 dB, measured", font=body_f, fill=WHITE)
        return fade(img, t, 16, 30)

    if t < 42:                                           # platform
        img, d = canvas()
        centre(d, "A full platform around the pipeline", 40, h_f, GREEN)
        items = ["Dashboard + REST API        Cost quotes + GPU routing",
                 "Geospatial + 3D Tiles        Change detection",
                 "Semantic layers                Drone flight planner",
                 "Browser 3D viewer            Auto scene reports",
                 "Job store + decision log    Docker + Kubernetes"]
        shown = min(len(items), int((t - 30) / 2.2) + 1)
        for i, item in enumerate(items[:shown]):
            d.text((150, 170 + i * 82), "✓  " + item, font=body_f, fill=WHITE)
        return fade(img, t, 30, 42)

    img, d = canvas()                                    # finale
    centre(d, "29 / 29 tests passing", 190, title_f, GREEN)
    centre(d, "Open on GitHub", 320, h_f)
    centre(d, "github.com/abhistorm/splat-agent-twinearth", 400, mono_f)
    centre(d, "SplatAgent — digital twins, autonomously.", 500, body_f, DIM)
    return fade(img, t, 42, DURATION + 1)


def main():
    out = RES / "splatagent_demo.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(RES / "demo_voiceover.mp3"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         "-c:a", "aac", "-shortest", str(out)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(int(DURATION * FPS)):
        proc.stdin.write(np.asarray(frame(i / FPS), dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    print("written", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
