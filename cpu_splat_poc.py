#!/usr/bin/env python3
"""CPU proof-of-concept: differentiable 2D Gaussian Splatting in PyTorch.

The official 3DGS rasteriser is a CUDA extension, so full 3D training
needs a GPU.  This script proves the core optimisation loop of the
method -- anisotropic Gaussians with position, covariance, colour and
opacity, alpha-composited and trained by gradient descent against a
target image -- running for real on CPU.  The target is a synthetic
aerial tile (fields, river, roads, buildings) to mirror TwinEarth's
geospatial use case.  Outputs land in results/ with measured PSNR.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

torch.manual_seed(7)
torch.set_num_threads(4)
H = W = 112
N = 800            # number of Gaussians
STEPS = 500
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def make_aerial_tile() -> np.ndarray:
    img = Image.new("RGB", (W, H), (86, 140, 70))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 62, 58], fill=(120, 170, 80))      # crop field
    d.rectangle([66, 0, 128, 44], fill=(190, 170, 90))    # dry field
    d.rectangle([0, 88, 70, 128], fill=(70, 120, 60))     # forest
    d.line([(0, 70), (45, 62), (90, 78), (128, 66)], fill=(60, 110, 190), width=9)   # river
    d.line([(64, 0), (64, 128)], fill=(90, 90, 90), width=5)                        # road
    d.line([(0, 100), (128, 100)], fill=(100, 100, 100), width=4)                   # road
    for x, y in [(78, 52), (92, 58), (84, 70), (104, 52), (96, 84), (112, 78)]:
        d.rectangle([x, y, x + 9, y + 7], fill=(205, 205, 215), outline=(120, 120, 130))
    d.ellipse([18, 14, 44, 38], fill=(150, 190, 90))      # orchard
    return np.asarray(img, dtype=np.float32) / 255.0


_ys, _xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                          torch.arange(W, dtype=torch.float32), indexing="ij")
PIXELS = torch.stack([_xs, _ys], dim=-1)                         # H x W x 2


def render(xy, log_scale, rot, colour, opacity):
    """Alpha-composite anisotropic 2D Gaussians, chunked to bound memory.

    Front-to-back compositing with running transmittance T, exactly the
    blending model of 3DGS (without the 3D projection step).
    """
    img = torch.zeros(H, W, 3)
    transmittance = torch.ones(H, W)
    colours = torch.sigmoid(colour)
    for s in range(0, N, 100):
        e = min(s + 100, N)
        diff = PIXELS.unsqueeze(0) - xy[s:e].view(-1, 1, 1, 2)
        cos = torch.cos(rot[s:e]).view(-1, 1, 1)
        sin = torch.sin(rot[s:e]).view(-1, 1, 1)
        local_x = cos * diff[..., 0] + sin * diff[..., 1]
        local_y = -sin * diff[..., 0] + cos * diff[..., 1]
        scale = torch.exp(log_scale[s:e])
        exponent = -0.5 * ((local_x / scale[:, 0].view(-1, 1, 1)) ** 2
                           + (local_y / scale[:, 1].view(-1, 1, 1)) ** 2)
        alpha = (torch.sigmoid(opacity[s:e]).view(-1, 1, 1)
                 * torch.exp(exponent)).clamp(max=0.99)
        # transmittance within this chunk, then fold into the running total
        inner = torch.cumprod(
            torch.cat([torch.ones(1, H, W), 1 - alpha[:-1]], dim=0), dim=0)
        weights = alpha * inner * transmittance.unsqueeze(0)
        img = img + torch.einsum("nhw,nc->hwc", weights, colours[s:e])
        transmittance = transmittance * torch.prod(1 - alpha, dim=0)
    return img + transmittance.unsqueeze(-1) * torch.tensor([0.35, 0.55, 0.30])


def main() -> None:
    target_np = make_aerial_tile()
    target = torch.from_numpy(target_np)
    Image.fromarray((target_np * 255).astype(np.uint8)).save(OUT / "target.png")

    xy = torch.nn.Parameter(torch.rand(N, 2) * torch.tensor([W - 1.0, H - 1.0]))
    log_scale = torch.nn.Parameter(torch.full((N, 2), math.log(3.0))
                                   + 0.3 * torch.randn(N, 2))
    rot = torch.nn.Parameter(torch.rand(N) * math.pi)
    colour = torch.nn.Parameter(torch.randn(N, 3))
    opacity = torch.nn.Parameter(torch.full((N,), -1.0))
    opt = torch.optim.Adam([
        {"params": [xy], "lr": 0.6}, {"params": [log_scale], "lr": 0.03},
        {"params": [rot], "lr": 0.02}, {"params": [colour], "lr": 0.05},
        {"params": [opacity], "lr": 0.05}])

    history, start = [], time.time()
    for step in range(STEPS + 1):
        opt.zero_grad()
        img = render(xy, log_scale, rot, colour, opacity)
        loss = torch.mean((img - target) ** 2)
        if step % 50 == 0 or step == STEPS:
            psnr = -10 * math.log10(max(loss.item(), 1e-12))
            history.append({"step": step, "mse": loss.item(), "psnr": psnr})
            print(f"step {step:4d}  MSE {loss.item():.5f}  PSNR {psnr:.2f} dB")
        if step == STEPS:
            break
        loss.backward()
        opt.step()
        with torch.no_grad():
            xy.clamp_(0, W - 1)
            log_scale.clamp_(math.log(0.6), math.log(18.0))

    final = render(xy, log_scale, rot, colour, opacity).detach().numpy()
    Image.fromarray((np.clip(final, 0, 1) * 255).astype(np.uint8)).save(
        OUT / "render.png")
    err = np.abs(final - target_np).mean(axis=2)
    err_img = (np.clip(err / max(err.max(), 1e-6), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(err_img).save(OUT / "error_map.png")

    summary = {"gaussians": N, "steps": STEPS, "image": f"{W}x{H}",
               "device": "cpu", "torch": torch.__version__,
               "initial_psnr": history[0]["psnr"],
               "final_psnr": history[-1]["psnr"],
               "final_mse": history[-1]["mse"],
               "wall_time_s": round(time.time() - start, 1),
               "history": history}
    (OUT / "poc_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"},
                     indent=2))


if __name__ == "__main__":
    main()
