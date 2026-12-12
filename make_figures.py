#!/usr/bin/env python3
"""Figures for the report: agent architecture diagram + POC loss curve."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path(__file__).parent
FIG = BASE / "results"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------- architecture
fig, ax = plt.subplots(figsize=(7.4, 3.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")

boxes = [
    (1, 26, 15, 12, "Capture\nimages / drone\nvideo frames", "#e8f0e8"),
    (19, 26, 15, 12, "Data Agent\nblur screen\nde-duplicate", "#e3ecf7"),
    (37, 26, 15, 12, "SfM Agent\nCOLMAP\nposes + sparse", "#e3ecf7"),
    (55, 26, 15, 12, "Planner Agent\nconfig from\ndata + VRAM", "#fdf0d8"),
    (73, 26, 15, 12, "Training Agent\n3DGS on GPU\nlive monitor", "#f7e3e3"),
    (73, 6, 15, 12, "QA Agent\nPSNR/SSIM/LPIPS\npublish gate", "#e8f0e8"),
    (55, 6, 15, 12, "Refinement\naccept / retrain\n/ escalate", "#fdf0d8"),
    (37, 6, 15, 12, "Publish\nPLY + 3D Tiles\nCRS metadata", "#e8f0e8"),
    (19, 6, 15, 12, "TwinEarth\nDigital Twin\nCesium / GIS", "#e3ecf7"),
    (1, 6, 15, 12, "Troubleshooter\nrules + LLM\nretry budget", "#f3e8f7"),
]
for x, y, w, h, label, colour in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                facecolor=colour, edgecolor="#445", lw=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.2)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=8, color="#334", lw=1.0))


for i in range(4):                       # top row, left to right
    x = boxes[i][0] + 15
    arrow(x + 0.4, 32, x + 2.6, 32)
arrow(80.5, 26, 80.5, 18.4)              # training -> QA
for i in range(5, 8):                    # bottom row, right to left
    x = boxes[i][0]
    arrow(x - 0.4, 12, x - 2.6, 12)
arrow(8.5, 18.4, 8.5, 25.6)              # troubleshooter feeds back up
ax.text(50, 41, "Orchestrator Agent — persistent job state, decision log, "
                "retry budget, human escalation",
        ha="center", fontsize=7, style="italic", color="#334")
plt.tight_layout(pad=0.2)
plt.savefig(FIG / "architecture.png", dpi=220, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------ loss curve
summary = json.loads((FIG / "poc_summary.json").read_text())
hist = summary["history"]
fig, ax1 = plt.subplots(figsize=(3.4, 2.3))
ax1.plot([h["step"] for h in hist], [h["psnr"] for h in hist],
         marker="o", ms=3, color="#1a6b3c")
ax1.set_xlabel("optimisation step", fontsize=8)
ax1.set_ylabel("PSNR (dB)", fontsize=8, color="#1a6b3c")
ax1.tick_params(labelsize=7)
ax2 = ax1.twinx()
ax2.plot([h["step"] for h in hist], [h["mse"] for h in hist],
         marker="s", ms=3, color="#8a3324")
ax2.set_ylabel("MSE", fontsize=8, color="#8a3324")
ax2.tick_params(labelsize=7)
ax1.grid(alpha=0.3)
plt.tight_layout(pad=0.4)
plt.savefig(FIG / "loss_curve.png", dpi=220, bbox_inches="tight")
print("figures written")
