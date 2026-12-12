# SplatAgent — Agentic AI for the 3D Gaussian Splatting Pipeline

Technical assignment submission for **TwinEarth.ai** (Software Development
Intern/Staff — Agentic AI & intelligent geospatial applications).
Author: Abhinav Gupta, M.Tech Data Science & AI, IIT Patna.

## What is in this repository

| Path | What it is |
|---|---|
| `Abhinav_Gupta_TwinEarth_Assignment.pdf` | 5-page report: official-repo setup & execution, CPU proof-of-concept results, agentic architecture, TwinEarth integration |
| `splat_agent/` | Working agentic orchestration code (orchestrator, planner, QA gates, auto-troubleshooter, optional LLM advisor) |
| `cli.py` | `plan` / `run --dry-run` / `diagnose <log>` commands |
| `cpu_splat_poc.py` | Differentiable Gaussian Splatting trained for real on CPU (PyTorch), with measured PSNR |
| `tests/test_agent.py` | 19 unit tests — all passing |
| `run_official_3dgs_colab.ipynb` | One-click notebook that runs the **official** repo end-to-end on a free Colab T4 GPU |
| `logs/` | Real execution logs from this machine (including the exact CUDA blocker) |
| `results/` | POC target / render / error map + `poc_summary.json` |

## Honest execution status

The official repo (`graphdeco-inria/gaussian-splatting`, commit `54c035f`)
was cloned and executed on the author's machine, which has **no CUDA GPU**.
It stops at `ModuleNotFoundError: diff_gaussian_rasterization` because that
rasteriser is a CUDA extension (Compute Capability ≥ 7.0 required) — see
`logs/official_train_attempt_torch_cpu.log`. No training metrics are claimed
for the official repo. Instead this submission provides (a) a real CPU
Gaussian-Splatting optimisation with measured results, (b) tested agentic
pipeline code, and (c) a Colab notebook that reproduces the full official
pipeline on a free T4 in ~15 minutes.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install numpy matplotlib pillow reportlab
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m unittest discover -s tests -v      # 11 tests
.venv/bin/python cli.py plan --images 240 --megapixels 12 --vram 16 --scene aerial
.venv/bin/python cli.py run --dataset data/site1 --output out/site1 --dry-run
.venv/bin/python cli.py diagnose logs/official_train_attempt.log
.venv/bin/python cpu_splat_poc.py                       # CPU splatting POC
```

Optional LLM troubleshooting for unknown failures: set `LLM_API_KEY`
(any OpenAI-compatible API), `LLM_BASE_URL`, `LLM_MODEL`. Without a key the
pipeline is fully deterministic.

## Platform (Phase 1)

This is growing from an assignment into a product — see `ROADMAP.md`.

```bash
pip install -r requirements.txt
uvicorn splat_agent.api:app --reload   # dashboard at /, API docs at /docs
```

- **Dashboard + REST API** — create jobs, planner config, cost quote,
  geo footprint + 3D Tiles attached automatically
- **Job store** — SQLite persistence of state, metrics, decision log
- **Geospatial module** — CRS footprint, OGC 3D Tiles tileset,
  area/volume measurement, temporal change detection
- **Cost agent** — GPU time/price quote + cheapest-fit GPU routing
- **3D viewer** — `web/viewer.html` (Three.js) renders PLY point clouds;
  demo asset at `results/scene.ply`
- **Docker + CI** — `docker build -t splatagent .` ; GitHub Actions runs tests
