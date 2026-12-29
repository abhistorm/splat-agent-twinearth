# TwinEarth.ai — Agentic AI for the 3D Gaussian Splatting Pipeline

Technical assignment submission for **TwinEarth.ai** (Software Development
Intern/Staff — Agentic AI & intelligent geospatial applications).
Built by **TwinEarth.ai**.

**Live dashboard:** https://twinearth-ai.vercel.app ·
**API docs:** https://twinearth-ai.vercel.app/docs ·
**Mirror:** https://splatagent.onrender.com ·
**Demo video:** `results/twinearth_demo.mp4` (50 s, with voiceover) ·
**Colab (official repo on free T4):** `run_official_3dgs_colab.ipynb`

## What it does

A capture goes in; a team of agents decides everything before GPU money is
spent, and every decision is logged for audit:

| Agent | Decision it makes |
|---|---|
| **Planner** | Iterations, matcher, resolution, densification from dataset + VRAM |
| **SfM** | COLMAP vs GLOMAP, GPS/RTK prior strength, alignment, quality gates, exact commands, hloc fallback |
| **Cost / GPU router** | Runtime + USD quote per GPU, cheapest fitting GPU recommended |
| **QA** | Predicted PSNR before training; publish gate (PSNR/SSIM/LPIPS) after |
| **Geo** | Capture footprint (GeoJSON), area, OGC 3D Tiles 1.1 tileset |
| **Troubleshooter** | Diagnoses known COLMAP/CUDA/training failures and applies the fix; guarded optional LLM advisor for unknown ones |
| **Orchestrator** | Persistent job state, retry budgets, human escalation |

Products from the same capture: Gaussian Splatting scene, browser 3D viewer,
Cesium globe twin, **orthomosaic + DEM hillshade** (`results/orthomosaic.png`,
`results/dem_hillshade.png`), mesh/LOD export, semantic layers, temporal
change detection, share links with expiring signed tokens, 3D annotations,
multi-scene 3D Tiles merging and incremental twin updates (only
added/changed tiles re-stream).

## Results

### Official 3D Gaussian Splatting — Colab T4 (verified 12 Dec 2026)

Tanks & Temples truck scene, 30,000 iterations, ~59 minutes on a free
Tesla T4. All three metrics pass the TwinEarth.ai QA publish gate
(PSNR ≥ 24, SSIM ≥ 0.80, LPIPS ≤ 0.25).

| Metric | Result | Gate |
|---|---|---|
| **PSNR** | **25.50 dB** | ≥ 24 ✅ |
| **SSIM** | **0.885** | ≥ 0.80 ✅ |
| **LPIPS** | **0.142** | ≤ 0.25 ✅ |

![Truck scene rendered by the trained 3DGS model](results/truck_render.png)

*Model-rendered view of the truck scene. Machine-readable metrics:
`results/colab_truck_results.json`. Reproduce it with the
[Colab notebook](https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/run_official_3dgs_colab.ipynb).*

### CPU Gaussian Splatting proof-of-concept

Differentiable Gaussian Splatting implemented in PyTorch and trained
for real on CPU: **PSNR 15.88 → 38.72 dB**.

| Target | Render | Error map |
|---|---|---|
| ![Target](results/target.png) | ![Render](results/render.png) | ![Error map](results/error_map.png) |

![Loss curve](results/loss_curve.png)

### Real-world twin — TwinEarth example site (843 × 843 m)

Built by the agent from open data only: Esri satellite imagery,
AWS terrain DEM, OpenStreetMap buildings at real heights
(34 buildings, 106,534 points, elevation 519–561 m).

| 2D orthomosaic (satellite) | 3D model preview | DEM (grey-green) |
|---|---|---|
| ![Orthomosaic](results/realworld/orthomosaic_real.jpg) | ![3D preview](results/realworld/preview_3d_real.jpg) | ![DEM](results/realworld/dem_real.jpg) |

### Live-verified whole-world builds

| Place | Buildings | Points | Build time |
|---|---|---|---|
| Shibuya, Tokyo | 899 | 362,959 | ~32 s |
| Eiffel Tower, Paris | 161 | — | ~31 s |
| Taj Mahal, Agra | 27 | 75,689 | ~18 s |
| TwinEarth | 46 | — | ~8 s |
| Pilibhit (sparse area) | 0 | 102,400 | ~21 s |

**59 unit tests passing** · Live platform: https://twinearth-ai.vercel.app

## Honest execution status

The official repo (`graphdeco-inria/gaussian-splatting`, commit `54c035f`)
was cloned and executed on the author's machine, which has **no CUDA GPU**.
It stops at `ModuleNotFoundError: diff_gaussian_rasterization` because that
rasteriser is a CUDA extension (Compute Capability ≥ 7.0 required) — see
`logs/official_train_attempt_torch_cpu.log`. The complete official pipeline
was then run end-to-end on a Colab T4 GPU (Tanks & Temples truck scene,
30,000 iterations): **PSNR 25.50, SSIM 0.885, LPIPS 0.142** on held-out
views (`results/colab_truck_results.json`, model-rendered photo in
`results/truck_render.png`). This submission provides:

1. a **real CPU Gaussian-Splatting optimisation** (PyTorch, differentiable)
   improving PSNR **15.88 → 38.72 dB**, with target/render/error-map images
   and the loss curve in `results/`;
2. **tested agentic pipeline code** — 59 unit tests, all passing;
3. a **one-click Colab notebook** that runs the complete official pipeline
   (COLMAP → train → render → metrics) on a free T4 GPU;
4. a **live deployed platform** (Vercel, Render mirror) with dashboard,
   REST API, job store, decision logs, share links and annotations;
5. a **whole-world map agent**: click/search any place on Earth and it
   builds the real 2D orthomosaic, rainbow 3D DEM and 3D twin
   (terrain + OSM buildings at real heights) with downloads for every
   output — verified live from Taj Mahal to Shibuya (899 buildings);
6. an **Upload Agent** (photo QA: sharpness, exposure, duplicates, EXIF
   GPS → full Planner/SfM/Cost/QA plan), a **photo-to-3D agent**
   (front photo → orbitable 3D relief model + PLY download), and an
   **AI assistant** in the dashboard that answers with build context.

## Real-world 2D/3D twin (TwinEarth example site)

Not just a synthetic demo: `make_realworld.py` builds a twin of any real
place from open data — satellite orthomosaic (Esri World Imagery,
1.1 m/px), DEM (AWS Terrain Tiles, real metres), and a 3D PLY with terrain
draped in satellite colour plus OpenStreetMap buildings extruded to height.
The committed example is **TwinEarth example site** (23.2886, 77.2757): 843×843 m,
elevation 519–561 m, 34 buildings, 81,852 points in
`results/realworld/` — see it live at `/demo/realworld` and in the
interactive viewer. Any other place:

```bash
python make_realworld.py --lat 25.5350 --lon 84.8510 --name "TwinEarth"
```

VS Code setup (local run, F5 debugging, tasks): see `VSCODE.md`.

## Repository map

| Path | What it is |
|---|---|
| `TwinEarth_Assignment_Report.pdf` | 5-page report: official-repo setup & execution, CPU proof-of-concept results, agentic architecture, TwinEarth integration |
| `splat_agent/` | Agents + platform: orchestrator, planner, SfM, QA, troubleshooter, cost, geo, orthomosaic/DEM, sharing, API |
| `cli.py` | `plan` / `run --dry-run` / `diagnose <log>` commands |
| `cpu_splat_poc.py` | Differentiable Gaussian Splatting trained for real on CPU |
| `tests/` | 59 unit tests (`test_agent`, `test_platform`, `test_phase2`, `test_advanced`) |
| `web/viewer.html`, `web/cesium.html` | Three.js PLY viewer; Cesium globe twin viewer (no token needed) |
| `results/` | POC images, scene PLY/OBJ/LOD, orthomosaic, DEM, demo video |
| `deploy/` | Kubernetes GPU-worker manifest, PostGIS catalogue schema |
| `ROADMAP.md` | Assignment → product roadmap, phase by phase |

## Install & run (step by step)

**You need:** Python 3.10+ and Git. No GPU and no API key are needed for
the dashboard, agents, world-map twin builder, upload agent or tests.

**Pollinations AI (default LLM):** create a secret key at
`enter.pollinations.ai/keys` and set it only as a server environment
variable, for example in Vercel project settings:

```text
POLLINATIONS_API_KEY=your_secret_key
POLLINATIONS_MODEL=openai/gpt-5.4-nano   (optional)
```

Never commit the key or put it in browser code. Without it, TwinEarth.ai
tries the legacy free Pollinations endpoint and then its own rules, and
the chat page also accepts a visitor's own Pollinations key, which stays
in that browser and is sent only to Pollinations.
A GPU is only needed for the official 3DGS training itself — use the
free Colab notebook for that (below).

### 1. Get the code

```bash
git clone https://github.com/abhistorm/splat-agent-twinearth.git
cd splat-agent-twinearth
```

### 2. Create a virtual environment and install dependencies

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt httpx
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt httpx
```

This installs: `numpy`, `pillow`, `matplotlib`, `fastapi`, `uvicorn`,
`pydantic`, `reportlab`, `python-multipart` (plus `httpx` for tests).
PyTorch is **not** required for the platform; install it only if you
want to run `cpu_splat_poc.py` or the official repo locally.

**One-command setup instead:** on Windows run `.\run_local.ps1`, on
macOS/Linux run `./run_local.sh` — each creates `.venv`, installs
everything, runs the tests and starts the website.

### 3. Run the tests (59 tests)

```bash
python -m unittest discover -s tests -v
```

### 4. Start the website locally

```bash
uvicorn splat_agent.api:app --reload
```

Then open <http://127.0.0.1:8000> for the dashboard and
<http://127.0.0.1:8000/docs> for the API documentation. The live
deployed version is at https://twinearth-ai.vercel.app.

### 5. Use the CLI agents

```bash
python cli.py plan --images 240 --megapixels 12 --vram 16 --scene aerial
python cli.py run --dataset data/site1 --output out/site1 --dry-run
python cli.py diagnose logs/official_train_attempt.log
python make_realworld.py --lat 23.2886 --lon 77.2757 --name "TwinEarth example site"
```

### 6. VS Code

Open the folder in VS Code (`code .`); the repo ships `.vscode/`
settings, launch configs (F5: run website / run tests / CLI demo),
tasks and extension recommendations. Full guide: `VSCODE.md`.

### 7. Official 3DGS pipeline on a free GPU (Colab)

Open `run_official_3dgs_colab.ipynb` in Google Colab (or the one-click
link: https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/run_official_3dgs_colab.ipynb),
select a **T4 GPU** runtime, and Run All. It clones the official repo,
builds the CUDA extensions (including the verified CUDA 13 fix), runs
COLMAP, trains 30,000 iterations, renders and reports PSNR/SSIM/LPIPS.
Verified result from 12 Dec 2026: **PSNR 25.50, SSIM 0.885,
LPIPS 0.142**.

### Troubleshooting

- `ModuleNotFoundError: diff_gaussian_rasterization` locally means your
  machine has no CUDA GPU — that is expected; use the Colab notebook.
- Port 8000 busy: `uvicorn splat_agent.api:app --port 8001`.
- Windows PowerShell blocks venv activation:
  `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.

Create a job with RTK aerial capture (planner + SfM + cost + QA + geo in
one call):

```bash
curl -X POST localhost:8000/jobs -H 'Content-Type: application/json' -d '{
  "name": "TwinEarth example site", "scene_type": "aerial", "image_count": 240,
  "megapixels": 12, "lat": 23.2869, "lon": 77.2708,
  "gps_accuracy_m": 0.03, "has_rtk": true}'
```

Optional LLM troubleshooting for unknown failures: set `LLM_API_KEY`
(any OpenAI-compatible API), `LLM_BASE_URL`, `LLM_MODEL`. Without a key the
pipeline is fully deterministic. Share-link signing uses
`SPLATAGENT_SHARE_SECRET` (set it in production).

## Deployment

- **Vercel** (live): https://twinearth-ai.vercel.app (`api/index.py` serverless entry).
- **Render** (mirror): `render.yaml` blueprint, autoDeploy on push, health check `/health`.
- **Docker**: `docker build -t twinearth . && docker run -p 8000:8000 twinearth`
- **Colab**: official 3DGS pipeline on a free T4 — `run_official_3dgs_colab.ipynb`.
- **Scale-out design**: `deploy/k8s/twinearth.yaml` (GPU workers),
  `deploy/postgis.sql` (spatial catalogue), Prometheus `/metrics`.
