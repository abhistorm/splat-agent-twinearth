"""SplatAgent platform API + dashboard.

Run:  uvicorn splat_agent.api:app --reload
Docs: http://localhost:8000/docs   Dashboard: http://localhost:8000/
Live: https://splatagent.onrender.com
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse,
                               PlainTextResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import (ai_agent, cost, flightplan, geo, planner, predict,
               photo3d, qa, realworld, sfm, sharing, troubleshooter,
               upload_agent)
from .store import JobStore

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent.parent
SHARE_SECRET = os.environ.get("SPLATAGENT_SHARE_SECRET", "dev-only-change-me")

app = FastAPI(title="SplatAgent", version=VERSION,
              description="Agentic AI orchestration for 3D Gaussian Splatting "
                          "and geospatial digital twins")
store = JobStore(os.environ.get("SPLATAGENT_DB", "splatagent.db"))
# Generated twins: /tmp on serverless (only writable path), results/ locally.
GENERATED = Path(os.environ.get(
    "SPLATAGENT_GENERATED",
    "/tmp/splatagent-generated" if os.environ.get("VERCEL")
    else str(ROOT / "results" / "generated")))


class JobIn(BaseModel):
    name: str
    scene_type: str = "outdoor"
    image_count: int = Field(default=150, ge=1)
    megapixels: float = Field(default=8.0, gt=0)
    vram_gb: float = Field(default=16.0, gt=0)
    lat: float | None = None
    lon: float | None = None
    gps_accuracy_m: float | None = None
    has_rtk: bool = False


class DiagnoseIn(BaseModel):
    log: str


class SfmIn(BaseModel):
    image_count: int = Field(ge=1)
    scene_type: str = "aerial"
    gps_accuracy_m: float | None = None
    has_rtk: bool = False
    overlap: float = 0.75


class AnnotationIn(BaseModel):
    x: float
    y: float
    z: float
    label: str
    category: str = "note"
    author: str = "agent"


@app.get("/health")
def health():
    return {"status": "ok", "service": "splatagent", "version": VERSION}


@app.post("/jobs")
def create_job(job: JobIn):
    """Create a job: planner + SfM + cost + quality + geo, all attached.

    Every agent decision is written to the job's decision log so the run is
    auditable — the same provenance a production twin platform must keep.
    """
    record = store.create(job.name, job.scene_type)
    config = planner.plan_config(job.image_count, job.megapixels,
                                 job.vram_gb, job.scene_type)
    sfm_plan = sfm.plan_sfm(job.image_count, job.scene_type,
                            gps_accuracy_m=job.gps_accuracy_m,
                            has_rtk=job.has_rtk)
    quote = cost.estimate(job.image_count, job.megapixels,
                          config["iterations"], job.scene_type)
    quality = predict.predict_psnr(job.image_count, job.megapixels,
                                   blurry_fraction=0.1)
    metrics = {"quote": quote, "sfm": sfm_plan, "predicted_quality": quality,
               "annotations": []}
    decisions = [
        {"agent": "planner", "decision": config["rationale"]},
        {"agent": "sfm", "decision":
            f"{sfm_plan['engine']}/{sfm_plan['matcher']} — {sfm_plan['reason']}"},
        {"agent": "cost", "decision":
            f"recommended {quote['recommended']['gpu']} "
            f"(${quote['recommended']['usd']})"},
        {"agent": "qa", "decision":
            f"predicted PSNR {quality.get('predicted_psnr', quality)} "
            f"before training"},
    ]
    if job.lat is not None and job.lon is not None:
        ring = geo.footprint_polygon(job.lat, job.lon, radius_m=250)
        metrics["footprint"] = {"type": "Polygon", "coordinates": [ring]}
        metrics["footprint_area_m2"] = round(geo.polygon_area_m2(ring), 1)
        metrics["tileset"] = geo.tileset_json(job.lat, job.lon, 60, 250)
        decisions.append({"agent": "geo", "decision":
                          "footprint + OGC 3D Tiles tileset attached "
                          f"({metrics['footprint_area_m2']} m2)"})
    return store.update(record["id"], config=config, metrics=metrics,
                        decisions=decisions, stage="planned")


@app.get("/jobs")
def list_jobs():
    return store.list()


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.post("/jobs/{job_id}/share")
def share_job(job_id: str):
    """Mint an expiring, signed share link for a job's twin."""
    if store.get(job_id) is None:
        raise HTTPException(404, "job not found")
    token = sharing.make_share_token(job_id, SHARE_SECRET)
    return {"share_path": f"/share/{token}", "expires_in_days": 30}


@app.get("/share/{token}")
def open_share(token: str):
    job_id = sharing.verify_share_token(token, SHARE_SECRET)
    if job_id is None:
        raise HTTPException(403, "invalid or expired share link")
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {"name": job["name"], "scene_type": job["scene_type"],
            "stage": job["stage"], "config": job["config"],
            "annotations": job["metrics"].get("annotations", [])}


@app.post("/jobs/{job_id}/annotations")
def add_annotation(job_id: str, body: AnnotationIn):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    try:
        annotation = sharing.make_annotation(
            body.x, body.y, body.z, body.label, body.category, body.author)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    metrics = job["metrics"]
    metrics.setdefault("annotations", []).append(annotation)
    store.update(job_id, metrics=metrics)
    return annotation


@app.get("/jobs/{job_id}/annotations")
def list_annotations(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job["metrics"].get("annotations", [])


@app.post("/plan")
def plan(job: JobIn):
    return planner.plan_config(job.image_count, job.megapixels,
                               job.vram_gb, job.scene_type)


@app.post("/sfm/plan")
def sfm_plan(body: SfmIn):
    """GPS/RTK-aware SfM engine selection (COLMAP vs GLOMAP, priors, gates)."""
    return sfm.plan_sfm(body.image_count, body.scene_type,
                        gps_accuracy_m=body.gps_accuracy_m,
                        has_rtk=body.has_rtk, overlap=body.overlap)


@app.post("/quote")
def quote(job: JobIn):
    cfg = planner.plan_config(job.image_count, job.megapixels,
                              job.vram_gb, job.scene_type)
    return cost.estimate(job.image_count, job.megapixels,
                         cfg["iterations"], job.scene_type)


@app.post("/diagnose")
def diagnose(body: DiagnoseIn):
    fix = troubleshooter.diagnose(body.log)
    if fix is None:
        return {"problem": "unknown", "action": "escalate to human"}
    return fix.__dict__


@app.post("/tiles/merge")
def merge_tiles(tilesets: list[dict]):
    """Merge per-scene tilesets into one city-scale 3D Tiles tileset."""
    try:
        return geo.merge_tilesets(tilesets)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, f"invalid tilesets: {exc}") from exc


@app.post("/tiles/diff")
def diff_tiles(body: dict):
    """Incremental twin update: which tiles actually need re-streaming."""
    old = geo.tile_manifest(body.get("old", {}))
    new = geo.tile_manifest(body.get("new", {}))
    return geo.incremental_update(old, new)


@app.get("/demo/products")
def demo_products():
    """Orthomosaic + DEM derived from the demo scene point cloud."""
    summary_path = ROOT / "results" / "products_summary.json"
    summary = (json.loads(summary_path.read_text())
               if summary_path.exists() else {})
    return {**summary,
            "orthomosaic_url": "/results/orthomosaic.png",
            "dem_url": "/results/dem_hillshade.png",
            "scene_url": "/results/scene.ply",
            "video_url": "/results/splatagent_demo.mp4"}


@app.get("/demo/realworld")
def demo_realworld():
    """Real-world 2D/3D twin of IISER Bhopal from open geospatial data."""
    summary_path = ROOT / "results" / "realworld" / "realworld_summary.json"
    summary = (json.loads(summary_path.read_text())
               if summary_path.exists() else {})
    base = "/results/realworld"
    return {**summary,
            "orthomosaic_url": f"{base}/orthomosaic_real.png",
            "dem_url": f"{base}/dem_real.png",
            "preview_3d_url": f"{base}/preview_3d_real.png",
            "scene_3d_url": f"{base}/scene_real.ply",
            "viewer_url": "/web/viewer.html?file=/results/realworld/scene_real.ply"}


class RealWorldIn(BaseModel):
    """A place selected on the dashboard map."""
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    name: str = "Selected place"
    zoom: int = Field(default=17, ge=15, le=19)


_GENERATED_FILES = {"orthomosaic_real.png", "dem_real.png",
                    "preview_3d_real.png", "scene_real.ply",
                    "orthomosaic_real.jpg", "dem_real.jpg",
                    "preview_3d_real.jpg", "realworld_summary.json"}


def _data_url(path: Path) -> str:
    """Image as a data URL — reliable on serverless, where each request
    may land on a different instance with an empty /tmp."""
    return ("data:image/jpeg;base64,"
            + base64.b64encode(path.read_bytes()).decode())


@app.post("/realworld/build")
def build_realworld(body: RealWorldIn):
    """Agent builds a real 2D/3D twin for any map-selected place.

    Fetches real satellite imagery, terrain DEM and OSM buildings for the
    selected coordinates and returns the finished products. Cached per
    place+zoom, so re-selecting the same spot is instant.
    """
    slug_base = re.sub(r"[^a-z0-9]+", "-", body.name.lower()).strip("-")
    digest = hashlib.sha1(
        f"{body.lat:.5f},{body.lon:.5f},{body.zoom}".encode()
    ).hexdigest()[:8]
    slug = f"{slug_base or 'place'}-{digest}"
    out_dir = GENERATED / slug
    summary_path = out_dir / "realworld_summary.json"
    cached = summary_path.exists()
    if not cached:
        try:
            summary = realworld.build_realworld_twin(
                body.lat, body.lon, body.name, out_dir, zoom=body.zoom,
                buildings_timeout=12, buildings_attempts=1)
        except Exception as exc:  # upstream tile/terrain service issue
            raise HTTPException(
                502, f"Could not fetch real data for this place: {exc}"
            ) from exc
    else:
        summary = json.loads(summary_path.read_text())
    base = f"/realworld/files/{slug}"
    ply_cache = out_dir / "scene_real.ply.gz.b64"
    if ply_cache.exists():
        ply_gzip_b64 = ply_cache.read_text()
    else:
        ply_gzip_b64 = base64.b64encode(gzip.compress(
            (out_dir / "scene_real.ply").read_bytes(), compresslevel=1)
        ).decode()
        ply_cache.write_text(ply_gzip_b64)
    return {**summary, "slug": slug, "cached": cached,
            "orthomosaic_url": _data_url(out_dir / "orthomosaic_real.jpg"),
            "dem_url": _data_url(out_dir / "dem_real.jpg"),
            "preview_3d_url": _data_url(out_dir / "preview_3d_real.jpg"),
            "scene_3d_url": f"{base}/scene_real.ply",
            "ply_gzip_b64": ply_gzip_b64,
            "viewer_url": ("/web/viewer.html?lat=" + str(body.lat)
                           + "&lon=" + str(body.lon)
                           + "&zoom=" + str(body.zoom)
                           + "&name=" + body.name.replace(" ", "%20"))}


@app.get("/realworld/files/{slug}/{filename}")
def generated_file(slug: str, filename: str):
    if filename not in _GENERATED_FILES or not re.fullmatch(
            r"[a-z0-9-]+", slug):
        raise HTTPException(404, "not found")
    path = GENERATED / slug / filename
    if not path.is_file():
        raise HTTPException(404, "not found — build this place first")
    return FileResponse(path)


class AskIn(BaseModel):
    question: str
    context: dict | None = None


@app.post("/agent/ask")
def agent_ask(body: AskIn):
    """AI Agent: explain decisions / answer about the pipeline."""
    return ai_agent.ask_ai(body.question, body.context)


@app.post("/upload/analyze")
async def upload_analyze(files: list[UploadFile] = File(...),
                         scene_type: str = Form("aerial")):
    """Upload Agent: data-prep + QA + full pipeline plan for photos."""
    if not files:
        raise HTTPException(422, "upload at least one photo")
    if len(files) > 200:
        raise HTTPException(422, "maximum 200 photos per upload")
    payload = []
    for upload in files:
        data = await upload.read()
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(422, f"{upload.filename} is over 25 MB")
        payload.append((upload.filename or "photo", data))
    result = upload_agent.analyze_uploads(payload, scene_type)
    result["ai_summary"] = ai_agent.ask_ai(
        "Summarise this upload analysis for the user in 3 short lines "
        "and say the next step.",
        {"kept": result["kept"], "rejected": result["rejected"],
         "centre": result["centre"],
         "decisions": result["decisions"]})["answer"]
    return result

@app.post("/upload/model")
async def upload_model(files: list[UploadFile] = File(...)):
    """Photo-to-3D Agent: build a 3D relief model from an uploaded photo.

    Uses the first readable photo (front view works best). Returns a
    preview image, the PLY model (gzipped) for the interactive viewer
    and download, plus an AI summary.
    """
    for upload in files:
        data = await upload.read()
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(422, f"{upload.filename} is over 25 MB")
        try:
            result = photo3d.photo_to_3d(data, upload.filename or "photo")
        except Exception:
            continue
        ply_gzip_b64 = base64.b64encode(gzip.compress(
            result["ply"].encode(), compresslevel=1)).decode()
        return {
            "name": result["name"], "points": result["points"],
            "width": result["width"], "height": result["height"],
            "model_type": result["model_type"],
            "preview_url": "data:image/jpeg;base64," + base64.b64encode(
                result["preview_jpeg"]).decode(),
            "ply_gzip_b64": ply_gzip_b64,
            "ai_summary": ai_agent.ask_ai(
                "In 2 short lines, tell the user their 3D relief model "
                "from the uploaded photo is ready, and that a true "
                "360-degree model needs photos from all sides run "
                "through the GPU pipeline.",
                {"points": result["points"]})["answer"],
        }
    raise HTTPException(422, "no readable photo in the upload")


@app.get("/qa/thresholds")
def thresholds():
    return qa.THRESHOLDS


class FlightIn(BaseModel):
    lat: float
    lon: float
    width_m: float = 500
    height_m: float = 500
    altitude_m: float = 60


@app.post("/flightplan")
def make_flightplan(body: FlightIn):
    return flightplan.survey_plan(body.lat, body.lon, body.width_m,
                                  body.height_m, body.altitude_m)


@app.post("/predict")
def predict_quality(job: JobIn):
    return predict.predict_psnr(job.image_count, job.megapixels,
                                blurry_fraction=0.1)


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    jobs = store.list()
    lines = [f"splatagent_jobs_total {len(jobs)}"]
    for stage in sorted({j["stage"] for j in jobs}):
        count = sum(1 for j in jobs if j["stage"] == stage)
        lines.append(f'splatagent_jobs{{stage="{stage}"}} {count}')
    return "\n".join(lines) + "\n"


DASHBOARD = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>SplatAgent — Agentic Digital Twin Pipeline</title>
<meta name="description" content="Agentic AI for 3D Gaussian Splatting and digital twins: whole-world 2D/3D twin builder, upload agent, photo-to-3D and AI assistant. Official 3DGS on Colab T4: PSNR 25.50, SSIM 0.885.">
<meta property="og:title" content="SplatAgent — Agentic Digital Twin Pipeline">
<meta property="og:description" content="Select any place on Earth, the agent builds its 2D orthomosaic, DEM and 3D twin.">
<meta property="og:image" content="https://splatagent.vercel.app/results/realworld/preview_3d_real.jpg">
<link rel="stylesheet" href="/web/vendor/leaflet.css">
<script src="/web/vendor/leaflet.js"></script>
<script src="/web/vendor/jszip.min.js"></script>
<style>
:root{--bg:#0b120e;--card:#12211a;--line:#24513a;--ink:#e6f2ea;--mut:#9fc4ae;--acc:#35c26e}
*{box-sizing:border-box}body{font-family:system-ui;margin:0;background:var(--bg);color:var(--ink)}
header{padding:2rem 1.2rem 1rem;max-width:1080px;margin:auto}
h1{color:#7fd6a4;margin:.2rem 0;font-size:clamp(1.6rem,4vw,2.4rem)}
.sub{color:var(--mut);max-width:760px;line-height:1.5}
main{max-width:1080px;margin:auto;padding:0 1.2rem 2.5rem;display:grid;gap:1rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:1rem}
.card{background:var(--card);border:1px solid var(--line);padding:1rem;border-radius:.8rem}
.card h3{margin:.1rem 0 .5rem;color:#a9e6c3}.card p{color:var(--mut);font-size:.92rem;line-height:1.45}
input,select,button,textarea{padding:.55rem;margin:.2rem;max-width:100%;border-radius:.45rem;border:1px solid var(--line);
background:#0e1a13;color:var(--ink)}button{background:#1a6b3c;color:#fff;cursor:pointer;border:0}
button:hover{background:#22854c}
.dl{display:inline-block;margin-top:.5rem;background:#1a6b3c;color:#fff;
padding:.5rem .9rem;border-radius:.45rem;text-decoration:none;font-weight:600}
.dl:hover{background:#22854c}pre{background:#0e1a13;padding:1rem;overflow:auto;white-space:pre-wrap;word-break:break-word;border-radius:.6rem;
font-size:.82rem;max-height:420px}a{color:#7fd6a4}.job{border-top:1px solid var(--line);padding:.6rem 0}
img{width:100%;border-radius:.6rem;border:1px solid var(--line)}
#map{height:min(430px,60vh);border-radius:.7rem;border:1px solid var(--line);z-index:0}
#twinResult{display:none}#twinResult .grid{margin-top:1rem}
.spin{display:inline-block;width:1rem;height:1rem;border:3px solid var(--line);
border-top-color:var(--acc);border-radius:50%;animation:sp 1s linear infinite;
vertical-align:-3px}@keyframes sp{to{transform:rotate(360deg)}}label{font-size:.85rem;color:var(--mut)}
</style></head><body>
<header><div style="color:var(--acc);font-weight:700;letter-spacing:.12em">SPLATAGENT</div>
<h1>Agentic AI for 3D Gaussian Splatting &amp; Digital Twins</h1>
<p class=sub>One capture in — Planner, SfM, Cost, QA and Geo agents decide the
reconstruction config, GPS/RTK strategy, GPU quote, predicted quality and
OGC 3D Tiles footprint, with every decision logged. Built by Abhinav Gupta,
M.Tech Data Science &amp; AI, IIT Patna, for the TwinEarth.ai assignment.</p>
<p><a href="/docs">API docs</a> · <a href="/web/viewer.html">3D viewer</a> ·
<a href="/web/cesium.html">Cesium twin viewer</a> ·
<a href="https://github.com/abhistorm/splat-agent-twinearth">GitHub</a> ·
<a href="/results/splatagent_demo.mp4">Demo video</a> · <a href="/results/splatagent_demo.mp4" download>⬇ Download video</a></p></header>
<main>
<section class=card><h3>🗺️ Whole-world map — select any place, the agent builds its 2D/3D twin</h3>
<p>This map covers the <b>whole Earth</b> — zoom out and <b>click</b> any
country or city, or search for a place by name. Then press
<b>Build Twin</b> and the agent fetches real satellite imagery, real terrain
(DEM) and real buildings to build that place's 2D orthomosaic + 3D model.</p>
<div style="display:flex;flex-wrap:wrap;gap:.3rem;align-items:center">
<input id=placeSearch placeholder="Search a place — e.g. IIT Patna, Taj Mahal…" size=34>
<button onclick=searchPlace()>Search</button>
<label>Area <select id=areaZoom>
<option value=16>Large (~1.7 km)</option>
<option value=17 selected>Medium (~850 m)</option>
<option value=18>Small (~420 m, more detail)</option>
<option value=19>Tiny (~210 m, building level)</option></select></label>
<button id=buildBtn onclick=buildTwin() style="font-weight:700">🤖 Agent: Build 2D/3D Twin</button>
</div>
<p id=selected>📍 Selected: <b>IISER Bhopal</b> (23.2886, 77.2757) — click the map to change it</p>
<div style="display:flex;flex-wrap:wrap;gap:.3rem;margin:.4rem 0">
<span style="color:var(--mut);font-size:.9rem">Try:</span>
<button onclick="preset(27.1751,78.0421,'Taj Mahal')">🇮🇳 Taj Mahal</button>
<button onclick="preset(48.8584,2.2945,'Eiffel Tower')">🇫🇷 Eiffel Tower</button>
<button onclick="preset(40.6892,-74.0445,'Statue of Liberty')">🇺🇸 Statue of Liberty</button>
<button onclick="preset(25.1972,55.2744,'Burj Khalifa')">🇦🇪 Burj Khalifa</button>
<button onclick="preset(-33.8568,151.2153,'Sydney Opera House')">🇦🇺 Sydney</button>
<button onclick="preset(35.6595,139.7005,'Shibuya Tokyo')">🇯🇵 Tokyo</button>
</div>
<div id=map></div>
<p id=twinStatus></p>
<div id=twinResult>
<h3 id=twinTitle></h3><p id=twinMeta></p>
<button id=dlZip onclick=downloadZip() style="font-weight:700">⬇ Download everything (.zip)</button>
<a class=dl id=dlSummary download>⬇ Download summary (.json)</a>
<div class=grid>
<div class=card><h3>2D Orthomosaic (satellite)</h3><img id=twinOrtho alt="Satellite orthomosaic">
<br><a class=dl id=dlOrtho download>⬇ Download 2D image</a></div>
<div class=card><h3>3D Model</h3><img id=twin3d alt="3D model preview">
<p><a id=twinViewer href="#" target=_blank>▶ Open interactive 3D (drag to orbit)</a></p>
<a class=dl id=dlPly download>⬇ Download 3D model (.ply)</a>
<a class=dl id=dlPreview download>⬇ Download 3D image</a></div>
<div class=card><h3>DEM (elevation)</h3><img id=twinDem alt="DEM 3D elevation model">
<br><a class=dl id=dlDem download>⬇ Download DEM</a></div>
</div></div></section>
<section class=card><h3>📤 Upload your photos — the agent runs the pipeline</h3>
<p>Upload drone or phone photos of any place (even a single small building).
The <b>Upload Agent</b> checks every frame (sharpness, exposure, EXIF GPS,
duplicates), then Planner, SfM, Cost and QA agents decide the full
reconstruction plan with a GPU quote and predicted quality.</p>
<input type=file id=uploadFiles accept="image/*" multiple>
<select id=uploadScene><option>aerial</option><option>outdoor</option>
<option>indoor</option></select>
<button id=uploadBtn onclick=uploadPhotos() style="font-weight:700">🤖 Run agent pipeline</button>
<button id=modelBtn onclick=makeModel() style="font-weight:700">🧊 Make 3D model from photo</button>
<div id=modelResult></div>
<div id=uploadResult></div></section>
<section class=card><h3>🧠 AI Agent — ask anything</h3>
<p>Ask about the pipeline, a build, your upload, or how to capture better
photos. The AI answers using the latest build/upload context.</p>
<div id=chatLog style="max-height:300px;overflow:auto"></div>
<input id=chatInput placeholder="e.g. How do I capture photos for a good 3D model?" size=44>
<button onclick=askAI()>Ask AI</button></section>
<section class=card><h3>Create a reconstruction job</h3>
<input id=name value="IISER Bhopal campus" size=24>
<select id=scene><option>aerial</option><option>outdoor</option><option>indoor</option></select>
<label>images <input id=images type=number value=240 style="width:6rem"></label>
<label>MP <input id=mp type=number value=12 style="width:5rem"></label>
<label>lat <input id=lat type=number step=any value=23.2869 style="width:8rem"></label>
<label>lon <input id=lon type=number step=any value=77.2708 style="width:8rem"></label>
<label>GPS m <input id=gps type=number step=any value=0.03 style="width:6rem"></label>
<label><input id=rtk type=checkbox checked> RTK</label>
<button onclick=create()>Run agents</button>
<div id=jobs></div><div id=out><p>Agent output will appear here.</p></div></section>
<section class=grid>
<div class=card><h3>Example: Real-world 2D orthomosaic — IISER Bhopal</h3><img src="/results/realworld/orthomosaic_real.png" alt="IISER Bhopal satellite orthomosaic">
<p>Real satellite imagery (Esri World Imagery, 1.1 m/px) stitched over 843×843 m. Sources in /demo/realworld.</p>
<a class=dl href="/results/realworld/orthomosaic_real.png" download>⬇ Download</a></div>
<div class=card><h3>Example: Real-world 3D model — IISER Bhopal</h3><img src="/results/realworld/preview_3d_real.png" alt="IISER Bhopal 3D terrain">
<p>Real terrain (519–561 m elevation) draped with satellite imagery + 34 OSM buildings extruded in the PLY. <a href="/web/viewer.html?file=/results/realworld/scene_real.ply">Open interactive 3D</a></p>
<a class=dl href="/results/realworld/scene_real.ply" download>⬇ Download 3D model (.ply)</a></div>
<div class=card><h3>DEM — 3D elevation model</h3><img src="/results/realworld/dem_real.png" alt="DEM 3D elevation model">
<p>Digital elevation model from AWS Terrain Tiles — flood, volume and change-detection ready.</p>
<a class=dl href="/results/realworld/dem_real.png" download>⬇ Download</a></div>
<div class=card><h3>What the agents do</h3><p>Planner picks iterations/matcher ·
SfM agent chooses COLMAP vs GLOMAP and GPS-prior strength · Cost agent routes
to the cheapest fitting GPU · QA predicts PSNR before training · Geo agent
attaches footprint + 3D Tiles · Troubleshooter auto-fixes known failures.</p></div>
</section>
<section class=card><h3>🩺 Troubleshooter — diagnose a failed run</h3>
<p>This is a helper tool, not an error: if a COLMAP / training run ever
fails, paste its log here and the agent tells you the cause and the fix.</p>
<textarea id=log rows=3 style="width:96%" placeholder="Paste a COLMAP / training log here… (example: ModuleNotFoundError: No module named 'diff_gaussian_rasterization')"></textarea>
<br><button onclick=diagnose()>Diagnose</button>
<div id=diagResult></div></section>
<p style='color:var(--mut);font-size:.85rem'>SplatAgent v1.0 · Built by Abhinav Gupta, M.Tech Data Science &amp; AI, IIT Patna · <a href="https://github.com/abhistorm/splat-agent-twinearth">GitHub</a> · Data: Esri World Imagery, AWS Terrain Tiles, © OpenStreetMap contributors</p></main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let sel={lat:23.2886,lon:77.2757,name:'IISER Bhopal'};
let lastBuild=null, plyText='';
let map=null, marker=null, box=null;
try{
 const street=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {attribution:'© OpenStreetMap contributors',maxZoom:19});
 const satellite=L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {attribution:'Esri, Maxar, Earthstar Geographics',maxZoom:19});
 map=L.map('map',{layers:[satellite],worldCopyJump:true,minZoom:2}).setView([24,60],3);
 L.control.layers({'Satellite':satellite,'Map':street}).addTo(map);
 marker=L.marker([sel.lat,sel.lon]).addTo(map);
 map.on('click',async e=>{
  select(e.latlng.lat,e.latlng.lng,'Selected place');
  try{const r=await fetch('https://nominatim.openstreetmap.org/reverse?format=json&lat='+
    e.latlng.lat+'&lon='+e.latlng.lng);
   const j=await r.json();
   if(j.name||j.display_name)select(e.latlng.lat,e.latlng.lng,
    (j.name||j.display_name.split(',')[0]));}catch(_){}});
}catch(err){
 $('map').innerHTML='<p style="padding:1rem">⚠️ Map could not load on this network — search a place by name above, or tap a Try button; the agent still works.</p>';
}
function drawBox(){
 if(!map)return;
 const z=+$('areaZoom').value, half=3*256/2*Math.pow(2,17-z); // px at z17 scale
 const dLat=half*1.1/111320, dLon=half*1.1/(111320*Math.cos(sel.lat*Math.PI/180));
 if(box)box.remove();
 box=L.rectangle([[sel.lat-dLat,sel.lon-dLon],[sel.lat+dLat,sel.lon+dLon]],
  {color:'#35c26e',weight:2,fillOpacity:.08}).addTo(map);}
function select(lat,lon,name){
 sel={lat,lon,name:name||'Selected place'};
 if(marker)marker.setLatLng([lat,lon]); drawBox();
 $('selected').innerHTML='📍 Selected: <b>'+esc(sel.name)+'</b> ('+
  lat.toFixed(5)+', '+lon.toFixed(5)+')';
 $('name').value=sel.name; $('lat').value=lat.toFixed(5); $('lon').value=lon.toFixed(5);}
$('areaZoom').onchange=drawBox; drawBox();
async function searchPlace(){
 const q=$('placeSearch').value.trim(); if(!q)return;
 $('twinStatus').textContent='🔎 Searching…';
 try{const r=await fetch('https://nominatim.openstreetmap.org/search?format=json&limit=1&q='+
   encodeURIComponent(q));
  const j=await r.json();
  if(!j.length){$('twinStatus').textContent='❌ Place not found — try another name.';return;}
  const lat=+j[0].lat,lon=+j[0].lon;
  if(map)map.setView([lat,lon],15); select(lat,lon,j[0].display_name.split(',')[0]);
  $('twinStatus').textContent='✅ Found it! Now press Build Twin.';
 }catch(_){$('twinStatus').textContent='❌ Search failed — click the map to select a place.';}}
$('placeSearch').addEventListener('keydown',e=>{if(e.key==='Enter')searchPlace();});
function preset(lat,lon,name){if(map)map.setView([lat,lon],15);select(lat,lon,name);buildTwin();}
async function downloadZip(){
 if(!lastBuild)return;
 const btn=$('dlZip'); btn.disabled=true; btn.textContent='⏳ Preparing ZIP…';
 try{
  const zip=new JSZip(); const slug=lastBuild.slug||'twin';
  const add=async(name,dataUrl)=>{
    zip.file(name,await (await fetch(dataUrl)).blob());};
  await add(slug+'-orthomosaic.jpg',lastBuild.orthomosaic_url);
  await add(slug+'-3d-preview.jpg',lastBuild.preview_3d_url);
  await add(slug+'-dem.jpg',lastBuild.dem_url);
  zip.file(slug+'-3d-model.ply',plyText);
  zip.file(slug+'-summary.json',JSON.stringify(lastBuild,(k,v)=>
    k.endsWith('_url')||k==='ply_gzip_b64'?undefined:v,2));
  const blob=await zip.generateAsync({type:'blob'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob); a.download=slug+'-twin.zip'; a.click();
 }finally{btn.disabled=false;
  btn.textContent='⬇ Download everything (.zip)';}}
async function buildTwin(){
 const btn=$('buildBtn'); btn.disabled=true;
 $('twinStatus').innerHTML='<span class=spin></span> 🤖 Agent is working — '+
  'fetching satellite imagery, terrain and buildings… (10–40 seconds)';
 $('twinResult').style.display='none';
 try{
  const ctrl=new AbortController(); const timer=setTimeout(()=>ctrl.abort(),55000);
  const r=await fetch('/realworld/build',{method:'POST',signal:ctrl.signal,
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({lat:sel.lat,lon:sel.lon,name:sel.name,
    zoom:+$('areaZoom').value})});
  clearTimeout(timer);
  const j=await r.json();
  if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
  $('twinTitle').textContent='✅ '+j.name+' — 2D/3D twin ready!';
  $('twinMeta').textContent=j.width_m+'×'+j.depth_m+' m area · elevation '+
   j.elevation_min_m+'–'+j.elevation_max_m+' m · '+j.buildings+
   ' buildings · '+j.points.toLocaleString()+' points · satellite '+
   j.ground_resolution_m+' m/pixel'+(j.cached?' · (cached, instant)':'');
  $('twinOrtho').src=j.orthomosaic_url; $('twin3d').src=j.preview_3d_url;
  $('twinDem').src=j.dem_url; $('twinViewer').href=j.viewer_url;
  lastBuild=j; lastContext={name:j.name,buildings:j.buildings,width_m:j.width_m,depth_m:j.depth_m,elevation_min_m:j.elevation_min_m,elevation_max_m:j.elevation_max_m,points:j.points};
  const slug=j.slug||'twin';
  const setDl=(id,href,name)=>{const a=$(id);a.href=href;a.download=name;};
  setDl('dlOrtho',j.orthomosaic_url,slug+'-orthomosaic.jpg');
  setDl('dlPreview',j.preview_3d_url,slug+'-3d-preview.jpg');
  setDl('dlDem',j.dem_url,slug+'-dem.jpg');
  setDl('dlSummary','data:application/json;charset=utf-8,'+
    encodeURIComponent(JSON.stringify(j,(k,v)=>
      k.endsWith('_url')||k==='ply_gzip_b64'?undefined:v,2)),
    slug+'-summary.json');
  // PLY: decompress once, offer as a downloadable blob.
  const bytes=Uint8Array.from(atob(j.ply_gzip_b64),c=>c.charCodeAt(0));
  plyText=await new Response(new Blob([bytes]).stream()
    .pipeThrough(new DecompressionStream('gzip'))).text();
  setDl('dlPly',URL.createObjectURL(
    new Blob([plyText],{type:'model/ply'})),slug+'-3d-model.ply');
  $('twinResult').style.display='block';
  $('twinStatus').textContent='🎉 Done! The 2D image, 3D model and DEM are below.';
  $('twinResult').scrollIntoView({behavior:'smooth'});
 }catch(err){
  $('twinStatus').textContent=err.name==='AbortError'
   ?'❌ That took too long — press Build once more; the second run is served from cache.'
   :'❌ Build failed: '+err.message+' — please try again.';
 }finally{btn.disabled=false;}}
let lastContext=null;
async function uploadPhotos(){
 const input=$('uploadFiles');
 if(!input.files.length){$('uploadResult').innerHTML='<p>ℹ️ Choose photos first.</p>';return;}
 const btn=$('uploadBtn'); btn.disabled=true;
 $('uploadResult').innerHTML='<p><span class=spin></span> 🤖 Upload Agent is inspecting '+input.files.length+' photos…</p>';
 try{
  const form=new FormData();
  for(const f of input.files)form.append('files',f);
  form.append('scene_type',$('uploadScene').value);
  const r=await fetch('/upload/analyze',{method:'POST',body:form});
  const j=await r.json();
  if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
  lastContext={kept:j.kept,rejected:j.rejected,centre:j.centre};
  let html='<p>✅ <b>'+j.kept+' photos kept, '+j.rejected+' rejected.</b></p>';
  if(j.centre){window._centre={lat:j.centre.lat,lon:j.centre.lon,name:'Uploaded capture'};
   html+='<p>📍 Capture centre (EXIF GPS): '+j.centre.lat+', '+j.centre.lon+
   ' <button onclick="preset(window._centre.lat,window._centre.lon,window._centre.name)">Build twin of this place</button></p>';}
  else html+='<p>📍 No GPS in photo EXIF — pick the place on the map above to build its twin.</p>';
  html+='<p>🧠 '+esc(j.ai_summary)+'</p>';
  html+=j.decisions.map(d=>'<div class=job><b>'+esc(d.agent)+' Agent:</b> '+esc(d.decision)+'</div>').join('');
  html+='<p><b>Next step:</b> '+esc(j.next_step)+'</p>';
  html+='<a class=dl download="upload-agent-report.json" href="data:application/json;charset=utf-8,'+
   encodeURIComponent(JSON.stringify(j,null,2))+'">⬇ Download agent report (.json)</a>';
  $('uploadResult').innerHTML=html;
 }catch(err){
  $('uploadResult').innerHTML='<p>❌ Upload failed: '+esc(err.message)+'</p>';
 }finally{btn.disabled=false;}}
async function makeModel(){
 const input=$('uploadFiles');
 if(!input.files.length){$('modelResult').innerHTML='<p>ℹ️ Choose a photo first (front view works best).</p>';return;}
 const btn=$('modelBtn'); btn.disabled=true;
 $('modelResult').innerHTML='<p><span class=spin></span> 🧊 Agent is building the 3D model from your photo…</p>';
 try{
  const form=new FormData();
  for(const f of input.files)form.append('files',f);
  const r=await fetch('/upload/model',{method:'POST',body:form});
  const j=await r.json();
  if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
  const bytes=Uint8Array.from(atob(j.ply_gzip_b64),c=>c.charCodeAt(0));
  const ply=await new Response(new Blob([bytes]).stream()
    .pipeThrough(new DecompressionStream('gzip'))).text();
  try{localStorage.setItem('uploadedPly',ply);}catch(_){}
  const blobUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  $('modelResult').innerHTML='<p>✅ <b>3D model ready!</b> '+j.points.toLocaleString()+
   ' points · '+esc(j.model_type)+'</p><p>🧠 '+esc(j.ai_summary)+'</p>'+
   '<img src="'+j.preview_url+'" alt="3D model preview">'+
   '<br><a class=dl href="/web/viewer.html?uploaded=1" target=_blank>▶ Open interactive 3D (drag to orbit)</a> '+
   '<a class=dl download="photo-3d-model.ply" href="'+blobUrl+'">⬇ Download 3D model (.ply)</a>';
 }catch(err){
  $('modelResult').innerHTML='<p>❌ Model failed: '+esc(err.message)+'</p>';
 }finally{btn.disabled=false;}}
async function askAI(){
 const q=$('chatInput').value.trim(); if(!q)return;
 $('chatInput').value='';
 $('chatLog').innerHTML+='<div class=job><b>You:</b> '+esc(q)+'</div>';
 $('chatLog').innerHTML+='<div class=job id=aiWait><span class=spin></span> AI is thinking…</div>';
 try{
  const r=await fetch('/agent/ask',{method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:q,context:lastContext})});
  const j=await r.json();
  $('aiWait').outerHTML='<div class=job><b>🧠 SplatAgent AI:</b> '+esc(j.answer)+'</div>';
 }catch(err){
  $('aiWait').outerHTML='<div class=job>❌ AI unreachable: '+esc(err.message)+'</div>';
 }
 $('chatLog').scrollTop=$('chatLog').scrollHeight;}
$('chatInput').addEventListener('keydown',e=>{if(e.key==='Enter')askAI();});
async function create(){
 const body={name:$('name').value,scene_type:$('scene').value,image_count:+$('images').value,
  megapixels:+$('mp').value,lat:+$('lat').value,lon:+$('lon').value,
  gps_accuracy_m:+$('gps').value,has_rtk:$('rtk').checked};
 $('out').innerHTML='<p><span class=spin></span> Agents are planning…</p>';
 try{
  const r=await fetch('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify(body)});
  const j=await r.json();
  if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
  const q=j.metrics.quote||{}, rec=q.recommended||{};
  const sfm=j.metrics.sfm||{}, qual=j.metrics.predicted_quality||{};
  let html='<h3>✅ '+esc(j.name)+' — job planned</h3>';
  html+='<p>Scene: '+esc(j.scene_type)+' · Stage: '+esc(j.stage)+
   ' · SfM: '+esc(sfm.engine||'-')+' / '+esc(sfm.matcher||'-')+
   ' · GPU: '+esc(rec.gpu||'-')+' ($'+(rec.usd??'-')+', ~'+(rec.minutes??'-')+' min)'+
   ' · Predicted PSNR: '+(qual.predicted_psnr??'-')+' dB</p>';
  html+=(j.decisions||[]).map(d=>'<div class=job><b>'+esc(d.agent)+
   ' Agent:</b> '+esc(d.decision)+'</div>').join('');
  html+='<details><summary>Full technical JSON</summary><pre>'+
   esc(JSON.stringify(j,null,2))+'</pre></details>';
  $('out').innerHTML=html;
  // Show THIS job at the top (serverless instances may not share the DB).
  $('jobs').innerHTML='<div class=job><b>'+esc(j.name)+'</b> · '+
   esc(j.scene_type)+' · stage: '+esc(j.stage)+' · SfM: '+
   esc(sfm.engine||'-')+' · quote: $'+(rec.usd??'-')+' on '+
   esc(rec.gpu||'-')+'</div>'+$('jobs').innerHTML;
 }catch(err){
  $('out').innerHTML='<p>❌ Job failed: '+esc(err.message)+'</p>';
 }}
async function diagnose(){
 const log=$('log').value.trim();
 if(!log){$('diagResult').innerHTML='<p>ℹ️ Paste an error log in the box above first — or try this example: <code>ModuleNotFoundError: diff_gaussian_rasterization</code></p>';return;}
 $('diagResult').innerHTML='<p><span class=spin></span> Diagnosing…</p>';
 const r=await fetch('/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({log})});
 const j=await r.json();
 $('diagResult').innerHTML=j.problem==='unknown'
  ?'<p>🤔 This error is not in the known list of the agent — send the full log and it will be escalated to a human.</p>'
  :'<p>✅ <b>Problem:</b> '+esc(j.problem)+'</p><p>🛠️ <b>Fix:</b> '+esc(j.action)+
   '</p><p>↩️ <b>Retry stage:</b> '+esc(j.retry_stage||'-')+'</p>';}
async function load(){const jobs=await(await fetch('/jobs')).json();
 $('jobs').innerHTML=jobs.slice(0,8).map(j=>
 `<div class=job><b>${esc(j.name)}</b> · ${esc(j.scene_type)} · stage: ${esc(j.stage)}
  · SfM: ${esc(j.metrics.sfm?.engine??'-')} · quote: $${j.metrics.quote?.recommended?.usd??'-'}
  on ${esc(j.metrics.quote?.recommended?.gpu??'-')}</div>`).join('');}
load();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


if (ROOT / "results").is_dir():
    app.mount("/results", StaticFiles(directory=ROOT / "results"),
              name="results")
if (ROOT / "web").is_dir():
    app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")
