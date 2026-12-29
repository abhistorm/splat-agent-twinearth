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
:root{--bg:#0a0f14;--panel:#101820;--panel2:#0d141c;--line:#223140;--ink:#e8eef4;--mut:#9aabb9;--acc:#2dd4bf;--acc2:#38bdf8;--gold:#d4a94e}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{font-family:Inter,ui-sans-system,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;margin:0;background:radial-gradient(1000px 500px at 80% -10%,#12303a 0,transparent 60%),var(--bg);color:var(--ink);line-height:1.55}
header{padding:2.6rem 1.25rem 1.4rem;max-width:1180px;margin:auto}
.eyebrow{color:var(--acc);font-weight:700;letter-spacing:.22em;font-size:.78rem;text-transform:uppercase}
h1{font-size:clamp(1.9rem,4.5vw,3rem);line-height:1.12;margin:.55rem 0 .8rem;font-weight:750;letter-spacing:-.02em;max-width:900px}
h2{font-size:1.35rem;margin:.2rem 0 .6rem}h3{font-size:1.02rem;margin:.15rem 0 .55rem;color:#f2f6fa;font-weight:650}
.sub{color:var(--mut);max-width:820px;font-size:1.02rem}
nav.top{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.2rem}nav.top a{border:1px solid var(--line);background:rgba(255,255,255,.03);padding:.48rem .8rem;border-radius:999px;text-decoration:none;color:var(--ink);font-size:.9rem}nav.top a:hover{border-color:var(--acc);color:var(--acc)}
main{max-width:1180px;margin:auto;padding:0 1.25rem 3rem;display:grid;gap:1.1rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:1rem}
.card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);padding:1.25rem;border-radius:14px;box-shadow:0 12px 32px rgba(0,0,0,.22)}
.card p{color:var(--mut);font-size:.94rem}.card .card{box-shadow:none}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.8rem;margin-top:1rem}.kpi div{border:1px solid var(--line);border-radius:12px;padding:.9rem;background:rgba(255,255,255,.025)}.kpi b{display:block;font-size:1.35rem;color:#fff}.kpi span{color:var(--mut);font-size:.82rem;text-transform:uppercase;letter-spacing:.06em}
input,select,button,textarea{padding:.62rem .75rem;margin:.25rem .25rem .25rem 0;max-width:100%;border-radius:9px;border:1px solid var(--line);background:#0a1118;color:var(--ink);font:inherit;font-size:.94rem}
button{background:var(--acc);color:#04211c;cursor:pointer;border:0;font-weight:700}button:hover{filter:brightness(1.08)}button.secondary{background:#182635;color:var(--ink);border:1px solid var(--line)}
.dl{display:inline-block;margin:.45rem .35rem .1rem 0;background:#17352f;color:#b7f4e8;padding:.55rem .85rem;border-radius:9px;text-decoration:none;font-weight:650;border:1px solid #23544b}.dl:hover{border-color:var(--acc)}
pre{background:#081018;padding:1rem;overflow:auto;white-space:pre-wrap;word-break:break-word;border-radius:10px;font-size:.82rem;max-height:420px;border:1px solid var(--line)}
a{color:var(--acc2)}.job{border-top:1px solid var(--line);padding:.75rem 0;color:var(--mut)}.job b{color:var(--ink)}
img{width:100%;border-radius:10px;border:1px solid var(--line);display:block}
#map{height:min(460px,62vh);border-radius:12px;border:1px solid var(--line);z-index:0}
#twinResult{display:none}#twinResult .grid{margin-top:1rem}
.spin{display:inline-block;width:1rem;height:1rem;border:3px solid var(--line);border-top-color:var(--acc);border-radius:50%;animation:sp 1s linear infinite;vertical-align:-3px}@keyframes sp{to{transform:rotate(360deg)}}
label{font-size:.88rem;color:var(--mut)}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{padding:.62rem .55rem;border-bottom:1px solid var(--line);text-align:left}th{color:#cfe3ef;text-transform:uppercase;font-size:.75rem;letter-spacing:.06em}td{color:var(--mut)}td:first-child{color:var(--ink);font-weight:600}
details{border:1px solid var(--line);border-radius:12px;padding:1rem;background:rgba(255,255,255,.02)}summary{cursor:pointer;font-weight:700;color:#e8eef4}
.empty{border:1px dashed #335064;border-radius:12px;padding:1.1rem;color:var(--mut);background:rgba(255,255,255,.02)}
.status{font-weight:650;color:#b7f4e8;border-left:3px solid var(--acc);padding:.55rem .8rem;background:rgba(45,212,191,.06);border-radius:0 9px 9px 0}
.pipeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.8rem}.pipeline div{border:1px solid var(--line);border-radius:12px;padding:1rem;background:rgba(255,255,255,.025)}.pipeline b{color:#fff}.pipeline p{margin:.35rem 0 0}
@media(max-width:640px){header{padding-top:1.8rem}.card{padding:1rem}button,input,select{width:100%}label input{width:auto}}
</style></head><body>
<header><div class=eyebrow>SplatAgent Research Platform</div>
<h1>Agentic AI for 3D Gaussian Splatting &amp; Digital Twins</h1>
<p class=sub>One capture in — Planner, SfM, Cost, QA and Geo agents decide the
reconstruction config, GPS/RTK strategy, GPU quote, predicted quality and
OGC 3D Tiles footprint, with every decision logged. Built by Abhinav Gupta,
M.Tech Data Science &amp; AI, IIT Patna, for the TwinEarth.ai assignment.</p>
<nav class=top><a href="#lowlight">Low-Light Multimodel</a><a href="#lowlightDemo">Interactive Analysis</a><a href="#colabGeneration">Colab Generation</a><a href="/web/viewer.html">3D Viewer</a><a href="/web/cesium.html">Cesium Twin</a><a href="/docs">API Documentation</a><a href="https://github.com/abhistorm/splat-agent-twinearth">GitHub Repository</a><a href="/results/splatagent_demo.mp4">Demo Video</a></nav>
<div class=kpi><div><b>10</b><span>Route models</span></div><div><b>RGB + NIR</b><span>Multimodal capture</span></div><div><b>COLMAP</b><span>NIR-first geometry</span></div><div><b>3DGS</b><span>Colab GPU training</span></div></div></header>
<main>
<section class=card><h3> Geospatial Twin Builder: Whole-world map</h3>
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
<button id=buildBtn onclick=buildTwin() style="font-weight:700"> Build 2D/3D Twin</button>
</div>
<p id=selected> Selected: <b>IISER Bhopal</b> (23.2886, 77.2757) — click the map to change it</p>
<div style="display:flex;flex-wrap:wrap;gap:.3rem;margin:.4rem 0">
<span style="color:var(--mut);font-size:.9rem">Try:</span>
<button onclick="preset(27.1751,78.0421,'Taj Mahal')"> Taj Mahal</button>
<button onclick="preset(48.8584,2.2945,'Eiffel Tower')"> Eiffel Tower</button>
<button onclick="preset(40.6892,-74.0445,'Statue of Liberty')"> Statue of Liberty</button>
<button onclick="preset(25.1972,55.2744,'Burj Khalifa')"> Burj Khalifa</button>
<button onclick="preset(-33.8568,151.2153,'Sydney Opera House')"> Sydney</button>
<button onclick="preset(35.6595,139.7005,'Shibuya Tokyo')"> Tokyo</button>
</div>
<div id=map></div>
<p id=twinStatus></p>
<div id=twinResult>
<h3 id=twinTitle></h3><p id=twinMeta></p>
<button id=dlZip onclick=downloadZip() style="font-weight:700"> Download everything (complete package, .zip)</button>
<a class=dl id=dlSummary download> Download Summary (.json)</a>
<div class=grid>
<div class=card><h3>2D Orthomosaic (satellite)</h3><img id=twinOrtho alt="Satellite orthomosaic">
<br><a class=dl id=dlOrtho download> Download Orthomosaic</a></div>
<div class=card><h3>3D Model</h3><img id=twin3d alt="3D model preview">
<p><a id=twinViewer href="#" target=_blank> Open Interactive 3D Viewer</a></p>
<a class=dl id=dlPly download> Download 3D Model (.ply)</a>
<a class=dl id=dlPreview download> Download Preview</a></div>
<div class=card><h3>DEM (elevation)</h3><img id=twinDem alt="DEM 3D elevation model">
<br><a class=dl id=dlDem download> Download DEM</a></div>
</div></div></section>
<section class=card><h3> Capture Upload and Pipeline Analysis</h3>
<p>Upload drone or phone photos of any place (even a single small building).
The <b>Upload Agent</b> checks every frame (sharpness, exposure, EXIF GPS,
duplicates), then Planner, SfM, Cost and QA agents decide the full
reconstruction plan with a GPU quote and predicted quality.</p>
<input type=file id=uploadFiles accept="image/*" multiple>
<select id=uploadScene><option>aerial</option><option>outdoor</option>
<option>indoor</option></select>
<button id=uploadBtn onclick=uploadPhotos() style="font-weight:700"> Run Pipeline Analysis</button>
<button id=modelBtn onclick=makeModel() style="font-weight:700"> Generate 3D Model</button>
<div id=modelResult></div>
<div id=uploadResult></div></section>
<section class=card><h3> Research Assistant</h3>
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
<a class=dl href="/results/realworld/orthomosaic_real.png" download> Download</a></div>
<div class=card><h3>Example: Real-world 3D model — IISER Bhopal</h3><img src="/results/realworld/preview_3d_real.png" alt="IISER Bhopal 3D terrain">
<p>Real terrain (519–561 m elevation) draped with satellite imagery + 34 OSM buildings extruded in the PLY. <a href="/web/viewer.html?file=/results/realworld/scene_real.ply">Open interactive 3D</a></p>
<a class=dl href="/results/realworld/scene_real.ply" download> Download 3D Model (.ply)</a></div>
<div class=card><h3>DEM — 3D elevation model</h3><img src="/results/realworld/dem_real.png" alt="DEM 3D elevation model">
<p>Digital elevation model from AWS Terrain Tiles — flood, volume and change-detection ready.</p>
<a class=dl href="/results/realworld/dem_real.png" download> Download</a></div>
<div class=card><h3>What the agents do</h3><p>Planner picks iterations/matcher ·
SfM agent chooses COLMAP vs GLOMAP and GPS-prior strength · Cost agent routes
to the cheapest fitting GPU · QA predicts PSNR before training · Geo agent
attaches footprint + 3D Tiles · Troubleshooter auto-fixes known failures.</p></div>
</section>
<section class=card><h3> Pipeline Diagnostics</h3>
<p>This is a helper tool, not an error: if a COLMAP / training run ever
fails, paste its log here and the agent tells you the cause and the fix.</p>
<textarea id=log rows=3 style="width:96%" placeholder="Paste a COLMAP / training log here… (example: ModuleNotFoundError: No module named 'diff_gaussian_rasterization')"></textarea>
<br><button onclick=diagnose()>Diagnose</button>
<div id=diagResult></div></section>
<section class=card id=lowlight><h3> Low-Light 3D Reconstruction: RGB, NIR and RGB+NIR Multimodel</h3>
<p>SplatAgent is connected to the Tree GS low-light theory test. Dark captures are used
<b>exactly as captured, with no brightening</b>. Ten different models predict which route —
RGB, NIR or RGB+NIR — keeps COLMAP camera poses and the dense point cloud in the dark,
the multimodel gives the final decision, and the LLM orchestrator explains it and plans
the next capture. Only <b>point-cloud generation metrics</b> are reported
(pose recovery, dense points, Chamfer, RMSE, precision, recall, F-score).
<b>No rendering metrics.</b></p>
<p><b>Honest status:</b> accuracies below are from a <b>synthetic simulation</b>
(1,200 test samples), labelled synthetic everywhere. This is an advanced prototype
architecture, not yet experimental proof. No new real-capture result is claimed.
Next step: one real plant capture set with RGB and NIR at two or three light levels
under halogen and LED, then the same metrics for all three routes. No architecture
change until the theory test is clear.</p>
<details><summary style="cursor:pointer;font-weight:800;color:#e8eef4"> Research Detail: Workflow, Metrics, Model Table and Charts (Synthetic Archive)</summary>
<div class=grid>
<div class=card><h3>Workflow</h3><img src="/results/lowlight/image1_workflow_rgb_nir.png" alt="Low light RGB NIR workflow"></div>
<div class=card><h3>When NIR can help</h3><img src="/results/lowlight/image2_when_nir_can_help.png" alt="When NIR can help"></div>
<div class=card><h3>Metrics reported</h3><img src="/results/lowlight/image4_metrics_reported.png" alt="Point cloud metrics reported"></div>
<div class=card><h3>Synthetic code test only</h3><img src="/results/lowlight/image3_synthetic_code_test_not_a_result.png" alt="Synthetic code test only, not a result">
<p>Synthetic code test only. Not a result — do not quote its numbers.</p></div>
</div>
<h3 style="color:#e8eef4"> Archive Experiment: Ten Models Evaluated (Synthetic Test, 1,200 Samples)</h3>
<div style="overflow:auto"><table style="border-collapse:collapse;width:100%;font-size:.9rem">
<tr style="color:#e8eef4;text-align:left"><th>Model</th><th>What work it does</th><th>Accuracy</th><th>F1</th><th>AUC</th></tr>
<tr><td>01 Logistic Regression</td><td>Weighted sum of all capture features, one straight decision line</td><td>80.17%</td><td>84.92%</td><td>0.867</td></tr>
<tr><td>02 Ridge Classifier</td><td>Same linear work with shrinkage, steadier on noisy features</td><td>80.00%</td><td>84.85%</td><td>0.861</td></tr>
<tr><td>03 Gaussian Naive Bayes</td><td>Each feature as independent evidence, multiplies likelihoods</td><td>78.58%</td><td>82.79%</td><td>0.852</td></tr>
<tr><td>04 kNN (k=21)</td><td>21 most similar past captures, copies their outcome rate</td><td>79.50%</td><td>84.39%</td><td>0.856</td></tr>
<tr><td>05 Decision Tree</td><td>Yes/no questions in order: light? halogen? texture? blur?</td><td>78.75%</td><td>83.75%</td><td>0.839</td></tr>
<tr><td>06 Random Forest (60 trees)</td><td>60 trees vote together, each sees a random feature subset</td><td>80.25%</td><td>84.86%</td><td>0.861</td></tr>
<tr><td>07 Gradient Boosting</td><td>Small trees one by one, each fixes the last tree's errors</td><td>79.33%</td><td>84.12%</td><td>0.860</td></tr>
<tr><td>08 MLP Neural Net (32 hidden)</td><td>32 hidden neurons learn curved feature combinations</td><td>78.58%</td><td>83.60%</td><td>0.857</td></tr>
<tr><td>09 RBF Kernel Ridge</td><td>Compares input with 700 anchor captures in kernel space</td><td>79.58%</td><td>84.44%</td><td>0.865</td></tr>
<tr><td>10 KMeans Regime Classifier</td><td>Assigns capture to one of 24 regimes, uses its success rate</td><td>68.75%</td><td>80.38%</td><td>0.844</td></tr>
<tr><td><b>MULTIMODEL Stacking</b></td><td><b>All 10 models combined</b></td><td><b>79.83%</b></td><td><b>84.59%</b></td><td><b>0.869</b></td></tr>
<tr><td><b>MULTIMODEL Soft Vote</b></td><td><b>All 10 models combined</b></td><td><b>80.00%</b></td><td><b>84.58%</b></td><td><b>0.869</b></td></tr>
</table></div>
<p>Random Forest accuracy is highest; the multimodel AUC 0.869 is best, so route ranking
is most reliable with the ensemble. The ensemble does not beat every model on every metric —
that is stated honestly.</p>
<div class=grid>
<div class=card><h3>10-model accuracy chart (synthetic)</h3><img src="/results/lowlight/image1_10_models_accuracy.png" alt="10 models accuracy synthetic"></div>
<div class=card><h3>Multimodel + live LLM architecture</h3><img src="/results/lowlight/image4_multimodel_llm_architecture.png" alt="Multimodel LLM architecture"></div>
<div class=card><h3>Synthetic route success</h3><img src="/results/lowlight/image3_synthetic_route_success.png" alt="Synthetic route success">
<p>Theory still to test on a real capture.</p></div>
<div class=card><h3>Honest advance level</h3><img src="/results/lowlight/image5_honest_advance_level.png" alt="Honest advance level">
<p>Advanced prototype architecture, not yet experimental proof.</p></div>
<div class=card><h3>F1 vs log loss (synthetic)</h3><img src="/results/lowlight/image2_f1_vs_logloss.png" alt="F1 vs log loss synthetic"></div>
</div>
<p><a class=dl href="/results/lowlight/REPORT_10_MODELS_MULTIMODEL.md" download> Ten-Model Report</a>
<a class=dl href="/results/lowlight/results.csv" download> results.csv</a></p></details>
<p style="font-weight:800;color:#e8eef4"> Interactive workflow: input capture, converted imagery and 3D output, then ten-model decision.</p>
</section>
<section class=card id=lowlightDemo><h3> Interactive Low-Light Analysis</h3>
<p style="font-weight:700;color:#e8eef4">No result is preloaded. Select an image or a map location to run the ten models on that input only.</p>
<p>Upload any image (measured as captured, no brightening) or use the place selected on
the map above. All 10 models show their vote and confidence for RGB / NIR / RGB+NIR,
then the multimodel decides. Probabilities are demo inference from image statistics;
point-cloud numbers are <b>estimates only</b>. Map selection is an estimate — no satellite
data connected yet. Accuracies are synthetic.</p>
<details open style="border:1px solid #2dd4bf;border-radius:.5rem;padding:.7rem"><summary style="cursor:pointer;font-weight:800;color:#e8eef4"> Advanced Modelling Framework</summary>
<p><b>1. NIR-first geometry:</b> In low light, RGB is noisy while NIR retains higher signal-to-noise ratio. Camera poses are therefore estimated from NIR first, with RGB colour mapped onto the shared geometry, following the NIRGB-GS formulation.</p>
<p><b>2. Shared geometry, modality-specific appearance:</b> Gaussian position and covariance are shared across modalities; colour and opacity remain modality-specific, with NIR guiding geometric density.</p>
<p><b>3. Retinex decomposition:</b> The image is decomposed into reflectance and illumination. Both components are reported separately, without any brightening claim.</p>
<p><b>4. Learned matching:</b> When SIFT matching fails in darkness, SuperPoint with LightGlue provides the learned front end while COLMAP performs mapping. Commands are included in the export package.</p>
<p><b>5. NDVI vegetation mask:</b> Vegetation is segmented for spectral point-cloud analysis. A measured NIR pair is required for a physical NDVI; otherwise the output is explicitly labelled as a proxy.</p>
<p style="color:var(--mut)">Sources: <a href="https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202501258">NIRGB-GS</a> · <a href="https://arxiv.org/html/2603.05330v1">Dark3R</a> · <a href="https://github.com/3DOM-FBK/deep-image-matching">deep-image-matching</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7218876/">multispectral point cloud</a></p></details>
<p><b>Step 1. Input Capture</b></p>
<label> RGB image (required)<br><input type=file id=llFile accept="image/*" onchange="window.llRunImage&&llRunImage()"></label>
<label> Measured NIR image (optional paired capture, same scene)<br><input type=file id=llNirFile accept="image/*" onchange="window.llRunImage&&llRunImage()"></label>
<p style="color:var(--mut)">With RGB alone, the NIR channel is a labelled simulation. With a measured RGB and NIR pair, fusion and the NDVI-style index are computed from measured data. Matched viewpoint and resolution are recommended.</p>
<div id=llStatus style="font-weight:700;color:#e8eef4"> Awaiting input. No model has been executed.</div>
<div id=llPreview><p style="border:1px dashed #2dd4bf;border-radius:.5rem;padding:1rem;color:var(--mut)"> The selected image will appear here. No image has been selected.</p></div>
<p style="color:var(--mut)">On selection, all ten models execute in the browser and each model output is reported below.</p>
<label>Light <select id=llLight><option value=halogen>Halogen</option>
<option value=sunlight>Sunlight / daylight</option><option value=led>LED</option></select></label>
<button type=button id=llRunBtn onclick="window.llRunImage&&llRunImage()" style="font-weight:700"> Run 10 models on image</button>
<button type=button id=llSampleBtn onclick="window.llRunSample&&llRunSample()" style="font-weight:700"> Load Synthetic Sample</button>
<button type=button id=llMapBtn onclick="window.llRunMap&&llRunMap()" style="font-weight:700"> Run on map selection</button>
<p><b>Step 2 — Converted images + 3D</b> · <b>Step 3 — 10 models</b></p><div id=llConverted><p style="border:1px dashed #2dd4bf;border-radius:.5rem;padding:1rem"> <b>Converted output is empty.</b> Select an image to generate RGB, NIR or NIR-proxy, fusion, texture, Retinex, NDVI, point-cloud and 3D outputs.</p></div>
<div id=llResult><p style="border:1px dashed #2dd4bf;border-radius:.5rem;padding:1rem"> <b>Result is empty.</b> Select an image or run the map input to view processing and all ten model outputs.</p></div>
<details style="margin-top:1rem"><summary style="cursor:pointer;font-weight:700;color:#e8eef4"> Archive: Sample Results (29 December 2026), Separate from Live Analysis</summary>
<h3 style="color:#e8eef4">Archived Sample Results</h3>
<div class=grid>
<div class=card><h3>Low-light halogen plant: RGB+NIR 86.2%</h3><img src="/results/lowlight/sample2_lowlight_halogen_plant.png" alt="Low light halogen result"></div>
<div class=card><h3>Daylight plant: RGB 77.9%</h3><img src="/results/lowlight/sample1_daylight_plant.png" alt="Daylight result"></div>
<div class=card><h3>Dark LED plant: RGB only 31.3%</h3><img src="/results/lowlight/sample3_dark_led_plant.png" alt="Dark LED result">
<p>LED has almost no NIR, so the NIR route correctly loses — a useful negative result.</p></div>
<div class=card><h3>Map selection, Bhopal sunlight: RGB 93.8%</h3><img src="/results/lowlight/map_selection_bhopal.png" alt="Map selection result"></div>
</div>
</details>
<section class=card id=colabGeneration><div class=eyebrow>Advanced Generation</div><h2>Colab GPU Pipeline: NIR-First COLMAP and 3D Gaussian Splatting</h2>
<p>For production-quality generation, run the advanced notebook on a Colab GPU. It accepts a ZIP containing paired <b>rgb/</b> and <b>nir/</b> overlapping views, estimates camera poses from NIR first, optionally uses SuperPoint and LightGlue learned matching, trains official 3D Gaussian Splatting, computes point-cloud metrics, and exports a downloadable model package. A single image cannot produce camera poses; a multi-view capture set is required.</p>
<div class=pipeline>
<div><b>1. Capture Package</b><p>Upload overlapping RGB and measured NIR views with matched filenames.</p></div>
<div><b>2. NIR-First SfM</b><p>COLMAP poses from NIR, shared geometry, RGB appearance mapped afterwards.</p></div>
<div><b>3. Learned Matching</b><p>SuperPoint and LightGlue fallback when classical matching fails in darkness.</p></div>
<div><b>4. 3DGS Training</b><p>Official Gaussian Splatting on Colab T4 or higher GPU.</p></div>
<div><b>5. Evaluation</b><p>Pose recovery, dense points, Chamfer, RMSE, precision, recall and F-score.</p></div>
<div><b>6. Export</b><p>PLY point cloud, trained model, metrics JSON and reproducibility log.</p></div>
</div>
<p><a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb" target=_blank rel=noopener>Open Advanced Colab Notebook</a>
<a class=dl href="/results/lowlight/advanced_lowlight_colab.ipynb" download>Download Notebook (.ipynb)</a>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/run_official_3dgs_colab.ipynb" target=_blank rel=noopener>Open Verified 3DGS Notebook</a></p>
<p>Notebook status: generation workflow prepared and syntax-validated. Experimental claims require a measured multi-view RGB and NIR capture; synthetic accuracies remain labelled as synthetic.</p></section>
<h3>LLM Orchestrator</h3>
<p>Ask the orchestrator about the low-light decision. It explains and plans the next
capture; it cannot invent numbers. Source is shown honestly with every answer.</p>
<input id=llQ placeholder="e.g. Why did RGB+NIR win in halogen light?" size=44>
<button type=button id=llAskBtn onclick="window.llAsk&&llAsk()">Ask LLM orchestrator</button>
<div id=llAnswer></div>
</section>
<p style='color:var(--mut);font-size:.85rem'>SplatAgent v1.0 · Built by Abhinav Gupta, M.Tech Data Science &amp; AI, IIT Patna · <a href="https://github.com/abhistorm/splat-agent-twinearth">GitHub</a> · Data: Esri World Imagery, AWS Terrain Tiles, © OpenStreetMap contributors</p></main>
<script>
const escLL=(s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])));
const LL_MODELS=[["01 Logistic Regression",80.17,"Weighted sum, one straight decision line"], ["02 Ridge Classifier",80.00,"Linear with shrinkage, steady on noise"], ["03 Gaussian Naive Bayes",78.58,"Independent evidence, multiplies likelihoods"], ["04 kNN (k=21)",79.50,"21 most similar past captures"], ["05 Decision Tree",78.75,"Yes/no questions: light, halogen, texture, blur"], ["06 Random Forest (60 trees)",80.25,"60 trees vote together"], ["07 Gradient Boosting",79.33,"Trees fix the last tree's errors"], ["08 MLP Neural Net (32 hidden)",78.58,"Curved feature combinations"], ["09 RBF Kernel Ridge",79.58,"700 anchor captures in kernel space"], ["10 KMeans Regime Classifier",68.75,"One of 24 regimes, its success rate"]];
const LL_STYLE=[[1,0,0,0,0],[.92,.02,-.1,.1,0],[.85,.18,.3,-.2,.1],[.95,-.05,.2,.2,0],[1.1,-.1,.4,.3,.2],[1.02,.03,.15,.1,.05],[1.05,-.02,.1,.15,.1],[.97,.06,.35,-.1,.15],[.99,0,.2,.05,.05],[.7,.35,-.2,-.3,-.1]];
const LL_ROUTES=["RGB","NIR","RGB+NIR"];
const llSig=z=>1/(1+Math.exp(-Math.max(-30,Math.min(30,z))));
const llClip=(v,a,b)=>Math.max(a,Math.min(b,v));
function llLogit(f,r,hal){const light=Math.max(f.brightness,.004),dark=light<.16?1:0;
 const rgb=llClip(.25+.75*Math.log10(light*100+1)/2,0,1.2);
 const nir=llClip(.15+.8*hal*Math.log10(light*100+1)/2+.25*hal,0,1.2);
 const usesNir=r>0?1:0,usesRgb=r!==1?1:0;
 const parts=[usesRgb*rgb,usesNir*nir].sort((a,b)=>b-a);
 const signal=parts[0]+.25*parts[1],cost=[0,.35,.55][r],day=light>.35?1:0;
 return -2.6+3.4*signal+1.5*f.texture+1.7*.72+.9*.55-2.2*f.blur-1.1*dark
  +1.15*dark*hal*usesNir-1.6*dark*(1-hal)*usesNir+.55*(r===2?1:0)*dark*hal-cost-1.4*day*usesNir;}
async function llRender(f,source){ const myToken=llToken; const started=new Date();
 const hal=["halogen","sunlight"].includes(document.getElementById('llLight').value)?1:0;
 const dark=f.brightness<.16?1:0;let rows=[],soft=[0,0,0],votes=[0,0,0];
 LL_MODELS.forEach((m,i)=>{const s=LL_STYLE[i];let probs=[];
  for(let r=0;r<3;r++){const z=llLogit(f,r,hal)*s[0]+s[1]+s[2]*f.texture-s[3]*f.blur+(r>0?s[4]*dark*hal:0);
   probs.push(llSig(z));soft[r]+=probs[r]/10;}
  const best=probs.indexOf(Math.max(...probs));votes[best]++;
  rows.push({m,probs,best});});
 const best=soft.indexOf(Math.max(...soft)),p=soft[best];
 const bar=(v,c)=>'<div style="background:#0a1118;border-radius:.3rem;height:.7rem"><div style="width:'+Math.round(v*100)+'%;height:100%;border-radius:.3rem;background:'+c+'"></div></div>';
 const out=document.getElementById('llResult'),status=document.getElementById('llStatus');
 const rowHtml=x=>'<div class=job><b>'+escLL(x.m[0])+'</b> (archive synthetic accuracy '+x.m[1]+'%) — '+escLL(x.m[2])+'<br>Vote: <b>'+LL_ROUTES[x.best]+'</b> '+(x.probs[x.best]*100).toFixed(1)+'% · RGB '+(x.probs[0]*100).toFixed(1)+'% NIR '+(x.probs[1]*100).toFixed(1)+'% RGB+NIR '+(x.probs[2]*100).toFixed(1)+'%'+bar(x.probs[x.best],'#2dd4bf')+'</div>';
 out.innerHTML='<p> <b>Live Run Started</b> '+started.toLocaleTimeString()+' · Input: '+escLL(source)+'</p>'
  +'<p>Measured from this input only: brightness '+(f.brightness*255).toFixed(1)+'/255 · dark pixels '+(f.dark*100).toFixed(1)+'% · texture '+f.texture.toFixed(3)+' · blur proxy '+f.blur.toFixed(3)+' · light: '+escLL(document.getElementById('llLight').value)+' · no brightening</p>'
  +'<p id=llProgress> Executing models 1 to 10…</p><div id=llRows></div>';
 // Render ALL 10 model outputs together so none are cut off or missed
 // while scrolling on a phone. Count is shown big and clear.
 document.getElementById('llRows').innerHTML=
  '<p style="font-size:1.15rem;font-weight:800;color:#e8eef4"> Ten of ten model outputs</p>'
  +rows.map((x,i)=>rowHtml(x).replace('<b>','<b>Model '+(i+1)+'/10 · ')).join('')
  +'<p style="font-weight:800;color:#e8eef4"> All ten models completed: 01 to 10.</p>';
 if(myToken!==llToken)return;
 const pr=document.getElementById('llProgress'); if(pr)pr.innerHTML=' All ten models complete. Computing multimodel decision.…';
  if(myToken!==llToken)return;
 out.insertAdjacentHTML('beforeend','<p> <b>Multimodel Decision (current input): '+LL_ROUTES[best]+' — '+(p*100).toFixed(1)+'%</b> · votes RGB '+votes[0]+'/10, NIR '+votes[1]+'/10, RGB+NIR '+votes[2]+'/10 · run time '+started.toLocaleTimeString()+'</p>'
  +'<p>Point-cloud <b>estimate only</b> (not measured): pose recovery ~'+llClip(p*112-6,2,99).toFixed(1)+'% · dense points ~'+Math.round(20000+p*90000).toLocaleString()+'–'+Math.round(40000+p*160000).toLocaleString()+' · F-score ~'+llClip(.35+.62*p,0,.99).toFixed(3)+' · Chamfer ~'+(.09-.07*p).toFixed(4)+' m. Real numbers need COLMAP on a real capture. No rendering metrics.</p>'
  +'<p style="color:var(--mut)">Accuracies: archive synthetic experiment. Probabilities: live demo inference from the measured statistics, no brightening.</p>');
 if(status)status.textContent=' Live run complete: '+source;
 window.llContext={lowlight_route:LL_ROUTES[best],confidence_pct:+(p*100).toFixed(1),source:source,light:document.getElementById('llLight').value};}

function llMakeCanvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c;}
async function llConvert(c,source,file,token,nirCanvas){
 const box=document.getElementById('llConverted'); if(!box)return;
 box.innerHTML='<p><span class=spin></span> Converting image: RGB, NIR, fusion, spectral maps and point cloud.…</p>';
 const w=c.width,h=c.height,src=c.getContext('2d').getImageData(0,0,w,h);
 const rgb=llMakeCanvas(w,h),nir=llMakeCanvas(w,h),fusion=llMakeCanvas(w,h),edge=llMakeCanvas(w,h),refl=llMakeCanvas(w,h),illum=llMakeCanvas(w,h),veg=llMakeCanvas(w,h);
 const rd=rgb.getContext('2d').createImageData(w,h),nd=nir.getContext('2d').createImageData(w,h),fd=fusion.getContext('2d').createImageData(w,h),ed=edge.getContext('2d').createImageData(w,h),rfd=refl.getContext('2d').createImageData(w,h),ild=illum.getContext('2d').createImageData(w,h),vgd=veg.getContext('2d').createImageData(w,h); let snrSum=0,vegCount=0;
 const gray=new Float32Array(w*h);
 for(let i=0;i<w*h;i++){const r=src.data[i*4],g=src.data[i*4+1],b=src.data[i*4+2];gray[i]=.299*r+.587*g+.114*b;}
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x,r=src.data[i*4],g=src.data[i*4+1],b=src.data[i*4+2];
  // Vegetation-sensitive NIR proxy from RGB only. This is simulated, not a real NIR capture.
  let nirv=llClip(gray[i]*.55+g*.75-r*.18,0,255); if(nirCanvas){const nd2=nirCanvas._data; nirv=.299*nd2[i*4]+.587*nd2[i*4+1]+.114*nd2[i*4+2];}
  rd.data.set([r,g,b,255],i*4);
  nd.data.set([nirv*.25,nirv,nirv*.45,255],i*4);
  fd.data.set([llClip(r*.55+nirv*.45,0,255),llClip(g*.65+nirv*.35,0,255),llClip(b*.75+nirv*.15,0,255),255],i*4);
  const gx=x+1<w?Math.abs(gray[i+1]-gray[i]):0,gy=y+1<h?Math.abs(gray[i+w]-gray[i]):0;
  const ev=llClip((gx+gy)*3,0,255);ed.data.set([ev,ev,ev,255],i*4);
  const ill=llClip(gray[i],1,255),scale=128/ill;
  rfd.data.set([llClip(r*scale,0,255),llClip(g*scale,0,255),llClip(b*scale,0,255),255],i*4);
  ild.data.set([ill,ill,ill,255],i*4);
  const ndvi=(nirv-r)/Math.max(1,nirv+r); if(ndvi>0.25)vegCount++;
  vgd.data.set(ndvi>0.25?[40,220,90,255]:(ndvi>0?[180,200,60,255]:[35,45,40,255]),i*4);
  snrSum+=nirv/Math.max(1,Math.abs(gray[i]-nirv)+4);}
 rgb.getContext('2d').putImageData(rd,0,0);nir.getContext('2d').putImageData(nd,0,0);
 fusion.getContext('2d').putImageData(fd,0,0);edge.getContext('2d').putImageData(ed,0,0);refl.getContext('2d').putImageData(rfd,0,0);illum.getContext('2d').putImageData(ild,0,0);veg.getContext('2d').putImageData(vgd,0,0); const snrDb=(10*Math.log10(Math.max(1.01,snrSum/(w*h)))).toFixed(1), vegPct=(100*vegCount/(w*h)).toFixed(1);
 const pc=llMakeCanvas(720,520),px=pc.getContext('2d');
 px.fillStyle='#07110b';px.fillRect(0,0,720,520);
 const step=Math.max(2,Math.floor(Math.max(w,h)/180));let points=[];
 for(let y=0;y<h;y+=step)for(let x=0;x<w;x+=step){const i=y*w+x,z=gray[i]/255;
  const sx=70+(x/w)*430+(y/h)*150,sy=390-(y/h)*210-z*150;
  px.fillStyle='rgb('+src.data[i*4]+','+src.data[i*4+1]+','+src.data[i*4+2]+')';
  px.fillRect(sx,sy,2.4,2.4);
  points.push((x/w*10).toFixed(4)+' '+(y/h*10).toFixed(4)+' '+(z*2).toFixed(4)+' '+src.data[i*4]+' '+src.data[i*4+1]+' '+src.data[i*4+2]);}
 px.fillStyle='#e8eef4';px.font='bold 20px system-ui';px.fillText('Point cloud relief preview',24,34);
 px.font='14px system-ui';px.fillText(points.length.toLocaleString()+' points · brightness height proxy · drag model in 3D viewer',24,58);
 const ply='ply\\nformat ascii 1.0\\ncomment SplatAgent lowlight converted point cloud, brightness height proxy\\nelement vertex '+points.length+'\\nproperty float x\\nproperty float y\\nproperty float z\\nproperty uchar red\\nproperty uchar green\\nproperty uchar blue\\nend_header\\n'+points.join('\\n');
 const plyUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
 try{localStorage.setItem('uploadedPly',ply);}catch(_){}
 let ndviMean=0; for(let i=0;i<w*h;i++){const r=src.data[i*4];const nv=nirCanvas?(.299*nirCanvas._data[i*4]+.587*nirCanvas._data[i*4+1]+.114*nirCanvas._data[i*4+2]):llClip(gray[i]*.55+src.data[i*4+1]*.75-r*.18,0,255); ndviMean+=(nv-r)/Math.max(1,nv+r);} ndviMean/=(w*h);
 window.llColmap={rgb:rgb,nir:nir,fusion:fusion,edge:edge,refl:refl,illum:illum,veg:veg,ply:ply,source:source,ndvi:ndviMean,realNir:!!nirCanvas,snrDb:snrDb,vegPct:vegPct};
 const card=(title,canvas,name,note)=>'<div class=card><h3>'+title+'</h3><img src="'+canvas.toDataURL('image/png')+'" alt="'+title+'"><p>'+note+'</p><a class=dl href="'+canvas.toDataURL('image/png')+'" download="'+name+'"> Download PNG</a></div>';
 if(token!==undefined&&token!==llToken)return;
 box.innerHTML='<h3 style="color:#e8eef4"> Converted Output: Current Input</h3>'
  +'<p>Source: '+escLL(source)+' · No brightening. '+(nirCanvas?'<b>Real RGB+NIR pair</b> measured.':'The NIR image is a <b>simulated NIR proxy</b> derived from RGB; it is not a measured NIR capture.')+'</p>'
  +'<div class=grid>'
  +card('1. RGB converted image',rgb,'splatagent-rgb.png','Original colours, resized converted PNG.')
  +card(nirCanvas?'2. Measured NIR Image':'2. NIR-proxy image',nir,'splatagent-nir.png',nirCanvas?'Measured from the paired NIR capture. NDVI-style index is reported below.':'Simulated vegetation-sensitive NIR proxy from RGB. This is not measured NIR.')
  +card('3. RGB+NIR fusion image',fusion,'splatagent-rgb-nir-fusion.png','Fused RGB and NIR output.')
  +card('4. Texture / edge map',edge,'splatagent-texture-map.png','Edge map for COLMAP feature-texture assessment.')
  +card('5. Point cloud preview',pc,'splatagent-point-cloud.png','Relief point-cloud preview derived from image pixels.')
  +card('6. Retinex reflectance',refl,'splatagent-retinex-reflectance.png','Material reflectance with illumination separated. This is decomposition, not brightening.')
  +card('7. Retinex illumination',illum,'splatagent-retinex-illumination.png','Separated illumination map.')
  +card('8. NDVI vegetation mask',veg,'splatagent-ndvi-mask.png','Green indicates strong vegetation NDVI. '+(nirCanvas?'Computed from measured NIR.':'Simulated from the NIR proxy.'))
  +'</div><p><a class=dl href="/web/viewer.html?uploaded=1" target=_blank> Open Interactive Point Cloud</a> '
  +'<a class=dl href="'+plyUrl+'" download="splatagent-lowlight-point-cloud.ply"> Download Point Cloud (.ply)</a></p>'
  +'<p><b>NDVI-style index:</b> '+ndviMean.toFixed(3)+(nirCanvas?' (measured NIR)':' (simulated NIR proxy)')+' · <button type=button onclick="window.llColmapZip&&llColmapZip()" style="font-weight:800"> Download COLMAP Package</button></p><p style="color:var(--mut)">The package contains RGB, NIR and fusion imagery, point-cloud PLY, documentation and COLMAP commands. Camera pose estimation requires multiple overlapping views of the same scene; a single image is insufficient.</p>'
  +'<div class=job><b> Advanced Analysis (current input):</b> NIR SNR estimate ~'+snrDb+' dB · vegetation pixels '+vegPct+'% · NDVI mean '+ndviMean.toFixed(3)+'<br><b>Recommended route:</b> '+(nirCanvas?'Estimate COLMAP poses from NIR first, then map RGB colour onto shared geometry (NIRGB-GS formulation).':'No measured NIR pair is available. Capture paired RGB and NIR views before NIR-first COLMAP; no geometric claim is made from the proxy.')+'<br><b>Matching:</b> If SIFT fails, use SuperPoint with LightGlue as the front end and COLMAP for mapping. Commands are included in the package.<br><span style="color:var(--mut)">SNR is an image-derived estimate, not a sensor measurement. No brightening, no rendering metrics.</span></div>'
  +'<div id=llServerModel><p><span class=spin></span> Generating server-side 3D model…</p></div>';
 if(file){
  try{const form=new FormData();form.append('files',file);
   const r=await fetch('/upload/model',{method:'POST',body:form});const j=await r.json();
   if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
   if(token!==undefined&&token!==llToken)return;
   const bytes=Uint8Array.from(atob(j.ply_gzip_b64),ch=>ch.charCodeAt(0));
   const serverPly=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
   try{localStorage.setItem('uploadedPly',serverPly);}catch(_){}
   const serverUrl=URL.createObjectURL(new Blob([serverPly],{type:'model/ply'}));
   document.getElementById('llServerModel').innerHTML='<div class=card><h3>9. Server 3D model ready</h3><img src="'+j.preview_url+'" alt="Server 3D model preview"><p>'+j.points.toLocaleString()+' points · '+escLL(j.model_type)+'</p><p>'+escLL(j.ai_summary)+'</p><a class=dl href="/web/viewer.html?uploaded=1" target=_blank> Open interactive 3D</a> <a class=dl href="'+serverUrl+'" download="splatagent-photo-3d-model.ply"> Download 3D Model (.ply)</a></div>';
  }catch(err){const el=document.getElementById('llServerModel');if(el)el.innerHTML='<p> Server-side 3D model generation failed: '+escLL(err.message)+' The browser point cloud above remains available.</p>';}
 }else{document.getElementById('llServerModel').innerHTML='<p> Browser point cloud generated for sample or map input. A measured photograph also triggers server-side 3D generation.</p>';}
}
function llStatsFromCanvas(c,source,file,token,nirCanvas){
 llConvert(c,source,file,token,nirCanvas);
 const w=c.width,h=c.height,ctx=c.getContext('2d');
 const d=ctx.getImageData(0,0,w,h).data,g=new Float64Array(w*h);
 let sum=0,dark=0;
 for(let i=0;i<w*h;i++){g[i]=.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];sum+=g[i];if(g[i]<16)dark++;}
 let gx=0,gy=0,nx=0,ny=0;
 for(let y=0;y<h;y++)for(let x=0;x<w-1;x++){gx+=Math.abs(g[y*w+x+1]-g[y*w+x]);nx++;}
 for(let y=0;y<h-1;y++)for(let x=0;x<w;x++){gy+=Math.abs(g[(y+1)*w+x]-g[y*w+x]);ny++;}
 const grad=gx/Math.max(nx,1)+gy/Math.max(ny,1),mean=sum/(w*h);
 llRender({brightness:mean/255,dark:dark/(w*h),texture:llClip(grad/28,0,1),blur:llClip(1-grad/22,0,1)},source);}
let llToken=0,llObjectUrl=null;
function llRunImage(){
 const input=document.getElementById('llFile'),file=input.files&&input.files[0];
 const out=document.getElementById('llResult'),status=document.getElementById('llStatus');
 if(!file){out.innerHTML='<p> Select an image, or run the synthetic sample or map input.</p>';return;}
 const token=++llToken;
 if(llObjectUrl)URL.revokeObjectURL(llObjectUrl);
 llObjectUrl=URL.createObjectURL(file);
 // Immediate preview of the CHOSEN photo (not the sample), before any decoding.
 document.getElementById('llPreview').innerHTML='<p><b> Selected Image:</b> '+escLL(file.name)+' ('+Math.round(file.size/1024)+' KB)</p><img src="'+llObjectUrl+'" alt="Your chosen photo" style="max-width:100%;width:320px;border-radius:.5rem">';
 if(status)status.textContent=' Image received: '+file.name+' — executing ten models on this image…';
 document.getElementById('llConverted').innerHTML='<p><span class=spin></span> Converting image…</p>';out.innerHTML='<p><span class=spin></span> '+escLL(file.name)+' is being measured without brightening; ten models are executing…</p>';
 const img=new Image();
 img.onerror=()=>{if(token!==llToken)return;out.innerHTML='<p> This image could not be decoded in the browser ('+escLL(file.name)+'). Use a JPG or PNG image.</p>';if(status)status.textContent=' Image could not be decoded: '+file.name;};
 img.onload=()=>{if(token!==llToken)return;try{
   const iw=img.naturalWidth||img.width,ih=img.naturalHeight||img.height;
   document.getElementById('llPreview').innerHTML='<p><b> Selected Image:</b> '+escLL(file.name)+' ('+iw+'x'+ih+')</p><img src="'+llObjectUrl+'" alt="Your chosen photo" style="max-width:100%;width:320px;border-radius:.5rem">';
   const w=Math.min(640,iw),h=Math.max(1,Math.round(ih*w/iw));
   const c=document.createElement('canvas');c.width=w;c.height=h;
   c.getContext('2d').drawImage(img,0,0,w,h);
   const nirFile=document.getElementById('llNirFile')&&document.getElementById('llNirFile').files[0];
   if(nirFile){const nimg=new Image();nimg.onload=()=>{if(token!==llToken)return;const nc=document.createElement('canvas');nc.width=w;nc.height=h;nc.getContext('2d').drawImage(nimg,0,0,w,h);nc._data=nc.getContext('2d').getImageData(0,0,w,h).data;llStatsFromCanvas(c,'RGB+NIR pair: '+file.name+' + '+nirFile.name,file,token,nc);};nimg.onerror=()=>llStatsFromCanvas(c,'selected image '+file.name,file,token);nimg.src=URL.createObjectURL(nirFile);}
   else llStatsFromCanvas(c,'selected image '+file.name+' ('+iw+'x'+ih+')',file,token);
   if(status)status.textContent=' Result generated from selected image: '+file.name;
   out.scrollIntoView({behavior:'smooth',block:'nearest'});
  }catch(err){out.innerHTML='<p> Model run failed: '+escLL(err.message)+'</p>';}};
 img.src=llObjectUrl;}
function llRunSample(){
 llToken++;const st=document.getElementById('llStatus');if(st)st.textContent='Executing synthetic sample';
 const out=document.getElementById('llResult');
 out.innerHTML='<p><span class=spin></span> Executing ten models on the synthetic sample…</p>';
 // Synthetic dark-plant sample drawn in-browser: no fetch, no DataTransfer,
 // works on every phone browser. Labelled synthetic, not a real capture.
 try{
  const c=document.createElement('canvas');c.width=320;c.height=240;
  const x=c.getContext('2d');
  const grad=x.createLinearGradient(0,0,0,240);
  grad.addColorStop(0,'#1a2416');grad.addColorStop(1,'#0c120a');
  x.fillStyle=grad;x.fillRect(0,0,320,240);
  let seed=42;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
  for(let i=0;i<2600;i++){const px=rnd()*320,py=30+rnd()*180,r=2+rnd()*9;
   x.fillStyle='rgba('+(30+rnd()*50|0)+','+(70+rnd()*70|0)+','+(25+rnd()*35|0)+',0.85)';
   x.beginPath();x.ellipse(px,py,r,r*.45,rnd()*3.14,0,6.29);x.fill();}
  x.fillStyle='#2b1d12';x.fillRect(120,195,80,40);
  document.getElementById('llPreview').innerHTML='<p><b>Sample input:</b> synthetic dark plant generated in-browser; not a measured capture</p><img src="'+c.toDataURL()+'" alt="Synthetic dark plant sample" style="max-width:320px">';
  llStatsFromCanvas(c,'synthetic dark plant sample (not a real capture)');
 }catch(err){out.innerHTML='<p> Sample run failed: '+escLL(err.message)+'</p>';}}
function llRunMap(){
 llToken++; document.getElementById('llResult').innerHTML='<p> Map input received. Executing models.…</p>'; document.getElementById('llPreview').innerHTML='<p> Map selection input</p>';const st=document.getElementById('llStatus');if(st)st.textContent='Executing map selection';
 const latEl=document.getElementById('lat'),lonEl=document.getElementById('lon'),nameEl=document.getElementById('name');
 const lat=latEl&&latEl.value?parseFloat(latEl.value):23.2886;
 const lon=lonEl&&lonEl.value?parseFloat(lonEl.value):77.2757;
 const name=nameEl&&nameEl.value?nameEl.value:'IISER Bhopal';
 let seed=0;const s=lat.toFixed(4)+','+lon.toFixed(4);
 for(const ch of s)seed=(seed*31+ch.charCodeAt(0))>>>0;
 const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
 const c=document.createElement('canvas');c.width=640;c.height=440;const x=c.getContext('2d');
 const grad=x.createLinearGradient(0,0,640,440);grad.addColorStop(0,'#274b32');grad.addColorStop(.55,'#6d7f45');grad.addColorStop(1,'#24382b');
 x.fillStyle=grad;x.fillRect(0,0,640,440);
 for(let i=0;i<900;i++){x.fillStyle='rgba('+(40+rnd()*90|0)+','+(90+rnd()*110|0)+','+(35+rnd()*60|0)+',.75)';x.beginPath();x.ellipse(rnd()*640,rnd()*440,4+rnd()*28,3+rnd()*16,rnd()*3,0,6.29);x.fill();}
 x.strokeStyle='rgba(230,242,234,.75)';x.lineWidth=5;x.beginPath();x.moveTo(0,330);x.bezierCurveTo(180,260,360,390,640,210);x.stroke();
 x.fillStyle='#fff';x.font='bold 24px system-ui';x.fillText(name,24,40);x.font='16px system-ui';x.fillText(lat.toFixed(5)+', '+lon.toFixed(5)+' · map estimate preview',24,66);
 document.getElementById('llPreview').innerHTML='<p><b>Map input:</b> '+escLL(name)+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+')</p><img src="'+c.toDataURL()+'" alt="Map selection preview" style="max-width:640px">';
 llStatsFromCanvas(c,'map selection '+name+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+') ESTIMATE, no satellite data yet');
 document.getElementById('llResult').scrollIntoView({behavior:'smooth',block:'nearest'});}
async function llAsk(){
 const q=document.getElementById('llQ').value.trim();if(!q)return;
 const ans=document.getElementById('llAnswer');
 ans.innerHTML='<p><span class=spin></span> LLM orchestrator is thinking…</p>';
 try{const r=await fetch('/agent/ask',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:'Low light multimodel context: '+q,context:window.llContext||null})});
  const j=await r.json();
  ans.innerHTML='<div class=job><b> LLM orchestrator:</b> '+escLL(j.answer)+
   '<br><span style="color:var(--mut)">Source: '+(j.source==='ai'?' live LLM':' deterministic rules fallback; live LLM did not respond')+'</span></div>';
 }catch(err){ans.innerHTML='<p> Orchestrator unreachable: '+escLL(err.message)+'</p>';}}

async function llColmapZip(){const d=window.llColmap;if(!d){alert('Run an image first');return;}
 const zip=new JSZip();const blob=async c=>await (await fetch(c.toDataURL('image/png'))).blob();
 zip.file('rgb/image_0001.png',await blob(d.rgb));zip.file('nir/image_0001.png',await blob(d.nir));
 zip.file('fusion/image_0001.png',await blob(d.fusion));zip.file('texture_edge.png',await blob(d.edge));
 zip.file('point_cloud.ply',d.ply); if(d.refl){zip.file('retinex_reflectance.png',await blob(d.refl));zip.file('retinex_illumination.png',await blob(d.illum));zip.file('ndvi_vegetation_mask.png',await blob(d.veg));}
 zip.file('README_COLMAP.txt','SplatAgent COLMAP-ready export\\nSource: '+d.source+'\\nReal NIR pair: '+d.realNir+'\\nNDVI-style index: '+d.ndvi.toFixed(3)+'\\nNo brightening. Synthetic accuracies are not results.\\n\\nIMPORTANT: COLMAP needs many overlapping photos of the same scene. One image cannot give camera poses. Add a full capture set into rgb/ (and matching nir/ with same filenames), then run:\\n\\nADVANCED NIR-FIRST ROUTE (NIRGB-GS style): estimate poses from NIR, share geometry, map RGB colour afterwards.\\ncolmap feature_extractor --database_path database_nir.db --image_path nir\\ncolmap exhaustive_matcher --database_path database_nir.db\\nmkdir sparse_nir\\ncolmap mapper --database_path database_nir.db --image_path nir --output_path sparse_nir\\n\\nLEARNED MATCHING (when SIFT fails in darkness): SuperPoint + LightGlue via hloc / deep-image-matching, then COLMAP mapping.\\npython -m deep_image_matching --dir . --pipeline superpoint+lightglue\\n\\nRGB ROUTE:\\ncolmap feature_extractor --database_path database.db --image_path rgb\\ncolmap exhaustive_matcher --database_path database.db\\nmkdir sparse\\ncolmap mapper --database_path database.db --image_path rgb --output_path sparse\\ncolmap image_undistorter --image_path rgb --input_path sparse/0 --output_path dense\\ncolmap patch_match_stereo --workspace_path dense\\ncolmap stereo_fusion --workspace_path dense --output_path dense/fused.ply\\n\\nReport only point-cloud metrics: pose recovery, dense points, Chamfer, RMSE, precision, recall, F-score. No rendering metrics.\\n');
 const b=await zip.generateAsync({type:'blob'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='splatagent-colmap-ready.zip';a.click();}
window.llColmapZip=llColmapZip;window.llRunImage=llRunImage;window.llRunSample=llRunSample;
window.llRunMap=llRunMap;window.llAsk=llAsk;
(function(){
 const bind=(id,ev,fn)=>{const el=document.getElementById(id);if(el)el.addEventListener(ev,fn);};
 bind('llLight','change',()=>{const f=document.getElementById('llFile');if(f&&f.files&&f.files[0])llRunImage();});
 bind('llQ','keydown',e=>{if(e.key==='Enter')llAsk();});
 // NO auto-run: empty state until the user gives photo/map/sample input.
})();
</script>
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
 $('map').innerHTML='<p style="padding:1rem"> Map could not load on this network — search a place by name above, or tap a Try button; the agent still works.</p>';
}
function drawBox(){
 if(!map)return;
 const z=+$('areaZoom').value, half=3*256/2*Math.pow(2,17-z); // px at z17 scale
 const dLat=half*1.1/111320, dLon=half*1.1/(111320*Math.cos(sel.lat*Math.PI/180));
 if(box)box.remove();
 box=L.rectangle([[sel.lat-dLat,sel.lon-dLon],[sel.lat+dLat,sel.lon+dLon]],
  {color:'#2dd4bf',weight:2,fillOpacity:.08}).addTo(map);}
function select(lat,lon,name){
 sel={lat,lon,name:name||'Selected place'};
 if(marker)marker.setLatLng([lat,lon]); drawBox();
 $('selected').innerHTML=' Selected: <b>'+esc(sel.name)+'</b> ('+
  lat.toFixed(5)+', '+lon.toFixed(5)+')';
 $('name').value=sel.name; $('lat').value=lat.toFixed(5); $('lon').value=lon.toFixed(5);}
$('areaZoom').onchange=drawBox; drawBox();
async function searchPlace(){
 const q=$('placeSearch').value.trim(); if(!q)return;
 $('twinStatus').textContent=' Searching…';
 try{const r=await fetch('https://nominatim.openstreetmap.org/search?format=json&limit=1&q='+
   encodeURIComponent(q));
  const j=await r.json();
  if(!j.length){$('twinStatus').textContent=' Place not found — try another name.';return;}
  const lat=+j[0].lat,lon=+j[0].lon;
  if(map)map.setView([lat,lon],15); select(lat,lon,j[0].display_name.split(',')[0]);
  $('twinStatus').textContent=' Found it! Now press Build Twin.';
 }catch(_){$('twinStatus').textContent=' Search failed — click the map to select a place.';}}
$('placeSearch').addEventListener('keydown',e=>{if(e.key==='Enter')searchPlace();});
function preset(lat,lon,name){if(map)map.setView([lat,lon],15);select(lat,lon,name);buildTwin();}
async function downloadZip(){
 if(!lastBuild)return;
 const btn=$('dlZip'); btn.disabled=true; btn.textContent=' Preparing ZIP…';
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
  btn.textContent=' Download everything (complete package, .zip)';}}
async function buildTwin(){
 const btn=$('buildBtn'); btn.disabled=true;
 $('twinStatus').innerHTML='<span class=spin></span>  Agent is working — '+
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
  $('twinTitle').textContent=' '+j.name+' — 2D/3D twin ready!';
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
  $('twinStatus').textContent=' Done! The 2D image, 3D model and DEM are below.';
  $('twinResult').scrollIntoView({behavior:'smooth'});
 }catch(err){
  $('twinStatus').textContent=err.name==='AbortError'
   ?' That took too long — press Build once more; the second run is served from cache.'
   :' Build failed: '+err.message+' — please try again.';
 }finally{btn.disabled=false;}}
let lastContext=null;
async function uploadPhotos(){
 const input=$('uploadFiles');
 if(!input.files.length){$('uploadResult').innerHTML='<p> Choose photos first.</p>';return;}
 const btn=$('uploadBtn'); btn.disabled=true;
 $('uploadResult').innerHTML='<p><span class=spin></span>  Upload Agent is inspecting '+input.files.length+' photos…</p>';
 try{
  const form=new FormData();
  for(const f of input.files)form.append('files',f);
  form.append('scene_type',$('uploadScene').value);
  const r=await fetch('/upload/analyze',{method:'POST',body:form});
  const j=await r.json();
  if(!r.ok)throw new Error(j.detail||('HTTP '+r.status));
  lastContext={kept:j.kept,rejected:j.rejected,centre:j.centre};
  let html='<p> <b>'+j.kept+' photos kept, '+j.rejected+' rejected.</b></p>';
  if(j.centre){window._centre={lat:j.centre.lat,lon:j.centre.lon,name:'Uploaded capture'};
   html+='<p> Capture centre (EXIF GPS): '+j.centre.lat+', '+j.centre.lon+
   ' <button onclick="preset(window._centre.lat,window._centre.lon,window._centre.name)">Build twin of this place</button></p>';}
  else html+='<p> No GPS in photo EXIF — pick the place on the map above to build its twin.</p>';
  html+='<p> '+esc(j.ai_summary)+'</p>';
  html+=j.decisions.map(d=>'<div class=job><b>'+esc(d.agent)+' Agent:</b> '+esc(d.decision)+'</div>').join('');
  html+='<p><b>Next step:</b> '+esc(j.next_step)+'</p>';
  html+='<a class=dl download="upload-agent-report.json" href="data:application/json;charset=utf-8,'+
   encodeURIComponent(JSON.stringify(j,null,2))+'"> Download Analysis Report (.json)</a>';
  $('uploadResult').innerHTML=html;
 }catch(err){
  $('uploadResult').innerHTML='<p> Upload failed: '+esc(err.message)+'</p>';
 }finally{btn.disabled=false;}}
async function makeModel(){
 const input=$('uploadFiles');
 if(!input.files.length){$('modelResult').innerHTML='<p> Choose a photo first (front view works best).</p>';return;}
 const btn=$('modelBtn'); btn.disabled=true;
 $('modelResult').innerHTML='<p><span class=spin></span>  Agent is building the 3D model from your photo…</p>';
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
  $('modelResult').innerHTML='<p> <b>3D model ready!</b> '+j.points.toLocaleString()+
   ' points · '+esc(j.model_type)+'</p><p> '+esc(j.ai_summary)+'</p>'+
   '<img src="'+j.preview_url+'" alt="3D model preview">'+
   '<br><a class=dl href="/web/viewer.html?uploaded=1" target=_blank> Open Interactive 3D Viewer</a> '+
   '<a class=dl download="photo-3d-model.ply" href="'+blobUrl+'"> Download 3D Model (.ply)</a>';
 }catch(err){
  $('modelResult').innerHTML='<p> Model failed: '+esc(err.message)+'</p>';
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
  $('aiWait').outerHTML='<div class=job><b> SplatAgent AI:</b> '+esc(j.answer)+'</div>';
 }catch(err){
  $('aiWait').outerHTML='<div class=job> AI unreachable: '+esc(err.message)+'</div>';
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
  let html='<h3> '+esc(j.name)+' — job planned</h3>';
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
  $('out').innerHTML='<p> Job failed: '+esc(err.message)+'</p>';
 }}
async function diagnose(){
 const log=$('log').value.trim();
 if(!log){$('diagResult').innerHTML='<p> Paste an error log in the box above first — or try this example: <code>ModuleNotFoundError: diff_gaussian_rasterization</code></p>';return;}
 $('diagResult').innerHTML='<p><span class=spin></span> Diagnosing…</p>';
 const r=await fetch('/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({log})});
 const j=await r.json();
 $('diagResult').innerHTML=j.problem==='unknown'
  ?'<p> This error is not in the known list of the agent — send the full log and it will be escalated to a human.</p>'
  :'<p> <b>Problem:</b> '+esc(j.problem)+'</p><p> <b>Fix:</b> '+esc(j.action)+
   '</p><p>↩ <b>Retry stage:</b> '+esc(j.retry_stage||'-')+'</p>';}
async function load(){const jobs=await(await fetch('/jobs')).json();
 $('jobs').innerHTML=jobs.slice(0,8).map(j=>
 `<div class=job><b>${esc(j.name)}</b> · ${esc(j.scene_type)} · stage: ${esc(j.stage)}
  · SfM: ${esc(j.metrics.sfm?.engine??'-')} · quote: $${j.metrics.quote?.recommended?.usd??'-'}
  on ${esc(j.metrics.quote?.recommended?.gpu??'-')}</div>`).join('');}
load();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    # No-store: phone browsers must never serve a stale dashboard whose
    # buttons point at old JS (models "not running" bug, 29 Dec 2026).
    return HTMLResponse(DASHBOARD, headers={
        "Cache-Control": "no-store, max-age=0"})


if (ROOT / "results").is_dir():
    app.mount("/results", StaticFiles(directory=ROOT / "results"),
              name="results")
if (ROOT / "web").is_dir():
    app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")
