"""SplatAgent platform API + dashboard.

Run:  uvicorn splat_agent.api:app --reload
Docs: http://localhost:8000/docs   Dashboard: http://localhost:8000/
Live: https://splatagent.onrender.com
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import (cost, flightplan, geo, planner, predict, qa, sfm, sharing,
               troubleshooter)
from .store import JobStore

VERSION = "0.3.0"
ROOT = Path(__file__).resolve().parent.parent
SHARE_SECRET = os.environ.get("SPLATAGENT_SHARE_SECRET", "dev-only-change-me")

app = FastAPI(title="SplatAgent", version=VERSION,
              description="Agentic AI orchestration for 3D Gaussian Splatting "
                          "and geospatial digital twins")
store = JobStore(os.environ.get("SPLATAGENT_DB", "splatagent.db"))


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
<style>
:root{--bg:#0b120e;--card:#12211a;--line:#24513a;--ink:#e6f2ea;--mut:#9fc4ae;--acc:#35c26e}
*{box-sizing:border-box}body{font-family:system-ui;margin:0;background:var(--bg);color:var(--ink)}
header{padding:2rem 1.2rem 1rem;max-width:1080px;margin:auto}
h1{color:#7fd6a4;margin:.2rem 0;font-size:clamp(1.6rem,4vw,2.4rem)}
.sub{color:var(--mut);max-width:760px;line-height:1.5}
main{max-width:1080px;margin:auto;padding:0 1.2rem 2.5rem;display:grid;gap:1rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}
.card{background:var(--card);border:1px solid var(--line);padding:1rem;border-radius:.8rem}
.card h3{margin:.1rem 0 .5rem;color:#a9e6c3}.card p{color:var(--mut);font-size:.92rem;line-height:1.45}
input,select,button,textarea{padding:.55rem;margin:.2rem;border-radius:.45rem;border:1px solid var(--line);
background:#0e1a13;color:var(--ink)}button{background:#1a6b3c;color:#fff;cursor:pointer;border:0}
button:hover{background:#22854c}pre{background:#0e1a13;padding:1rem;overflow:auto;border-radius:.6rem;
font-size:.82rem;max-height:420px}a{color:#7fd6a4}.job{border-top:1px solid var(--line);padding:.6rem 0}
img{width:100%;border-radius:.6rem;border:1px solid var(--line)}label{font-size:.85rem;color:var(--mut)}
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
<a href="/results/splatagent_demo.mp4">Demo video</a></p></header>
<main>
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
<div id=jobs></div><pre id=out>Agent output will appear here.</pre></section>
<section class=grid>
<div class=card><h3>Real-world 2D orthomosaic — IISER Bhopal</h3><img src="/results/realworld/orthomosaic_real.png" alt="IISER Bhopal satellite orthomosaic">
<p>Real satellite imagery (Esri World Imagery, 1.1 m/px) stitched over 843×843 m. Sources in /demo/realworld.</p></div>
<div class=card><h3>Real-world 3D model — IISER Bhopal</h3><img src="/results/realworld/preview_3d_real.png" alt="IISER Bhopal 3D terrain">
<p>Real terrain (518–562 m elevation) draped with satellite imagery + 34 OSM buildings extruded in the PLY. <a href="/web/viewer.html?file=/results/realworld/scene_real.ply">Open interactive 3D</a></p></div>
<div class=card><h3>Real DEM hillshade</h3><img src="/results/realworld/dem_real.png" alt="DEM hillshade">
<p>Digital elevation model from AWS Terrain Tiles — flood, volume and change-detection ready.</p></div>
<div class=card><h3>What the agents do</h3><p>Planner picks iterations/matcher ·
SfM agent chooses COLMAP vs GLOMAP and GPS-prior strength · Cost agent routes
to the cheapest fitting GPU · QA predicts PSNR before training · Geo agent
attaches footprint + 3D Tiles · Troubleshooter auto-fixes known failures.</p></div>
</section>
<section class=card><h3>Diagnose a failed run</h3>
<textarea id=log rows=3 style="width:96%" placeholder="Paste a COLMAP / training log…">ModuleNotFoundError: No module named 'diff_gaussian_rasterization'</textarea>
<button onclick=diagnose()>Diagnose</button></section>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function create(){
 const body={name:$('name').value,scene_type:$('scene').value,image_count:+$('images').value,
  megapixels:+$('mp').value,lat:+$('lat').value,lon:+$('lon').value,
  gps_accuracy_m:+$('gps').value,has_rtk:$('rtk').checked};
 const r=await fetch('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)});
 const j=await r.json();
 $('out').textContent=JSON.stringify({decisions:j.decisions,sfm:j.metrics.sfm,
  quote:j.metrics.quote,predicted_quality:j.metrics.predicted_quality},null,2); load();}
async function diagnose(){
 const r=await fetch('/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({log:$('log').value})});
 $('out').textContent=JSON.stringify(await r.json(),null,2);}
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
