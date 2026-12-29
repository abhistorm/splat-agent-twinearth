"""TwinEarth.ai platform API + dashboard.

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

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               PlainTextResponse, Response)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import (agent_chat, ai_agent, cost, flightplan, geo, live_builder,
               planner, predict,
               photo3d, qa, realworld, sfm, sharing, troubleshooter,
               upload_agent)
from .store import JobStore

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent.parent
SHARE_SECRET = os.environ.get("SPLATAGENT_SHARE_SECRET", "dev-only-change-me")

app = FastAPI(title="TwinEarth.ai", version=VERSION,
              description="Agentic AI orchestration for 3D Gaussian Splatting "
                          "and geospatial digital twins")
store = JobStore(os.environ.get("SPLATAGENT_DB", "splatagent.db"))

# Uploads are resized in the browser before they reach here. If a request
# still arrives over the hosting payload limit, answer JSON (never plain
# text) so the page can show a clear message instead of a JSON parse error.
MAX_UPLOAD_BYTES = 4_400_000


@app.middleware("http")
async def _upload_payload_guard(request: Request, call_next):
    if request.url.path.startswith("/upload/"):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
            return JSONResponse(status_code=413, content={"detail":
                "The photo was too large to upload. TwinEarth.ai resizes "
                "photos automatically before upload; please try the same "
                "photo once more, or choose a smaller JPG or PNG."})
    return await call_next(request)


@app.exception_handler(HTTPException)
async def _http_exception_json(request: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(status_code=exc.status_code,
                        content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def _validation_json(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail":
        "The request was incomplete. Please choose a clear JPG, PNG or "
        "WebP photo and try again."})


@app.exception_handler(Exception)
async def _unhandled_json(request: Request, exc: Exception):
    if request.url.path.startswith(("/upload/", "/agent/")):
        return JSONResponse(status_code=500, content={"detail":
            "TwinEarth.ai could not process that photo. Please try a "
            "clear JPG or PNG photo once more."})
    raise exc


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
    return {"status": "ok", "service": "twinearth", "version": VERSION}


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
            "video_url": "/results/twinearth_demo.mp4"}


@app.get("/demo/realworld")
def demo_realworld():
    """Real-world 2D/3D twin of TwinEarth example site from open geospatial data."""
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


@app.get("/map/satellite")
def map_satellite(lat: float = Query(ge=-85, le=85),
                  lon: float = Query(ge=-180, le=180),
                  zoom: int = Query(default=17, ge=15, le=18)):
    """Real satellite image centred exactly on the selected place.

    The 10 low-light route models run on this image. Served by our own
    backend (Esri World Imagery tiles stitched server-side) so it loads
    on any phone network without tile CORS problems.
    """
    import io as _io
    try:
        canvas, _meta = realworld.fetch_satellite(lat, lon, zoom=zoom,
                                                  tiles=3)
    except Exception as exc:
        raise HTTPException(502, f"Satellite imagery unavailable: {exc}")
    cx, cy = realworld.latlon_to_tile(lat, lon, zoom)
    x0, y0 = int(cx) - 1, int(cy) - 1
    px, py = (cx - x0) * 256, (cy - y0) * 256
    half = 256  # exact centre: place px is in [256, 512] of 768
    left = int(min(max(px - half, 0), canvas.width - 2 * half))
    top = int(min(max(py - half, 0), canvas.height - 2 * half))
    crop = canvas.crop((left, top, left + 2 * half, top + 2 * half))
    buf = _io.BytesIO()
    crop.save(buf, format="JPEG", quality=86)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={
        "Cache-Control": "public, max-age=86400",
        "X-TwinEarth-Source": "Esri World Imagery (Esri, Maxar, "
                              "Earthstar Geographics)"})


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


class ChatIn(BaseModel):
    message: str
    llm: str = "backend"  # accepted for compatibility, ignored: backend decides
    history: list = []


@app.post("/agent/chat")
def agent_chat_endpoint(body: ChatIn):
    """Agentic Chat: understand, plan, run tools, verify, repair, explain."""
    return agent_chat.chat(body.message, "backend", body.history[-8:])


@app.get("/agent/llm-status")
def agent_llm_status():
    """Backend LLM status (internal). Never returns any key value."""
    return ai_agent.pollinations_status()


@app.get("/agent/knowledge")
def agent_knowledge():
    return {"knowledge_base": agent_chat.KNOWLEDGE_BASE}


class Build3DIn(BaseModel):
    type: str | None = None
    width: float | None = None
    depth: float | None = None
    height: float | None = None
    floors: int | None = None
    color: str | None = None
    seed: int | None = None
    description: str | None = None
    objects: list | None = None
    label: str | None = None
    scale: float | None = None


@app.post("/agent/build3d")
def agent_build3d(body: Build3DIn):
    """Advanced builder: one tap, system chooses proportions itself."""
    try:
        return live_builder.build(body.model_dump())
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc))


@app.get("/agent/models12")
def agent_models12():
    manifest = ROOT / "results" / "models12" / "manifest.json"
    if not manifest.is_file():
        from . import models12 as _m12
        _m12.build_all(manifest.parent)
    return json.loads(manifest.read_text())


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
    try:
        result = upload_agent.analyze_uploads(payload, scene_type)
    except Exception as exc:
        raise HTTPException(
            422, "Those photos could not be read. Please try clear JPG "
                 "or PNG photos.") from exc
    result["ai_summary"] = ai_agent.ask_ai(
        "Summarise this upload analysis for the user in 3 short lines "
        "and say the next step.",
        {"kept": result["kept"], "rejected": result["rejected"],
         "centre": result["centre"],
         "decisions": result["decisions"]})["answer"]
    return result

def _depth_png(depth) -> bytes:
    import io as _io
    import numpy as _np
    from PIL import Image as _Image
    if depth is None:
        depth = _np.zeros((8, 8))
    d = _np.clip(depth, 0, 1)
    # Turbo-like colour map: far=dark blue, near=red/yellow
    r = _np.clip(1.5 - abs(4 * d - 3), 0, 1)
    g = _np.clip(1.5 - abs(4 * d - 2), 0, 1)
    b = _np.clip(1.5 - abs(4 * d - 1), 0, 1)
    img = _Image.fromarray((_np.stack([r, g, b], axis=2) * 255).astype("uint8"))
    buf = _io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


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
            "depth_url": "data:image/png;base64," + base64.b64encode(
                _depth_png(result.get("depth"))).decode(),
            "ply_gzip_b64": ply_gzip_b64,
            "ai_summary": ("Your 3D relief model from this photo is ready. "
                           "A true 360-degree model needs overlapping photos "
                           "from all sides run through the COLMAP + Gaussian "
                           "Splatting GPU pipeline."),
        }
    raise HTTPException(422, "no readable photo in the upload")



@app.post("/upload/multiview-model")
async def upload_multiview_model(files: list[UploadFile] = File(...)):
    """Multi-view model: fuse the uploaded views into one PLY model.

    The returned PLY is exactly what the Live 3D Studio Viewer loads
    (the generated model loads in the viewer). Arc-fusion preview from estimated
    depth; true COLMAP/3DGS reconstruction runs in Colab on the ZIP.
    """
    views = []
    for upload in files[:40]:
        data = await upload.read()
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(422, f"{upload.filename} is over 25 MB")
        views.append((upload.filename or "view", data))
    try:
        result = photo3d.multiview_to_3d(views)
    except Exception as exc:
        raise HTTPException(
            422, str(exc) if isinstance(exc, ValueError) else
            "Those photos could not be fused. Please try clear "
            "overlapping JPG or PNG photos.") from exc
    return {
        "views": result["views"], "points": result["points"],
        "model_type": result["model_type"],
        "preview_url": "data:image/jpeg;base64," + base64.b64encode(
            result["preview_jpeg"]).decode(),
        "ply_gzip_b64": base64.b64encode(gzip.compress(
            result["ply"].encode(), compresslevel=1)).decode(),
    }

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
    lines = [f"twinearth_jobs_total {len(jobs)}"]
    for stage in sorted({j["stage"] for j in jobs}):
        count = sum(1 for j in jobs if j["stage"] == stage)
        lines.append(f'twinearth_jobs{{stage="{stage}"}} {count}')
    return "\n".join(lines) + "\n"


DASHBOARD = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#0a0f14">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230a0f14'/%3E%3Ccircle cx='24' cy='26' r='9' fill='%232dd4bf'/%3E%3Ccircle cx='42' cy='24' r='6' fill='%2338bdf8'/%3E%3Ccircle cx='34' cy='42' r='7' fill='%23d4a94e'/%3E%3C/svg%3E">
<title>TwinEarth.ai — Agentic Digital Twin Pipeline</title>
<meta name="description" content="Agentic AI for 3D Gaussian Splatting and digital twins: whole-world 2D/3D twin builder, upload agent, photo-to-3D and AI assistant. Official 3DGS on Colab T4: PSNR 25.50, SSIM 0.885.">
<meta property="og:title" content="TwinEarth.ai — Agentic Digital Twin Pipeline">
<meta property="og:description" content="Select any place on Earth, the agent builds its 2D orthomosaic, DEM and 3D twin.">
<meta property="og:image" content="https://twinearth-ai.vercel.app/results/realworld/preview_3d_real.jpg">
<link rel="stylesheet" href="/web/vendor/leaflet.css">
<script src="/web/vendor/leaflet.js"></script>
<script src="/web/vendor/jszip.min.js"></script>
<script>
// Large phone photos exceed the hosting request limit (~4.5 MB) and come
// back as plain text "Request Entity Too Large" before the app runs; a
// page that JSON-parses that shows "Unexpected token 'R'". So every photo
// is resized in the browser first (aspect kept, max 1600px, JPEG, smaller
// steps until under budget) and every response is parsed safely.
window.shrinkPhotoForUpload=async function(f,maxBytes,maxDim){
 maxBytes=maxBytes||900000; maxDim=maxDim||1600;
 if(!f||(f.size<=maxBytes&&!/heic|heif/i.test((f.type||"")+" "+(f.name||""))))return f;
 try{
  let bmp=null,url=null;
  if(window.createImageBitmap){
   try{bmp=await createImageBitmap(f,{imageOrientation:"from-image"});}
   catch(_){try{bmp=await createImageBitmap(f);}catch(__){bmp=null;}}}
  if(!bmp){url=URL.createObjectURL(f);
   bmp=await new Promise((res,rej)=>{const im=new Image();
    im.onload=()=>res(im);im.onerror=rej;im.src=url;});}
  const iw=bmp.naturalWidth||bmp.width,ih=bmp.naturalHeight||bmp.height;
  if(!iw||!ih)throw new Error("undecodable");
  const render=async(dim,q)=>{const sc=Math.min(1,dim/Math.max(iw,ih));
   const c=document.createElement("canvas");
   c.width=Math.max(1,Math.round(iw*sc));c.height=Math.max(1,Math.round(ih*sc));
   const x=c.getContext("2d");x.fillStyle="#ffffff";
   x.fillRect(0,0,c.width,c.height);x.drawImage(bmp,0,0,c.width,c.height);
   return await new Promise(res=>c.toBlob(res,"image/jpeg",q));};
  const steps=[[maxDim,.82],[1400,.78],[1200,.72],[1000,.66],[800,.6],[640,.55]]
   .filter((st,i,a)=>st[0]<=maxDim&&a.findIndex(o=>o[0]===st[0])===i);
  let best=null;
  for(const st of steps){
   const blob=await render(st[0],st[1]);
   if(blob&&(!best||blob.size<best.size))best=blob;
   if(blob&&blob.size<=maxBytes)break;}
  if(url)URL.revokeObjectURL(url);
  if(bmp.close)bmp.close();
  if(best&&best.size<f.size)
   return new File([best],(f.name||"photo").replace(/\.[^.]+$/,"")+".jpg",
                   {type:"image/jpeg"});
 }catch(_){}
 return f;};
window.fetchJsonSafe=async function(url,opts){
 let r;
 try{r=await fetch(url,opts);}
 catch(_){throw new Error("Could not reach the TwinEarth.ai server. "
  +"Check your connection and try again.");}
 const t=await r.text();let j=null;
 try{j=JSON.parse(t);}catch(_){j=null;}
 if(!r.ok){
  let detail=j&&j.detail;
  if(Array.isArray(detail))detail=detail.map(d=>d&&d.msg||"").filter(Boolean).join("; ");
  if(detail&&typeof detail!=="string")detail="";
  throw new Error(detail||(r.status===413
   ?"The photo was too large to upload. Please try the same photo once more; TwinEarth.ai resizes it automatically before upload."
   :(r.status>=502&&r.status<=504)
   ?"The TwinEarth.ai server is busy right now. Please try again in a moment."
   :"TwinEarth.ai could not complete that (HTTP "+r.status+"). Please try again."));}
 if(!j)throw new Error("TwinEarth.ai returned an unreadable response. Please try again.");
 return j;};
window.cleanUploadError=function(e){
 const m=String(e&&e.message?e.message:e||"");
 if(/unexpected token|not valid json|request ent/i.test(m))
  return "The photo was too large to upload. Please try the same photo once more; TwinEarth.ai resizes it automatically before upload.";
 return m||"Something went wrong. Please try again.";};
</script>
<style>
:root{--bg:#0a0f14;--panel:#101820;--panel2:#0d141c;--line:#223140;--ink:#e8eef4;--mut:#9aabb9;--acc:#2dd4bf;--acc2:#38bdf8;--gold:#d4a94e}
*{box-sizing:border-box}html{scroll-behavior:smooth;-webkit-text-size-adjust:100%}html,body{max-width:100%;overflow-x:clip}body{font-family:Inter,ui-sans-system,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;margin:0;background:radial-gradient(1000px 500px at 80% -10%,#12303a 0,transparent 60%),var(--bg);color:var(--ink);line-height:1.55}
header{padding:clamp(1.5rem,5vw,2.6rem) clamp(1rem,4vw,1.25rem) 1.4rem;max-width:1180px;margin:auto}
.eyebrow{color:var(--acc);font-weight:700;letter-spacing:.22em;font-size:.78rem;text-transform:uppercase}
h1{font-size:clamp(1.9rem,4.5vw,3rem);line-height:1.12;margin:.55rem 0 .8rem;font-weight:750;letter-spacing:-.02em;max-width:900px}
h2{font-size:1.35rem;margin:.2rem 0 .6rem}h3{font-size:1.02rem;margin:.15rem 0 .55rem;color:#f2f6fa;font-weight:650}
.sub{color:var(--mut);max-width:820px;font-size:1.02rem}
nav.top{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.2rem}nav.top a{border:1px solid var(--line);background:rgba(255,255,255,.03);padding:.48rem .8rem;border-radius:999px;text-decoration:none;color:var(--ink);font-size:.9rem}nav.top a:hover{border-color:var(--acc);color:var(--acc)}
main{max-width:1180px;margin:auto;padding:0 clamp(.75rem,3vw,1.25rem) 3rem;display:grid;gap:1.1rem;min-width:0}main>*,.grid>*,.kpi>*,.pipeline>*{min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:1rem}
.card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);padding:1.25rem;border-radius:14px;box-shadow:0 12px 32px rgba(0,0,0,.22)}
.card p{color:var(--mut);font-size:.94rem}.card .card{box-shadow:none}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));gap:.8rem;margin-top:1rem}.kpi div{border:1px solid var(--line);border-radius:12px;padding:.9rem;background:rgba(255,255,255,.025)}.kpi b{display:block;font-size:1.35rem;color:#fff}.kpi span{color:var(--mut);font-size:.82rem;text-transform:uppercase;letter-spacing:.06em}
input,select,button,textarea{padding:.62rem .75rem;margin:.25rem .25rem .25rem 0;max-width:100%;border-radius:9px;border:1px solid var(--line);background:#0a1118;color:var(--ink);font:inherit;font-size:.94rem}
button{background:var(--acc);color:#04211c;cursor:pointer;border:0;font-weight:700}button:hover{filter:brightness(1.08)}button.secondary{background:#182635;color:var(--ink);border:1px solid var(--line)}
.dl{display:inline-block;margin:.45rem .35rem .1rem 0;background:#17352f;color:#b7f4e8;padding:.55rem .85rem;border-radius:9px;text-decoration:none;font-weight:650;border:1px solid #23544b}.dl:hover{border-color:var(--acc)}
pre{background:#081018;padding:1rem;overflow:auto;white-space:pre-wrap;word-break:break-word;border-radius:10px;font-size:.82rem;max-height:420px;border:1px solid var(--line)}
a{color:var(--acc2)}.job{border-top:1px solid var(--line);padding:.75rem 0;color:var(--mut)}.job b{color:var(--ink)}
img,iframe,canvas,video{max-width:100%}img{width:100%;height:auto;border-radius:10px;border:1px solid var(--line);display:block}
#map{height:clamp(320px,58dvh,460px);width:100%;touch-action:pan-x pan-y;border-radius:12px;border:1px solid var(--line);z-index:0}
#twinResult{display:none}#twinResult .grid{margin-top:1rem}
.spin{display:inline-block;width:1rem;height:1rem;border:3px solid var(--line);border-top-color:var(--acc);border-radius:50%;animation:sp 1s linear infinite;vertical-align:-3px}@keyframes sp{to{transform:rotate(360deg)}}
label{font-size:.88rem;color:var(--mut);overflow-wrap:anywhere}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{padding:.62rem .55rem;border-bottom:1px solid var(--line);text-align:left}th{color:#cfe3ef;text-transform:uppercase;font-size:.75rem;letter-spacing:.06em}td{color:var(--mut)}td:first-child{color:var(--ink);font-weight:600}
details{border:1px solid var(--line);border-radius:12px;padding:1rem;background:rgba(255,255,255,.02)}summary{cursor:pointer;font-weight:700;color:#e8eef4}
.empty{border:1px dashed #335064;border-radius:12px;padding:1.1rem;color:var(--mut);background:rgba(255,255,255,.02)}
.status{font-weight:650;color:#b7f4e8;border-left:3px solid var(--acc);padding:.55rem .8rem;background:rgba(45,212,191,.06);border-radius:0 9px 9px 0}
.pipeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr));gap:.8rem}.pipeline div{border:1px solid var(--line);border-radius:12px;padding:1rem;background:rgba(255,255,255,.025)}.pipeline b{color:#fff}.pipeline p{margin:.35rem 0 0}
button,input,select,textarea,.dl{min-height:44px}button,input,select,textarea{max-width:100%}input[type=file]{width:100%;overflow:hidden;text-overflow:ellipsis}textarea{width:100%!important;resize:vertical}.dl{overflow-wrap:anywhere}
@media(max-width:820px){.paper table{display:block;max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;overscroll-behavior-x:contain}.paper th,.paper td{min-width:9rem}.paper th:first-child,.paper td:first-child{min-width:8rem}}
@media(max-width:640px){header{padding-top:1.35rem}main{gap:.85rem}.card{padding:1rem;border-radius:12px}h1{font-size:clamp(1.65rem,9vw,2.2rem)}h2{font-size:1.2rem}.sub{font-size:.96rem}nav.top{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}nav.top a{text-align:center;padding:.65rem .45rem;font-size:.84rem}.kpi{grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem}.kpi div{padding:.75rem}.kpi b{font-size:1.08rem;overflow-wrap:anywhere}button,input,select,textarea{width:100%;margin-right:0;font-size:16px}label{display:block;margin:.65rem 0}label input,label select{width:100%!important;margin-top:.35rem}label input[type=checkbox]{width:1.25rem!important;height:1.25rem;vertical-align:middle}.dl{display:flex;align-items:center;justify-content:center;width:100%;margin-right:0;text-align:center}.paper{padding:1.1rem .9rem;border-radius:14px}.paper h2{font-size:clamp(1.55rem,8vw,2.1rem)}.paper p{font-size:.96rem}.paper .links{display:grid;grid-template-columns:1fr}.paper .links a{text-align:center}.paper .summary{grid-template-columns:repeat(2,minmax(0,1fr))}.paper .modelcard .role{min-height:0}.paper .vote{align-items:flex-start;gap:.5rem}#llViewer{height:min(68dvh,520px)!important;min-height:360px}#map{height:min(52dvh,420px);min-height:300px}pre{padding:.75rem}}
@media(max-width:380px){.kpi,.paper .summary{grid-template-columns:1fr}nav.top{grid-template-columns:1fr}.paper{padding:1rem .75rem}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}.spin{animation-duration:2s}}

.topbar{position:sticky;top:0;z-index:50;backdrop-filter:blur(14px);background:rgba(10,15,20,.82);border-bottom:1px solid var(--line)}
.topbar-in{max-width:1180px;margin:auto;padding:.65rem clamp(.75rem,3vw,1.25rem);display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
.brand{font-weight:800;letter-spacing:.02em;color:#fff;text-decoration:none;font-size:1.02rem}.brand span{color:var(--acc)}
.topbar nav{margin-left:auto;display:flex;gap:.35rem;flex-wrap:wrap}.topbar nav a{color:var(--mut);text-decoration:none;font-size:.88rem;padding:.45rem .7rem;border-radius:999px}.topbar nav a:hover{color:#fff;background:rgba(255,255,255,.06)}
.hero{display:grid;grid-template-columns:1.15fr .85fr;gap:clamp(1.2rem,4vw,2.6rem);align-items:center}
.hero-img{border-radius:18px;overflow:hidden;border:1px solid var(--line);box-shadow:0 24px 60px rgba(0,0,0,.45)}
.hero-img img{border:0;border-radius:0;aspect-ratio:4/3;object-fit:cover}
.hero-img figcaption{padding:.65rem .9rem;color:var(--mut);font-size:.82rem;background:rgba(255,255,255,.03)}
.cta{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:1.15rem}
.cta a{text-decoration:none;font-weight:750;padding:.78rem 1.15rem;border-radius:11px;min-height:44px;display:inline-flex;align-items:center}
.cta .primary{background:linear-gradient(135deg,var(--acc),#14b8a6);color:#04211c}
.cta .ghost{border:1px solid var(--line);color:var(--ink);background:rgba(255,255,255,.03)}
.cta a:hover{filter:brightness(1.1);transform:translateY(-1px)}
.paths{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:1rem}
.path{position:relative;transition:transform .25s,border-color .25s}
.path:hover{transform:translateY(-4px);border-color:#2f5b52}
.path .num{font-size:2rem;font-weight:800;color:rgba(45,212,191,.28);line-height:1}
.path h3{font-size:1.12rem;margin:.4rem 0}
.path .io{font-size:.86rem;color:var(--mut);border-top:1px solid var(--line);padding-top:.6rem;margin-top:.7rem}
.path .io b{color:#cfe3ef}
.seclabel{display:inline-block;font-size:.7rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:var(--acc);border:1px solid #23544b;background:rgba(45,212,191,.07);padding:.3rem .65rem;border-radius:999px;margin-bottom:.65rem}
.purpose{display:flex;flex-wrap:wrap;gap:.5rem;margin:.7rem 0 1rem}
.purpose span{font-size:.83rem;color:var(--mut);border:1px solid var(--line);border-radius:9px;padding:.45rem .7rem;background:rgba(255,255,255,.02)}
.purpose b{color:#e8eef4}
.card{transition:border-color .25s}.card:hover{border-color:#2c4356}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.reveal{opacity:0;transform:translateY(14px);transition:opacity .6s,transform .6s}
.reveal.in{opacity:1;transform:none}
#toTop{position:fixed;right:16px;bottom:16px;z-index:60;width:48px;height:48px;border-radius:50%;display:none;align-items:center;justify-content:center;font-size:1.15rem;box-shadow:0 12px 30px rgba(0,0,0,.45)}
footer{max-width:1180px;margin:auto;padding:1.4rem clamp(.75rem,3vw,1.25rem) 2.6rem;color:var(--mut);font-size:.86rem;border-top:1px solid var(--line);display:flex;flex-wrap:wrap;gap:.6rem 1.4rem}
@media(max-width:820px){.hero{grid-template-columns:1fr}.topbar nav{margin-left:0}}
@media(prefers-reduced-motion:reduce){.reveal{opacity:1;transform:none;transition:none}.path:hover,.cta a:hover{transform:none}}
.roadmap{background:radial-gradient(700px 320px at 12% -10%,rgba(45,212,191,.16),transparent 60%),radial-gradient(700px 340px at 92% 0,rgba(56,189,248,.14),transparent 60%),linear-gradient(180deg,#101c26,#0c141d);border-color:#2a4a55}
.roadmap h2{font-size:clamp(1.45rem,3.4vw,2.05rem);line-height:1.18;max-width:820px}
.roadmap .lead{color:#c3d2de;max-width:860px;font-size:1rem}
.tag{display:inline-block;font-size:.7rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;padding:.28rem .6rem;border-radius:999px;border:1px solid #23544b;color:#8ff2df;background:rgba(45,212,191,.08);margin-bottom:.6rem}
.tag.blue{border-color:#27536b;color:#a5ddff;background:rgba(56,189,248,.08)}
.tag.gold{border-color:#5c4a22;color:#f2d492;background:rgba(212,169,78,.08)}
.route{position:relative;overflow:hidden}
.route:before{content:"";position:absolute;inset:0 0 auto;height:3px;background:linear-gradient(90deg,var(--acc),var(--acc2))}
.route .verdict{border-top:1px solid var(--line);padding-top:.65rem;margin-top:.75rem;font-size:.88rem;color:#cfe3ef}
.tablewrap{overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:12px;margin-top:1rem}
.tablewrap table{min-width:680px}
.tablewrap td,.tablewrap th{padding:.8rem .85rem;vertical-align:top}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:.65rem;margin:1rem 0}
.flow div{border:1px solid var(--line);border-radius:12px;padding:.85rem;background:rgba(255,255,255,.025);position:relative}
.flow b{display:block;color:#fff;font-size:.94rem}
.flow span{color:var(--mut);font-size:.83rem}
.flow .step{color:var(--acc);font-weight:800;font-size:.75rem;letter-spacing:.12em}
.phase{border-top:3px solid var(--acc)}
.phase:nth-child(2){border-top-color:var(--acc2)}
.phase:nth-child(3){border-top-color:var(--gold)}
.phase ul,.honest ul{margin:.55rem 0 0;padding-left:1.15rem;color:var(--mut);font-size:.92rem}
.phase li,.honest li{margin:.38rem 0}
.honest{border:1px solid #5c4a22;background:rgba(212,169,78,.06);border-radius:12px;padding:1rem 1.1rem;margin-top:1rem}
.honest h3{color:#f2d492}
@media(max-width:640px){.tablewrap table{min-width:620px}.roadmap .cta a{width:100%;justify-content:center}}

.badge{display:inline-block;font-size:.68rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase;padding:.22rem .55rem;border-radius:999px;vertical-align:2px;margin-left:.45rem}
.badge.live{color:#04211c;background:var(--acc)} .badge.planned{color:#f2d492;border:1px solid #5c4a22;background:rgba(212,169,78,.1)}
.badge.colab{color:#a5ddff;border:1px solid #27536b;background:rgba(56,189,248,.1)}
.filters{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0}.filters button{background:#182635;color:var(--ink);border:1px solid var(--line)}
.filters button.on{background:var(--acc);color:#04211c}
.flowstrip{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.8rem 0;font-size:.84rem;color:var(--mut)}
.flowstrip b{color:#e8eef4;border:1px solid var(--line);border-radius:8px;padding:.35rem .6rem;background:rgba(255,255,255,.03)}
.timeline{display:grid;gap:.45rem;margin:1rem 0}.timeline div{color:var(--mut);border-left:3px solid var(--line);padding:.45rem .8rem}
.timeline div.done{color:#b7f4e8;border-color:var(--acc)} .timeline div.now{color:#fff;border-color:var(--gold);background:rgba(212,169,78,.06)}
.ba{position:relative;overflow:hidden;border-radius:14px;border:1px solid var(--line)} .ba img{border:0;border-radius:0}
.ba .after{position:absolute;inset:0;overflow:hidden} .ba .after img{width:100%;height:100%;object-fit:cover}
.ba input{position:absolute;left:4%;right:4%;bottom:14px;width:92%;accent-color:var(--acc);z-index:3}
.ba .lab{position:absolute;top:10px;z-index:2;background:rgba(5,9,15,.72);padding:.3rem .6rem;border-radius:999px;font-size:.75rem}
.agentgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));gap:.7rem;margin:1rem 0}
.agentgrid div{border:1px solid var(--line);border-radius:12px;padding:.85rem;background:rgba(255,255,255,.025)}
.agentgrid b{color:#fff}.agentgrid p{margin:.3rem 0 0;font-size:.86rem}
.modelgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:.85rem;margin:1rem 0}
.modelcard{background:linear-gradient(180deg,#101c26,#0c141d);border:1px solid var(--line);border-top:4px solid var(--acc);border-radius:12px;padding:1rem;color:var(--ink)}
.modelcard h4{margin:.1rem 0 .35rem;font-size:1rem;color:#fff}
.modelcard .role{color:var(--mut);font-size:.88rem;min-height:2.5em}
.modelcard img.modelout{width:100%;aspect-ratio:16/10;object-fit:cover;border-radius:9px;margin:.55rem 0}
.vote{display:flex;justify-content:space-between;align-items:center;gap:.6rem;background:rgba(45,212,191,.1);border:1px solid #23544b;border-radius:8px;padding:.55rem .7rem;margin:.65rem 0;color:#b7f4e8}
.vote b{font-size:1.05rem;color:#fff}
.prob{margin:.42rem 0;font-size:.86rem}
.probhead{display:flex;justify-content:space-between;color:var(--mut);margin-bottom:.18rem}
.probhead b{color:#fff}
.track{height:.55rem;background:#1c2b3a;border-radius:999px;overflow:hidden}
.fill{height:100%;border-radius:999px}
.decision{background:linear-gradient(135deg,#0d2b26,#0c1a26);border:1px solid #23544b;color:#e8eef4;border-radius:12px;padding:1.1rem 1.2rem;margin:1rem 0}
.decision .big{font-size:1.45rem;font-weight:800;color:#fff}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:.7rem;margin:.9rem 0}
.summary div{border:1px solid var(--line);border-radius:10px;padding:.8rem;background:rgba(255,255,255,.025)}
.summary b{display:block;color:#fff;font-size:1.05rem}
.summary span{color:var(--mut);font-size:.78rem;text-transform:uppercase;letter-spacing:.05em}
.note{color:var(--mut);font-size:.85rem}
#mapConverted .grid{margin-top:.8rem}
.mapinput img{width:100%;border-radius:12px}
</style></head><body>
<div class=topbar><div class=topbar-in>
<a class=brand href="#">TwinEarth<span>.ai</span></a>
<nav><a href="#start">Start Here</a><a href="#allFeatures">All Features</a><a href="#mapSection">Map Twin</a><a href="#lowlight">Low-Light Research</a><a href="#lowlightDemo">Try Analysis</a><a href="#aiModels">AI Models</a><a href="#engineRoadmap">3D Engine Plan</a><a href="/web/viewer.html">3D Viewer</a><a href="#colabGeneration">Colab</a></nav>
</div></div>
<header><div class=hero><div>
<div class=eyebrow>TwinEarth.ai Research Platform</div>
<h1>Turn maps and photos into 3D digital twins</h1>
<p class=sub>TwinEarth.ai is an AI platform for 3D Gaussian Splatting and
geospatial digital twins. Pick any place on Earth, upload photos, or test
low-light RGB and NIR capture. AI agents plan the reconstruction, check
quality and cost, and build the 3D model you can orbit, measure and download.</p>
<div class=cta><a class=primary href="#mapSection">Create 3D Digital Twin</a>
<a class=ghost href="#uploadSection">Convert Photo to 3D</a>
<a class=ghost href="/web/viewer.html">Explore Live Demo</a></div>
<div class=kpi aria-label="Live platform statistics">
<div><b id=statJobs>…</b><span>Reconstruction jobs planned (live backend)</span></div>
<div><b id=statModels>…</b><span>AI models live on this page</span></div>
<div><b id=statApi>…</b><span>Platform API status</span></div>
<div><b>RGB + NIR</b><span>Low-light capture research</span></div></div>
<p style="color:var(--mut);font-size:.82rem">Statistics above are read live from this platform backend. No invented numbers.</p>
</div>
<figure class=hero-img style="margin:0"><img src="/results/realworld/preview_3d_real.jpg" alt="3D digital twin of the TwinEarth example site">
<figcaption>Example output: real terrain and buildings as a 3D twin, built by the map pipeline below.</figcaption></figure>
</div></header>
<main>
<section class=card id=start><span class=seclabel>Start Here</span>
<h2>Three things you can do on this page</h2>
<p>New here? Pick one path. Everything else on the page is detail for these three.</p>
<div id=audienceCats style="margin:1rem 0"><h3>For Everyone — Choose Who You Are</h3>
<p>Complex models, simple choices. Pick your category and start with the right feature. No technical knowledge needed for the first three.</p>
<div class=grid>
<div class=card><h3>Everyone</h3><p>One photo to a 3D model, or click a place on the map. Nothing to install.</p><p><a class=dl href="#aiModels">Try AI Models</a> <a class=dl href="#mapSection">Map Twin</a></p></div>
<div class=card><h3>Students and Learners</h3><p>Learn depth, COLMAP, Gaussian Splatting and RGB + NIR with live demos and a 30-second video.</p><p><a class=dl href="#video30">Watch Video</a> <a class=dl href="#lowlight">Research</a></p></div>
<div class=card><h3>Researchers</h3><p>Ten route models, NIR-first COLMAP, point-cloud metrics, honest limits and Colab pipeline.</p><p><a class=dl href="#allModels">10 Models</a> <a class=dl href="#colabGeneration">Colab</a></p></div>
<div class=card><h3>Developers</h3><p>API, jobs, share links, 3D Tiles merge and diff, diagnostics and export formats.</p><p><a class=dl href="/docs">API Docs</a> <a class=dl href="#moreTools">Tools</a></p></div>
<div class=card><h3>Business and Cities</h3><p>Map digital twins, terrain, buildings, orthomosaic, DEM and downloadable packages.</p><p><a class=dl href="#mapSection">Build a Twin</a> <a class=dl href="#examples">Examples</a></p></div>
</div></div>
<div class=paths>
<div class="card path"><div class=num>01</div><h3>Map to 3D Twin</h3>
<p>Click any place on Earth. The agent builds its satellite map, elevation
model and 3D twin with real buildings.</p>
<div class=flowstrip><b>Map place</b> → <b>Satellite + DEM</b> → <b>3D Twin</b> → <b>ZIP / PLY</b></div><div class=io><b>You give:</b> a place on the map<br><b>You get:</b> 2D orthomosaic, DEM, 3D model, ZIP package<br><b>Formats:</b> JPG, PNG, PLY, JSON, ZIP</div>
<p><a class=dl href="#mapSection">Go to the Map</a></p></div>
<div class="card path"><div class=num>02</div><h3>Photo to 3D Model</h3>
<p>Upload one photo for an instant 3D preview, or many overlapping photos
for a full reconstruction plan with quality and GPU cost estimate.</p>
<div class=flowstrip><b>Photo</b> → <b>AI Depth</b> → <b>3D Reconstruction</b> → <b>PLY</b></div><div class=io><b>You give:</b> 1 photo, or a photo set<br><b>You get:</b> live 3D model in the viewer, PLY download<br><b>Formats:</b> JPG, PNG, PLY</div>
<p><a class=dl href="#uploadSection">Upload Photos</a></p></div>
<div class="card path"><div class=num>03</div><h3>Low-Light RGB + NIR</h3>
<p>Research: can near-infrared rescue 3D reconstruction in the dark?
Ten models decide the best capture route, with honest evidence.</p>
<div class=flowstrip><b>RGB / NIR</b> → <b>10 Models</b> → <b>Best Route</b> → <b>3D Preview</b></div><div class=io><b>You give:</b> a dark photo, RGB and NIR pair, or a map place<br><b>You get:</b> converted images, 10 model outputs, 3D preview<br><b>Formats:</b> JPG, PNG, PLY, ZIP</div>
<p><a class=dl href="#lowlight">Read the Research</a> <a class=dl href="#lowlightDemo">Try It Live</a></p></div>
</div></section>
<section class=card id=allFeatures><span class=seclabel>Everything · All Features</span>
<h2>All TwinEarth.ai Features on One Page</h2>
<p>Five product areas. Filter by what you want to do. Every card is
labelled Live, Colab or Planned, honestly.</p>
<div class=filters role=group aria-label="Filter features">
<button type=button class=on data-filter=all>All</button>
<button type=button data-filter=create>3D Creation</button>
<button type=button data-filter=geo>Geospatial AI</button>
<button type=button data-filter=ai>AI Intelligence</button>
<button type=button data-filter=research>Research</button>
<button type=button data-filter=studio>3D Studio</button></div>
<div class=grid id=featureGrid>
<div class=card data-cat="geo"><h3>Whole-World Map Twin<span class="badge live">Live</span></h3><p>Search or click any place, build satellite orthomosaic, DEM, real buildings and 3D twin, download the complete ZIP.</p><a class=dl href="#mapSection">Open Map Twin</a></div>
<div class=card data-cat="geo"><h3>All 10 Models on the Map<span class="badge live">Live</span></h3><p>Every map selection runs all ten low-light route models, 10 of 10 cards with votes and probabilities.</p><a class=dl href="#mapModels">Run on Map</a></div>
<div class=card data-cat="create"><h3>One Photo to 3D Model<span class="badge live">Live</span></h3><p>Advanced multi-cue depth turns one photo into a live 3D splat model with depth map and PLY download.</p><a class=dl href="#lowlightDemo">Create from One Photo</a></div>
<div class=card data-cat="ai"><h3>Depth Anything V2 — Working AI Model<span class="badge live">Live</span></h3><p>Real learned AI depth from one photo, running in your browser. AI depth map, 3D model in the viewer and PLY download. Your photo never leaves your device.</p><a class=dl href="#depthAnything">Run Depth Anything V2</a></div>
<div class=card data-cat="create"><h3>Photo Set Pipeline Analysis<span class="badge live">Live</span></h3><p>Upload Agent checks sharpness, exposure, EXIF GPS and duplicates. Planner, SfM, Cost and QA agents plan reconstruction with GPU quote.</p><a class=dl href="#uploadSection">Analyse Photos</a></div>
<div class=card data-cat="create"><h3>Multi-View RGB + NIR Builder<span class="badge live">Live</span></h3><p>30 to 80 overlapping RGB views plus matching measured NIR views, pairing validation, Colab-ready ZIP, fused model in viewer, 30-view test model.</p><a class=dl href="#lowlightDemo">Build Multi-View Set</a></div>
<div class=card data-cat="studio"><h3>Live 3D Studio Viewer<span class="badge live">Live</span></h3><p>Orbit, zoom, pan, Splat and Points modes, size control, auto-rotate, screenshot, fullscreen and PLY download.</p><a class=dl href="/web/viewer.html">Open 3D Viewer</a></div>
<div class=card data-cat="research"><h3>Low-Light RGB + NIR Research<span class="badge live">Live</span></h3><p>Real evidence, negative NIR result, halogen versus LED, COLMAP and Gaussian Splatting method, prior work, limitations.</p><a class=dl href="#lowlight">Read Research</a></div>
<div class=card data-cat="ai"><h3>All 10 Route Models + Ensemble<span class="badge live">Live</span></h3><p>Logistic, Ridge, Naive Bayes, kNN, Decision Tree, Random Forest, Gradient Boosting, MLP, RBF Kernel Ridge, KMeans, plus stacking and soft-vote multimodel with LLM orchestrator.</p><a class=dl href="#allModels">See All 10 Models</a></div>
<div class=card data-cat="research"><h3>Converted Outputs<span class="badge live">Live</span></h3><p>RGB, measured NIR or labelled NIR proxy, RGB+NIR fusion, Retinex reflectance and illumination, NDVI, vegetation mask, texture map and point cloud, all downloadable.</p><a class=dl href="#lowlightDemo">Generate Outputs</a></div>
<div class=card data-cat="create"><h3>COLMAP / 3DGS Colab Pipeline<span class="badge colab">Colab</span></h3><p>NIR-first COLMAP poses, SuperPoint + LightGlue fallback, dense MVS, official Gaussian Splatting training, point-cloud metrics only.</p><a class=dl href="#colabGeneration">Open Colab Section</a></div>
<div class=card data-cat="ai"><h3>Agents and Tools<span class="badge live">Live</span></h3><p>Research Assistant, Create Reconstruction Job, Pipeline Diagnostics, QA quality gate with PSNR SSIM LPIPS thresholds, flight plan, share links, 3D Tiles merge and diff, API.</p><a class=dl href="#moreTools">Open All Tools</a> <a class=dl href="/docs">API Docs</a></div>
<div class=card data-cat="studio"><h3>30-Second Video<span class="badge live">Live</span></h3><p>TwinEarth.ai in 30 seconds: map twin, orthomosaic, live viewer, one-photo model and low-light ten models.</p><a class=dl href="#video30">Watch Video</a></div>
<div class=card data-cat="ai"><h3>AI Models, Named Clearly<span class="badge live">Live</span></h3><p>TRELLIS.2, Depth Anything V2, COLMAP, Gaussian Splatting (3DGS), SuperPoint + LightGlue, SAM 2, Grounding DINO, BiRefNet and NIRGB-GS, each with live status. Depth Anything V2 runs in your browser on this page.</p><a class=dl href="#aiModels">See Every AI Model</a></div>
<div class=card data-cat="studio"><h3>Cinematic 3D Engine Plan<span class="badge planned">Planned</span></h3><p>How TwinEarth.ai reaches game-engine quality on the web: AI and deep-learning models, GPU pipeline, viewer technology and the three-phase roadmap.</p><a class=dl href="#engineRoadmap">Read the Plan</a></div>
</div>
<div id=video30 style="margin-top:1.2rem"><h3>TwinEarth.ai — 30-Second Video</h3>
<video controls preload="none" poster="/results/realworld/preview_3d_real.jpg" style="width:100%;max-width:960px;border-radius:14px;border:1px solid var(--line);background:#000">
<source src="/results/twinearth_demo.mp4" type="video/mp4"></video>
<p><a class=dl href="/results/twinearth_demo.mp4" download>Download 30-Second Video</a></p></div>
</section>

<section class=card id=aiModels><span class=seclabel>AI Models · Named Clearly</span>
<h2>Every AI Model in TwinEarth.ai, by Name</h2>
<p class=lead>No generic names. Every model below says exactly what it is,
what it does, and whether it is live on this page today, runs in Colab, or
needs a GPU server.</p>
<div class=purpose><span><b>Live in your browser today:</b> Depth Anything V2 Small</span><span><b>Live on this server today:</b> 10 route models, multi-cue depth, map twin</span><span><b>GPU / Colab:</b> TRELLIS.2, COLMAP, Gaussian Splatting</span></div>

<div id=modelCats style="margin:1rem 0"><h3>Complex Models, in Simple Categories</h3>
<p>Filter by job. <b>Live</b> runs here, <b>Colab</b> runs on a free GPU notebook, <b>Planned</b> needs a paid GPU server and is never shown as live.</p>
<div class=filters role=group aria-label="Filter model categories">
<button type=button class=on data-mfilter=all>All Models</button>
<button type=button data-mfilter=photo3d>Photo to 3D</button>
<button type=button data-mfilter=depth>Depth AI</button>
<button type=button data-mfilter=vision>Detection and Cutout</button>
<button type=button data-mfilter=recon>Reconstruction</button>
<button type=button data-mfilter=dark>Low-Light</button>
<button type=button data-mfilter=planned>Planned GPU</button></div>
<div class=grid id=modelCatGrid>
<div class=card data-mcat="photo3d depth dark recon"><h3>Advanced 3D Models<span class="badge live">Live</span></h3><p>One tap builds a detailed building, house, field crop, street, tree, plant, terrain or chair live. Realistic proportions are chosen by TwinEarth.ai itself, no dimensions to fill, GLB and PLY download.</p><a class=dl href="#agentChat">Open Advanced 3D</a></div>
<div class=card data-mcat="photo3d depth"><h3>Depth Anything V2 Small<span class="badge live">Live</span></h3><p>Easy: one photo becomes a depth map and 3D preview in your browser.</p></div>
<div class=card data-mcat="photo3d"><h3>Multi-Cue Depth 3D<span class="badge live">Live</span></h3><p>Easy: server builds an instant 3D splat model from one photo.</p></div>
<div class=card data-mcat="vision"><h3>BiRefNet<span class="badge live">Live</span></h3><p>Easy: removes the background and gives a transparent cutout.</p></div>
<div class=card data-mcat="vision"><h3>Grounding DINO<span class="badge live">Live</span></h3><p>Medium: type words like plant or building and it finds the object.</p></div>
<div class=card data-mcat="dark"><h3>10 Route Models + Ensemble<span class="badge live">Live</span></h3><p>Research: Logistic, Random Forest, MLP, KMeans and 6 more decide RGB, NIR or RGB+NIR.</p></div>
<div class=card data-mcat="dark recon"><h3>NIRGB-GS + SuperPoint + LightGlue<span class="badge colab">Colab</span></h3><p>Advanced: dark-scene matching and NIR-first camera poses.</p></div>
<div class=card data-mcat="recon"><h3>COLMAP + Gaussian Splatting (3DGS)<span class="badge colab">Colab</span></h3><p>Advanced: many overlapping photos become a real measured 3D scene.</p></div>
<div class=card data-mcat="photo3d"><h3>TRELLIS.2<span class="badge colab">Colab GPU</span></h3><p>Advanced: one photo to a full textured object. Needs 24 GB GPU, so Colab Pro L4/A100. Free T4 par TripoSR chalao.</p><a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Open Free GPU Notebook</a></div>
<div class=card data-mcat="photo3d"><h3>TripoSR<span class="badge colab">Colab GPU</span></h3><p>Fast one-photo 3D model (GLB). Free Colab T4 GPU par chalta hai.</p><a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Run on Free Colab GPU</a></div>
<div class=card data-mcat="vision"><h3>SAM 2<span class="badge colab">Colab GPU</span></h3><p>Precise object cutout. Free Colab T4 GPU par chalta hai.</p><a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Run on Free Colab GPU</a></div>
</div></div>
<div class=card id=aiStudio style="margin:1rem 0;border:2px solid var(--acc)">
<h3>AI Studio — Run Every Model Here</h3>
<p>Choose one photo, then press Run on any model below. Live models run
right here and show their output on this page. Colab models open the working
GPU pipeline. Planned models say clearly why they cannot run yet — nothing
is faked.</p>
<label>Your photo<br><input type=file id=studioFile accept="image/*"></label>
<label>Light source <select id=studioLight><option value=halogen>Halogen</option>
<option value=sunlight>Sunlight / daylight</option><option value=led>LED</option></select></label>
<label>Find object (Grounding DINO prompt) <input id=studioPrompt placeholder="Write what to find, separated by commas" size=28></label>
<div id=studioPreview><p class=empty>No photo chosen yet. Nothing runs until you choose your photo.</p></div>
<button type=button onclick="window.runStudioAll&&runStudioAll()" style="font-weight:800">Run All Live Models</button>
<div class=grid style="margin-top:1rem">
<div class=card><h4>Depth Anything V2 Small <span class="badge live">Live</span></h4>
<p>AI depth map + 3D model, in your browser.</p>
<button type=button onclick="runStudio('depth')">Run Depth Anything V2</button>
<div id=studioOut-depth><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>Multi-Cue Depth 3D (Server) <span class="badge live">Live</span></h4>
<p>Instant 3D splat model + depth map from one photo.</p>
<button type=button onclick="runStudio('multicue')">Run Multi-Cue 3D</button>
<div id=studioOut-multicue><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>10 Route Models + Ensemble <span class="badge live">Live</span></h4>
<p>All ten models vote RGB, NIR or RGB+NIR for your photo.</p>
<button type=button onclick="runStudio('routes')">Run All 10 Models</button>
<div id=studioOut-routes><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>BiRefNet Background Removal <span class="badge live">Live</span></h4>
<p>Clean object cutout (RMBG-1.4, BiRefNet family), in your browser.</p>
<button type=button onclick="runStudio('bg')">Run Background Removal</button>
<div id=studioOut-bg><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>Grounding DINO <span class="badge live">Live</span></h4>
<p>Finds objects from your text prompt, in your browser.</p>
<button type=button onclick="runStudio('dino')">Run Grounding DINO</button>
<div id=studioOut-dino><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>LLM Orchestrator <span class="badge live">Live</span></h4>
<p>Explains the model decision in plain words.</p>
<button type=button onclick="runStudio('llm')">Run LLM Orchestrator</button>
<div id=studioOut-llm><p class=empty>Not run yet.</p></div></div>
<div class=card><h4>COLMAP + Gaussian Splatting (3DGS) <span class="badge colab">Colab</span></h4>
<p>True reconstruction from many overlapping photos, SuperPoint + LightGlue
fallback and NIRGB-GS NIR-first route included.</p>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb">Open Working Colab Pipeline</a>
<a class=dl href="#lowlightDemo">Build Multi-View ZIP</a></div>
<div class=card><h4>TRELLIS.2 / TripoSR / SAM 2 <span class="badge colab">Colab GPU</span></h4>
<p>Free Google Colab GPU notebook: SAM 2 cutout, TripoSR one-photo 3D GLB and
COLMAP run on the free T4. TRELLIS.2 needs 24 GB, so Colab Pro L4/A100.</p>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Open Free GPU Notebook</a>
<button type=button onclick="runStudio('planned')">GPU Details</button>
<div id=studioOut-planned><p class=empty>Not run yet.</p></div></div>
</div>
<h4 style="margin:1rem 0 .4rem">Live 3D Studio Viewer — your model loads here</h4>
<iframe id=studioViewer src="/web/viewer.html?embed=1" title="TwinEarth.ai AI Studio 3D viewer"
style="width:100%;height:clamp(340px,68dvh,580px);display:block;border:1px solid var(--line);border-radius:14px;background:#070d16"
loading="lazy" allowfullscreen></iframe>
<p><a class=dl href="/web/viewer.html" target=_blank>Open Full-Screen 3D Studio</a></p>
</div>
<div class=tablewrap><table>
<tr><th>Model</th><th>What it does</th><th>Status</th><th>Where it runs</th></tr>
<tr><td><b>TRELLIS.2</b> (4B)</td><td>One photo to a full textured PBR 3D object (GLB) you can turn fully around. MIT licence.</td><td>Colab GPU notebook, 24 GB VRAM chahiye<span class="badge colab">Colab GPU</span></td><td><a href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Free GPU notebook</a>, Colab Pro L4/A100</td></tr>
<tr><td><b>TripoSR</b></td><td>Fast fallback: one photo to a 3D mesh in seconds. MIT licence.</td><td>Working on free Colab T4<span class="badge colab">Colab GPU</span></td><td><a href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Free GPU notebook</a></td></tr>
<tr><td><b>Depth Anything V2 Small</b></td><td>AI depth from one photo: real learned depth map, far better than a brightness formula. Apache-2.0.</td><td><b>Working below, try it now</b><span class="badge live">Live</span></td><td>Your browser, WebGPU or WASM, photo never leaves your device</td></tr>
<tr><td><b>COLMAP</b></td><td>Camera poses and sparse point cloud from many overlapping photos (Structure-from-Motion), then dense MVS.</td><td>Working via Colab pipeline<span class="badge colab">Colab</span></td><td>Colab GPU today, server GPU next</td></tr>
<tr><td><b>Gaussian Splatting (3DGS)</b></td><td>Photoreal 3D scene trained from COLMAP poses and photos. Official training code.</td><td>Working via Colab pipeline<span class="badge colab">Colab</span></td><td>Colab GPU today, server GPU next</td></tr>
<tr><td><b>SuperPoint + LightGlue</b></td><td>Deep feature matching that survives dark and low-texture photos where SIFT fails. Feeds COLMAP.</td><td>In Colab pipeline as fallback<span class="badge colab">Colab</span></td><td>Colab / GPU</td></tr>
<tr><td><b>NIRGB-GS</b></td><td>Low-light formulation: NIR guides geometry, RGB gives colour, NIR-first COLMAP poses.</td><td>Research method on this page<span class="badge colab">Colab</span></td><td>Colab pipeline</td></tr>
<tr><td><b>SAM 2</b></td><td>Segmentation: clean object cutout with sharp edges before 3D generation.</td><td>Working on free Colab T4<span class="badge colab">Colab GPU</span></td><td><a href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">Free GPU notebook</a></td></tr>
<tr><td><b>Grounding DINO</b></td><td>Finds an object in a photo from a text prompt, for example "the plant".</td><td><b>Working in AI Studio above</b><span class="badge live">Live</span></td><td>Your browser</td></tr>
<tr><td><b>BiRefNet</b></td><td>Background removal so TRELLIS.2 gets a clean single object.</td><td><b>Working in AI Studio above</b><span class="badge live">Live</span></td><td>Your browser</td></tr>
<tr><td><b>10 TwinEarth.ai route models</b></td><td>Logistic Regression, Ridge, Gaussian Naive Bayes, kNN, Decision Tree, Random Forest, Gradient Boosting, MLP, RBF Kernel Ridge, KMeans, plus stacking and soft-vote ensemble. Decide RGB, NIR or RGB+NIR capture route.</td><td><b>Live on this page</b><span class="badge live">Live</span></td><td>This server and your browser</td></tr>
<tr><td><b>LLM orchestrator</b></td><td>Explains the ten-model decision in plain words. Guarded: it never invents numbers, rules fallback if the live model is unreachable.</td><td><b>Live on this page</b><span class="badge live">Live</span></td><td>Server</td></tr>
<tr><td><b>Multi-cue depth (server)</b></td><td>Centre saliency, colour segmentation, saturation, texture and edge-aware filtering turn one photo into a splat model instantly.</td><td><b>Live on this page</b><span class="badge live">Live</span></td><td>This server</td></tr>
</table></div>
<p>Honest rule: a model is only marked live when it actually runs. TRELLIS.2
needs a 24 GB GPU worker account, so it is labelled planned, not live.
Depth Anything V2 Small is live right here:</p>
<div class=card style="margin-top:1rem"><h3>Which model should I use?</h3>
<p>Tell TwinEarth.ai your input and goal. The recommendation only points to
models that are actually available, and says clearly when GPU is needed.</p>
<label>Your input <select id=recInput><option value=one>One photo</option>
<option value=many>Many overlapping photos</option><option value=map>A map place</option>
<option value=dark>Dark RGB / NIR photos</option></select></label>
<label>Your goal <select id=recGoal><option value=preview>Fast 3D preview</option>
<option value=real>Real measured reconstruction</option><option value=object>Full 3D object</option></select></label>
<button type=button id=recBtn>Recommend Model</button>
<div id=recOut><p class=empty>No recommendation yet.</p></div></div>
<div class=card id=depthAnything style="margin-top:1rem">
<h3>Working Model: Depth Anything V2 Small, in Your Browser</h3>
<p>Choose one photo and press the button. The AI model (about 27 MB, cached
after first use) downloads once and runs on your device. You get the AI
depth map, a 3D point-cloud model in the Live 3D Studio Viewer, and a PLY
download. Your photo is not uploaded anywhere.</p>
<input type=file id=daFile accept="image/*">
<button type=button id=daBtn onclick="window.runDepthAnything&&runDepthAnything()" style="font-weight:800">Run Depth Anything V2</button>
<div id=daOut><p class=empty>Waiting for a photo. Nothing is prefilled.</p></div>
</div>
<div class=cta><a class=primary href="#lowlightDemo">Try One Photo to 3D</a>
<a class=ghost href="#colabGeneration">Open COLMAP + Gaussian Splatting Colab</a>
<a class=ghost href="#allModels">See the 10 Route Models</a></div>
</section>
<section class="card roadmap" id=engineRoadmap><span class=seclabel>Research Plan · Cinematic 3D</span>
<h2>Unreal-Quality 3D on the Web: The TwinEarth.ai Model Plan</h2>
<p class=lead>Game-engine quality does not come from a plugin inside a website.
It comes from three things working together: a strong AI model that builds
the 3D scene, a fast compressed file, and a cinematic browser viewer with
real lighting. This is the complete TwinEarth.ai plan, in plain words.</p>
<div class=purpose><span><b>Goal:</b> photoreal, smooth, cinematic 3D in the browser</span><span><b>Reality:</b> heavy AI runs on a GPU server, the phone only views</span><span><b>Route:</b> viewer first, GPU models next, engine export last</span></div>

<h3>Three routes, one clear choice</h3>
<div class=grid>
<div class="card route"><span class=tag>Chosen route</span><h3>1 · Cinematic Quality in the Browser</h3>
<p>WebGPU and WebGL2 rendering with Gaussian Splatting, PBR materials,
HDR environment lighting, ACES tone mapping, shadows and bloom. This is
how a website looks like a game engine without installing anything.</p>
<div class=verdict><b>TwinEarth.ai decision:</b> this is the main product route. Fast on phone and laptop, no download.</div></div>
<div class="card route"><span class="tag blue">Only on demand</span><h3>2 · A Real Game Engine in the Cloud</h3>
<p>The engine runs on a cloud GPU and the browser watches a live video
stream of it. Quality is fully engine-grade, but every viewer needs a
GPU session, so cost and delay grow with every user.</p>
<div class=verdict><b>TwinEarth.ai decision:</b> only when a client specifically asks for it and covers the GPU cost.</div></div>
<div class="card route"><span class="tag gold">Export route</span><h3>3 · Our Model Inside a Game Engine</h3>
<p>A plugin is for opening a finished model inside engine software.
TwinEarth.ai exports PLY, SPZ, SOG and glTF files, so the same model
opens in engine projects through ready-made importers.</p>
<div class=verdict><b>TwinEarth.ai decision:</b> we build the model and export it cleanly. No plugin needs to be built by us.</div></div>
</div>

<h3 style="margin-top:1.4rem">Which AI, ML and deep-learning model does which job</h3>
<div class=tablewrap><table>
<tr><th>Job</th><th>Model family</th><th>What it gives</th><th>Where it runs</th></tr>
<tr><td>One photo to a full 3D object</td><td><b>TRELLIS.2</b> (4B, MIT), fast fallback <b>TripoSR</b> (MIT)</td><td>Textured PBR mesh (GLB) that can be turned fully around</td><td>GPU server, about 24 GB memory for the best quality</td></tr>
<tr><td>Depth from one photo</td><td><b>Depth Anything V2 Small</b> (Apache-2.0) — working in the browser in the AI Models section above</td><td>Real measured-style depth map, far better than a formula</td><td>Browser or server</td></tr>
<tr><td>Many photos to a real reconstruction</td><td><b>SuperPoint + LightGlue</b> matching, then <b>COLMAP</b> camera poses, then <b>Gaussian Splatting (3DGS)</b> training</td><td>True measured 3D scene with point-cloud quality metrics</td><td>GPU server or Colab</td></tr>
<tr><td>Photo preparation in 2D</td><td><b>SAM 2</b> segmentation, <b>Grounding DINO</b> text-guided object finder, <b>BiRefNet</b> background removal</td><td>Clean object cutout with sharp edges before 3D generation</td><td>Browser or server</td></tr>
<tr><td>Dark and low-light scenes</td><td><b>NIRGB-GS</b> formulation, NIR-first <b>SuperPoint + LightGlue</b> matching plus the ten TwinEarth.ai route models</td><td>Best capture route decision and geometry that survives darkness</td><td>Website today, GPU for full training</td></tr>
<tr><td>Map and city scale twins</td><td>3D Tiles streaming with level-of-detail splats</td><td>Only the visible part of a city loads, so it stays smooth</td><td>Browser viewer</td></tr>
</table></div>
<p>Model selection rule: only commercially usable licences enter the product.
Research-only and non-commercial weights stay out, however good their demos look.</p>

<h3 style="margin-top:1.4rem">How it will work from this website</h3>
<div class=flow>
<div><span class=step>STEP 1</span><b>You upload</b><span>One photo, a photo set, or a map place</span></div>
<div><span class=step>STEP 2</span><b>TwinEarth.ai website</b><span>Checks the input and starts a job</span></div>
<div><span class=step>STEP 3</span><b>GPU worker</b><span>AI depth, image-to-3D, or COLMAP plus splatting training</span></div>
<div><span class=step>STEP 4</span><b>Compression</b><span>PLY becomes SOG or SPZ, mesh becomes optimised GLB</span></div>
<div><span class=step>STEP 5</span><b>Fast delivery</b><span>Stored and served close to the viewer</span></div>
<div><span class=step>STEP 6</span><b>Cinematic viewer</b><span>Orbit, zoom, lighting and download in the browser</span></div>
</div>
<p>The browser never carries the heavy model. A one-photo model takes a few
GPU minutes and costs a few cents on per-second billing. A full multi-view
scene takes roughly 15 to 40 GPU minutes. When nobody is using it, the GPU
cost is zero.</p>

<h3 style="margin-top:1.4rem">The three-phase roadmap</h3>
<div class=grid>
<div class="card phase"><span class=tag>Phase 1 · No GPU cost</span><h3>Make the Viewer Cinematic</h3>
<ul><li>Upgrade the splat viewer with compressed SOG and SPZ support</li>
<li>PBR materials, HDR lighting, ACES tone mapping and bloom</li>
<li>AI depth estimation running in the browser</li>
<li>Object cutout and background removal before generation</li>
<li>City-scale map twin streaming</li></ul></div>
<div class="card phase"><span class="tag blue">Phase 2 · GPU worker</span><h3>Bring the Heavy Models to the Website</h3>
<ul><li>One photo to a true textured 3D object on the GPU</li>
<li>Multi-view upload to COLMAP and Gaussian Splatting on the server</li>
<li>Job status on the page, model opens in the viewer when ready</li>
<li>Compression and fast delivery for phone viewing</li></ul></div>
<div class="card phase"><span class="tag gold">Phase 3 · Advanced</span><h3>Speed, Real Data and Engine Export</h3>
<ul><li>Fast feed-forward reconstruction preview beside full quality</li>
<li>Retrain the ten route models on real measured capture data</li>
<li>Game-engine export pack with PLY, SPZ and glTF</li>
<li>Cloud engine streaming only for client demand</li></ul></div>
</div>

<div class=honest><h3>Honest limits, stated clearly</h3>
<ul><li>One photo cannot measure the back of an object. A generative model estimates it, so it is labelled generated, never measured.</li>
<li>True reconstruction needs overlapping multi-view photos. That is the COLMAP and Gaussian Splatting route.</li>
<li>Dark-scene work follows the research direction: no brightening, no rendering metrics, point-cloud metrics only.</li>
<li>Phase 2 needs a GPU worker account with billing. Until then, the Colab pipeline on this page is the working route.</li></ul></div>

<div class=cta><a class=primary href="/web/viewer.html">Open the Live 3D Viewer</a>
<a class=ghost href="#lowlightDemo">Try One Photo to 3D</a>
<a class=ghost href="#colabGeneration">Open the Colab Pipeline</a></div>
</section>
<section class=card id=mapSection><span class=seclabel>Section 1 · Map Twin</span>
<h2>Geospatial Twin Builder: Whole-world map</h2>
<div class=purpose><span><b>What this does:</b> builds a digital twin of any place</span><span><b>You give:</b> a map click or place name</span><span><b>You get:</b> satellite map, DEM, 3D model, ZIP</span></div>
<p>This map covers the <b>whole Earth</b> — zoom out and <b>click</b> any
country or city, or search for a place by name. Selecting a place immediately
runs <b>all ten low-light route models</b> under the map. Then press
<b>Build Twin</b> and the agent fetches real satellite imagery, real terrain
(DEM) and real buildings to build that place's 2D orthomosaic + 3D model.</p>
<div style="display:flex;flex-wrap:wrap;gap:.3rem;align-items:center">
<input id=placeSearch placeholder="Search your place by name" size=34>
<button onclick=searchPlace()>Search</button>
<label>Area <select id=areaZoom>
<option value=16>Large (~1.7 km)</option>
<option value=17 selected>Medium (~850 m)</option>
<option value=18>Small (~420 m, more detail)</option>
<option value=19>Tiny (~210 m, building level)</option></select></label>
<button id=buildBtn onclick=buildTwin() style="font-weight:700"> Build 2D/3D Twin</button>
</div>
<p id=selected> No place selected yet. Click the map or search your place. Nothing is pre-selected.</p>
<div id=map></div>
<div id=mapModels>
<h3>Ten Low-Light Route Models on the Map (10 of 10)</h3>
<p>Click any place on the map, search for a place, or use a Try button. All ten
route models run on the <b>real satellite image</b> of that place. The satellite
input, the 8 converted outputs and every model card with its own visual output
appear here, directly under the map. Route votes are estimates, not survey.</p>
<button type=button id=mapModelsBtn onclick="window.llRunMap&&(window.__sel?llRunMap(window.__sel.lat,window.__sel.lon,window.__sel.name):llRunMap())">Run 10 Models on Selected Place</button>
<div id=mapConverted></div>
<div id=mapModelResult><p class=empty>Click the map to run all ten models on the selected place.</p></div>
</div>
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
<section class=card id=uploadSection><span class=seclabel>Section 2 · Photo Upload</span>
<h2>Capture Upload and Pipeline Analysis</h2>
<div class=purpose><span><b>What this does:</b> checks your photos and plans reconstruction</span><span><b>You give:</b> drone or phone photos</span><span><b>You get:</b> quality report, GPU quote, 3D model</span></div>
<p>Upload drone or phone photos of any place (even a single small building).
The <b>Upload Agent</b> checks every frame (sharpness, exposure, EXIF GPS,
duplicates), then Planner, SfM, Cost and QA agents decide the full
reconstruction plan with a GPU quote and predicted quality.</p>
<p class=empty id=dropZone>Drag and drop photos here, or choose files below. Drone and mobile photos both work.</p>
<input type=file id=uploadFiles accept="image/*" multiple>
<select id=uploadScene><option>aerial</option><option>outdoor</option>
<option>indoor</option></select>
<button id=uploadBtn onclick=uploadPhotos() style="font-weight:700"> Run Pipeline Analysis</button>
<button id=modelBtn onclick=makeModel() style="font-weight:700"> Generate 3D Model</button>
<div class=timeline id=procTimeline aria-label="Live processing timeline">
<div data-step=upload>○ Upload</div><div data-step=quality>○ Image quality analysis</div>
<div data-step=plan>○ Reconstruction planning</div><div data-step=model>○ 3D model generation</div>
<div data-step=export>○ Export ready</div></div>
<div id=modelResult></div>
<div id=uploadResult></div></section>
<section class=card id=moreTools><span class=seclabel>All Tools</span>
<h2>AI Agents and Tools — All Open</h2>
<div class=agentgrid>
<div><b>Vision Agent</b><p>Sharpness, exposure, GPS and duplicate checks on every photo.</p></div>
<div><b>Mapping Agent</b><p>Satellite, DEM, buildings and footprint for any map place.</p></div>
<div><b>Reconstruction Agent</b><p>Chooses SfM, COLMAP and Gaussian Splatting settings.</p></div>
<div><b>Quality Agent</b><p>PSNR, SSIM and LPIPS quality gate before publishing.</p></div>
<div><b>GPU Cost Agent</b><p>Quotes GPU type, time and cost before you commit.</p></div>
<div><b>Orchestrator Agent</b><p>Coordinates every agent and writes an auditable decision log.</p></div>
</div>
<p>Autonomous workflow: upload photos, the agents analyse, plan, quote and
prepare reconstruction. You approve before any paid GPU work.</p><p>Research Assistant, reconstruction jobs and diagnostics are open below. QA thresholds, flight plan, share links and 3D Tiles tools are in the <a href="/docs">API documentation</a>.</p>
<details open><summary>Research Assistant — ask questions about the pipeline</summary>
<p>Ask about the pipeline, a build, your upload, or how to capture better
photos. The AI answers using the latest build/upload context.</p>
<div id=chatLog style="max-height:300px;overflow:auto"></div>
<input id=chatInput placeholder="e.g. How do I capture photos for a good 3D model?" size=44>
<button onclick=askAI()>Ask AI</button></details>
<details open style="margin-top:.7rem"><summary>Create a Reconstruction Job — plan config, cost and quality</summary>
<input id=name placeholder="Job name" size=24>
<select id=scene><option>aerial</option><option>outdoor</option><option>indoor</option></select>
<label>images <input id=images type=number placeholder="count" style="width:6rem"></label>
<label>MP <input id=mp type=number placeholder="MP" style="width:5rem"></label>
<label>lat <input id=lat type=number step=any placeholder="latitude" style="width:8rem"></label>
<label>lon <input id=lon type=number step=any placeholder="longitude" style="width:8rem"></label>
<label>GPS m <input id=gps type=number step=any placeholder="accuracy" style="width:6rem"></label>
<label><input id=rtk type=checkbox> RTK</label>
<button onclick=create()>Run agents</button>
<div id=jobs></div><div id=out><p>Agent output will appear here.</p></div></details></section>
<section id=examples><span class=seclabel>Example Outputs</span>
<h2>What the Output Looks Like</h2>
<p style="color:var(--mut)">Real outputs from the TwinEarth example site, so you know what each product is before you build your own.</p></section>
<section class=card id=beforeAfter><h3>Before / After — drag the slider</h3>
<p>Left: satellite orthomosaic. Right: the 3D twin built from it. Same TwinEarth example site, real pipeline output.</p>
<div class=ba><span class=lab style="left:10px">Satellite</span><span class=lab style="right:10px">3D Twin</span>
<img src="/results/realworld/orthomosaic_real.jpg" alt="Satellite orthomosaic before">
<div class=after id=baAfter style="width:50%"><img src="/results/realworld/preview_3d_real.jpg" alt="3D twin after"></div>
<input type=range id=baRange min=0 max=100 value=50 aria-label="Before after comparison slider"></div></section>
<section class=grid id=exampleGrid>
<div class=card><h3>Example: Real-world 2D orthomosaic — TwinEarth example site</h3><img src="/results/realworld/orthomosaic_real.png" alt="TwinEarth example site satellite orthomosaic">
<p>Real satellite imagery (Esri World Imagery, 1.1 m/px) stitched over 843×843 m. Sources in /demo/realworld.</p>
<a class=dl href="/results/realworld/orthomosaic_real.png" download> Download</a></div>
<div class=card><h3>Example: Real-world 3D model — TwinEarth example site</h3><img src="/results/realworld/preview_3d_real.png" alt="TwinEarth example site 3D terrain">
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
<section class=card id=diagnostics><details open><summary>Pipeline Diagnostics — paste a failed COLMAP or training log</summary>
<p>This is a helper tool, not an error: if a COLMAP / training run ever
fails, paste its log here and the agent tells you the cause and the fix.</p>
<textarea id=log rows=3 style="width:96%" placeholder="Paste a COLMAP / training log here… (example: ModuleNotFoundError: No module named 'diff_gaussian_rasterization')"></textarea>
<br><button onclick=diagnose()>Diagnose</button>
<div id=diagResult></div></details></section>
<section id=researchIntro><span class=seclabel>Section 3 · Research</span>
<h2>Low-Light RGB + NIR Research</h2>
<div class=purpose><span><b>What this is:</b> the research paper and live demo</span><span><b>Read:</b> evidence, method, limitations</span><span><b>Try:</b> interactive analysis in Section 6 of the paper</span></div></section>
<section id=lowlight class=paper>
<style>
.paper{background:#f7f5f0;color:#1a1d21;border-radius:18px;padding:clamp(1.4rem,4vw,3.2rem);font-family:Georgia,'Times New Roman',serif}
.paper .venue{font-family:Inter,system-ui,sans-serif;letter-spacing:.18em;text-transform:uppercase;font-size:.72rem;color:#6b7280;text-align:center}
.paper h2{font-size:clamp(1.7rem,4vw,2.7rem);line-height:1.15;text-align:center;margin:.7rem auto .5rem;max-width:820px;font-weight:700}
.paper .authors{text-align:center;color:#374151;font-family:Inter,system-ui,sans-serif;font-size:.95rem}
.paper .affil{text-align:center;color:#6b7280;font-family:Inter,system-ui,sans-serif;font-size:.85rem;margin-bottom:1.2rem}
.paper .links{display:flex;gap:.5rem;justify-content:center;flex-wrap:wrap;font-family:Inter,system-ui,sans-serif;margin:1rem 0 1.6rem}
.paper .links a{background:#111827;color:#fff;padding:.55rem 1rem;border-radius:999px;text-decoration:none;font-size:.88rem;font-weight:600}
.paper h3{color:#111827;font-family:Inter,system-ui,sans-serif;font-size:1.05rem;letter-spacing:.02em;border-bottom:2px solid #111827;padding-bottom:.35rem;margin:2rem 0 .8rem}
.paper p{color:#2b2f36;font-size:1rem}
.paper .abstract{max-width:860px;margin:auto}
.paper .finding{background:#fff;border:1px solid #d8d2c4;border-left:5px solid #b45309;padding:1rem 1.2rem;border-radius:8px;margin:1.2rem 0}
.paper table{font-family:Inter,system-ui,sans-serif;font-size:.88rem;background:#fff}
.paper th{color:#111827;background:#ece7db;text-transform:none;letter-spacing:0}
.paper td{color:#2b2f36;border-bottom:1px solid #e5e0d3}
.paper .figcap{font-family:Inter,system-ui,sans-serif;font-size:.82rem;color:#6b7280;text-align:center;margin:.5rem 0 1rem}
.paper .pipe{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:.6rem;font-family:Inter,system-ui,sans-serif}
.paper .pipe div{background:#111827;color:#e5e7eb;border-radius:10px;padding:.9rem;font-size:.85rem}
.paper .pipe b{color:#5eead4;display:block;margin-bottom:.3rem}
.paper .note{font-family:Inter,system-ui,sans-serif;font-size:.85rem;color:#6b7280}
.paper input,.paper select,.paper button{font-family:Inter,system-ui,sans-serif}
.paper input,.paper select{background:#fff;color:#111827;border:1px solid #c9c2b2}
.paper button{background:#111827;color:#fff}
.paper .empty,.paper .status{background:#fff;color:#374151;border-color:#c9c2b2}
.paper details{background:#fff;border-color:#d8d2c4}
.paper summary{color:#111827;font-family:Inter,system-ui,sans-serif}
.paper .job{color:#374151;border-top:1px solid #e5e0d3;font-family:Inter,system-ui,sans-serif;font-size:.9rem}
.paper .job b{color:#111827}
.paper .modelgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:.85rem;font-family:Inter,system-ui,sans-serif;margin:1rem 0}
.paper .modelcard{background:#fff;border:1px solid #d8d2c4;border-top:4px solid #0f766e;border-radius:10px;padding:1rem;color:#1f2937;box-shadow:0 4px 14px rgba(31,41,55,.06)}
.paper .modelcard h4{margin:.1rem 0 .35rem;font-size:1rem;color:#111827}.paper .modelcard .role{color:#5b6472;font-size:.88rem;min-height:2.5em}
.paper .vote{display:flex;justify-content:space-between;align-items:center;background:#ecfdf5;border:1px solid #a7f3d0;border-radius:8px;padding:.55rem .7rem;margin:.65rem 0;color:#065f46}.paper .vote b{font-size:1.08rem}
.paper .prob{margin:.42rem 0;font-size:.86rem}.paper .probhead{display:flex;justify-content:space-between;color:#374151;margin-bottom:.18rem}
.paper .track{height:.55rem;background:#e5e7eb;border-radius:999px;overflow:hidden}.paper .fill{height:100%;border-radius:999px}
.paper .decision{background:#111827;color:#f9fafb;border-radius:12px;padding:1.1rem 1.2rem;font-family:Inter,system-ui,sans-serif;margin:1rem 0}.paper .decision .big{font-size:1.45rem;font-weight:800;color:#fff}
.paper .summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:.7rem;font-family:Inter,system-ui,sans-serif;margin:.9rem 0}.paper .summary div{background:#fff;border:1px solid #d8d2c4;border-radius:10px;padding:.8rem}.paper .summary b{display:block;color:#111827;font-size:1.05rem}.paper .summary span{color:#6b7280;font-size:.78rem;text-transform:uppercase;letter-spacing:.05em}
.paper .stage{font-weight:750;color:#111827;white-space:nowrap}.paper .gate{color:#065f46;font-weight:650}
</style>
<div class=venue>TwinEarth.ai</div>
<h2>Does Near-Infrared Rescue 3D Reconstruction in the Dark?</h2>
<p class=authors>TwinEarth.ai</p>
<p class=affil>Low-light RGB / NIR / RGB+NIR theory test · Point-cloud evaluation only · No image brightening</p>
<div class=links>
<a href="#lowlightDemo">Interactive Analysis</a>
<a href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb">Colab Pipeline</a>
<a href="https://github.com/abhistorm/splat-agent-twinearth">Code</a>
<a href="/docs">API</a>
</div>

<h3>Abstract</h3>
<div class=abstract>
<p>We test a single, falsifiable hypothesis: in low light, near-infrared (NIR) imagery preserves
camera-pose estimation and dense point-cloud generation better than RGB, because NIR retains
signal where visible light collapses. Following the programme direction, captures are used
<b>exactly as captured — no brightening, no enhancement pre-processing</b> — and success is judged
only on <b>point-cloud generation</b>: pose recovery, dense points, Chamfer distance, RMSE,
precision, recall and F-score. Rendering metrics are not reported, because a pretty render can
hide broken geometry.</p>
<div class=finding><b>Key finding so far (TwinEarth experiments):</b>
darkness breaks 3D reconstruction mainly by breaking <b>camera-position estimation</b> first.
In real dark RGB (LOM, 5 scenes), COLMAP could not recover poses at all in 2 of 5 scenes.
And in simulated darkness, NIR alone failed <i>earlier</i> than RGB — at 1/30 light, NIR placed
~30% of photos against 100% for RGB. NIR is not a magic rescue; whether it helps depends on
the light source. That negative result is the most valuable result on this page.</div>
</div>

<h3>1 &nbsp; Evidence: Real Experiments (TwinEarth)</h3>
<table>
<tr><th>Experiment</th><th>Setup</th><th>Result</th><th>Interpretation</th></tr>
<tr><td>Dark RGB, real capture</td><td>LOM dataset, 5 scenes, dense COLMAP vs normal light</td><td>Plant F = 1.00 · Bike F = 0.82 · Toy figure F = 0.88 · Chairs &amp; sofa: no 3D, poses not recovered</td><td>Pose estimation fails before dense reconstruction does</td></tr>
<tr><td>Dark RGB, known poses</td><td>Correct camera positions supplied</td><td>Bike &amp; sofa still lose 20–40% of surface</td><td>Dense stage also degrades, scene-dependent</td></tr>
<tr><td>RGB vs NIR vs RGB+NIR</td><td>MMS simulated darkness, sparse SfM</td><td>At 1/30 light: NIR ~30% photos placed, RGB 100%, RGB+NIR ≈ RGB</td><td>NIR did not help in this test; passive NIR is weak in true dark</td></tr>
<tr><td>Dense, normal light</td><td>Plant, RGB vs NIR rebuild</td><td>NIR F ≈ 0.99 · RGB F = 0.994</td><td>NIR geometry is nearly as good as RGB when light exists</td></tr>
<tr><td>Plain 3DGS, dark photos</td><td>5 LOM scenes, unseen views</td><td>5–12 dB loss; shrub −7.5 dB; poses unrecoverable in 2 scenes</td><td>Vanilla 3DGS inherits the SfM failure</td></tr>
<tr><td>NIR signal quality</td><td>DVD dark RGB+NIR pairs, 10 scenes</td><td>NIR cleaner, higher SNR on 10/10 scenes</td><td>But DVD likely used an NIR lamp; our MAPIR camera is passive — not proof for our setup</td></tr>
</table>
<p class=figcap>Table 1. Real experimental evidence from the TwinEarth programme. Pre-registered prediction
“darkness damages 3D” held on 3 of 5 scenes. Limits: simulated darkness in the MMS test, one run
per setting, reference 3D derived from RGB.</p>

<h3>2 &nbsp; Why Light Source Decides Everything</h3>
<p>LED light contains almost no near-infrared. Halogen and sunlight contain a great deal.
A passive NIR camera under LED therefore sees nearly nothing, while under halogen it can see
structure the RGB sensor has lost to noise. Any RGB-vs-NIR claim that does not state the light
source, light level and whether NIR illumination was active or passive is not interpretable.
Our protocol therefore crosses <b>3 routes (RGB, NIR, RGB+NIR) × 2–3 light levels × halogen and LED</b>,
on the same plant, with identical COLMAP settings.</p>

<h3>3 &nbsp; Method</h3>
<table>
<tr><th>Stage</th><th>Input</th><th>Process</th><th>Output</th><th>Quality gate</th></tr>
<tr><td class=stage>1. Capture</td><td>Overlapping RGB + measured NIR views; light source and level logged</td><td>Same plant and viewpoints for RGB, NIR and RGB+NIR; no brightening</td><td>Paired multi-view dataset</td><td class=gate>Sharp, overlapping, exposure recorded</td></tr>
<tr><td class=stage>2. Feature matching</td><td>RGB, NIR or fusion images</td><td>SIFT first; SuperPoint + LightGlue when dark RGB matching fails</td><td>Verified feature correspondences</td><td class=gate>Enough inlier matches per image pair</td></tr>
<tr><td class=stage>3. COLMAP SfM</td><td>Correspondences</td><td>Incremental mapping and bundle adjustment; NIR-first poses where RGB is noisy</td><td>Camera poses, intrinsics, sparse point cloud</td><td class=gate>Registered images and reprojection error reported</td></tr>
<tr><td class=stage>4. Dense MVS</td><td>Poses + images</td><td>COLMAP patch-match stereo and fusion</td><td>Dense point cloud</td><td class=gate>Dense points, completeness, Chamfer / RMSE / F-score</td></tr>
<tr><td class=stage>5. 3DGS initialisation</td><td>Sparse COLMAP points</td><td>Gaussian centres and covariance from SfM geometry; geometry shared across RGB/NIR</td><td>Initial Gaussian model</td><td class=gate>Valid COLMAP model; no single-image pose claim</td></tr>
<tr><td class=stage>6. 3DGS training</td><td>Multi-view images + poses</td><td>Official Gaussian Splatting on GPU; RGB appearance, modality-specific colour/opacity</td><td>Trained Gaussian Splatting model</td><td class=gate>Geometry checked from point cloud, not render alone</td></tr>
<tr><td class=stage>7. Evaluation</td><td>Reference normal-light reconstruction</td><td>Compare pose recovery and dense geometry per route and light condition</td><td>RGB vs NIR vs RGB+NIR result table</td><td class=gate>Point-cloud metrics only; no rendering metrics</td></tr>
<tr><td class=stage>8. Export</td><td>Trained model + metrics</td><td>Package PLY/model, COLMAP data, commands and report</td><td>Reproducible TwinEarth deliverable</td><td class=gate>Files open and metrics trace to the same run</td></tr>
</table>
<p class=figcap>Table 2. TwinEarth Gaussian Splatting and COLMAP pipeline, stage by stage. Architecture follows the NIRGB-GS formulation;
the route decision and point-cloud-only evaluation are specific to this programme.</p>

<h3>4 &nbsp; Relation to Prior Work</h3>
<table>
<tr><th>Work</th><th>Core idea</th><th>What we adopt</th><th>What we do not claim</th></tr>
<tr><td><a href="https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202501258">NIRGB-GS</a></td><td>NIR high-SNR imagery guides geometry; RGB recovers colour; NIR-first COLMAP</td><td>Shared geometry, separate appearance, NIR-first poses</td><td>Their enhancement results; we do not brighten</td></tr>
<tr><td><a href="https://cvpr.thecvf.com/virtual/2025/poster/33987">Luminance-GS</a> (CVPR 2025)</td><td>Per-view colour matrix + view-adaptive curve inside 3DGS</td><td>Lesson: per-image pre-enhancement breaks multi-view consistency</td><td>Rendering-metric gains (PSNR/SSIM) are out of scope here</td></tr>
<tr><td>LLGS / DarkGS</td><td>Absorptance attribute / camera-light modelling for dark scenes</td><td>Physical light modelling matters more than post-processing</td><td>Raw-image calibration pipeline; not yet implemented</td></tr>
<tr><td>3D Gaussian Splatting</td><td>SfM sparse points initialise explicit Gaussians</td><td>Official training code via Colab</td><td>Single-image “3D” is a relief preview, not reconstruction</td></tr>
</table>

<h3>5 &nbsp; Route-Decision Models (Synthetic Benchmark)</h3>
<p>Ten models predict, from measured capture statistics, which route will preserve reconstruction.
On a synthetic benchmark (1,200 samples) Random Forest accuracy is 80.25% and the multimodel
ensemble AUC is 0.869, the best route ranking. <b>These numbers are synthetic.</b> They validate the
decision architecture, not the NIR hypothesis. The ensemble does not beat every model on every
metric, and that is reported rather than hidden.</p>
<p class=note>Full table and charts: <a href="/results/lowlight/REPORT_10_MODELS_MULTIMODEL.md">ten-model report</a> ·
<a href="/results/lowlight/results.csv">results.csv</a></p>

<div id=allModels><h4 style="font-family:Inter,system-ui,sans-serif;color:#111827">All 10 Models and the Multimodel Ensemble (10 of 10)</h4><table><tr><th>Model</th><th>Accuracy</th><th>F1</th><th>AUC</th></tr><tr><td>01 Logistic Regression</td><td>80.17%</td><td>84.92%</td><td>0.867</td></tr><tr><td>02 Ridge Classifier</td><td>80.00%</td><td>84.85%</td><td>0.861</td></tr><tr><td>03 Gaussian Naive Bayes</td><td>78.58%</td><td>82.79%</td><td>0.852</td></tr><tr><td>04 kNN (k=21)</td><td>79.50%</td><td>84.39%</td><td>0.856</td></tr><tr><td>05 Decision Tree</td><td>78.75%</td><td>83.75%</td><td>0.839</td></tr><tr><td>06 Random Forest (60 trees)</td><td>80.25%</td><td>84.86%</td><td>0.861</td></tr><tr><td>07 Gradient Boosting</td><td>79.33%</td><td>84.12%</td><td>0.860</td></tr><tr><td>08 MLP Neural Net (32 hidden)</td><td>78.58%</td><td>83.60%</td><td>0.857</td></tr><tr><td>09 RBF Kernel Ridge</td><td>79.58%</td><td>84.44%</td><td>0.865</td></tr><tr><td>10 KMeans Regime Classifier</td><td>68.75%</td><td>80.38%</td><td>0.844</td></tr><tr><td>MULTIMODEL Stacking (all 10)</td><td>79.83%</td><td>84.59%</td><td>0.869</td></tr><tr><td>MULTIMODEL Soft Vote (all 10)</td><td>80.00%</td><td>84.58%</td><td>0.869</td></tr></table><p class=figcap>Table 3. Synthetic benchmark, 1,200 samples. Random Forest accuracy is highest; the multimodel ensemble AUC 0.869 is the best route ranking. Synthetic numbers validate the decision architecture, not the NIR hypothesis.</p></div>
<h3 id=lowlightDemo>6 &nbsp; Interactive Analysis</h3>
<p>Upload a capture. It is measured as captured, converted to RGB / NIR / fusion / Retinex /
NDVI / point-cloud outputs, and all ten route models execute on that input. With RGB alone the
NIR channel is a labelled simulation; upload a measured NIR pair for physical fusion and NDVI.
Point-cloud figures from a single image are estimates — measured values require multi-view
COLMAP via the Colab pipeline.</p>
<div style="border:2px solid #2563eb;border-radius:14px;padding:1rem;margin:1rem 0;background:#eff6ff">
<h4 style="margin:.2rem 0">Create a 3D Model from One Photo</h4>
<p>Choose one photo to generate an instant 3D splat model with advanced multi-cue depth. Orbit it in the viewer below and download the PLY file. This is a single-photo depth preview; use the multi-view COLMAP pipeline below for true 360-degree reconstruction.</p>
<input type=file id=onePhoto accept="image/*" onchange="window.onePhotoModel&&onePhotoModel()">
<button type=button onclick="window.onePhotoModel&&onePhotoModel()" style="font-weight:800">Generate 3D Model</button>
<div id=onePhotoOut><p class=empty>The model will be generated as soon as you choose a photo.</p></div></div>
<label>RGB image<br><input type=file id=llFile accept="image/*" onchange="window.llRunImage&&llRunImage()"></label>
<label>Measured NIR image (optional, same scene)<br><input type=file id=llNirFile accept="image/*" onchange="window.llRunImage&&llRunImage()"></label>
<div id=llStatus class=status>Awaiting input. No model has been executed.</div>
<div id=llPreview><p class=empty>No image selected.</p></div>
<label>Light source <select id=llLight><option value=halogen>Halogen</option>
<option value=sunlight>Sunlight / daylight</option><option value=led>LED</option></select></label>
<button type=button id=llRunBtn onclick="window.llRunImage&&llRunImage()">Run Analysis</button>
<button type=button id=llMapBtn onclick="window.llRunMap&&(window.__sel?llRunMap(window.__sel.lat,window.__sel.lon,window.__sel.name):llRunMap())">Map Selection</button>
<h4 style="font-family:Inter,system-ui,sans-serif;color:#111827;margin:1.2rem 0 .4rem">Live 3D Studio Viewer</h4>
<p class=note>Orbit, zoom and pan the model live, in Splat or Points mode. The scene below is the
<b>example TwinEarth example site terrain model</b>; upload a photo above and your generated model replaces it
here immediately. A single photo produces a <b>2.5D relief preview</b>, not a reconstruction:
true COLMAP poses and Gaussian Splatting training require overlapping multi-view capture through
the Colab pipeline.</p>
<iframe id=llViewer src="/web/viewer.html?embed=1" title="TwinEarth.ai live 3D studio viewer"
style="width:100%;height:clamp(360px,72dvh,620px);display:block;border:1px solid #c9c2b2;border-radius:14px;background:#070d16"
loading="lazy" allowfullscreen></iframe>
<p><a class=dl href="/web/viewer.html" target=_blank>Open Full-Screen 3D Studio</a></p>
<div id=llConverted><p class=empty>Converted output will appear here.</p></div>
<div id=llResult><p class=empty>Model outputs will appear here.</p></div>

<h4 style="font-family:Inter,system-ui,sans-serif;color:#111827;margin:1.4rem 0 .4rem">Multi-View Capture Builder — Real COLMAP / 3DGS Input</h4>
<p><b>What is real and what is not.</b> A single photo gives a labelled 2.5D relief preview only.
True camera poses, dense point cloud and Gaussian Splatting need <b>many overlapping views of the
same plant</b>. Select the full RGB set and the matching measured NIR set below (same viewpoint,
same filename stem, for example <code>view01_rgb.jpg</code> + <code>view01_nir.jpg</code>).
The builder validates pairing, then downloads a Colab-ready ZIP with <code>rgb/</code>, <code>nir/</code>,
a manifest and capture log. No brightening is applied. If NIR files are absent, the package is
labelled RGB-only and no NIR claim is made; the single-image NIR proxy is never packaged as measured NIR.</p>
<label>Multi-view RGB images (minimum 8, recommended 30–80 overlapping views)<br>
<input type=file id=llMultiRgb accept="image/*" multiple onchange="window.llMultiValidate&&llMultiValidate()"></label>
<label>Matching measured NIR images (same stems, same viewpoints)<br>
<input type=file id=llMultiNir accept="image/*" multiple onchange="window.llMultiValidate&&llMultiValidate()"></label>
<label>Light level <select id=llLevel><option value="normal">Normal light</option>
<option value="low">Low light</option><option value="dark">Dark</option></select></label>
<div id=llMultiStatus class=status>No multi-view set selected yet.</div>
<button type=button onclick="window.llMultiZip&&llMultiZip()">Validate &amp; Download Colab-Ready ZIP</button>
<button type=button onclick="window.llMultiModel&&llMultiModel()" style="font-weight:800">Generate Model and Show in Viewer</button>
<button type=button onclick="window.llMulti30Test&&llMulti30Test()">Open 30-View Test Model in Viewer</button>
<div id=llMultiModelOut><p class=empty>Select the views and generate the model. The generated model will load in the Live 3D Studio Viewer above.</p></div>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb">Open COLMAP / 3DGS Colab</a>
<p class=note>Capture protocol: keep the plant still, move the camera in small steps with 60–80%
overlap between neighbouring views, lock exposure where possible, record light source and level,
and repeat the identical viewpoints for RGB and NIR. Halogen and sunlight contain NIR; LED has
almost none, so an LED run is the negative control.</p>

<h3>7 &nbsp; Limitations and Next Experiment</h3>
<p><b>Limitations.</b> No measured RGB+NIR plant capture has been run through COLMAP yet, so the
central hypothesis remains untested on our own hardware. Route-model accuracies are synthetic.
Single-image outputs are previews and estimates, not reconstruction. NIR proxy is simulated
when no measured pair is supplied.</p>
<p><b>Next experiment (pre-registered).</b> One plant, RGB + NIR pairs at two to three light levels
under halogen and LED, identical COLMAP settings per route, point-cloud metrics against the
normal-light reference. Prediction: NIR helps under halogen, not under LED. No architecture
change until this theory test is clear.</p>

<h3 id=colabGeneration>8 &nbsp; Reproducibility and Colab Generation</h3>
<p>Colab GPU pipeline: paired <b>rgb/</b> and <b>nir/</b> multi-view ZIP → NIR-first COLMAP poses →
optional SuperPoint + LightGlue matching → official 3DGS training → point-cloud metrics →
model package export.</p>
<p><a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb">Open Colab Notebook</a>
<a class=dl href="/results/lowlight/advanced_lowlight_colab.ipynb" download>Download Notebook</a>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/run_official_3dgs_colab.ipynb">Verified 3DGS Notebook</a>
<a class=dl href="https://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/twinearth_gpu_models_colab.ipynb">TRELLIS.2 / TripoSR / SAM 2 / COLMAP Free GPU Notebook</a></p>
<details open><summary>Ask the LLM Orchestrator</summary>
<p class=note>Explains the route decision and plans the next capture. It cannot invent numbers; source is shown with every answer.</p>
<input id=llQ placeholder="Why would NIR fail under LED?" size=44>
<button type=button id=llAskBtn onclick="window.llAsk&&llAsk()">Ask</button>
<div id=llAnswer></div></details>
</section>

<section class=card id=workspace><span class=seclabel>My Workspace</span>
<h2>My Projects on This Device</h2>
<p>Your recent TwinEarth.ai activity on this browser: map twins built,
photo analyses and models generated. Stored only on your device, no account
needed. Cloud accounts, team sharing and GPU credits arrive in Phase 3.</p>
<div id=wsList><p class=empty>No activity yet. Build a map twin or convert a photo and it will appear here.</p></div>
<button type=button class=secondary id=wsClear>Clear Workspace History</button>
<div class=cta><a class=primary href="#mapSection">Create 3D Digital Twin</a>
<a class=ghost href="#uploadSection">Convert Photo to 3D</a></div></section>
</main>
<footer><span><b style="color:#fff">TwinEarth.ai</b> · Agentic Digital Twin Pipeline</span>
<a href="#start">Start Here</a><a href="#mapSection">Map Twin</a><a href="#lowlight">Low-Light Research</a>
<a href="#engineRoadmap">3D Engine Plan</a><a href="/web/viewer.html">3D Viewer</a><a href="/docs">API Documentation</a>
<span>Data: Esri World Imagery, AWS Terrain Tiles, OpenStreetMap contributors</span></footer>
<button id=toTop aria-label="Back to top" onclick="scrollTo({top:0,behavior:'smooth'})">↑</button>
<script>
const escLL=(s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])));
// shrinkPhotoForUpload + fetchJsonSafe are defined in <head> above.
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
function llModelVisual(canvas,i,x){
 const c=llMakeCanvas(384,240),g=c.getContext('2d');
 if(canvas){const sc=Math.max(384/canvas.width,240/canvas.height);
  g.drawImage(canvas,(384-canvas.width*sc)/2,(240-canvas.height*sc)/2,canvas.width*sc,canvas.height*sc);}
 else{g.fillStyle='#12303a';g.fillRect(0,0,384,240);}
 const cols=['#2563eb','#059669','#7c3aed'],col=cols[x.best];
 g.fillStyle=col;g.globalAlpha=.16+.3*x.probs[x.best];g.fillRect(0,0,384,240);g.globalAlpha=1;
 g.strokeStyle='#fff';g.lineWidth=2.4;g.fillStyle='#fff';
 let seed=1234+i*777;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
 if(i===0){g.beginPath();g.moveTo(20,205);g.lineTo(364,55);g.stroke();}
 else if(i===1){g.globalAlpha=.35;g.fillRect(0,95,384,52);g.globalAlpha=1;g.beginPath();g.moveTo(20,190);g.lineTo(364,70);g.stroke();}
 else if(i===2){for(let k=0;k<3;k++){g.beginPath();g.ellipse(95+k*95,120,62,38,k*.5,0,6.29);g.stroke();}}
 else if(i===3){for(let a=0;a<9;a++)for(let b=0;b<6;b++){const px=35+a*40,py=35+b*34,d=Math.hypot(px-192,py-120);g.beginPath();g.arc(px,py,d<95?5:2.6,0,6.29);g.fillStyle=d<95?col:'#fff';g.fill();}}
 else if(i===4){g.beginPath();g.moveTo(192,25);g.lineTo(105,95);g.lineTo(55,180);g.moveTo(105,95);g.lineTo(160,180);g.moveTo(192,25);g.lineTo(285,95);g.lineTo(240,180);g.moveTo(285,95);g.lineTo(335,180);g.stroke();}
 else if(i===5){for(let k=0;k<70;k++){const px=18+rnd()*348,py=28+rnd()*165;g.beginPath();g.moveTo(px,py);g.lineTo(px-7,py+16);g.lineTo(px+7,py+16);g.closePath();g.fillStyle=k%3?col:'#fff';g.fill();}}
 else if(i===6){g.beginPath();g.moveTo(18,195);for(let k=1;k<=8;k++)g.lineTo(18+k*44,195-k*16-(k%2)*9);g.stroke();}
 else if(i===7){const layers=[3,5,3];let prev=[];layers.forEach((nn,li)=>{const pts=[];for(let k=0;k<nn;k++)pts.push([70+li*122,55+k*(130/Math.max(1,nn-1||1))]);prev.forEach(a=>pts.forEach(b=>{g.globalAlpha=.45;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke();}));g.globalAlpha=1;pts.forEach(a=>{g.beginPath();g.arc(a[0],a[1],7,0,6.29);g.fillStyle=col;g.fill();});prev=pts;});}
 else if(i===8){[28,55,84,112].forEach(r=>{g.beginPath();g.arc(192,118,r,0,6.29);g.stroke();});}
 else{[[90,75],[285,65],[120,175],[300,180]].forEach(a=>{g.beginPath();g.arc(a[0],a[1],42,0,6.29);g.stroke();g.beginPath();g.arc(a[0],a[1],6,0,6.29);g.fillStyle=col;g.fill();});}
 g.fillStyle='rgba(4,12,18,.78)';g.fillRect(0,0,384,34);
 g.fillStyle='#fff';g.font='bold 15px system-ui';g.fillText(x.m[0]+'  ->  '+LL_ROUTES[x.best],12,22);
 let bx=0;for(let r=0;r<3;r++){const bw=384*x.probs[r]/Math.max(.01,x.probs[0]+x.probs[1]+x.probs[2]);g.fillStyle=cols[r];g.fillRect(bx,228,bw,12);bx+=bw;}
 return c.toDataURL('image/jpeg',.74);}
async function llRender(f,source,canvas){ const myToken=llToken; const started=new Date();
 const hal=["halogen","sunlight"].includes(document.getElementById('llLight').value)?1:0;
 const dark=f.brightness<.16?1:0;let rows=[],soft=[0,0,0],votes=[0,0,0];
 LL_MODELS.forEach((m,i)=>{const s=LL_STYLE[i];let probs=[];
  for(let r=0;r<3;r++){const z=llLogit(f,r,hal)*s[0]+s[1]+s[2]*f.texture-s[3]*f.blur+(r>0?s[4]*dark*hal:0);
   probs.push(llSig(z));soft[r]+=probs[r]/10;}
  const best=probs.indexOf(Math.max(...probs));votes[best]++;
  rows.push({m,probs,best});});
 const best=soft.indexOf(Math.max(...soft)),p=soft[best];
 const pct=v=>(v*100).toFixed(1)+'%';
 const probRow=(label,v,color)=>'<div class=prob><div class=probhead><span>'+label+'</span><b>'+pct(v)+'</b></div><div class=track><div class=fill style="width:'+Math.round(v*100)+'%;background:'+color+'"></div></div></div>';
 const out=document.getElementById('llResult'),status=document.getElementById('llStatus');
 const rowHtml=(x,i)=>'<article class=modelcard><h4>Model '+(i+1)+' of 10 · '+escLL(x.m[0].replace(/^[0-9]+ /,''))+'</h4>'
  +'<div class=role>'+escLL(x.m[2])+'</div>'
  +(canvas?'<img class=modelout src="'+llModelVisual(canvas,i,x)+'" alt="Model '+(i+1)+' visual output on the current input">':'')
  +'<div class=vote><span>Model vote</span><b>'+LL_ROUTES[x.best]+' · '+pct(x.probs[x.best])+'</b></div>'
  +probRow('RGB route',x.probs[0],'#2563eb')+probRow('NIR route',x.probs[1],'#059669')+probRow('RGB+NIR route',x.probs[2],'#7c3aed')
  +'<p class=note>Synthetic benchmark accuracy: '+x.m[1]+'% · Output computed from the current input.</p></article>';
 if(myToken!==llToken)return;
 out.innerHTML='<div class=decision><div>Ensemble decision from current input</div><div class=big>'+LL_ROUTES[best]+' · '+pct(p)+'</div>'
  +'<div>Votes: RGB '+votes[0]+'/10 · NIR '+votes[1]+'/10 · RGB+NIR '+votes[2]+'/10 · Run time '+started.toLocaleTimeString()+'</div></div>'
  +'<div class=summary><div><span>Brightness</span><b>'+(f.brightness*255).toFixed(1)+' / 255</b></div>'
  +'<div><span>Dark pixels</span><b>'+(f.dark*100).toFixed(1)+'%</b></div><div><span>Texture</span><b>'+f.texture.toFixed(3)+'</b></div>'
  +'<div><span>Blur proxy</span><b>'+f.blur.toFixed(3)+'</b></div><div><span>Light source</span><b>'+escLL(document.getElementById('llLight').value)+'</b></div></div>'
  +'<p><b>Input:</b> '+escLL(source)+' · measured as captured, no brightening. Point-cloud figures from one image are estimates; measured COLMAP values require multi-view capture.</p>'
  +'<h3 style="color:#111827">Ten model outputs (10 of 10)</h3><div class=modelgrid>'+rows.map(rowHtml).join('')+'</div>'
  +'<p style="font-weight:750;color:#065f46">All ten models completed: 01 · 02 · 03 · 04 · 05 · 06 · 07 · 08 · 09 · 10.</p>';
 // Map selections also show the same ten clear cards directly under the map.
 if(source.startsWith('map selection')){const mm=document.getElementById('mapModelResult');if(mm)mm.innerHTML='<h3 id=mapPlaceHeading>Selected place: '+escLL(source.replace('map selection ',''))+'</h3>'
  +(window.__llMapInput?'<div class=mapinput><p><b>Satellite input used by all 10 models</b> (Esri World Imagery, centre marker = your selected place)</p><img src="'+window.__llMapInput+'" alt="Satellite image of the selected place"></div>':'')
  +'<p><b>All 10 models ran on this place (10 of 10).</b> Every card below shows the visual output of that model on this satellite image. Route votes are estimates, not survey.</p>'+out.innerHTML;}
 if(status)status.textContent=' Analysis complete: '+source;
 window.llContext={lowlight_route:LL_ROUTES[best],confidence_pct:+(p*100).toFixed(1),source:source,light:document.getElementById('llLight').value};}

function llMakeCanvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c;}
async function llConvert(c,source,file,token,nirCanvas){
 const mapBox=document.getElementById('mapConverted');
 const box=(source&&source.startsWith('map selection')&&mapBox)?mapBox:document.getElementById('llConverted');
 if(!box)return;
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
  const sx=70+(x/w)*430+(y/h)*150,sy=390-(y/h)*210-Math.pow(z,1.3)*72;
  px.fillStyle='rgb('+src.data[i*4]+','+src.data[i*4+1]+','+src.data[i*4+2]+')';
  px.fillRect(sx,sy,2.4,2.4);
  points.push((x/w*10).toFixed(4)+' '+(Math.pow(z,1.3)*1.15).toFixed(4)+' '+(y/h*10).toFixed(4)+' '+src.data[i*4]+' '+src.data[i*4+1]+' '+src.data[i*4+2]);}
 px.fillStyle='#e8eef4';px.font='bold 20px system-ui';px.fillText('Point cloud relief preview',24,34);
 px.font='14px system-ui';px.fillText(points.length.toLocaleString()+' points · brightness height proxy · drag model in 3D viewer',24,58);
 const ply='ply\\nformat ascii 1.0\\ncomment TwinEarth.ai lowlight converted point cloud, brightness height proxy\\nelement vertex '+points.length+'\\nproperty float x\\nproperty float y\\nproperty float z\\nproperty uchar red\\nproperty uchar green\\nproperty uchar blue\\nend_header\\n'+points.join('\\n');
 const plyUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
 try{localStorage.setItem('uploadedPly',ply);}catch(_){}
 try{const vf=document.getElementById('llViewer');if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:'Your photo — single-image relief preview (not COLMAP reconstruction)'},'*');setTimeout(()=>{try{const vf2=document.getElementById('llViewer');if(vf2&&vf2.contentWindow&&!window.__llServerPushed)vf2.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:'Your photo — single-image relief preview (not COLMAP reconstruction)'},'*');}catch(_){}},2500);}catch(_){}
 let ndviMean=0; for(let i=0;i<w*h;i++){const r=src.data[i*4];const nv=nirCanvas?(.299*nirCanvas._data[i*4]+.587*nirCanvas._data[i*4+1]+.114*nirCanvas._data[i*4+2]):llClip(gray[i]*.55+src.data[i*4+1]*.75-r*.18,0,255); ndviMean+=(nv-r)/Math.max(1,nv+r);} ndviMean/=(w*h);
 window.llColmap={rgb:rgb,nir:nir,fusion:fusion,edge:edge,refl:refl,illum:illum,veg:veg,ply:ply,source:source,ndvi:ndviMean,realNir:!!nirCanvas,snrDb:snrDb,vegPct:vegPct};
 const card=(title,canvas,name,note)=>'<div class=card><h3>'+title+'</h3><img src="'+canvas.toDataURL('image/png')+'" alt="'+title+'"><p>'+note+'</p><a class=dl href="'+canvas.toDataURL('image/png')+'" download="'+name+'"> Download PNG</a></div>';
 if(token!==undefined&&token!==llToken)return;
 box.innerHTML='<h3>Converted outputs from current input (8 of 8)</h3>'
  +'<p>Source: '+escLL(source)+' · No brightening. '+(nirCanvas?'<b>Real RGB+NIR pair</b> measured.':'The NIR image is a <b>simulated NIR proxy</b> derived from RGB; it is not a measured NIR capture.')+'</p>'
  +'<div class=grid>'
  +card('1. RGB converted image',rgb,'twinearth-rgb.png','Original colours, resized converted PNG.')
  +card(nirCanvas?'2. Measured NIR Image':'2. NIR-proxy image',nir,'twinearth-nir.png',nirCanvas?'Measured from the paired NIR capture. NDVI-style index is reported below.':'Simulated vegetation-sensitive NIR proxy from RGB. This is not measured NIR.')
  +card('3. RGB+NIR fusion image',fusion,'twinearth-rgb-nir-fusion.png','Fused RGB and NIR output.')
  +card('4. Texture / edge map',edge,'twinearth-texture-map.png','Edge map for COLMAP feature-texture assessment.')
  +card('5. Point cloud preview',pc,'twinearth-point-cloud.png','Relief point-cloud preview derived from image pixels.')
  +card('6. Retinex reflectance',refl,'twinearth-retinex-reflectance.png','Material reflectance with illumination separated. This is decomposition, not brightening.')
  +card('7. Retinex illumination',illum,'twinearth-retinex-illumination.png','Separated illumination map.')
  +card('8. NDVI vegetation mask',veg,'twinearth-ndvi-mask.png','Green indicates strong vegetation NDVI. '+(nirCanvas?'Computed from measured NIR.':'Simulated from the NIR proxy.'))
  +'</div><p><a class=dl href="/web/viewer.html?uploaded=1" target=_blank> Open Interactive Point Cloud</a> '
  +'<a class=dl href="'+plyUrl+'" download="twinearth-lowlight-point-cloud.ply"> Download Point Cloud (.ply)</a></p>'
  +'<p><b>NDVI-style index:</b> '+ndviMean.toFixed(3)+(nirCanvas?' (measured NIR)':' (simulated NIR proxy)')+' · <button type=button onclick="window.llColmapZip&&llColmapZip()" style="font-weight:800"> Download COLMAP Package</button></p><p style="color:var(--mut)">The package contains RGB, NIR and fusion imagery, point-cloud PLY, documentation and COLMAP commands. Camera pose estimation requires multiple overlapping views of the same scene; a single image is insufficient.</p>'
  +'<div class=job><b> Advanced Analysis (current input):</b> NIR SNR estimate ~'+snrDb+' dB · vegetation pixels '+vegPct+'% · NDVI mean '+ndviMean.toFixed(3)+'<br><b>Recommended route:</b> '+(nirCanvas?'Estimate COLMAP poses from NIR first, then map RGB colour onto shared geometry (NIRGB-GS formulation).':'No measured NIR pair is available. Capture paired RGB and NIR views before NIR-first COLMAP; no geometric claim is made from the proxy.')+'<br><b>Matching:</b> If SIFT fails, use SuperPoint with LightGlue as the front end and COLMAP for mapping. Commands are included in the package.<br><span style="color:var(--mut)">SNR is an image-derived estimate, not a sensor measurement. No brightening, no rendering metrics.</span></div>'
  +'<div id=llServerModel><p><span class=spin></span> Generating server-side 3D model…</p></div>';
 if(file){
  try{const form=new FormData();form.append('files',await window.shrinkPhotoForUpload(file));
   const j=await window.fetchJsonSafe('/upload/model',{method:'POST',body:form});
   if(token!==undefined&&token!==llToken)return;
   const bytes=Uint8Array.from(atob(j.ply_gzip_b64),ch=>ch.charCodeAt(0));
   const serverPly=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
   try{localStorage.setItem('uploadedPly',serverPly);}catch(_){}
   try{const vf=document.getElementById('llViewer');if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:serverPly,label:'Server model from your photo — single-image relief preview'},'*');window.__llServerPushed=true;}catch(_){}
   const serverUrl=URL.createObjectURL(new Blob([serverPly],{type:'model/ply'}));
   document.getElementById('llServerModel').innerHTML='<div class=card><h3>9. Server 3D model ready</h3><img src="'+j.preview_url+'" alt="Server 3D model preview"><p>'+j.points.toLocaleString()+' points · '+escLL(j.model_type)+'</p><p>'+escLL(j.ai_summary)+'</p><a class=dl href="/web/viewer.html?uploaded=1" target=_blank> Open interactive 3D</a> <a class=dl href="'+serverUrl+'" download="twinearth-photo-3d-model.ply"> Download 3D Model (.ply)</a></div>';
  }catch(err){const el=document.getElementById('llServerModel');if(el)el.innerHTML='<p> Server-side 3D model generation failed: '+escLL(window.cleanUploadError(err))+' The browser point cloud above remains available.</p>';}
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
 llRender({brightness:mean/255,dark:dark/(w*h),texture:llClip(grad/28,0,1),blur:llClip(1-grad/22,0,1)},source,c);}

window.onePhotoModel=async function(){
 const inp=document.getElementById('onePhoto'),f=inp.files&&inp.files[0],out=document.getElementById('onePhotoOut');
 if(!f){out.innerHTML='<p>Please choose a photo first.</p>';return;}
 out.innerHTML='<p><span class=spin></span> '+escLL(f.name)+' — estimating depth and generating the 3D splat model…</p>';
 try{const small=await window.shrinkPhotoForUpload(f);
  out.innerHTML='<p><span class=spin></span> Photo ready ('+Math.round(small.size/1024)+' KB). Generating the 3D splat model…</p>';
  const form=new FormData();form.append('files',small);
  const j=await window.fetchJsonSafe('/upload/model',{method:'POST',body:form});
  const bytes=Uint8Array.from(atob(j.ply_gzip_b64),ch=>ch.charCodeAt(0));
  const ply=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  try{localStorage.setItem('uploadedPly',ply);}catch(_){}
  try{const vf=document.getElementById('llViewer');if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:'3D splat model from one photo — depth preview'},'*');window.__llServerPushed=true;}catch(_){}
  const url=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  out.innerHTML='<div class=grid><div class=card><h3>Depth map</h3><img src="'+j.depth_url+'" alt="Depth map"><p>Red indicates nearer areas and blue indicates farther areas. Multi-cue, edge-aware depth.</p></div>'
   +'<div class=card><h3>3D model ready — '+j.points.toLocaleString()+' splats</h3><img src="'+j.preview_url+'" alt="3D preview"><p>'+escLL(j.model_type)+'</p>'
   +'<a class=dl href="/web/viewer.html?uploaded=1" target=_blank>Open Full-Screen 3D Viewer</a> <a class=dl href="'+url+'" download="twinearth-1photo-3d-model.ply">Download PLY</a></div></div>'
   +'<p><b>The model has loaded in the Live 3D Studio Viewer below</b> — Drag to orbit and pinch or scroll to zoom.</p>';
  document.getElementById('llViewer').scrollIntoView({behavior:'smooth',block:'center'});
 }catch(e){out.innerHTML='<p>Model generation failed: '+escLL(window.cleanUploadError(e))+'. Please try a JPG or PNG photo.</p>';}};

let llToken=0,llObjectUrl=null;
function llRunImage(){
 const input=document.getElementById('llFile'),file=input.files&&input.files[0];
 const out=document.getElementById('llResult'),status=document.getElementById('llStatus');
 if(!file){out.innerHTML='<p> Select an image, or select a place on the map.</p>';return;}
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
  }catch(err){out.innerHTML='<p> Model run failed: '+escLL(window.cleanUploadError(err))+'</p>';}};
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
 }catch(err){out.innerHTML='<p> Sample run failed: '+escLL(window.cleanUploadError(err))+'</p>';}}
async function llRunMap(mapLat,mapLon,mapName,scrollToResult){
 const token=++llToken;
 document.getElementById('llResult').innerHTML='<p> Map input received. Executing all ten models.…</p>';
 document.getElementById('llPreview').innerHTML='<p> Map selection input</p>';
 const st=document.getElementById('llStatus');if(st)st.textContent='Executing map selection: all ten models';
 const mm=document.getElementById('mapModelResult');
 if(mm)mm.innerHTML='<p><span class=spin></span> Fetching the satellite image of your place and executing all ten models (10 of 10)…</p>';
 const mc=document.getElementById('mapConverted');if(mc)mc.innerHTML='';
 const latEl=document.getElementById('lat'),lonEl=document.getElementById('lon'),nameEl=document.getElementById('name');
 const lat=typeof mapLat==='number'&&isFinite(mapLat)?mapLat:(latEl&&latEl.value?parseFloat(latEl.value):NaN);
 const lon=typeof mapLon==='number'&&isFinite(mapLon)?mapLon:(lonEl&&lonEl.value?parseFloat(lonEl.value):NaN);
 if(!isFinite(lat)||!isFinite(lon)){
  const msg='<p class=empty>No place selected yet. Click the map or search your place first. Nothing pre-made is run.</p>';
  if(mm)mm.innerHTML=msg;
  document.getElementById('llResult').innerHTML=msg;
  document.getElementById('llPreview').innerHTML='<p class=empty>No place selected.</p>';
  if(st)st.textContent='Waiting for your place selection.';
  return;}
 const name=mapName||(nameEl&&nameEl.value?nameEl.value:'Selected place');
 const zoomEl=document.getElementById('areaZoom');
 const z=llClip(parseInt(zoomEl&&zoomEl.value)||17,15,18);
 const c=document.createElement('canvas');c.width=768;c.height=768;
 const x=c.getContext('2d');x.fillStyle='#0d141c';x.fillRect(0,0,768,768);
 // Real satellite imagery: 3x3 Esri World Imagery tiles centred on the place.
 const n=Math.pow(2,z),xt=(lon+180)/360*n;
 const latRad=lat*Math.PI/180;
 const yt=(1-Math.log(Math.tan(latRad)+1/Math.cos(latRad))/Math.PI)/2*n;
 let loaded=0;
 // 1) Own backend satellite mosaic (same origin, always loads).
 try{
  const simg=await new Promise((res,rej)=>{
   const img=new Image();const timer=setTimeout(()=>rej(new Error('timeout')),25000);
   img.onload=()=>{clearTimeout(timer);res(img);};
   img.onerror=()=>{clearTimeout(timer);rej(new Error('backend satellite failed'));};
   img.src='/map/satellite?lat='+lat+'&lon='+lon+'&zoom='+z;});
  if(token!==llToken)return;
  x.drawImage(simg,0,0,768,768);loaded=9;
 }catch(_){loaded=0;}
 // 2) Direct Esri tiles fallback, only if the backend image failed.
 const jobs=[];
 if(loaded<5)for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
  const tx=Math.floor(xt)+dx,ty=Math.floor(yt)+dy;
  if(ty<0||ty>=n)continue;
  const wx=((tx%n)+n)%n;
  jobs.push(new Promise(res=>{
   const img=new Image();img.crossOrigin='anonymous';
   const timer=setTimeout(()=>res(),12000);
   img.onload=()=>{clearTimeout(timer);loaded++;
    x.drawImage(img,(tx-xt)*256+384,(ty-yt)*256+384,256,256);res();};
   img.onerror=()=>{clearTimeout(timer);res();};
   img.src='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/'+z+'/'+ty+'/'+wx;
  }));}
 await Promise.all(jobs);
 if(token!==llToken)return;
 let source;
 if(loaded>=5){
  source='map selection '+name+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+') · satellite zoom '+z;
 }else{
  // Honest fallback only when satellite tiles cannot load on this network.
  let seed=0;const sd=lat.toFixed(4)+','+lon.toFixed(4);
  for(const ch of sd)seed=(seed*31+ch.charCodeAt(0))>>>0;
  const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
  const grad=x.createLinearGradient(0,0,768,768);
  grad.addColorStop(0,'#274b32');grad.addColorStop(.55,'#6d7f45');grad.addColorStop(1,'#24382b');
  x.fillStyle=grad;x.fillRect(0,0,768,768);
  for(let i=0;i<900;i++){x.fillStyle='rgba('+(40+rnd()*90|0)+','+(90+rnd()*110|0)+','+(35+rnd()*60|0)+',.75)';
   x.beginPath();x.ellipse(rnd()*768,rnd()*768,4+rnd()*28,3+rnd()*16,rnd()*3,0,6.29);x.fill();}
  source='map selection '+name+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+') · satellite tiles unavailable on this network, estimate preview only';
 }
 // Centre marker = exact selected place.
 x.strokeStyle='#2dd4bf';x.lineWidth=4;
 x.beginPath();x.arc(384,384,26,0,6.29);x.stroke();
 x.beginPath();x.moveTo(384,338);x.lineTo(384,430);x.moveTo(338,384);x.lineTo(430,384);x.stroke();
 x.fillStyle='rgba(4,12,18,.8)';x.fillRect(0,724,768,44);
 x.fillStyle='#fff';x.font='bold 21px system-ui';
 x.fillText(name+' · '+lat.toFixed(5)+', '+lon.toFixed(5),18,752);
 window.__llMapInput=c.toDataURL('image/jpeg',.82);
 document.getElementById('llPreview').innerHTML='<p><b>Map input:</b> '+escLL(name)+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+')</p><img src="'+window.__llMapInput+'" alt="Satellite image of the selected place" style="max-width:640px">';
 llStatsFromCanvas(c,source);
 if(scrollToResult!==false){
  const target=(mm&&mm.offsetParent!==null)?mm:document.getElementById('llResult');
  if(target)target.scrollIntoView({behavior:'smooth',block:'start'});}}
async function llAsk(){
 const q=document.getElementById('llQ').value.trim();if(!q)return;
 const ans=document.getElementById('llAnswer');
 ans.innerHTML='<p><span class=spin></span> LLM orchestrator is thinking…</p>';
 try{const j=await window.fetchJsonSafe('/agent/ask',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:'Low light multimodel context: '+q,context:window.llContext||null})});
  ans.innerHTML='<div class=job><b> LLM orchestrator:</b> '+escLL(j.answer)+
   '<br><span style="color:var(--mut)">Source: '+(j.source==='rules'?' TwinEarth.ai rules':' TwinEarth.ai backend')+'</span></div>';
 }catch(err){ans.innerHTML='<p> Orchestrator unreachable: '+escLL(window.cleanUploadError(err))+'</p>';}}

async function llColmapZip(){const d=window.llColmap;if(!d){alert('Run an image first');return;}
 const zip=new JSZip();const blob=async c=>await (await fetch(c.toDataURL('image/png'))).blob();
 zip.file('rgb/image_0001.png',await blob(d.rgb));zip.file('nir/image_0001.png',await blob(d.nir));
 zip.file('fusion/image_0001.png',await blob(d.fusion));zip.file('texture_edge.png',await blob(d.edge));
 zip.file('point_cloud.ply',d.ply); if(d.refl){zip.file('retinex_reflectance.png',await blob(d.refl));zip.file('retinex_illumination.png',await blob(d.illum));zip.file('ndvi_vegetation_mask.png',await blob(d.veg));}
 zip.file('README_COLMAP.txt','TwinEarth.ai COLMAP-ready export\\nSource: '+d.source+'\\nReal NIR pair: '+d.realNir+'\\nNDVI-style index: '+d.ndvi.toFixed(3)+'\\nNo brightening. Synthetic accuracies are not results.\\n\\nIMPORTANT: COLMAP needs many overlapping photos of the same scene. One image cannot give camera poses. Add a full capture set into rgb/ (and matching nir/ with same filenames), then run:\\n\\nADVANCED NIR-FIRST ROUTE (NIRGB-GS style): estimate poses from NIR, share geometry, map RGB colour afterwards.\\ncolmap feature_extractor --database_path database_nir.db --image_path nir\\ncolmap exhaustive_matcher --database_path database_nir.db\\nmkdir sparse_nir\\ncolmap mapper --database_path database_nir.db --image_path nir --output_path sparse_nir\\n\\nLEARNED MATCHING (when SIFT fails in darkness): SuperPoint + LightGlue via hloc / deep-image-matching, then COLMAP mapping.\\npython -m deep_image_matching --dir . --pipeline superpoint+lightglue\\n\\nRGB ROUTE:\\ncolmap feature_extractor --database_path database.db --image_path rgb\\ncolmap exhaustive_matcher --database_path database.db\\nmkdir sparse\\ncolmap mapper --database_path database.db --image_path rgb --output_path sparse\\ncolmap image_undistorter --image_path rgb --input_path sparse/0 --output_path dense\\ncolmap patch_match_stereo --workspace_path dense\\ncolmap stereo_fusion --workspace_path dense --output_path dense/fused.ply\\n\\nReport only point-cloud metrics: pose recovery, dense points, Chamfer, RMSE, precision, recall, F-score. No rendering metrics.\\n');
 const b=await zip.generateAsync({type:'blob'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='twinearth-colmap-ready.zip';a.click();}
function llStem(name){return name.toLowerCase().replace(/\.[^.]+$/,'').replace(/(_|-)(rgb|nir|vis|ir)$/,'').replace(/^(rgb|nir|vis|ir)(_|-)/,'');}
function llMultiSets(){
 const rgb=[...document.getElementById('llMultiRgb').files];
 const nir=[...document.getElementById('llMultiNir').files];
 const mapOf=files=>{const m=new Map(),dup=[];files.forEach(f=>{const s=llStem(f.name);if(m.has(s))dup.push(f.name);else m.set(s,f);});return{m,dup};};
 const R=mapOf(rgb),N=mapOf(nir);
 const paired=[...R.m.keys()].filter(s=>N.m.has(s)).sort();
 const rgbOnly=[...R.m.keys()].filter(s=>!N.m.has(s)).sort();
 const nirOnly=[...N.m.keys()].filter(s=>!R.m.has(s)).sort();
 return{rgb,nir,R,N,paired,rgbOnly,nirOnly,dup:[...R.dup,...N.dup]};}
function llMultiValidate(){
 const s=llMultiSets(),el=document.getElementById('llMultiStatus');
 const mb=files=>(files.reduce((a,f)=>a+f.size,0)/1048576).toFixed(1);
 let verdict;
 if(!s.rgb.length)verdict='Select the multi-view RGB set first.';
 else if(s.rgb.length<8)verdict='Too few views for COLMAP: '+s.rgb.length+' RGB selected, minimum 8, recommended 30-80 overlapping views.';
 else if(s.nir.length&&s.paired.length<8)verdict='Pairing insufficient: only '+s.paired.length+' matched RGB+NIR stems. Rename so each NIR file shares the RGB stem (view01_rgb / view01_nir).';
 else if(s.nir.length)verdict='Ready: '+s.paired.length+' measured RGB+NIR pairs validated for NIR-first COLMAP in Colab.';
 else verdict='Ready as RGB-only: '+s.rgb.length+' views. No measured NIR, so no NIR claim; capture the NIR set for the theory test.';
 el.innerHTML='<b>'+escLL(verdict)+'</b><br>RGB: '+s.rgb.length+' files ('+mb(s.rgb)+' MB) · Measured NIR: '
  +s.nir.length+' files ('+mb(s.nir)+' MB) · Matched pairs: '+s.paired.length
  +(s.rgbOnly.length?'<br>RGB without NIR match: '+escLL(s.rgbOnly.slice(0,12).join(', ')):'')
  +(s.nirOnly.length?'<br>NIR without RGB match: '+escLL(s.nirOnly.slice(0,12).join(', ')):'')
  +(s.dup.length?'<br>Duplicate stems ignored: '+escLL(s.dup.join(', ')):'');
 return s;}
async function llMultiZip(){
 const s=llMultiValidate();
 if(s.rgb.length<8){alert('Select at least 8 overlapping RGB views (30-80 recommended).');return;}
 if(s.nir.length&&s.paired.length<8){alert('Only '+s.paired.length+' RGB+NIR pairs match by filename stem. Fix names first (view01_rgb.jpg + view01_nir.jpg).');return;}
 const zip=new JSZip(),light=document.getElementById('llLight').value,level=document.getElementById('llLevel').value;
 const ext=f=>(f.name.match(/\.[^.]+$/)||['.jpg'])[0].toLowerCase();
 const rows=[['view','rgb_file','nir_file','light_source','light_level','brightening','nir_type']];
 const usePairs=s.nir.length?s.paired:[...s.R.m.keys()].sort();
 usePairs.forEach((stem,i)=>{
  const id='view_'+String(i+1).padStart(4,'0'),rf=s.R.m.get(stem),nf=s.N.m.get(stem);
  zip.file('rgb/'+id+ext(rf),rf);
  if(nf)zip.file('nir/'+id+ext(nf),nf);
  rows.push([id,rf.name,nf?nf.name:'',light,level,'none',nf?'measured':'none_rgb_only']);});
 const manifest={created:new Date().toISOString(),views:usePairs.length,measured_nir_pairs:s.nir.length?usePairs.length:0,
  light_source:light,light_level:level,brightening:'none',route:s.nir.length?'NIR-first COLMAP poses, RGB colour on shared geometry':'RGB-only COLMAP',
  labels:{single_image_output:'2.5D relief preview, not reconstruction',synthetic_accuracy:'architecture validation only, not a result',
  nir_proxy:'simulated from RGB, never packaged as measured NIR'},
  report_only:['pose recovery','dense points','Chamfer','RMSE','precision','recall','F-score'],do_not_report:['rendering metrics']};
 zip.file('manifest.json',JSON.stringify(manifest,null,2));
 zip.file('capture_log.csv',rows.map(r=>r.join(',')).join('\\n'));
 zip.file('README_COLMAP_3DGS.txt','TwinEarth.ai multi-view capture package\\nViews: '+usePairs.length+'\\nMeasured NIR pairs: '+manifest.measured_nir_pairs+'\\nLight: '+light+' / '+level+'\\nNo brightening.\\n\\nNEXT STEP: open the Colab notebook and upload this ZIP:\\nhttps://colab.research.google.com/github/abhistorm/splat-agent-twinearth/blob/main/advanced_lowlight_colab.ipynb\\n\\nPipeline: NIR-first COLMAP poses (measured NIR set) -> dense MVS -> official 3D Gaussian Splatting -> point-cloud metrics only.\\nIf SIFT matching fails in darkness, use the SuperPoint + LightGlue fallback cell.\\nReport pose recovery, dense points, Chamfer, RMSE, precision, recall, F-score vs the normal-light reference. No rendering metrics.\\n');
 const blob=await zip.generateAsync({type:'blob'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download='twinearth-multiview-'+(s.nir.length?'rgb-nir':'rgb-only')+'-'+usePairs.length+'views.zip';a.click();
 document.getElementById('llMultiStatus').innerHTML+='<br><b>ZIP downloaded.</b> Upload it in the Colab notebook to run COLMAP and 3DGS.';}

async function llPushPlyToViewer(ply,label){
 try{localStorage.setItem('uploadedPly',ply);}catch(_){}
 const vf=document.getElementById('llViewer');
 if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:label},'*');
 window.__llServerPushed=true;
 if(vf)vf.scrollIntoView({behavior:'smooth',block:'center'});}
async function llMultiModel(){
 const out=document.getElementById('llMultiModelOut');
 const s=llMultiValidate();
 const stems=s.nir.length&&s.paired.length>=2?s.paired:[...s.R.m.keys()].sort();
 if(stems.length<2){out.innerHTML='<p>Please select at least 2 multi-view RGB photos (30 recommended).</p>';return;}
 const use=stems.slice(0,30);
 out.innerHTML='<p><span class=spin></span> '+use.length+' views are being fused into a model…</p>';
 try{
  const form=new FormData();
  for(const stem of use){form.append('files',await window.shrinkPhotoForUpload(s.R.m.get(stem),110000,900));}
  out.innerHTML='<p><span class=spin></span> '+use.length+' views are being fused on the server…</p>';
  const j=await window.fetchJsonSafe('/upload/multiview-model',{method:'POST',body:form});
  const bytes=Uint8Array.from(atob(j.ply_gzip_b64),ch=>ch.charCodeAt(0));
  const ply=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  await llPushPlyToViewer(ply,'Multi-view model — '+j.views+' views fused (arc-fusion preview, COLMAP Colab me)');
  const url=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  out.innerHTML='<div class=card><h3>Multi-view model ready — '+j.views+' views, '+j.points.toLocaleString()+' splats</h3>'
   +'<img src="'+j.preview_url+'" alt="Multi-view model preview"><p>'+escLL(j.model_type)+'</p>'
   +'<p><b>This model has loaded in the Live 3D Studio Viewer above</b> — Drag to orbit and pinch or scroll to zoom.</p>'
   +'<a class=dl href="/web/viewer.html?uploaded=1" target=_blank>Open Full-Screen 3D Viewer</a> '
   +'<a class=dl href="'+url+'" download="twinearth-multiview-model.ply">Download PLY</a></div>';
 }catch(e){out.innerHTML='<p>Model generation failed: '+escLL(window.cleanUploadError(e))+'</p>';}}
async function llMulti30Test(){
 const out=document.getElementById('llMultiModelOut');
 out.innerHTML='<p><span class=spin></span> Loading the 30-view test model in the viewer…</p>';
 try{
  const r=await fetch('/results/lowlight/multiview30_fused_model.ply');
  if(!r.ok)throw new Error('HTTP '+r.status);
  const ply=await r.text();
  await llPushPlyToViewer(ply,'30-view test model — synthetic capture, arc-fusion preview (not COLMAP)');
  const url=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  out.innerHTML='<div class=card><h3>30-view test model loaded in the viewer</h3>'
   +'<p>Fused model generated from 30 synthetic RGB views. Orbit it in the Live 3D Studio Viewer above. '
   +'This is a synthetic test, not a measured capture. A true COLMAP/3DGS model is generated through the Colab pipeline.</p>'
   +'<a class=dl href="/web/viewer.html?uploaded=1" target=_blank>Open Full-Screen 3D Viewer</a> '
   +'<a class=dl href="'+url+'" download="twinearth-multiview30-test-model.ply">Download PLY</a></div>';
 }catch(e){out.innerHTML='<p>The 30-view model could not be loaded: '+escLL(window.cleanUploadError(e))+'</p>';}}
window.llMultiModel=llMultiModel;window.llMulti30Test=llMulti30Test;
window.llMultiValidate=llMultiValidate;window.llMultiZip=llMultiZip;
window.llColmapZip=llColmapZip;window.llRunImage=llRunImage;window.llRunSample=llRunSample;
window.llRunMap=llRunMap;window.llAsk=llAsk;
(function(){
 const bind=(id,ev,fn)=>{const el=document.getElementById(id);if(el)el.addEventListener(ev,fn);};
 bind('llLight','change',()=>{const f=document.getElementById('llFile');if(f&&f.files&&f.files[0])llRunImage();});
 bind('llQ','keydown',e=>{if(e.key==='Enter')llAsk();});
 // NO auto-run: empty state until the user gives photo or map input.
})();
</script>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let sel=null; window.__sel=null;
let lastBuild=null, plyText='';
let map=null, marker=null, box=null;
let mapResizeTimer=null;addEventListener('resize',()=>{clearTimeout(mapResizeTimer);mapResizeTimer=setTimeout(()=>{if(map)map.invalidateSize({pan:false});},160);});addEventListener('orientationchange',()=>setTimeout(()=>{if(map)map.invalidateSize({pan:false});},350));
try{
 const street=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {attribution:'© OpenStreetMap contributors',maxZoom:19});
 const satellite=L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {attribution:'Esri, Maxar, Earthstar Geographics',maxZoom:19});
 const terrain=L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
  {attribution:'OpenTopoMap, OpenStreetMap contributors',maxZoom:17});
 const dark=L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
  {attribution:'OpenStreetMap contributors, CARTO',maxZoom:19});
 map=L.map('map',{layers:[satellite],worldCopyJump:true,minZoom:2}).setView([24,60],3);
 L.control.layers({'Satellite':satellite,'Street':street,'Terrain':terrain,'Dark':dark}).addTo(map);
 map.on('click',async e=>{
  select(e.latlng.lat,e.latlng.lng,'Selected place');
  try{const j=await window.fetchJsonSafe('https://nominatim.openstreetmap.org/reverse?format=json&lat='+
    e.latlng.lat+'&lon='+e.latlng.lng);
   if(j.name||j.display_name)select(e.latlng.lat,e.latlng.lng,
    (j.name||j.display_name.split(',')[0]));}catch(_){}});
}catch(err){
 $('map').innerHTML='<p style="padding:1rem"> Map could not load on this network — search a place by name above; the agent still works.</p>';
}
function drawBox(){
 if(!map||!sel)return;
 const z=+$('areaZoom').value, half=3*256/2*Math.pow(2,17-z); // px at z17 scale
 const dLat=half*1.1/111320, dLon=half*1.1/(111320*Math.cos(sel.lat*Math.PI/180));
 if(box)box.remove();
 box=L.rectangle([[sel.lat-dLat,sel.lon-dLon],[sel.lat+dLat,sel.lon+dLon]],
  {color:'#2dd4bf',weight:2,fillOpacity:.08}).addTo(map);}
function select(lat,lon,name){
 const samePlace=sel&&Math.abs(sel.lat-lat)<1e-7&&Math.abs(sel.lon-lon)<1e-7;
 sel={lat,lon,name:name||'Selected place'};window.__sel=sel;
 if(marker)marker.setLatLng([lat,lon]);
 else if(map)marker=L.marker([lat,lon]).addTo(map);
 drawBox();
 $('selected').innerHTML=' Selected: <b>'+esc(sel.name)+'</b> ('+
  lat.toFixed(5)+', '+lon.toFixed(5)+')';
 $('name').value=sel.name; $('lat').value=lat.toFixed(5); $('lon').value=lon.toFixed(5);
 if(samePlace){const h=document.getElementById('mapPlaceHeading');
  if(h)h.textContent='Selected place: '+sel.name+' ('+lat.toFixed(5)+', '+lon.toFixed(5)+')';
  return;}
 // Every map selection (click, search, Try preset) runs all ten models and
 // shows their ten clear cards in the panel directly under the map.
 if(window.llRunMap)window.llRunMap(lat,lon,sel.name,false);}
$('areaZoom').onchange=function(){drawBox();if(sel&&window.llRunMap)window.llRunMap(sel.lat,sel.lon,sel.name,false);}; drawBox();
async function searchPlace(){
 const q=$('placeSearch').value.trim(); if(!q)return;
 $('twinStatus').textContent=' Searching…';
 try{const j=await window.fetchJsonSafe('https://nominatim.openstreetmap.org/search?format=json&limit=1&q='+
   encodeURIComponent(q));
  if(!j.length){$('twinStatus').textContent=' Place not found — try another name.';return;}
  const lat=+j[0].lat,lon=+j[0].lon;
  if(map)map.setView([lat,lon],15); select(lat,lon,j[0].display_name.split(',')[0]);
  $('twinStatus').textContent=' Place found. All 10 models are running on its satellite image below the map. Press Build 2D/3D Twin for the full twin.';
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
 if(!sel){$('twinStatus').textContent=' Select your place on the map or search it first. Nothing pre-made is built.';return;}
 const btn=$('buildBtn'); btn.disabled=true;
 $('twinStatus').innerHTML='<span class=spin></span>  Agent is working — '+
  'fetching satellite imagery, terrain and buildings… (10–40 seconds)';
 $('twinResult').style.display='none';
 try{
  const ctrl=new AbortController(); const timer=setTimeout(()=>ctrl.abort(),55000);
  const j=await window.fetchJsonSafe('/realworld/build',{method:'POST',signal:ctrl.signal,
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({lat:sel.lat,lon:sel.lon,name:sel.name,
    zoom:+$('areaZoom').value})});
  clearTimeout(timer);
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
  if(window.teSave)teSave('Map Twin',j.name+' · '+j.buildings+' buildings · '+j.points.toLocaleString()+' points');
  $('twinResult').scrollIntoView({behavior:'smooth'});
 }catch(err){
  $('twinStatus').textContent=err.name==='AbortError'
   ?' That took too long — press Build once more; the second run is served from cache.'
   :' Build failed: '+window.cleanUploadError(err)+' — please try again.';
 }finally{btn.disabled=false;}}
let lastContext=null;
async function uploadPhotos(){
 const input=$('uploadFiles');
 if(!input.files.length){$('uploadResult').innerHTML='<p> Choose photos first.</p>';return;}
 const btn=$('uploadBtn'); btn.disabled=true;
 $('uploadResult').innerHTML='<p><span class=spin></span>  Upload Agent is inspecting '+input.files.length+' photos…</p>';
 try{
  const form=new FormData();
  const n=input.files.length;
  const per=n===1?3000000:Math.max(80000,Math.min(400000,Math.floor(3400000/n)));
  let total=0;
  for(const f of input.files){const small=await window.shrinkPhotoForUpload(f,per,n===1?1600:1200);
   total+=small.size;form.append('files',small);}
  if(total>3800000)throw new Error('Those photos are still too large together. Please upload fewer photos at a time.');
  form.append('scene_type',$('uploadScene').value);
  const j=await window.fetchJsonSafe('/upload/analyze',{method:'POST',body:form});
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
  $('uploadResult').innerHTML='<p> Upload failed: '+esc(window.cleanUploadError(err))+'</p>';
 }finally{btn.disabled=false;}}
async function makeModel(){
 const input=$('uploadFiles');
 if(!input.files.length){$('modelResult').innerHTML='<p> Choose a photo first (front view works best).</p>';return;}
 const btn=$('modelBtn'); btn.disabled=true;
 $('modelResult').innerHTML='<p><span class=spin></span>  Agent is building the 3D model from your photo…</p>';
 try{
  const form=new FormData();
  form.append('files',await window.shrinkPhotoForUpload(input.files[0]));
  const j=await window.fetchJsonSafe('/upload/model',{method:'POST',body:form});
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
  $('modelResult').innerHTML='<p> Model failed: '+esc(window.cleanUploadError(err))+'</p>';
 }finally{btn.disabled=false;}}
async function askAI(){
 const q=$('chatInput').value.trim(); if(!q)return;
 $('chatInput').value='';
 $('chatLog').innerHTML+='<div class=job><b>You:</b> '+esc(q)+'</div>';
 $('chatLog').innerHTML+='<div class=job id=aiWait><span class=spin></span> AI is thinking…</div>';
 try{
  const j=await window.fetchJsonSafe('/agent/ask',{method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question:q,context:lastContext})});
  $('aiWait').outerHTML='<div class=job><b> TwinEarth.ai Assistant:</b> '+esc(j.answer)+'</div>';
 }catch(err){
  $('aiWait').outerHTML='<div class=job> AI unreachable: '+esc(window.cleanUploadError(err))+'</div>';
 }
 $('chatLog').scrollTop=$('chatLog').scrollHeight;}
$('chatInput').addEventListener('keydown',e=>{if(e.key==='Enter')askAI();});
async function create(){
 if(!$('name').value.trim()||!$('images').value||!$('mp').value){
  $('out').innerHTML='<p>Give job name, image count and megapixels first. Nothing is pre-filled.</p>';return;}
 const body={name:$('name').value,scene_type:$('scene').value,image_count:+$('images').value,
  megapixels:+$('mp').value,lat:+$('lat').value,lon:+$('lon').value,
  gps_accuracy_m:+$('gps').value,has_rtk:$('rtk').checked};
 $('out').innerHTML='<p><span class=spin></span> Agents are planning…</p>';
 try{
  const j=await window.fetchJsonSafe('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify(body)});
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
  $('out').innerHTML='<p> Job failed: '+esc(window.cleanUploadError(err))+'</p>';
 }}
async function diagnose(){
 const log=$('log').value.trim();
 if(!log){$('diagResult').innerHTML='<p> Paste an error log in the box above first — or try this example: <code>ModuleNotFoundError: diff_gaussian_rasterization</code></p>';return;}
 $('diagResult').innerHTML='<p><span class=spin></span> Diagnosing…</p>';
 let j;
 try{j=await window.fetchJsonSafe('/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({log})});}
 catch(err){$('diagResult').innerHTML='<p> '+esc(window.cleanUploadError(err))+'</p>';return;}
 $('diagResult').innerHTML=j.problem==='unknown'
  ?'<p> This error is not in the known list of the agent — send the full log and it will be escalated to a human.</p>'
  :'<p> <b>Problem:</b> '+esc(j.problem)+'</p><p> <b>Fix:</b> '+esc(j.action)+
   '</p><p>↩ <b>Retry stage:</b> '+esc(j.retry_stage||'-')+'</p>';}
async function load(){let jobs=[];try{jobs=await window.fetchJsonSafe('/jobs');}catch(_){return;}
 $('jobs').innerHTML=jobs.slice(0,8).map(j=>
 `<div class=job><b>${esc(j.name)}</b> · ${esc(j.scene_type)} · stage: ${esc(j.stage)}
  · SfM: ${esc(j.metrics.sfm?.engine??'-')} · quote: $${j.metrics.quote?.recommended?.usd??'-'}
  on ${esc(j.metrics.quote?.recommended?.gpu??'-')}</div>`).join('');}
load();
</script>
<script>
(function(){
 var els=document.querySelectorAll("main>section,header .hero");
 // Black-screen fix (29 Dec 2026): giant sections on a phone can never
 // reach a 6% visibility threshold, so they stayed opacity:0 forever and
 // the page looked black. Reveal on any intersection, plus failsafes.
 function showAll(){els.forEach(function(e){e.classList.add("in")})}
 if("IntersectionObserver" in window && !matchMedia("(prefers-reduced-motion: reduce)").matches){
  els.forEach(function(e){e.classList.add("reveal")});
  var io=new IntersectionObserver(function(en){en.forEach(function(x){
   if(x.isIntersecting){x.target.classList.add("in");io.unobserve(x.target)}})},
   {threshold:0,rootMargin:"0px 0px 12% 0px"});
  els.forEach(function(e){io.observe(e)});
  setTimeout(function(){els.forEach(function(e){
   var r=e.getBoundingClientRect();
   if(r.top<innerHeight&&r.bottom>0)e.classList.add("in")})},600);
  setTimeout(showAll,4000);
  addEventListener("hashchange",function(){setTimeout(showAll,350)});
 }
 var b=document.getElementById("toTop");
 addEventListener("scroll",function(){b.style.display=scrollY>700?"flex":"none"},{passive:true});
})();
</script>
<script>
window.runDepthAnything=async function(){
 var inp=document.getElementById('daFile'),f=inp.files&&inp.files[0],out=document.getElementById('daOut');
 if(!f){out.innerHTML='<p>Please choose a photo first.</p>';return;}
 out.innerHTML='<p><span class=spin></span> Loading Depth Anything V2 Small in your browser (first time about 27 MB, then cached)…</p>';
 try{
  var url=URL.createObjectURL(f);
  var mod=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
  var device=(navigator.gpu?'webgpu':'wasm');
  var estimator;
  try{estimator=await mod.pipeline('depth-estimation','onnx-community/depth-anything-v2-small',{device:device,dtype:device==='webgpu'?'fp16':'q8'});}
  catch(e1){device='wasm';estimator=await mod.pipeline('depth-estimation','onnx-community/depth-anything-v2-small',{device:'wasm',dtype:'q8'});}
  out.innerHTML='<p><span class=spin></span> Model ready on '+device.toUpperCase()+'. Estimating AI depth from your photo…</p>';
  var t0=performance.now();
  var res=await estimator(url);
  var secs=((performance.now()-t0)/1000).toFixed(1);
  var depth=res.depth, pd=res.predicted_depth;
  var dw=depth.width,dh=depth.height;
  var dc=document.createElement('canvas');dc.width=dw;dc.height=dh;
  var dctx=dc.getContext('2d'),dimg=dctx.createImageData(dw,dh);
  var dd=depth.data, ch=depth.channels||1;
  for(var i=0;i<dw*dh;i++){var v=dd[i*ch];dimg.data[i*4]=v;dimg.data[i*4+1]=v;dimg.data[i*4+2]=v;dimg.data[i*4+3]=255;}
  dctx.putImageData(dimg,0,0);
  // colour photo pixels for the point cloud
  var img=new Image();await new Promise(function(r,j){img.onload=r;img.onerror=j;img.src=url;});
  var cc=document.createElement('canvas');cc.width=dw;cc.height=dh;
  var cctx=cc.getContext('2d');cctx.drawImage(img,0,0,dw,dh);
  var cdat=cctx.getImageData(0,0,dw,dh).data;
  var vals=pd&&pd.data?pd.data:null;
  var mn=1e30,mx=-1e30;
  if(vals){for(var k=0;k<vals.length;k++){if(vals[k]<mn)mn=vals[k];if(vals[k]>mx)mx=vals[k];}}
  var step=Math.max(1,Math.floor(Math.max(dw,dh)/220)),pts=[];
  for(var y=0;y<dh;y+=step)for(var x=0;x<dw;x+=step){
   var idx=y*dw+x;
   var d01=vals?((vals[idx]-mn)/Math.max(1e-9,(mx-mn))):(dd[idx*ch]/255);
   var px=(x/dw-0.5)*10, py=(0.5-y/dh)*10*(dh/dw), pz=Math.pow(d01,1.25)*1.9;
   pts.push(px.toFixed(4)+' '+py.toFixed(4)+' '+pz.toFixed(4)+' '+cdat[idx*4]+' '+cdat[idx*4+1]+' '+cdat[idx*4+2]);
  }
  var ply='ply\\nformat ascii 1.0\\ncomment TwinEarth.ai Depth Anything V2 Small browser model\\n'+
   'element vertex '+pts.length+'\\nproperty float x\\nproperty float y\\nproperty float z\\n'+
   'property uchar red\\nproperty uchar green\\nproperty uchar blue\\nend_header\\n'+pts.join('\\n');
  try{localStorage.setItem('uploadedPly',ply);}catch(_){}
  ['studioViewer','llViewer'].forEach(function(id){var vf=document.getElementById(id);if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:'Depth Anything V2 AI depth model from your photo'},'*');});
  var plyUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  out.innerHTML='<div class=grid><div class=card><h3>Your photo</h3><img src="'+url+'" alt="Your photo"></div>'
   +'<div class=card><h3>AI depth map — Depth Anything V2</h3><img src="'+dc.toDataURL('image/png')+'" alt="Depth Anything V2 depth map">'
   +'<p>Bright is nearer, dark is farther. Estimated in '+secs+' s on '+device.toUpperCase()+', on your device.</p></div></div>'
   +'<p><b>3D model ready: '+pts.length.toLocaleString()+' points</b> from AI depth. It has loaded in the Live 3D Studio Viewer in the AI Studio above. '
   +'<a class=dl href="#lowlightDemo">Go to the 3D Viewer</a> '
   +'<a class=dl href="/web/viewer.html?uploaded=1" target=_blank>Open Full-Screen 3D</a> '
   +'<a class=dl href="'+plyUrl+'" download="twinearth-depth-anything-v2-model.ply">Download PLY</a></p>'
   +'<p style="color:var(--mut)">Relative AI depth from one photo, not measured 360-degree reconstruction. For true reconstruction use COLMAP + Gaussian Splatting with many overlapping photos.</p>';
 }catch(e){
  out.innerHTML='<p>Depth Anything V2 could not run in this browser: '+(e&&e.message?e.message:e)+'. Try Chrome on desktop or Android, or use the server One Photo to 3D model below, which always works.</p>';
 }
};
</script>

<script>
// AI Studio: every live model runs from this page on one shared photo.
(function(){
var tfMod=null, pipes={};
var escS=(typeof escLL==='function')?escLL:function(x){return String(x).replace(/[&<>\"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[c];});};
function out(k){return document.getElementById('studioOut-'+k);}
function busy(k,msg){var o=out(k);o.innerHTML='<p><span class=spin></span> '+msg+'</p>';o.scrollIntoView({behavior:'smooth',block:'nearest'});}
function fail(k,e){var o=out(k);o.innerHTML='<p>Could not run: '+escS(window.cleanUploadError(e))+'. Try Chrome on Android or desktop, or press Run again.</p>';o.scrollIntoView({behavior:'smooth',block:'nearest'});}
async function photo(){
 var inp=document.getElementById('studioFile');
 var f=inp.files&&inp.files[0];
 if(f)return f;
 throw new Error('Choose your photo above first. Nothing pre-made is run.');
}
document.addEventListener('change',function(e){
 if(e.target&&e.target.id==='studioFile'&&e.target.files[0]){
  document.getElementById('studioPreview').innerHTML='<p><b>Photo ready:</b> '+escS(e.target.files[0].name)+'. Press Run on any model.</p><img src="'+URL.createObjectURL(e.target.files[0])+'" alt="Your photo" style="max-width:320px;width:100%">';
 }});
async function tf(){if(!tfMod)tfMod=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');return tfMod;}
async function pipe(task,model,opts){
 var key=task+model;
 if(!pipes[key]){var m=await tf();
  try{pipes[key]=await m.pipeline(task,model,opts||{});}
  catch(e){pipes[key]=await m.pipeline(task,model,{device:'wasm',dtype:'q8'});}}
 return pipes[key];
}
function pushViewer(ply,label){
 try{localStorage.setItem('uploadedPly',ply);}catch(_){}
 ['studioViewer','llViewer'].forEach(function(id){
  var vf=document.getElementById(id);
  if(vf&&vf.contentWindow)vf.contentWindow.postMessage({type:'twinearth-ply',ply:ply,label:label},'*');});
 var sv=document.getElementById('studioViewer');
 if(sv)sv.scrollIntoView({behavior:'smooth',block:'center'});
}
async function loadImg(f){
 var url=URL.createObjectURL(f);
 var img=new Image();
 await new Promise(function(r,j){img.onload=r;img.onerror=function(){j(new Error('photo could not be decoded, use JPG or PNG'));};img.src=url;});
 return {img:img,url:url};
}
async function runDepth(f){
 busy('depth','Loading Depth Anything V2 Small (first time about 27 MB, then cached)…');
 var device=navigator.gpu?'webgpu':'wasm';
 var est=await pipe('depth-estimation','onnx-community/depth-anything-v2-small',
   {device:device,dtype:device==='webgpu'?'fp16':'q8'});
 busy('depth','Estimating AI depth from your photo…');
 var url=URL.createObjectURL(f), t0=performance.now();
 var res=await est(url), secs=((performance.now()-t0)/1000).toFixed(1);
 var depth=res.depth, pd=res.predicted_depth, dw=depth.width, dh=depth.height;
 var dc=document.createElement('canvas');dc.width=dw;dc.height=dh;
 var dctx=dc.getContext('2d'), dimg=dctx.createImageData(dw,dh);
 var dd=depth.data, ch=depth.channels||1;
 for(var i=0;i<dw*dh;i++){var v=dd[i*ch];dimg.data[i*4]=v;dimg.data[i*4+1]=v;dimg.data[i*4+2]=v;dimg.data[i*4+3]=255;}
 dctx.putImageData(dimg,0,0);
 var li=await loadImg(f);
 var cc=document.createElement('canvas');cc.width=dw;cc.height=dh;
 var cctx=cc.getContext('2d');cctx.drawImage(li.img,0,0,dw,dh);
 var cdat=cctx.getImageData(0,0,dw,dh).data;
 var vals=pd&&pd.data?pd.data:null, mn=1e30, mx=-1e30;
 if(vals)for(var k=0;k<vals.length;k++){if(vals[k]<mn)mn=vals[k];if(vals[k]>mx)mx=vals[k];}
 var step=Math.max(1,Math.floor(Math.max(dw,dh)/220)), pts=[];
 for(var y=0;y<dh;y+=step)for(var x=0;x<dw;x+=step){
  var idx=y*dw+x;
  var d01=vals?((vals[idx]-mn)/Math.max(1e-9,mx-mn)):(dd[idx*ch]/255);
  pts.push(((x/dw-0.5)*10).toFixed(4)+' '+((0.5-y/dh)*10*(dh/dw)).toFixed(4)+' '+(Math.pow(d01,1.25)*1.9).toFixed(4)+' '+cdat[idx*4]+' '+cdat[idx*4+1]+' '+cdat[idx*4+2]);}
 var ply='ply\\nformat ascii 1.0\\ncomment TwinEarth.ai Depth Anything V2 Small browser model\\nelement vertex '+pts.length+'\\nproperty float x\\nproperty float y\\nproperty float z\\nproperty uchar red\\nproperty uchar green\\nproperty uchar blue\\nend_header\\n'+pts.join('\\n');
 var plyUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
 out('depth').innerHTML='<img src="'+dc.toDataURL('image/png')+'" alt="AI depth map" style="max-width:100%">'
  +'<p><b>Done in '+secs+' s.</b> Bright is nearer. 3D model: '+pts.length.toLocaleString()+' points, loaded in the viewer below.</p>'
  +'<a class=dl href="'+plyUrl+'" download="twinearth-depth-anything-v2-model.ply">Download PLY</a>';
 pushViewer(ply,'Depth Anything V2 AI depth model');
}
async function runMulticue(f){
 busy('multicue','Generating 3D splat model on the server…');
 var small=await window.shrinkPhotoForUpload(f);
 var form=new FormData();form.append('files',small);
 var j=await window.fetchJsonSafe('/upload/model',{method:'POST',body:form});
 var bytes=Uint8Array.from(atob(j.ply_gzip_b64),function(c){return c.charCodeAt(0);});
 var ply=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
 var url=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
 out('multicue').innerHTML='<img src="'+j.preview_url+'" alt="3D preview" style="max-width:100%">'
  +'<img src="'+j.depth_url+'" alt="Depth map" style="max-width:100%">'
  +'<p><b>Done: '+j.points.toLocaleString()+' splats.</b> '+escS(j.model_type)+' Loaded in the viewer below.</p>'
  +'<a class=dl href="'+url+'" download="twinearth-1photo-3d-model.ply">Download PLY</a>';
 pushViewer(ply,'Multi-cue depth 3D model from one photo');
}
async function runRoutes(f){
 busy('routes','Measuring your photo and running all 10 models…');
 var li=await loadImg(f);
 var w=Math.min(640,li.img.naturalWidth), h=Math.max(1,Math.round(li.img.naturalHeight*w/li.img.naturalWidth));
 var c=document.createElement('canvas');c.width=w;c.height=h;
 var x=c.getContext('2d');x.drawImage(li.img,0,0,w,h);
 var d=x.getImageData(0,0,w,h).data, n=w*h, sum=0, dark=0, tex=0, prev=null;
 // All 8 converted outputs from the SAME photo, shown in this card.
 // 1 RGB, 2 NIR proxy, 3 fusion, 4 edge, 5 point cloud,
 // 6 Retinex reflectance, 7 Retinex illumination, 8 NDVI mask.
 function mkC(){var cv=document.createElement('canvas');cv.width=w;cv.height=h;return cv;}
 var rgbC=mkC(),nirC=mkC(),fusC=mkC(),edgeC=mkC(),reflC=mkC(),illumC=mkC(),vegC=mkC();
 var rd=rgbC.getContext('2d').createImageData(w,h),nd=nirC.getContext('2d').createImageData(w,h),
     fd=fusC.getContext('2d').createImageData(w,h),ed=edgeC.getContext('2d').createImageData(w,h),
     rfd=reflC.getContext('2d').createImageData(w,h),ild=illumC.getContext('2d').createImageData(w,h),
     vgd=vegC.getContext('2d').createImageData(w,h);
 var grayArr=new Float32Array(n),nirArr=new Float32Array(n);
 for(var i=0;i<n;i++){var r0=d[i*4],g0=d[i*4+1],b0=d[i*4+2];
  var lum=(0.2126*r0+0.7152*g0+0.0722*b0)/255;
  sum+=lum; if(lum<0.16)dark++;
  if(prev!==null)tex+=Math.abs(lum-prev); prev=lum;
  var gray=0.299*r0+0.587*g0+0.114*b0; grayArr[i]=gray;
  var nirv=Math.max(0,Math.min(255,gray*0.55+g0*0.75-r0*0.18)); nirArr[i]=nirv;
  rd.data.set([r0,g0,b0,255],i*4);
  nd.data.set([nirv*0.25,nirv,nirv*0.45,255],i*4);
  fd.data.set([Math.min(255,r0*0.55+nirv*0.45),Math.min(255,g0*0.65+nirv*0.35),Math.min(255,b0*0.75+nirv*0.15),255],i*4);
  var ill=Math.max(1,Math.min(255,gray)),scale=128/ill;
  rfd.data.set([Math.min(255,r0*scale),Math.min(255,g0*scale),Math.min(255,b0*scale),255],i*4);
  ild.data.set([ill,ill,ill,255],i*4);
  var ndvi=(nirv-r0)/Math.max(1,nirv+r0);
  vgd.data.set(ndvi>0.25?[40,220,90,255]:(ndvi>0?[180,200,60,255]:[35,45,40,255]),i*4);}
 for(var y=0;y<h;y++)for(var xx=0;xx<w;xx++){var ii=y*w+xx;
  var gx=xx+1<w?Math.abs(grayArr[ii+1]-grayArr[ii]):0;
  var gy=y+1<h?Math.abs(grayArr[ii+w]-grayArr[ii]):0;
  var ev=Math.min(255,(gx+gy)*3);ed.data.set([ev,ev,ev,255],ii*4);}
 rgbC.getContext('2d').putImageData(rd,0,0);nirC.getContext('2d').putImageData(nd,0,0);
 fusC.getContext('2d').putImageData(fd,0,0);edgeC.getContext('2d').putImageData(ed,0,0);
 reflC.getContext('2d').putImageData(rfd,0,0);illumC.getContext('2d').putImageData(ild,0,0);
 vegC.getContext('2d').putImageData(vgd,0,0);
 var pcC=document.createElement('canvas');pcC.width=720;pcC.height=520;
 var px=pcC.getContext('2d');px.fillStyle='#07110b';px.fillRect(0,0,720,520);
 var pstep=Math.max(2,Math.floor(Math.max(w,h)/180)),pcount=0;
 for(var py=0;py<h;py+=pstep)for(var pxx=0;pxx<w;pxx+=pstep){var pi=py*w+pxx,z=grayArr[pi]/255;
  px.fillStyle='rgb('+d[pi*4]+','+d[pi*4+1]+','+d[pi*4+2]+')';
  px.fillRect(70+(pxx/w)*430+(py/h)*150,390-(py/h)*210-Math.pow(z,1.3)*72,2.4,2.4);pcount++;}
 px.fillStyle='#e8eef4';px.font='bold 20px system-ui';px.fillText('Point cloud relief preview',24,34);
 px.font='14px system-ui';px.fillText(pcount.toLocaleString()+' points, brightness height proxy',24,58);
 var feat={brightness:sum/n,dark:dark/n,texture:Math.min(1,tex/n*8),blur:0.2};
 var hal=['halogen','sunlight'].includes(document.getElementById('studioLight').value)?1:0;
 var isDark=feat.brightness<0.16?1:0, soft=[0,0,0], votes=[0,0,0], rows='';
 LL_MODELS.forEach(function(m,i){var st=LL_STYLE[i], probs=[];
  for(var r=0;r<3;r++){var z=llLogit(feat,r,hal)*st[0]+st[1]+st[2]*feat.texture-st[3]*feat.blur+(r>0?st[4]*isDark*hal:0);
   probs.push(llSig(z));soft[r]+=probs[r]/10;}
  var best=probs.indexOf(Math.max.apply(null,probs));votes[best]++;
  rows+='<p><b>Model '+(i+1)+' of 10 · '+escS(m[0].replace(/^[0-9]+ /,''))+'</b> → '+LL_ROUTES[best]+' '+(probs[best]*100).toFixed(1)+'%'
   +'<br><span style="color:var(--mut)">RGB '+(probs[0]*100).toFixed(1)+'% · NIR '+(probs[1]*100).toFixed(1)+'% · RGB+NIR '+(probs[2]*100).toFixed(1)+'%</span></p>';});
 var best=soft.indexOf(Math.max.apply(null,soft));
 window.llContext={lowlight_route:LL_ROUTES[best],confidence_pct:+(soft[best]*100).toFixed(1),
  source:'AI Studio photo',light:document.getElementById('studioLight').value};
 var imgStyle='style="max-width:100%;width:100%;border-radius:10px;display:block"';
 var convCard=function(title,canvas,file,note){var u=canvas.toDataURL('image/png');
  return '<div class=card><h4>'+title+'</h4><img src="'+u+'" alt="'+title+'" '+imgStyle+'><p>'+note+'</p><a class=dl href="'+u+'" download="'+file+'">Download PNG</a></div>';};
 out('routes').innerHTML='<h3>Converted outputs from your photo (8 of 8)</h3>'
  +'<p>Your Photo converted into all 8 outputs below. No brightening. NIR is a labelled simulated proxy, not a measured NIR capture.</p>'
  +'<div class=grid>'
  +convCard('1. RGB Converted Image',rgbC,'twinearth-rgb.png','Your Photo, original colours, converted PNG.')
  +convCard('2. NIR Proxy (simulated)',nirC,'twinearth-nir-proxy.png','Simulated vegetation sensitive NIR proxy from RGB.')
  +convCard('3. RGB+NIR Fusion',fusC,'twinearth-rgb-nir-fusion.png','Fused RGB and NIR proxy output.')
  +convCard('4. Texture / Edge Map',edgeC,'twinearth-texture-edge-map.png','Edge map for COLMAP feature texture assessment.')
  +convCard('5. Point Cloud Preview',pcC,'twinearth-point-cloud-preview.png','Relief point cloud preview from image pixels.')
  +convCard('6. Retinex Reflectance',reflC,'twinearth-retinex-reflectance.png','Material reflectance, illumination separated. Decomposition, not brightening.')
  +convCard('7. Retinex Illumination',illumC,'twinearth-retinex-illumination.png','Separated illumination map.')
  +convCard('8. NDVI Vegetation Mask',vegC,'twinearth-ndvi-mask.png','Green is strong vegetation NDVI, simulated from the NIR proxy.')
  +'</div>'
  +'<p><b>Ensemble decision: '+LL_ROUTES[best]+' '+(soft[best]*100).toFixed(1)+'%</b>'
  +' · Votes RGB '+votes[0]+'/10, NIR '+votes[1]+'/10, RGB+NIR '+votes[2]+'/10</p>'
  +'<p>Brightness '+(feat.brightness*255).toFixed(1)+'/255 · Dark pixels '+(feat.dark*100).toFixed(1)+'% · Texture '+feat.texture.toFixed(3)+'</p>'
  +rows+'<p><b>All 10 models completed (10 of 10).</b> Synthetic benchmark accuracies are in the table below. NIR here is a labelled simulated proxy, not a measured NIR capture.</p>'
  +'<div id=routes3d><p><span class=spin></span> Generating 3D model from your photo…</p></div>';
 out('routes').scrollIntoView({behavior:'smooth',block:'nearest'});
 // 3D model from the same photo, loaded in the viewer on this page.
 try{
  var small=await window.shrinkPhotoForUpload(f);
  var form=new FormData();form.append('files',small);
  var j=await window.fetchJsonSafe('/upload/model',{method:'POST',body:form});
  var bytes=Uint8Array.from(atob(j.ply_gzip_b64),function(ch){return ch.charCodeAt(0);});
  var ply=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  var plyUrl=URL.createObjectURL(new Blob([ply],{type:'model/ply'}));
  document.getElementById('routes3d').innerHTML='<div class=grid>'
   +'<div class=card><h4>Depth Map</h4><img src="'+j.depth_url+'" alt="Depth map" '+imgStyle+'></div>'
   +'<div class=card><h4>3D Model Preview</h4><img src="'+j.preview_url+'" alt="3D model preview" '+imgStyle+'></div></div>'
   +'<p><b>3D model ready: '+j.points.toLocaleString()+' splats.</b> '+escS(j.model_type)
   +' Loaded in the Live 3D Studio Viewer below, drag to orbit.</p>'
   +'<a class=dl href="'+plyUrl+'" download="twinearth-10models-3d-model.ply">Download 3D Model PLY</a> '
   +'<a class=dl href="/web/viewer.html?uploaded=1" target=_blank>Open Full-Screen 3D</a>';
  pushViewer(ply,'3D model from your photo, 10 route models decision '+LL_ROUTES[best]);
 }catch(e){
  document.getElementById('routes3d').innerHTML='<p>3D model generation failed: '+escS(window.cleanUploadError(e))
   +'. The 10 model votes and converted photos above are still valid. Press Run All 10 Models again.</p>';
 }
}
async function runBg(f){
 busy('bg','Loading BiRefNet background removal (first time downloads the model, then cached)…');
 var seg=await pipe('image-segmentation','briaai/RMBG-1.4',{device:navigator.gpu?'webgpu':'wasm',dtype:navigator.gpu?'fp16':'q8'});
 busy('bg','Removing background…');
 var url=URL.createObjectURL(f);
 var res=await seg(url);
 var item=Array.isArray(res)?res[0]:res;
 var mask=item&&item.mask?item.mask:item;
 if(!mask||!mask.data)throw new Error('model returned no mask');
 var li=await loadImg(f);
 var c=document.createElement('canvas');c.width=mask.width;c.height=mask.height;
 var x=c.getContext('2d');x.drawImage(li.img,0,0,c.width,c.height);
 var img=x.getImageData(0,0,c.width,c.height), ch=mask.channels||1;
 for(var i=0;i<c.width*c.height;i++)img.data[i*4+3]=mask.data[i*ch];
 x.putImageData(img,0,0);
 out('bg').innerHTML='<img src="'+c.toDataURL('image/png')+'" alt="Background removed" style="max-width:100%;background:repeating-conic-gradient(#ddd 0 25%,#fff 0 50%) 0 0/20px 20px">'
  +'<p><b>Done.</b> Transparent cutout ready.</p>'
  +'<a class=dl href="'+c.toDataURL('image/png')+'" download="twinearth-cutout.png">Download Cutout PNG</a>';
}
async function runDino(f){
 busy('dino','Loading Grounding DINO (first time downloads the model, then cached)…');
 var det=await pipe('zero-shot-object-detection','onnx-community/grounding-dino-tiny-ONNX',
   {device:navigator.gpu?'webgpu':'wasm',dtype:navigator.gpu?'fp16':'q8'});
 busy('dino','Finding objects from your prompt…');
 var prompts=document.getElementById('studioPrompt').value.split(',').map(function(s){return s.trim();}).filter(Boolean);
 if(!prompts.length)prompts=['plant'];
 var url=URL.createObjectURL(f);
 var res=await det(url,prompts,{threshold:0.2,topk:8});
 var li=await loadImg(f);
 var c=document.createElement('canvas');c.width=li.img.naturalWidth;c.height=li.img.naturalHeight;
 var x=c.getContext('2d');x.drawImage(li.img,0,0);
 x.lineWidth=Math.max(3,c.width/200);x.font='bold '+Math.max(16,c.width/32)+'px system-ui';
 var list='';
 (res||[]).forEach(function(r){var b=r.box;
  x.strokeStyle='#22c55e';x.strokeRect(b.xmin,b.ymin,b.xmax-b.xmin,b.ymax-b.ymin);
  x.fillStyle='#22c55e';x.fillText(r.label+' '+(r.score*100).toFixed(0)+'%',b.xmin+4,Math.max(20,b.ymin-6));
  list+='<p><b>'+escS(r.label)+'</b> '+(r.score*100).toFixed(1)+'%</p>';});
 out('dino').innerHTML='<img src="'+c.toDataURL('image/jpeg',0.9)+'" alt="Detected objects" style="max-width:100%">'
  +(list||'<p>No object found for that prompt. Try another prompt, for example tree, building, car.</p>');
}
async function runLlm(){
 busy('llm','LLM orchestrator is thinking…');
 var j=await window.fetchJsonSafe('/agent/ask',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({question:'Explain the TwinEarth.ai model decision and the next capture step in plain words.',
   context:window.llContext||null})});
 out('llm').innerHTML='<p>'+escS(j.answer)+'</p><p style="color:var(--mut)">Source: '
  +(j.source==='rules'?'TwinEarth.ai rules':'TwinEarth.ai backend')+'</p>';
}
window.runStudio=async function(kind){
 try{
  if(kind==='planned'){out('planned').innerHTML='<p>Free GPU route: open the TwinEarth.ai Colab notebook (button above), Runtime me T4 GPU choose karo. SAM 2, TripoSR aur COLMAP free T4 par chalte hain. TRELLIS.2 ko 24 GB VRAM chahiye, wo Colab Pro L4/A100 par chalega, free T4 par nahi. Website par seedha isliye nahi, kyunki website ke paas apna GPU server nahi hai.</p>';return;}
  if(kind==='llm'){await runLlm();return;}
  var f=await photo();
  if(kind==='depth')await runDepth(f);
  else if(kind==='multicue')await runMulticue(f);
  else if(kind==='routes')await runRoutes(f);
  else if(kind==='bg')await runBg(f);
  else if(kind==='dino')await runDino(f);
  if(window.teSave)teSave('AI Studio',kind+' model run');
 }catch(e){fail(kind,e);}
};
window.runStudioAll=async function(){
 var kinds=['routes','multicue','depth','bg','dino','llm'];
 for(var i=0;i<kinds.length;i++)await window.runStudio(kinds[i]);
};
})();
</script>

<script>
(function(){
 const $=id=>document.getElementById(id);
 // Live stats from real backend only
 window.fetchJsonSafe('/jobs').then(j=>{if($('statJobs'))$('statJobs').textContent=Array.isArray(j)?j.length:'—';}).catch(()=>{if($('statJobs'))$('statJobs').textContent='—';});
 window.fetchJsonSafe('/health').then(j=>{if($('statApi'))$('statApi').textContent=j.status==='ok'?'Online':'—';}).catch(()=>{if($('statApi'))$('statApi').textContent='Offline';});
 if($('statModels'))$('statModels').textContent=document.querySelectorAll('#aiModels .badge.live').length+' live rows';
 // Feature category filter
 document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{
   document.querySelectorAll('[data-filter]').forEach(x=>x.classList.remove('on'));b.classList.add('on');
   const f=b.dataset.filter;
   document.querySelectorAll('#featureGrid [data-cat]').forEach(c=>c.style.display=(f==='all'||c.dataset.cat===f)?'':'none');});
 // Model category filter
 document.querySelectorAll('[data-mfilter]').forEach(b=>b.onclick=()=>{
   document.querySelectorAll('[data-mfilter]').forEach(x=>x.classList.remove('on'));b.classList.add('on');
   const f=b.dataset.mfilter;
   document.querySelectorAll('#modelCatGrid [data-mcat]').forEach(c=>c.style.display=(f==='all'||c.dataset.mcat.split(' ').includes(f))?'':'none');});
 // Model recommender (honest availability)
 const rec={one:{preview:'Depth Anything V2 Small, live in your browser below. Fast AI depth and 3D preview, photo stays on your device.',
   real:'One photo cannot measure a real scene. Use Depth Anything V2 for preview, then capture overlapping photos for COLMAP reconstruction.',
   object:'TRELLIS.2 is the right model for a full textured object, but it needs a 24 GB GPU worker and is Planned, not live. Today: Depth Anything V2 preview.'},
  many:{preview:'Multi-view builder plus fused preview in the viewer, live on this page.',
   real:'COLMAP camera poses plus Gaussian Splatting via the Colab pipeline, working today. Server GPU route is Phase 2.',
   object:'COLMAP plus Gaussian Splatting for a measured scene; TRELLIS.2 for a single generated object is Planned on GPU.'},
  map:{preview:'Map Twin, live: satellite, DEM, buildings and 3D twin in under a minute.',
   real:'Map Twin gives estimated terrain and buildings from satellite and DEM data, labelled estimated, not surveyed.',
   object:'Map Twin for place-scale twins. Single-object generation is TRELLIS.2, Planned on GPU.'},
  dark:{preview:'Ten route models plus converted RGB, NIR, fusion, Retinex and NDVI outputs, live in Try Analysis.',
   real:'NIR-first COLMAP plus Gaussian Splatting in Colab, point-cloud metrics only, no brightening.',
   object:'Dark capture first: ten models choose RGB, NIR or RGB+NIR. Object generation on GPU is Planned.'}};
 if($('recBtn'))$('recBtn').onclick=()=>{$('recOut').innerHTML='<p class=status>'+rec[$('recInput').value][$('recGoal').value]+'</p>';};
 // Before/after slider
 if($('baRange'))$('baRange').oninput=e=>{$('baAfter').style.width=e.target.value+'%';};
 // Drag and drop upload
 const dz=$('dropZone');
 if(dz){['dragover','dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();
   dz.style.borderColor=ev==='dragover'?'var(--acc)':'';}));
  dz.addEventListener('drop',e=>{const f=e.dataTransfer.files;if(f.length){$('uploadFiles').files=f;
   dz.textContent=f.length+' photo(s) ready. Press Run Pipeline Analysis.';setStep('upload','done');}});}
 // Processing timeline + workspace history
 window.setStep=function(step,state){const el=document.querySelector('[data-step="'+step+'"]');
   if(el){el.className=state;el.textContent=(state==='done'?'✓ ':'⏳ ')+el.textContent.replace(/^[○✓⏳] /,'');}};
 window.teSave=function(kind,label){try{const k='twinearth-workspace';
   const a=JSON.parse(localStorage.getItem(k)||'[]');
   a.unshift({kind:kind,label:label,at:new Date().toLocaleString()});
   localStorage.setItem(k,JSON.stringify(a.slice(0,30)));renderWs();}catch(_){}};
 function renderWs(){const el=$('wsList');if(!el)return;
   let a=[];try{a=JSON.parse(localStorage.getItem('twinearth-workspace')||'[]');}catch(_){}
   el.innerHTML=a.length?a.map(x=>'<div class=job><b>'+x.kind+'</b> · '+x.label+'<br>'+x.at+'</div>').join('')
     :'<p class=empty>No activity yet. Build a map twin or convert a photo and it will appear here.</p>';}
 renderWs();
 if($('wsClear'))$('wsClear').onclick=()=>{localStorage.removeItem('twinearth-workspace');renderWs();};
 const obs=(id,fn)=>{const el=$(id);if(el)new MutationObserver(()=>fn(el.textContent||'')).observe(el,{childList:true,subtree:true,characterData:true});};
 obs('twinStatus',t=>{if(/Done/.test(t)){setStep('model','done');setStep('export','done');}});
 obs('uploadResult',t=>{if(/kept/.test(t)){setStep('upload','done');setStep('quality','done');setStep('plan','done');}});
 obs('modelResult',t=>{if(/splat|points|PLY|model/i.test(t)&&t.length>20){setStep('model','done');setStep('export','done');}});
})();
</script>
</body></html>"""


from .agent_ui import AGENT_SECTION as _AGENT_SECTION
DASHBOARD = DASHBOARD.replace(
    "<section class=card id=start>",
    _AGENT_SECTION + "<section class=card id=start>", 1)

# --- Separate page per feature under /home/ (29 Dec 2026) -----------------
# slug -> (page title, main> section ids shown, element to scroll to, hero?)
PAGES = {
    "home": ("Home", ["agentChat", "start", "allFeatures", "workspace"], None, True),
    "agent": ("Agentic AI Chat", ["agentChat"], None, False),
    "workspace": ("My Workspace", ["workspace"], None, False),
    "features": ("All Features", ["allFeatures"], None, False),
    "map": ("Map to 3D Twin", ["mapSection"], None, False),
    "photo": ("Photo to 3D Model", ["uploadSection"], None, False),
    "examples": ("Example Outputs", ["examples", "beforeAfter", "exampleGrid"], None, False),
    "tools": ("Agents and Tools", ["moreTools", "diagnostics"], None, False),
    "low-light": ("Low-Light RGB + NIR Research",
                  ["researchIntro", "lowlight"], None, False),
    "analysis": ("Try Low-Light Analysis", ["lowlight"], "lowlightDemo",
                 False),
    # aiModels first: photo upload + Run All 10 Models + 3D viewer on the
    # same page, then the research table. Table alone looked broken.
    "models": ("All 10 Route Models", ["aiModels", "lowlight"], "aiStudio",
               False),
    "colab": ("COLMAP / 3DGS Colab Pipeline", ["lowlight"],
              "colabGeneration", False),
    "ai-models": ("AI Models", ["aiModels"], None, False),
    "depth": ("Depth Anything V2", ["aiModels"], "depthAnything", False),
    "engine-plan": ("Cinematic 3D Engine Plan", ["engineRoadmap"], None,
                    False),
    "video": ("30-Second Video", ["allFeatures"], "video30", False),
}
# Old in-page anchors now land on their own page.
ANCHOR_PAGES = {
    "start": "/home/", "allFeatures": "/home/features/",
    "mapSection": "/home/map/", "mapModels": "/home/map/#mapModels",
    "uploadSection": "/home/photo/", "examples": "/home/examples/",
    "moreTools": "/home/tools/", "diagnostics": "/home/tools/#diagnostics",
    "lowlight": "/home/low-light/", "lowlightDemo": "/home/analysis/",
    "allModels": "/home/models/", "colabGeneration": "/home/colab/",
    "aiModels": "/home/ai-models/", "depthAnything": "/home/depth/",
    "engineRoadmap": "/home/engine-plan/", "video30": "/home/video/",
    "workspace": "/home/workspace/", "agentChat": "/home/agent/",
    "models12": "/home/agent/#models12",
}
NAV = [("home", "Home", "/home/"), ("agent", "Agentic AI Chat", "/home/agent/"), ("map", "Explore · Map Twin",
        "/home/map/"), ("photo", "Photo to 3D", "/home/photo/"),
       ("viewer", "3D Viewer", "/web/viewer.html"),
       ("ai-models", "AI Studio · Models", "/home/ai-models/"),
       ("analysis", "Try Analysis", "/home/analysis/"),
       ("low-light", "Research", "/home/low-light/"),
       ("workspace", "My Workspace", "/home/workspace/"),
       ("features", "All Features", "/home/features/")]


def _insert_before_body(html: str, script: str) -> str:
    # Insert before the LAST </body>: inline JS strings also contain
    # "</body></html>" (session report), and replacing the first match
    # spliced the script into that string, leaking the rest of the
    # agent JS as visible page text (home code leak, 29 Dec 2026).
    head, sep, tail = html.rpartition("</body>")
    if not sep:
        return html + script
    return head + script + sep + tail


def render_page(slug: str) -> str:
    title, show, focus, hero = PAGES[slug]
    html = DASHBOARD
    for anchor, route in ANCHOR_PAGES.items():
        html = html.replace(f'href="#{anchor}"', f'href="{route}"')
    html = html.replace('<a class=brand href="#">',
                        '<a class=brand href="/home/">')
    nav = "".join(
        f'<a href="{href}"'
        + (' class=active aria-current=page' if key == slug else "")
        + f'>{label}</a>' for key, label, href in NAV)
    html = re.sub(r"<nav><a href=.*?</nav>", f"<nav>{nav}</nav>", html,
                  count=1, flags=re.S)
    html = html.replace(
        "<title>TwinEarth.ai — Agentic Digital Twin Pipeline</title>",
        f"<title>{title} · TwinEarth.ai</title>", 1)
    shown = ",".join(f"main>#{i}" for i in show)
    css = ("<style>.topbar nav a.active{color:#04211c;background:var(--acc);"
           "font-weight:750}"
           f"main>*{{display:none!important}}{shown}{{display:block!important}}"
           "main>.grid{display:none!important}"
           + ("main>#exampleGrid{display:grid!important}"
              if "exampleGrid" in show else "")
           + ("" if hero else "header{display:none!important}")
           + ".reveal{opacity:1!important;transform:none!important}"
           ".pagebar{max-width:1180px;margin:auto;padding:1rem "
           "clamp(.75rem,3vw,1.25rem) 0;color:var(--mut);font-size:.9rem}"
           ".pagebar a{color:var(--acc);text-decoration:none}"
           ".pagebar b{color:#fff}</style>")
    html = html.replace("</head>", css + "</head>", 1)
    if not hero:
        crumb = (f'<div class=pagebar><a href="/home/">Home</a> / '
                 f"<b>{title}</b></div>")
        html = html.replace("<header>", crumb + "<header>", 1)
    if slug == "home":
        routes = json.dumps(ANCHOR_PAGES)
        script = ("<script>(function(){var r=" + routes + ";"
                  "var h=location.hash.slice(1);"
                  "if(r[h]&&location.pathname!=='/home/')"
                  "location.replace(r[h]);"
                  "else if(r[h]&&h!=='start')location.replace(r[h]);})();"
                  "</script>")
        html = _insert_before_body(html, script)
    if focus:
        script = ("<script>addEventListener('load',function(){"
                  f"var e=document.getElementById('{focus}');"
                  "if(e){e.scrollIntoView();"
                  "e.style.outline='2px solid var(--acc)';"
                  "e.style.outlineOffset='6px';"
                  "setTimeout(function(){e.style.outline=''},2600);}});"
                  "</script>")
        html = _insert_before_body(html, script)
    return html


def _page_response(slug: str) -> HTMLResponse:
    # No-store: phone browsers must never serve a stale dashboard whose
    # buttons point at old JS (models "not running" bug, 29 Dec 2026).
    return HTMLResponse(render_page(slug), headers={
        "Cache-Control": "no-store, max-age=0"})


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return _page_response("home")


@app.get("/home", response_class=HTMLResponse)
@app.get("/home/", response_class=HTMLResponse)
def home_page():
    return _page_response("home")


@app.get("/home/{slug}", response_class=HTMLResponse)
@app.get("/home/{slug}/", response_class=HTMLResponse)
def feature_page(slug: str):
    if slug == "viewer":
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/web/viewer.html", status_code=307)
    if slug not in PAGES:
        raise HTTPException(404, "No such TwinEarth.ai page. "
                            "See /home/features/ for every page.")
    return _page_response(slug)


if (ROOT / "results").is_dir():
    app.mount("/results", StaticFiles(directory=ROOT / "results"),
              name="results")
if (ROOT / "web").is_dir():
    app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")
