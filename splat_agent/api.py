"""SplatAgent platform API + dashboard.

Run:  uvicorn splat_agent.api:app --reload
Docs: http://localhost:8000/docs   Dashboard: http://localhost:8000/
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from . import cost, flightplan, geo, planner, predict, qa, troubleshooter
from .store import JobStore

app = FastAPI(title="SplatAgent", version="0.2.0",
              description="Agentic AI orchestration for 3D Gaussian Splatting")
store = JobStore()


class JobIn(BaseModel):
    name: str
    scene_type: str = "outdoor"
    image_count: int = 150
    megapixels: float = 8.0
    vram_gb: float = 16.0
    lat: float | None = None
    lon: float | None = None


class DiagnoseIn(BaseModel):
    log: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "splatagent", "version": "0.2.0"}


@app.post("/jobs")
def create_job(job: JobIn):
    """Create a job: planner config + cost quote + geo footprint attached."""
    record = store.create(job.name, job.scene_type)
    config = planner.plan_config(job.image_count, job.megapixels,
                                 job.vram_gb, job.scene_type)
    quote = cost.estimate(job.image_count, job.megapixels,
                          config["iterations"], job.scene_type)
    metrics = {"quote": quote}
    if job.lat is not None and job.lon is not None:
        ring = geo.footprint_polygon(job.lat, job.lon, radius_m=250)
        metrics["footprint"] = {"type": "Polygon", "coordinates": [ring]}
        metrics["footprint_area_m2"] = round(geo.polygon_area_m2(ring), 1)
        metrics["tileset"] = geo.tileset_json(job.lat, job.lon, 60, 250)
    return store.update(record["id"], config=config, metrics=metrics,
                        stage="planned")


@app.get("/jobs")
def list_jobs():
    return store.list()


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.post("/plan")
def plan(job: JobIn):
    return planner.plan_config(job.image_count, job.megapixels,
                               job.vram_gb, job.scene_type)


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


@app.get("/qa/thresholds")
def thresholds():
    return qa.THRESHOLDS


DASHBOARD = """<!doctype html><html><head><meta charset=utf-8>
<title>SplatAgent Dashboard</title>
<style>body{font-family:system-ui;margin:2rem;background:#0d1512;color:#e6f2ea}
h1{color:#7fd6a4}input,select,button{padding:.5rem;margin:.2rem;border-radius:.4rem;border:1px solid #2c4}
button{background:#1a6b3c;color:#fff;cursor:pointer}pre{background:#12211a;padding:1rem;overflow:auto}
.card{background:#12211a;border:1px solid #245;padding:1rem;border-radius:.6rem;margin:.5rem 0}</style>
</head><body><h1>SplatAgent — Digital Twin Pipeline</h1>
<p>Create a reconstruction job. The Planner Agent picks the config, the
Cost Agent quotes GPU time, the Geo module attaches footprint + 3D Tiles.</p>
<input id=name placeholder="Scene name" value="IISER Bhopal campus">
<select id=scene><option>aerial</option><option>outdoor</option><option>indoor</option></select>
<input id=images type=number value=240 title="images">
<input id=mp type=number value=12 title="megapixels">
<input id=lat type=number step=any value=23.2869 title="lat">
<input id=lon type=number step=any value=77.2708 title="lon">
<button onclick=create()>Create job</button>
<div id=jobs></div><pre id=out></pre>
<script>
async function create(){
 const body={name:nameEl.value,scene_type:scene.value,image_count:+images.value,
  megapixels:+mp.value,lat:+lat.value,lon:+lon.value};
 const r=await fetch('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)});
 out.textContent=JSON.stringify(await r.json(),null,2); load();}
const nameEl=document.getElementById('name');
async function load(){const jobs=await(await fetch('/jobs')).json();
 document.getElementById('jobs').innerHTML=jobs.map(j=>
 `<div class=card><b>${j.name}</b> · ${j.scene_type} · stage: ${j.stage}
  · quote: $${j.metrics.quote?.recommended?.usd ?? '-'}
  on ${j.metrics.quote?.recommended?.gpu ?? '-'}</div>`).join('');}
load();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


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
