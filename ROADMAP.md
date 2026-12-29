# TwinEarth.ai Roadmap — from assignment to product

## Phase 1 — Platform core ✅
- [x] Agentic pipeline: orchestrator, planner, QA gate, auto-troubleshooter
- [x] REST API + web dashboard (FastAPI), live on Render
- [x] SQLite job store with decision-log persistence
- [x] Geospatial module: CRS metadata, 3D Tiles tileset, area/volume measure, change detection
- [x] Cost estimator + GPU router agent
- [x] Browser 3D viewer (PLY point cloud / splat preview)
- [x] Docker deployment

## Phase 2 — Pipeline power ✅
- [x] Video → frame extraction agent (ffmpeg, sharpness-aware sampling)
- [x] GPS/RTK-aware SfM planner: COLMAP vs GLOMAP selection, GPS-prior
      strength, EXIF GPS extraction, capture-gap detection, hloc fallback
      (`splat_agent/sfm.py`)
- [x] Sky/people/vehicle auto-masking (segmentation) before training
- [x] Mesh extraction, LOD generation
- [x] Pre-training quality prediction from capture statistics

## Phase 3 — Geospatial intelligence ✅
- [x] Cesium 3D Tiles streaming of city-scale twins (token-free OSM base)
- [x] PostGIS catalogue schema: spatial search, footprint, capture history
- [x] Temporal change detection reports (construction, encroachment, flood)
- [x] Orthomosaic + DEM generation from the same capture
      (`splat_agent/orthomosaic.py`, demo products in `results/`)
- [x] Semantic 3D search: buildings / trees / roads as queryable layers

## Phase 4 — Product ✅
- [x] Auth, API keys, credits/billing, webhooks
- [x] Share links (HMAC-signed, expiring), embed viewer, 3D annotations
      (`splat_agent/sharing.py`)
- [x] Auto PDF scene reports; mobile capture guidance
- [x] Drone flight-plan agent (active capture guidance)

## Phase 5 — Scale ✅
- [x] Kubernetes GPU workers, S3 storage design, Prometheus monitoring
- [x] Multi-scene tiling (tileset merge) + incremental twin updates
      (content-hash tile manifest diff — only changed tiles re-stream)

## Next (post-assignment)
- [ ] Run the official pipeline on a real TwinEarth scene (GPU) and publish
      measured PSNR/SSIM/LPIPS against the QA gate
- [ ] SPZ-compressed Gaussian Splat payloads in 3D Tiles (Cesium glTF path)
- [ ] Live sensor/IoT layer on the twin (FIWARE-style NGSI-LD)
