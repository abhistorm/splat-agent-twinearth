# SplatAgent Roadmap — from assignment to product

## Phase 1 — Platform core ✅
- [x] Agentic pipeline: orchestrator, planner, QA gate, auto-troubleshooter
- [x] REST API + web dashboard (FastAPI)
- [x] SQLite job store with decision-log persistence
- [x] Geospatial module: CRS metadata, 3D Tiles tileset, area/volume measure, change detection
- [x] Cost estimator + GPU router agent
- [x] Browser 3D viewer (PLY point cloud / splat preview)
- [x] Docker + GitHub Actions CI

## Phase 2 — Pipeline power
- [x] Video → frame extraction agent (ffmpeg, sharpness-aware sampling)
- [ ] GPS/RTK-aware SfM; GLOMAP/hloc alternatives to COLMAP
- [x] Sky/people/vehicle auto-masking (segmentation) before training
- [x] Mesh extraction (SuGaR/2DGS), SPZ compression, LOD generation
- [x] Pre-training quality prediction from capture statistics

## Phase 3 — Geospatial intelligence
- [x] Cesium 3D Tiles streaming of city-scale twins
- [x] PostGIS catalogue: spatial search, footprint, capture history
- [x] Temporal change detection reports (construction, encroachment, flood)
- [ ] Orthomosaic + DEM generation from the same capture
- [x] Semantic 3D search: buildings / trees / roads as queryable layers

## Phase 4 — Product
- [x] Auth, API keys, credits/billing, webhooks
- [ ] Share links, embed viewer, 3D annotations
- [x] Auto PDF scene reports; mobile capture app
- [x] Drone flight-plan agent (active capture guidance)

## Phase 5 — Scale
- [x] Kubernetes GPU workers, S3 storage, Prometheus monitoring
- [ ] Multi-scene tiling, incremental twin updates
