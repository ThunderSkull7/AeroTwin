# AeroTwin System Architecture

- **Updated:** 2026-12-31 (Week 4, Day 26)
- **Branch baseline:** `origin/main` (`9ee7b99`)
- **Physics scope:** 3D transient heat conduction $(x, y, z, t) \mapsto T$ over $t \in [0, 10]\,\text{s}$ (thermal-stress and coupled Navier–Stokes modeling remain out of scope unless separately approved).

> **Implementation note:** The live backend framework in `backend/app/main.py` is **Starlette + Uvicorn** (not FastAPI), and the live inverse endpoint route is **`POST /api/v1/inverse/estimate`** (not `/api/v1/inverse`). Every module path, route, and data flow below matches the committed codebase.

---

## 1. End-to-End Component Architecture

```mermaid
flowchart TB
  subgraph UI["React 19 + Vite Dashboard (frontend/)"]
    APP["App.jsx (Sandstone & Copper UI, Point Inference & Compact Run History)"]
    VP["ThreeViewport.jsx (Three.js STL, Turbo Heatmap, OrbitControls, Click-to-Pick Probe)"]
    PB["TimePlaybackBar.jsx (0-10 s Slider, Play/Pause, Synced Status)"]
    LG["Temperature Legend (Auto-scale vs Fixed 300-1300 K)"]
    TC["TemperatureChart.jsx (Plotly Time-Series, Lazy Chunk)"]
    CC["ComparisonChart.jsx (Plotly PINN vs Analytical Reference - Not CFD)"]
    API_CL["services/predictionApi.js (Fetch, Batch, Health, Runs Client)"]
  end

  subgraph BE["Starlette + Uvicorn Backend (backend/)"]
    MAIN["app/main.py (ASGI Factory, CORS, Error Handlers)"]
    HLT["GET /health (api/health.py)"]
    PRD["POST /api/v1/predict (api/predict.py + api/validation.py)"]
    INV_API["POST /api/v1/inverse/estimate (api/inverse.py)"]
    RUNS["POST & GET /api/v1/runs, GET /api/v1/runs/{run_id} (api/runs.py)"]
    MGR["ModelManager (inference/manager.py, threading.RLock)"]
    ADP["PhysicalBenchmarkAdapter (NumPy Vectorized) / MockPINNAdapter"]
    DB["RunRepository + Database (db/database.py -> backend/data/aerotwin.db)"]
  end

  subgraph PINN["PyTorch PINN Engine (pinn/, models/, physics/)"]
    FWD["AeroTwinModel (pinn/model.py, 4-64-64-64-1 Tanh MLP)"]
    CKPT["aerotwin_physical_benchmark.pth (39,717 B, physical-benchmark-v2)"]
    LOSS["pinn/training/losses.py (Data, PDE, BC, IC Autograd Losses)"]
    DEV["pinn/training/device.py (CPU/CUDA, VramSafeConfig, Chunked PDE Loss)"]
    INV_MOD["pinn/inverse.py (Bounded Sigmoid k Recovery, Multi-Timestep Utility)"]
    SHARED["models/pinn_model.py & physics/heat_equation.py (DeepXDE Pipeline)"]
    PBENCH["pinn/benchmarks/benchmark_training.py"]
  end

  subgraph DATA["Data, Evaluation & Verification (data/, scripts/, results/)"]
    STL["data/meshes/turbine_blade.stl (NASA pyturbo-aero, 4,720 tris / 2,360 unique)"]
    VAL["data/benchmarks/frozen_validation_sets.npz (SHA-256 Verified)"]
    SENS["data/sensors/ & data/collocation/ & data/synthetic/"]
    EVAL["scripts/eval/run_pinn_vs_reference_benchmark.py"]
    PERF["scripts/perf/profile_prediction_api.py & stress_prediction_api.py"]
    RES["results/benchmarks/ (7 Committed JSON/CSV Artifacts)"]
    AUD["docs/audits/ (timeseries_bounds_check.json, week2_reference_comparison.json)"]
  end

  APP --> VP
  APP --> PB
  APP --> LG
  APP --> TC
  APP --> CC
  APP --> API_CL
  STL --> VP
  AUD --> CC
  PB --> VP
  PB --> TC

  API_CL -->|"HTTP JSON"| MAIN
  MAIN --> HLT
  MAIN --> PRD
  MAIN --> INV_API
  MAIN --> RUNS
  HLT --> MGR
  PRD --> MGR
  MGR --> ADP
  ADP --> FWD
  CKPT --> FWD
  INV_API --> INV_MOD
  RUNS --> DB

  LOSS --> FWD
  DEV --> LOSS
  INV_MOD --> FWD
  SHARED --> LOSS
  PBENCH --> DEV
  VAL --> EVAL
  SENS --> EVAL
  CKPT --> EVAL
  EVAL --> RES
  PBENCH --> RES
  MAIN --> PERF
  PERF --> RES
```

---

## 2. Primary Runtime Request Flows

```mermaid
sequenceDiagram
  participant User
  participant UI as React + Three.js (frontend/)
  participant API as Starlette API (backend/)
  participant MGR as ModelManager (RLock)
  participant PINN as AeroTwinModel (CPU)
  participant DB as SQLite (aerotwin.db)

  UI->>API: GET /health
  API->>MGR: get_status()
  MGR-->>API: state, mode, checkpoint, version
  API-->>UI: 200 OK (version 0.1.0, physical-benchmark-v2)

  User->>UI: Load dashboard or scrub 0-10 s slider
  UI->>UI: Deduplicate STL (14,160 -> 2,360 unique vertices) & check timestep cache
  alt Cache miss
    UI->>API: POST /api/v1/predict (batch <= 2,500 unique vertices)
    API->>MGR: predict(validated_coords, allow_mock=false)
    MGR->>PINN: Vectorized NumPy norm -> PyTorch forward -> [300, 1300] K check
    PINN-->>MGR: temperatures_k
    MGR-->>API: InferenceResult
    API-->>UI: 200 OK (predictions, model metadata)
    UI->>UI: Store in timestepCacheRef & expand 2,360 -> 14,160 vertex RGB colors
  else Cache hit
    UI->>UI: Reuse cached temperatures (0 network requests)
  end

  User->>UI: Click blade surface or submit Run Prediction
  UI->>API: POST /api/v1/predict (single point + 0-10 s sweep)
  API-->>UI: Point result + cooling curve
  UI->>API: POST /api/v1/runs
  API->>DB: Insert simulation_runs row
  DB-->>API: Saved run record
  API-->>UI: 201 Created (appears in Run History)
```

---

## 3. Component-by-Component Breakdown

### 3.1 Frontend Dashboard (`frontend/`)
- **`frontend/src/app/App.jsx` & `App.css`:** Root dashboard implementing the **Sandstone & Copper** palette (`#E9E3DC` canvas, `#F7F4EF` cards, `#302D2A` ink and dark viewport, `#BD8065` / `#8A4E36` copper accents, synced to `frontend/DESIGN.md`). Orchestrates backend health polling, Point Inference form (`Label`, `X`, `Y`, `Z`, `T` with validated mesh/domain bounds), Run History table (`View` / `Refresh`), and playback state.
- **`frontend/src/features/viewer/ThreeViewport.jsx`:** Loads `data/meshes/turbine_blade.stl` with `STLLoader`, wraps `OrbitControls`, deduplicates repeated corners (`14,160 → 2,360` unique vertices via `deduplicateMeshVertices()`), caches per-timestep fields in memory (`timestepCacheRef`), supports `Auto-scale` vs. `Fixed (300–1300 K)` Turbo vertex coloring (`colormap.js`, `temperatureMapping.js`), and performs raycast click-to-pick + exact surface projection (`findClosestPointOnMesh()`).
- **`frontend/src/features/playback/TimePlaybackBar.jsx`:** Discrete `0–10 s` slider (`1 s` step) with Play/Pause toggle, distinct selected vs. displayed timestamps, loading/error/recovery states (`playbackState.js`), and stale-safe `AbortController` request sequencing (`livePlaybackController.js`).
- **`frontend/src/features/analytics/TemperatureChart.jsx`:** Lazy-loads `plotly.js-dist-min` via dynamic `import()`, renders the `0–10 s` temperature-vs-time cooling curve with `Plotly.react` + `ResizeObserver` + `Plotly.purge` on unmount.
- **`frontend/src/features/analytics/ComparisonChart.jsx`:** Renders committed audit datasets (`docs/audits/timeseries_bounds_check.json` and `docs/audits/week2_reference_comparison.json`) explicitly badged **`Analytical Reference · Not CFD`**.
- **`frontend/src/services/predictionApi.js`:** Centralizes `/health`, `/api/v1/predict` (single and batched), and `/api/v1/runs` serialization, error normalization, and mock rejection. Dev-only state switcher (`AnalyticsDevSwitcher.jsx`) is gated behind `import.meta.env.DEV` and excluded from production builds (`0` matches for `Dev only` in `dist/assets/*.js`).

### 3.2 Backend API & Persistence (`backend/`)
- **`backend/app/main.py`:** Builds the Starlette ASGI app (`create_app()`), applies `CORSMiddleware`, registers uniform JSON error envelopes (`BAD_REQUEST`, `VALIDATION_ERROR`, `MODEL_UNAVAILABLE`, `INFERENCE_ERROR`, `NOT_FOUND`, `METHOD_NOT_ALLOWED`, `INTERNAL_ERROR`), loads the configured checkpoint once on startup, and wires all six routes:
  - `GET /health` (`backend/app/api/health.py`) — Service status, backend version (`0.1.0`), model version (`physical-benchmark-v2` when real model is `ready`), and checkpoint metadata.
  - `POST /api/v1/predict` (`backend/app/api/predict.py` + `backend/app/api/validation.py`) — Single-point or batched `(x, y, z, t) → T [K]` inference (max `20,000` points, SI bounds with STL float tolerance, `t ∈ [0.0, 10.0] s`).
  - `POST /api/v1/inverse/estimate` (`backend/app/api/inverse.py`) — Additive inverse thermal-conductivity estimator backed by `pinn.inverse.train_inverse_pinn()`, sharing `DOMAIN_BOUNDS`, `TIME_MIN_S`, and `TIME_MAX_S` with `validation.py`; enforces `initial_k_w_mk ∈ (5, 40)`, `epochs ∈ [1, 50]`, `learning_rate ∈ [1e-6, 0.1]`, returns separated physics/data metrics and `benchmark_label: "analytical_heat_benchmark_not_cfd"`.
  - `POST /api/v1/runs`, `GET /api/v1/runs`, `GET /api/v1/runs/{run_id:int}` (`backend/app/api/runs.py`) — Validates equal-length coordinates/predictions and persists/reads simulation history.
- **`backend/app/core/config.py`:** Loads `.env` (process env takes precedence) for `AEROTWIN_ENV`, `BACKEND_HOST`, `BACKEND_PORT`, `LOG_LEVEL`, `CORS_ALLOW_ORIGINS`, `AEROTWIN_MODEL_PATH`, `AEROTWIN_ALLOW_MOCK_FALLBACK`, and `AEROTWIN_DEVICE`.
- **`backend/app/inference/manager.py`:** Thread-safe lifecycle manager (`not_loaded`, `loading`, `ready`, `failed`) synchronized with `threading.RLock()` so observing `state` inside loader hooks cannot deadlock.
- **`backend/app/inference/physical_benchmark_adapter.py`:** NumPy-vectorized coordinate bounds check, affine `[-1, 1]` normalization, `torch.from_numpy` inference, and `[300, 1300] K` output check (with slow per-row diagnostic fallback preserving exact validation messages).
- **`backend/app/db/database.py` & `repository.py`:** Initializes `backend/data/aerotwin.db` (overridable via `AEROTWIN_DB_PATH`) with the `simulation_runs` table and `idx_simulation_runs_created_at` index.

### 3.3 PyTorch PINN Engine (`pinn/`, `models/`, `physics/`)
- **`pinn/model.py`:** `AeroTwinModel` (`4 → 64 → 64 → 64 → 1` `Tanh` MLP, `8,705` parameters) mapping normalized `(x̂, ŷ, ẑ, t̂) ∈ [-1, 1]⁴` to dimensionless `T̂`, converted to Kelvin via `T_K = 800.0 + 500.0 · T̂`.
- **`pinn/models/aerotwin_physical_benchmark.pth`:** Active committed checkpoint (`39,717` bytes, `100` epochs, CPU-friendly).
- **`pinn/training/losses.py`:** Separate autograd `data_loss`, `pde_residual_loss`, `bc_loss`, `ic_loss`, and configurable `weighted_total_loss` built on `calculate_physics_residual`.
- **`pinn/training/device.py`:** `select_device()`, `get_hardware_profile()`, `VramSafeConfig` (6 GB VRAM budget + optional CUDA FP16 AMP), `chunked_pde_residual_loss()` (exact gradient equivalence verified in `pinn/tests/test_day25_regression.py`), and CPU-safe memory reporting (`None` for CUDA VRAM on CPU).
- **`pinn/inverse.py`:** `InverseAeroTwinPINN` with bounded-sigmoid `k ∈ (5.0, 40.0) W/(m·K)` (fixed `ρ = 8190 kg/m³`, `c_p = 435 J/(kg·K)`), `train_inverse_pinn()`, and `predict_multi_timestep()`.
- **`pinn/pinn.py`, `models/pinn_model.py`, `physics/heat_equation.py`:** Legacy/DeepXDE Week 1–2 pipelines and standalone Week 3 demo (`run_week3_inverse_demo()`, guarded under `if __name__ == "__main__":` so importing `pinn.pinn` has no side effects).

### 3.4 Data, Evaluation & Benchmark Verification (`data/`, `scripts/`, `results/`)
- **`data/meshes/turbine_blade.stl`:** Binary STL sourced from NASA `pyturbo-aero` (`NASA-1.3`, `236,084` bytes, SHA-256 `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459`).
- **`data/benchmarks/frozen_validation_sets.npz`:** Frozen SHA-256-verified analytical validation sets (`59accb521c3fd4e24558f27e5e1a7a8845f303dbc7cc30b2305b30b9623fc1f5`).
- **`scripts/eval/run_pinn_vs_reference_benchmark.py`:** Reproducible evaluator enforcing `docs/benchmarks/benchmark_export_schema.json` and emitting `results/benchmarks/pinn_vs_reference_metrics.{json,csv}`.
- **`pinn/benchmarks/benchmark_training.py`:** Emits `pinn_training_baseline.json` and `pinn_batch_size_benchmark.json`.
- **`scripts/perf/profile_prediction_api.py` & `stress_prediction_api.py`:** Emit `backend_latency_baseline.json`, `backend_latency_optimized.json`, and `backend_stress_results.json`.

---

## 4. Scientific Scope & Known Runtime Limits
- **Analytical reference, not CFD:** Benchmarks and UI comparison charts evaluate a separable analytical solution to the 3D transient heat equation over the blade bounding box (`analytical_heat_benchmark_not_cfd`), not CFD/FEA or experimental rig telemetry.
- **CPU-only benchmark hardware:** Recorded runs executed on Windows 11 (`16` CPU threads, Python `3.12.10`, `torch 2.15.0+cpu`, `cuda_available: False`). Physical CUDA VRAM measurements remain pending a GPU-equipped host.
- **Active checkpoint limits:** The 100-epoch baseline exhibits `below_800k_count = 11,310` boundary undershoot evaluations below the `800 K` analytical floor, with `0` violations outside `[300, 1300] K` (`grid_MAE = 4.6002 K`, `mesh_MAE = 5.8975 K`).
