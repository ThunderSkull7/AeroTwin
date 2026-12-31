# AeroTwin

AeroTwin is a 3D transient heat-conduction **Thermal Digital Twin** for an Inconel 718 gas turbine blade over a `0–10 s` simulation window. It combines a PyTorch Physics-Informed Neural Network (PINN), a **Starlette + Uvicorn** + SQLite inference API, and a React 19 + Three.js + Plotly 3D dashboard to visualize spatial temperature fields, scrub time steps, inspect point-wise cooling curves, compare against an analytical reference, and log simulation runs.

> **Scope & integrity note:** All benchmark evaluations use an **Analytical / Numerical Reference (not CFD)**. Thermal-stress modeling is excluded unless separately approved, and coupled Navier–Stokes modeling requires mentor confirmation before expansion. Committed benchmarks were executed on **CPU only** (`cuda_available: False`).

## Key Features

- **3D Turbo Thermal Heatmap** — Renders `turbine_blade.stl` with synchronized Turbo vertex colors, `OrbitControls`, raycast click-to-pick probe projection, and a live toggle between **Auto-scale** and **Fixed (300–1300 K)** color bounds.
- **Discrete `0–10 s` Playback & Performance** — Play/Pause time slider backed by **6× STL vertex deduplication** (`14,160 → 2,360` unique vertices, cutting uncached batch requests from `15 → 1`), an **in-memory timestep cache**, and stale-safe `AbortController` request sequencing.
- **Synced Plotly Charts** — Lazy-loaded `plotly.js-dist-min` renders both the live `0–10 s` **Temperature Profile** cooling curve and the **PINN vs. Analytical Reference** comparison chart (`Analytical Reference · Not CFD`).
- **Compact Run History (SQLite)** — Persists and reloads simulation runs via `backend/data/aerotwin.db` (auto-created, gitignored).
- **Additive Inverse Thermal Conductivity (`k`) API** — `POST /api/v1/inverse/estimate` wraps `pinn/inverse.py` with bounded-sigmoid `k ∈ (5, 40) W/(m·K)` parameterization and separated physics/data metrics.
- **Thread-Safe Inference & Vectorized Adapter** — `ModelManager` uses `threading.RLock()` and `PhysicalBenchmarkAdapter` uses vectorized NumPy bounds/normalization/range checks (`6.01×` direct p50 speedup at `2,360` vertices on CPU).

## System Architecture

See the full architecture diagram, sequence flow, and component breakdown in [docs/architecture/aerotwin-architecture.md](docs/architecture/aerotwin-architecture.md).

```mermaid
flowchart LR
  subgraph Data["Data & Verification"]
    STL["turbine_blade.stl (2,360 unique verts)"]
    VAL["frozen_validation_sets.npz"]
    EVAL["scripts/eval & scripts/perf"]
    RES["results/benchmarks/"]
  end

  subgraph PINN["PyTorch PINN Engine"]
    MOD["AeroTwinModel (4-64-64-64-1 Tanh)"]
    CKPT["aerotwin_physical_benchmark.pth"]
    INV["pinn/inverse.py (bounded k)"]
  end

  subgraph API["Starlette + Uvicorn Backend"]
    HLT["GET /health"]
    PRD["POST /api/v1/predict"]
    INVA["POST /api/v1/inverse/estimate"]
    RUN["/api/v1/runs & /api/v1/runs/{run_id}"]
    DB["SQLite (aerotwin.db)"]
  end

  subgraph UI["React 19 + Three.js + Plotly"]
    VP["ThreeViewport & TimePlaybackBar"]
    CH["TemperatureChart & ComparisonChart"]
    RH["Point Inference & Run History"]
  end

  STL --> VP
  VAL --> EVAL
  CKPT --> EVAL
  EVAL --> RES
  MOD --> CKPT
  CKPT --> PRD
  INV --> INVA
  HLT --> RH
  PRD --> VP
  PRD --> CH
  RUN --> DB
  DB --> RH
```

## Governing PDE & Verified Physical Constants

AeroTwin solves the 3D transient heat-conduction equation in SI units (**metres `m`**, **seconds `s`**, **kelvin `K`**):

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T, \qquad \alpha(k) = \frac{k}{\rho c_p}$$

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Material | Inconel 718 reference at 298 K | `physics/heat_equation.py` |
| Thermal diffusivity (`α`) | `3.200e-6 m²/s` | `pinn/training/losses.py` |
| Thermal conductivity (`k`) | `11.4 W/(m·K)` (reference) | `pinn/inverse.py` |
| Density (`ρ`) | `8190 kg/m³` | `pinn/inverse.py` |
| Specific heat (`c_p`) | `435 J/(kg·K)` | `pinn/inverse.py` |
| Temperature scaling | `T_ref = 800.0 K`, `ΔT = 500.0 K` | `pinn/training/losses.py` |
| Spatial domain (`x, y, z`) | `[-0.067045, 0.001] × [-0.000997, 0.038] × [0.0, 0.02] m` | `backend/app/api/validation.py` |
| Time domain (`t`) | `0.0 – 10.0 s` | `backend/app/api/validation.py` |
| Active checkpoint | `pinn/models/aerotwin_physical_benchmark.pth` (`39,717` bytes, `100` epochs, `physical-benchmark-v2`) | `pinn/models/` |

## API Endpoints (Starlette)

Live routes registered in [backend/app/main.py](backend/app/main.py) (contract: [docs/api-contract-v1.md](docs/api-contract-v1.md)):

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend version (`0.1.0`), model version (`physical-benchmark-v2`), and active checkpoint status |
| `POST` | `/api/v1/predict` | Single-point or batched `(x, y, z, t) → T [K]` inference (max `20,000` points) |
| `POST` | `/api/v1/inverse/estimate` | Additive bounded-`k` inverse conductivity estimation with separated physics/data metrics |
| `POST` | `/api/v1/runs` | Save a simulation run to SQLite |
| `GET` | `/api/v1/runs` | List recent simulation runs (`limit` `1–100`) |
| `GET` | `/api/v1/runs/{run_id}` | Retrieve a single saved run by integer ID |

> **Backward compatibility:** `/health`, `/api/v1/predict`, `/api/v1/runs`, and `/api/v1/runs/{run_id}` remain 100% compatible with the React dashboard. The live inverse endpoint path is `/api/v1/inverse/estimate`.

## Verified Benchmarks (CPU-Only)

Executed on Windows 11 (`16` CPU threads, Python `3.12.10`, `torch 2.15.0+cpu`, **`cuda_available: False`**). All VRAM fields are `null` on CPU; all comparisons are **Analytical / Numerical Reference (not CFD)**.

| Suite / Artifact | Key Measured Results |
| :--- | :--- |
| **PINN vs. Analytical Reference** (`results/benchmarks/pinn_vs_reference_metrics.json`) | `grid_MAE = 4.6002 K`, `grid_RMSE = 6.4516 K`, `mesh_MAE = 5.8975 K`, `BC_MAE = 4.1856 K`, `IC_MAE = 8.0856 K`, `PDE_RMS = 3.2690 K/s`, `sensor_MSE = 134.9398 K²`, `rel_l2_total = 0.00777`, `rel_l2_perturbation = 0.12868`, `violations_300_1300 = 0`, `below_800k_count = 11,310` |
| **PINN Training Batch Sweep** (`results/benchmarks/pinn_batch_size_benchmark.json`) | Peak CPU throughput at `bs = 2,048` (`132,721.3 pts/s`, `15.43 ms/epoch`, `chunk_size = 2048`, VRAM `null`) |
| **Backend Latency Optimization** (`results/benchmarks/backend_latency_{baseline,optimized}.json`) | `bs = 2,360` direct p50: `7.597 → 1.265 ms` (**`6.01×`**, `1,865,613 pts/s`); `bs = 20,000` direct p50: `53.617 → 9.401 ms` (**`5.70×`**) |
| **Backend Stress Check** (`results/benchmarks/backend_stress_results.json`) | `0` errors across `c = 1, 2, 4` (`bs = 2,360`, 24 reqs each) and `bs = 20,000` max-batch check (`129,660–145,204 pts/s`) |

## Geometry Provenance & Known Limitations

- **Mesh asset:** `data/meshes/turbine_blade.stl` from NASA [`pyturbo-aero`](https://github.com/nasa/pyturbo-aero) (`NASA-1.3` license, `236,084` bytes, SHA-256 `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459`). `4,720` triangles, `14,160` unindexed corner vertices, `2,360` unique surface vertices; `0` open edges, `4` zero-area cap triangles, `2` pinched edges. See [docs/data-governance/geometry_provenance.md](docs/data-governance/geometry_provenance.md).
- **Analytical scope:** Reference comparisons use a separable 3D transient heat-equation solution over the bounding box—not CFD/FEA or experimental turbine telemetry. Legacy `data/synthetic/benchmark_summary.json` (`T_0 = 300 K`, `A = 800 K`) is excluded from live model comparisons.
- **Boundary undershoot:** Active 100-epoch baseline exhibits `11,310` evaluations below the `800 K` analytical floor, with `0` violations outside `[300, 1300] K`.
- **GPU pending:** `pinn/training/device.py` supports CUDA and 6 GB VRAM-safe chunked training; physical CUDA VRAM numbers remain pending a GPU-equipped host.

## Quickstart (Fresh Clone)

Full env-var reference, dependency notes, and benchmark reproduction commands: [docs/setup/backend-startup.md](docs/setup/backend-startup.md).

```powershell
# 1. Copy env template (never commit .env)
Copy-Item .env.example .env

# 2. Backend (Starlette + Uvicorn + PyTorch, from repo root)
pip install -r backend/requirements.txt
pip install -r requirements.txt
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# 3. Frontend (React 19 + Vite + Three.js + Plotly, in a second terminal)
cd frontend
npm install
npm run dev      # http://localhost:5173 (or `npm run demo` for production preview)
```

### Verification Commands
```powershell
# All Python tests (68 passed)
python -m pytest pinn/tests/ scripts/eval/ backend/tests/ -v

# Frontend unit tests (67 passed) & production build
cd frontend
npm test
npm run build
```

## Repository Structure

```text
AeroTwin/
├── backend/    # Starlette API, validation, ModelManager (RLock), SQLite DB, tests
├── pinn/       # AeroTwinModel, losses, device helpers, inverse k, benchmarks, checkpoint
├── models/     # Shared AeroTwinPINN / BasicHeatNN model definitions
├── physics/    # Shared PhysicsConfig and DeepXDE PDE residual helper
├── frontend/   # React 19 + Vite + Three.js + Plotly dashboard and unit tests
├── data/       # turbine_blade.stl, frozen validation sets, sensors, collocation, schemas
├── scripts/    # Data generation, eval benchmarks, and backend latency/stress profilers
├── results/    # Committed JSON/CSV benchmark artifacts (results/benchmarks/)
└── docs/       # Architecture, setup, demo checklist, API contracts, math specs, audits
```

## Team Ownership & Key Documentation

| Member | Branch | Ownership |
| :--- | :--- | :--- |
| Sai Ram | `sairam` | Backend API, validation, run logging, performance, and API integration |
| Shafi | `shafi` | PINN architecture, training, physics losses, inverse `k`, and evaluation |
| Shahab | `shahab` | React dashboard, Three.js 3D viewer, Plotly charts, and UI integration |
| Samarth | `samarth` | Mathematics, data preparation, mesh provenance, governance, and schemas |

- [docs/architecture/aerotwin-architecture.md](docs/architecture/aerotwin-architecture.md) — System architecture diagram & data flows
- [docs/setup/backend-startup.md](docs/setup/backend-startup.md) — Reproducible setup, env vars, model config & benchmark commands
- [docs/demo/final-demo-flow.md](docs/demo/final-demo-flow.md) — Text-only manual demo walkthrough checklist
- [docs/data-governance/geometry_provenance.md](docs/data-governance/geometry_provenance.md) — Blade STL provenance & checksum
- [docs/api-contract-v1.md](docs/api-contract-v1.md) — Forward REST API contract
- [docs/api/inverse-problem-contract.md](docs/api/inverse-problem-contract.md) — Inverse `k` API contract
- [frontend/DESIGN.md](frontend/DESIGN.md) — Sandstone & Copper design tokens
- [docs/team-ownership.md](docs/team-ownership.md) — Team & branch ownership
- [CONTRIBUTING.md](CONTRIBUTING.md) — Git workflow and contribution guidelines
