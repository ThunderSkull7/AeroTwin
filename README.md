# AeroTwin

AeroTwin is a 3D transient heat-conduction **Thermal Digital Twin** for an Inconel 718 gas turbine blade over a `0–10 s` simulation window. It combines a PyTorch Physics-Informed Neural Network (PINN), a Starlette + SQLite inference API, and a React 19 + Three.js + Plotly 3D dashboard to visualize spatial temperature fields, scrub time steps, inspect point-wise cooling curves, and log simulation runs.

> **Scope note:** Thermal-stress modeling is not included unless separately approved. Coupled Navier–Stokes modeling requires mentor confirmation before expansion.

## Key Features

- **3D Turbo Thermal Heatmap** — Renders `turbine_blade.stl` with synchronized Turbo vertex colors and a live toggle between **Auto-scale** and **Fixed (300–1300 K)** color bounds.
- **Discrete `0–10 s` Playback & Performance** — Interactive time slider backed by **6× STL vertex deduplication** (`14,160 → 2,360` unique vertices, cutting uncached batch requests from `15 → 1`), an **in-memory timestep cache**, and stale-safe `AbortController` request sequencing.
- **Aligned 3D Surface Probe** — Displays the active Point Inference coordinate directly in the 3D scene using the exact centering transform applied to the blade mesh.
- **Synced Plotly Cooling Curves** — Plots `0–10 s` temperature-vs-time profiles (lazy-loaded `plotly.js-dist-min`) synchronized with the active coordinate and playback timestamp.
- **SQLite Run History** — Persists and reloads single-point and time-sweep simulation runs via `backend/data/aerotwin.db` (auto-created, gitignored).
- **Inverse Thermal Conductivity (`k`) Recovery** — PyTorch inverse PINN module (`pinn/inverse.py`) with bounded-sigmoid `k ∈ (5, 40) W/(m·K)` parameterization and separated physics/data loss terms.

## System Architecture

```mermaid
flowchart LR
  subgraph Data["Physics & Data"]
    STL["turbine_blade.stl (14,160 verts / 2,360 unique)"]
    PDE["physics/heat_equation.py (Inconel 718)"]
    SYN["data/ (collocation & synthetic sensors)"]
  end

  subgraph PINN["PINN Core (PyTorch)"]
    MOD["AeroTwinModel (4 -> 64 -> 64 -> 64 -> 1 Tanh)"]
    LOSS["pinn/training/losses.py (data, PDE, BC, IC)"]
    INV["pinn/inverse.py (bounded k recovery)"]
    CKPT["aerotwin_physical_benchmark.pth (39.7 KB)"]
  end

  subgraph API["Starlette Backend & SQLite"]
    HLT["GET /health"]
    PRD["POST /api/v1/predict"]
    RUN["/api/v1/runs & /api/v1/runs/{id}"]
    DB["SQLite (backend/data/aerotwin.db)"]
  end

  subgraph UI["React 19 + Three.js + Plotly"]
    VP["ThreeViewport (dedup + cache)"]
    PB["TimePlaybackBar (0-10 s)"]
    CH["TemperatureChart (Plotly lazy chunk)"]
    RH["Run History & Model Info"]
  end

  STL --> VP
  PDE --> LOSS
  SYN --> LOSS
  LOSS --> MOD
  MOD --> CKPT
  INV --> MOD
  CKPT --> PRD
  PRD --> VP
  PRD --> CH
  HLT --> RH
  RUN --> DB
  DB --> RH
  PB --> VP
  PB --> CH
```

## How It Works

### Governing PDE & Verified Physical Constants

AeroTwin solves the 3D transient heat-conduction equation in SI units:

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T, \qquad \alpha(k) = \frac{k}{\rho c_p}$$

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Material | Inconel 718 reference at 298 K | `physics/heat_equation.py` |
| Thermal diffusivity (`α`) | `3.200e-6 m²/s` | `pinn/training/losses.py` |
| Thermal conductivity (`k`) | `11.4 W/(m·K)` (reference) | `pinn/inverse.py` |
| Density (`ρ`) | `8190 kg/m³` | `pinn/inverse.py` |
| Specific heat (`c_p`) | `435 J/(kg·K)` | `pinn/inverse.py` |
| Temperature scaling | `T_ref = 800.0 K`, `ΔT = 500.0 K` | `pinn/training/losses.py` |
| Spatial domain (`x, y, z`) | `[-0.067045, 0.001] × [-0.000997, 0.038] × [0.0, 0.02] m` | `pinn/training/losses.py` |
| Time domain (`t`) | `0.0 – 10.0 s` | `pinn/training/losses.py` |
| Mesh (`turbine_blade.stl`) | `4,720` triangles · `14,160` vertices · `2,360` unique | `data/meshes/turbine_blade.stl` |

### Forward Inference vs. Inverse `k` Discovery

- **Forward Inference (`AeroTwinModel`)** — A `4 → 64 → 64 → 64 → 1` `Tanh` MLP taking coordinates normalized to `[-1, 1]⁴` (`x, y, z, t`) and returning dimensionless temperature mapped to Kelvin via `T_K = T_ref + ΔT · T_hat`. The active checkpoint (`pinn/models/aerotwin_physical_benchmark.pth`) is `39.7 KB` (`39,717` bytes) and runs on CPU without requiring a GPU.
- **Inverse `k` Discovery (`pinn/inverse.py`)** — Pairs `AeroTwinModel` with a trainable `ConductivityParameter` using a bounded sigmoid `k ∈ (5.0, 40.0) W/(m·K)` and fixed `ρ · c_p = 3,562,650.0 J/(m³·K)` to preserve identifiability. Separately reports `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, and `total_loss`.

### 3D Rendering & Bundle Optimizations

Measured on the production frontend build and `data/meshes/turbine_blade.stl`:

- **STL Vertex Deduplication** — `deduplicateMeshVertices()` collapses repeated unindexed STL corners (`14,160 → 2,360` unique vertices, **6× fewer** inference points) and `expandUniqueTemperatures()` maps predictions back to the full buffer. Combined with `BATCH_SIZE = 2500`, uncached timestep requests drop from **`15 → 1`**.
- **In-Memory Timestep Cache** — `ThreeViewport` caches per-timestep results (`0–10 s`) in memory so revisiting a scrubbed timestamp updates the 3D blade with **0 network requests**. Cache clears automatically when `meshUrl`, `refreshKey`, or backend `modelKey` (`checkpoint:version`) changes.
- **Vite Code Splitting** — `node_modules/three` is split into a dedicated `three-vendor` chunk:
  - Entry chunk `index`: `824.08 kB` → **`272.24 kB`** (**−67.0%**, gzip `85.14 kB`)
  - Vendor chunk `three-vendor`: **`550.51 kB`** (gzip `137.50 kB`)
  - Lazy chart chunk `plotly.min`: `4,789.17 kB` (loaded on demand when plotting)

## API Endpoints

Live routes registered on branch `shahab` in [backend/app/main.py](backend/app/main.py) (contract draft: [docs/api-contract-v1.md](docs/api-contract-v1.md)):

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend status, versions, and active PINN checkpoint metadata |
| `POST` | `/api/v1/predict` | Batched `(x, y, z, t) → T [K]` inference with strict payload validation |
| `POST` | `/api/v1/runs` | Save a simulation run (coordinates, predictions, metadata) to SQLite |
| `GET` | `/api/v1/runs` | List saved simulation runs |
| `GET` | `/api/v1/runs/{run_id}` | Retrieve a single saved run by integer ID |

> **Note:** `/api/v1/inverse*` backend endpoints are implemented on this branch and remain disabled by default pending runtime and production-readiness verification (see [docs/api/inverse-problem-contract.md](docs/api/inverse-problem-contract.md)).

## Repository Structure

```text
AeroTwin/
├── backend/    # Starlette API, request validation, inference manager, SQLite DB
├── pinn/       # Forward model, physics losses, inverse k PINN, checkpoint, tests
├── models/     # Shared AeroTwinPINN / BasicHeatNN model definitions
├── physics/    # Shared PhysicsConfig and DeepXDE PDE residual helper
├── frontend/   # React 19 + Vite + Three.js + Plotly dashboard and unit tests
├── data/       # turbine_blade.stl mesh, synthetic benchmarks, schemas
├── scripts/    # Data-generation and evaluation utilities
└── docs/       # Architecture, API contracts, math specs, audits, reviews
```

## Quickstart (Fresh Clone)

### 1. Environment Configuration
Copy `.env.example` to `.env` if you use local overrides (never commit `.env`):
```powershell
Copy-Item .env.example .env
```

### 2. Backend (Starlette + SQLite)
From the repository root (PyTorch is required to load `aerotwin_physical_benchmark.pth`):
```powershell
pip install -r backend/requirements.txt
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- SQLite DB (`backend/data/aerotwin.db`) is created automatically on startup and is gitignored.

### 3. Frontend (React 19 + Vite + Three.js + Plotly)
From `frontend/` (do not run `dev` and `demo` simultaneously; both use port `5173`):
```powershell
cd frontend
npm install
npm run dev      # development server at http://localhost:5173
# Or production preview on port 5173:
npm run demo
```

### 4. Verification & Test Commands
```powershell
# Frontend unit tests (57 passing)
cd frontend
npm test
npm run build

# PINN unit & inverse-model tests (11 passing)
cd ..
python -m pytest pinn/tests/ -v
```

## Scientific Integrity Note

Current benchmark checkpoints and inverse-model tests use an **analytical rectangular-domain 3D heat-equation reference** and **synthetic sensor observations**—not validated CFD or FEA turbine simulations. Data, PDE residual, boundary-condition, and initial-condition error metrics are tracked separately in `docs/audits/` and `docs/reviews/`.

## Team Ownership & Key Documentation

| Member | Branch | Ownership |
| :--- | :--- | :--- |
| Sai Ram | `sairam` | Backend API, validation, run logging, and frontend-API integration |
| Shafi | `shafi` | PINN architecture, training, physics losses, and model evaluation |
| Shahab | `shahab` | React dashboard, Three.js 3D viewer, Plotly charts, and UI integration |
| Samarth | `samarth` | Mathematics, data preparation, mesh specs, and schemas |

- [docs/api-contract-v1.md](docs/api-contract-v1.md) — Working REST API contract
- [docs/api/inverse-problem-contract.md](docs/api/inverse-problem-contract.md) — Inverse `k` API contract
- [docs/mathematics/inverse_conductivity_formulation.md](docs/mathematics/inverse_conductivity_formulation.md) — Inverse thermal conductivity formulation
- [docs/team-ownership.md](docs/team-ownership.md) — Team & branch ownership
- [CONTRIBUTING.md](CONTRIBUTING.md) — Git workflow and contribution guidelines
