# AeroTwin Setup, Startup & Reproducible Run Guide

- **Updated:** 2026-12-31 (Week 4, Day 26)
- **Verified environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), 16 CPU threads, Python `3.12.10`, `torch 2.15.0+cpu` (`cuda_available: False`), Node.js / npm (Vite `6.4.6`).

> **Framework note:** The backend uses **Starlette + Uvicorn** (`backend/app/main.py`), not FastAPI. All commands below use Windows PowerShell 5.1 syntax (`;` instead of `&&`) from the repository root (`AeroTwin/`) unless noted otherwise.

---

## 1. Environment Configuration (`.env`)

Copy the tracked template to a local `.env` file (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

All environment variables read by `backend/app/core/config.py` and `backend/app/db/database.py` (process environment variables always override `.env`):

| Variable | `.env.example` Value | Code Default (if unset) | Purpose |
| :--- | :--- | :--- | :--- |
| `AEROTWIN_ENV` | `development` | `development` | Environment label returned by `GET /health` |
| `BACKEND_HOST` | `127.0.0.1` | `localhost` | Bind host for Uvicorn |
| `BACKEND_PORT` | `8000` | `8000` | Bind port (`1–65535`) |
| `AEROTWIN_MODEL_PATH` | `pinn/models/aerotwin_physical_benchmark.pth` | `None` | Checkpoint path resolved relative to repo root / CWD |
| `AEROTWIN_ALLOW_MOCK_FALLBACK` | `false` | `true` | If `false`, returns HTTP `503` instead of mock predictions when model is not ready |
| `AEROTWIN_DEVICE` | `cpu` | `cpu` | Inference device (`auto`, `cpu`, or `cuda`) |
| `AEROTWIN_DB_PATH` | `backend/data/aerotwin.db` | `backend/data/aerotwin.db` | SQLite run-history file (auto-created, gitignored) |
| `CORS_ALLOW_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | same | Comma-separated allowed browser origins |
| `LOG_LEVEL` | `INFO` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, or `DEBUG` |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Vite proxy to `127.0.0.1:8000` | Frontend API base URL |

---

## 2. Backend Setup & Startup (Starlette + SQLite)

### 2.1 Install Dependencies

`backend/requirements.txt` installs the ASGI/HTTP stack (`starlette`, `uvicorn`, `jsonschema`, `anyio`, `requests`). Loading the real PyTorch checkpoint and running vectorized inference also requires **`torch`** and **`numpy`** (listed in the root `requirements.txt`):

```powershell
# Optional: create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install backend HTTP dependencies + PyTorch/NumPy runtime
pip install -r backend/requirements.txt
pip install -r requirements.txt
```

> **Optional (`pinn/pinn.py` legacy DeepXDE pipeline):** `deepxde` is required only when importing `pinn.pinn` or running `pinn/tests/test_pinn.py` (`pip install deepxde`, with `DDE_BACKEND=pytorch`).

### 2.2 Start the Backend Server (Real PINN Checkpoint)

```powershell
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
$env:AEROTWIN_DEVICE = "cpu"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Or rely directly on `.env`:

```powershell
python -m backend.app.main
```

### 2.3 Verify Live Health

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Depth 4
```

Expected fields when the checkpoint is loaded:
- `status`: `"ok"`
- `version`: `"0.1.0"`
- `model.state`: `"ready"`
- `model.mode`: `"real"`
- `model.checkpoint`: `"aerotwin_physical_benchmark.pth"`
- `model.version`: `"physical-benchmark-v2"`
- `model.device`: `"cpu"` (or `"cuda"` if configured on a GPU host)

---

## 3. Frontend Setup & Startup (React 19 + Vite + Three.js + Plotly)

Run from `frontend/` (do not run `npm run dev` and `npm run demo` simultaneously; both bind port `5173`):

```powershell
cd frontend
npm install
npm run dev    # Dev server on http://localhost:5173 (proxies /api and /health to :8000)
# Or production preview build on port 5173:
npm run demo
```

---

## 4. Active Model Configuration

| Property | Verified Value | Source |
| :--- | :--- | :--- |
| Checkpoint file | `pinn/models/aerotwin_physical_benchmark.pth` (`39,717` bytes) | Tracked in Git |
| Architecture | `AeroTwinModel`: `4 → 64 → 64 → 64 → 1` `Tanh` MLP (`8,705` params) | `pinn/model.py` |
| Input normalization | Physical `(x, y, z, t)` mapped linearly to `[-1, 1]⁴` | `pinn/training/losses.py` |
| Output denormalization | `T_K = 800.0 + 500.0 · T̂` | `pinn/training/losses.py` |
| Spatial domain (`m`) | `x ∈ [-0.067045, 0.001]`, `y ∈ [-0.000997, 0.038]`, `z ∈ [0.0, 0.02]` | `backend/app/api/validation.py` |
| Time window (`s`) | `t ∈ [0.0, 10.0]` | `backend/app/api/validation.py` |
| Reference material | Inconel 718 (`α = 3.200e-6 m²/s`, `k = 11.4 W/(m·K)`, `ρ = 8190 kg/m³`, `c_p = 435 J/(kg·K)`) | `pinn/training/losses.py`, `pinn/inverse.py` |
| Sanity limits (`K`) | API/validator `[200.0, 2000.0] K`; active adapter & standard color scale `[300.0, 1300.0] K` | `backend/app/inference/manager.py`, `physical_benchmark_adapter.py` |
| Model version | `physical-benchmark-v2` (reported separately from backend `0.1.0`) | `backend/app/core/config.py` |
| Training epochs | `100` (Week 2 forward baseline) | `results/benchmarks/pinn_vs_reference_metrics.json` |

---

## 5. Reproducible Test & Benchmark Commands

### 5.1 Test Suites
```powershell
# All Python tests (PINN, eval schema, backend API, lifecycle, inverse, validation)
python -m pytest pinn/tests/ scripts/eval/ backend/tests/ -v

# Backend unittest runner (alternative)
python -m unittest discover -s backend/tests -v

# Frontend unit tests & production build
cd frontend
npm test
npm run build
Select-String -Path "dist/assets/*.js" -Pattern "Dev only" -SimpleMatch
cd ..
```

### 5.2 Reproducible Benchmarks (Outputs under `results/benchmarks/`)
```powershell
# 1. PINN vs. analytical reference (SHA-256 verified frozen validation sets)
python -m scripts.eval.run_pinn_vs_reference_benchmark `
  --device cpu --warmup 5 --repeats 20 `
  --out-json results/benchmarks/pinn_vs_reference_metrics.json `
  --out-csv results/benchmarks/pinn_vs_reference_metrics.csv

# 2. PINN training timing baseline & collocation batch-size sweep
python -m pinn.benchmarks.benchmark_training `
  --device auto --baseline-epochs 20 --sweep-epochs 15 `
  --batch-sizes 256,1024,2048,4096 --chunk-size 2048

# 3. Backend direct + ASGI latency profiler
python -m scripts.perf.profile_prediction_api `
  --device cpu --warmup 3 --repeats 10 `
  --out-json results/benchmarks/backend_latency_optimized.json

# 4. Backend concurrent & 20,000-point max-batch stress check
python -m scripts.perf.stress_prediction_api `
  --device cpu --out-json results/benchmarks/backend_stress_results.json
```

> **Note on CUDA / GPU:** This repository's committed benchmarks were executed on CPU (`cuda_available: False`), so CUDA VRAM metrics are recorded as `null` rather than fabricated. Re-run commands 1–4 with `--device cuda` (or `--device auto`) on a CUDA-capable host to capture real GPU VRAM and latency figures.

---

## 6. Geometry Provenance & Known Limitations

- **Mesh asset:** `data/meshes/turbine_blade.stl` — binary STL from NASA `pyturbo-aero` (`NASA-1.3` license, `236,084` bytes, SHA-256 `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459`). Full audit: [geometry_provenance.md](../data-governance/geometry_provenance.md).
- **Topology:** `4,720` triangles, `14,160` unindexed corner vertices, `2,360` unique surface vertices (6× deduplicated on the frontend before inference); `0` open boundary edges, `4` zero-area cap triangles, `2` pinched edges.
- **Units:** Spatial coordinates in **metres (`m`)**, simulation time in **seconds (`s`)**, temperature in **kelvin (`K`)**.
- **Scope & caveats:**
  - All reference comparisons are **Analytical / Numerical Reference (not CFD)**.
  - `data/synthetic/benchmark_summary.json` uses a legacy analytical solution (`T_0 = 300 K`, `A = 800 K`) distinct from the active checkpoint (`T_ref = 800 K`, `A = 250 K`) and must not be mixed into live comparisons.
  - The 100-epoch baseline checkpoint shows `below_800k_count = 11,310` boundary undershoot evaluations below `800 K` with `0` violations outside `[300, 1300] K`.
