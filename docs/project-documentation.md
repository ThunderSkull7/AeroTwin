# AeroTwin Project Documentation

Short technical reference for the **AeroTwin** 3D Turbine Blade Thermal Digital Twin.

---

## 1. Overview & Objective

AeroTwin predicts 3D temperature fields on an Inconel 718 turbine blade over `0–10 s`.
It connects a PyTorch Physics-Informed Neural Network (PINN) to a Starlette API and a React + Three.js + Plotly dashboard.
Users can view the 3D thermal heatmap, scrub time steps, query single points, save runs to SQLite, and inspect benchmark charts.
All evaluations compare against an **Analytical 3D Heat-Equation Reference (Not CFD)** on **CPU only** (`cuda_available: False`).

---

## 2. System Architecture

![AeroTwin System Architecture](../ThunderSkull7-AeroTwin-diagram.png)

*Summary: Auto-generated GitDiagram snapshot (`gitdiagram.com`) showing core React UI components alongside legacy 2D airfoil scripts; see [aerotwin-architecture.md](architecture/aerotwin-architecture.md) for the live 3D Starlette + PINN Mermaid diagram.*

| Component | Folder | Stack | Main Role |
| :--- | :--- | :--- | :--- |
| Frontend Dashboard | `frontend/` | React 19, Vite, Three.js, Plotly | 3D blade heatmap, `0–10 s` slider, charts, Run Prediction, Run History |
| Backend API | `backend/` | Starlette, Uvicorn, SQLite | Validation, thread-safe `ModelManager` (`RLock`), inference, run logging |
| PINN Engine | `pinn/`, `models/`, `physics/` | PyTorch, NumPy (DeepXDE legacy) | Forward MLP, physics losses, inverse `k` estimator, VRAM-safe helpers |
| Data & Eval | `data/`, `scripts/`, `results/` | STL mesh, NPZ, JSON/CSV | Blade geometry, frozen validation sets, reproducible benchmark scripts |

*Summary: Four modular layers separate UI rendering, Starlette HTTP serving, PyTorch physics modeling, and benchmark verification.*

---

## 3. Repository Structure

```text
AeroTwin/
├── backend/              # Starlette API, validation, ModelManager (RLock), SQLite DB, tests
├── frontend/             # React 19 + Vite + Three.js + Plotly UI and Node unit tests
├── pinn/                 # AeroTwinModel, losses, device helpers, inverse k, benchmarks, checkpoint
├── models/               # Shared AeroTwinPINN / BasicHeatNN model classes
├── physics/              # Shared PhysicsConfig and DeepXDE PDE helper
├── data/                 # turbine_blade.stl, frozen validation sets, sensors, collocation, schemas
├── scripts/              # Data generators, eval scripts, backend latency & stress profilers
├── results/benchmarks/   # Committed CPU benchmark JSON and CSV outputs
├── docs/                 # Project docs, architecture, setup guide, demo checklist, audits
├── src/                  # Legacy 2D airfoil prototype scripts (unused by live 3D API)
├── .env.example          # Environment variable template (no secrets)
└── README.md             # GitHub landing page
```

---

## 4. API Reference

Live routes registered in [backend/app/main.py](../backend/app/main.py) (**Starlette + Uvicorn**):

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, backend version (`0.1.0`), model version (`physical-benchmark-v2`), checkpoint state |
| `POST` | `/api/v1/predict` | Single-point or batched `(x, y, z, t) → T [K]` inference (max `20,000` points) |
| `POST` | `/api/v1/runs` | Save a simulation run (coordinates, predictions, metadata) to SQLite |
| `GET` | `/api/v1/runs` | List recent saved runs (`limit` `1–100`) |
| `GET` | `/api/v1/runs/{run_id}` | Fetch one saved run by integer ID |
| `POST` | `/api/v1/inverse/estimate` | Estimate thermal conductivity `k` from sensor points with separated loss metrics |

*Summary: Six Starlette endpoints serve live forward inference, SQLite run history, and bounded inverse conductivity estimation.*

---

## 5. Model & Physics Summary

- **Active checkpoint:** `pinn/models/aerotwin_physical_benchmark.pth` (`39,717` bytes, `100` epochs, version `physical-benchmark-v2`).
- **Forward model:** `AeroTwinModel` (`4 → 64 → 64 → 64 → 1` `Tanh` MLP, `8,705` params) maps normalized `[-1, 1]⁴` inputs to `T_K = 800.0 + 500.0 · T̂`.
- **Units & window:** Coordinates in **metres (`m`)**, time in **seconds (`s`, `0.0–10.0 s`)**, temperature in **kelvin (`K`)**.
- **Domain bounds:** `x ∈ [-0.0670455, 0.001]`, `y ∈ [-0.0009973, 0.038]`, `z ∈ [0.0, 0.02]` m (includes STL float tolerance from `backend/app/api/validation.py`).
- **Mesh geometry:** NASA `pyturbo-aero` binary STL (`NASA-1.3`, `236,084` bytes, `4,720` triangles, `14,160` unindexed corners, **`2,360` unique vertices**).
- **Inverse `k` workflow:** `pinn/inverse.py` bounds conductivity with a sigmoid (`k ∈ (5.0, 40.0) W/(m·K)`), fixes `ρ = 8190 kg/m³` and `c_p = 435 J/(kg·K)`, and reports sensor, PDE, BC, IC, and total losses separately.

---

## 6. Verified Evaluation Results

All results come directly from `results/benchmarks/`.
Scope: **Analytical 3D Heat-Equation Reference (Not CFD)**.
Host: Windows 11, 16 CPU threads, Python `3.12.10`, `torch 2.15.0+cpu`, **`cuda_available: False`**.

### 6.1 Accuracy Metrics (`pinn_vs_reference_metrics.json`)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Grid MAE / RMSE | `4.6002 K` / `6.4516 K` | Frozen analytical grid (`max = 31.0194 K`) |
| Mesh MAE / RMSE | `5.8975 K` / `7.8014 K` | Evaluated on `turbine_blade.stl` vertices |
| BC MAE / IC MAE | `4.1856 K` / `8.0856 K` | Reported separately from grid error |
| Sensor MSE / MAE | `134.9398 K²` / `9.3512 K` | Synthetic sensor points |
| PDE Residual RMS | `3.2690 K/s` | `10.6865 K²/s²` residual MSE |
| Relative L2 (total / δT) | `0.00777` / `0.12868` | `0.777%` total, `12.87%` perturbation |
| Bounds Violations | `0` (`[300, 1300] K`) | `11,310` evaluations below `800 K` floor |

*Summary: The 100-epoch baseline hits 4.60 K grid MAE with zero `[300, 1300] K` violations against the analytical heat reference (not CFD).*

### 6.2 Inference Speed (`backend_latency_{baseline,optimized}.json`, CPU)

| Batch Size | Baseline Direct p50 | Optimized Direct p50 | Speedup | Optimized ASGI p50 |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `0.050 ms` | `0.081 ms` | `0.62×` | `0.730 ms` |
| `32` | `0.340 ms` | `0.488 ms` | `0.70×` | `1.322 ms` |
| `256` | `0.722 ms` | `0.253 ms` | `2.85×` | `3.539 ms` |
| `1,000` | `2.652 ms` | `0.625 ms` | `4.24×` | `11.002 ms` |
| `2,360` (STL) | `7.597 ms` | `1.265 ms` | `6.01×` | `26.165 ms` |
| `5,000` | `12.446 ms` | `2.464 ms` | `5.05×` | `58.930 ms` |
| `20,000` (max) | `53.617 ms` | `9.401 ms` | `5.70×` | `205.919 ms` |

*Summary: NumPy vectorization cuts full-blade (`2,360`-vertex) direct adapter latency by 6.01× on CPU, and ASGI latency improved at every batch size.*

### 6.3 Training Sweep & Stress Check (`pinn_batch_size_benchmark.json`, `backend_stress_results.json`)

| Check | Config | Key Result | VRAM / Errors |
| :--- | :--- | :--- | :--- |
| Training Baseline | `bs=1024`, 20 ep | `12.44 ms/ep`, `82,321.2 pts/s`, `val_MAE=29.0345 K` | `VRAM: null` (CPU) |
| Peak Batch Sweep | `bs=2048`, 15 ep, `chunk=2048` | `15.43 ms/ep`, `132,721.3 pts/s` | `VRAM: null` (CPU) |
| Concurrent Stress | `bs=2360`, `c=1, 2, 4` (24 reqs) | `129,660–141,832 pts/s`, p50 `14.7–65.1 ms` | `0` errors |
| Max-Batch Stress | `bs=20000`, single req | `137.738 ms`, `145,203.6 pts/s`, `1.895 MB` heap | `0` errors |

*Summary: CPU training peaks at 2,048 interior points per batch (VRAM `null`), and API stress checks pass with zero errors.*

---

## 7. Quickstart & Reproduction Commands

Full environment table and troubleshooting: [docs/setup/backend-startup.md](setup/backend-startup.md).

### Windows PowerShell
```powershell
# Setup
Copy-Item .env.example .env
pip install -r backend/requirements.txt
pip install -r requirements.txt

# Start backend (repo root)
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Start frontend (second terminal)
cd frontend
npm install
npm run dev
```

### Bash (Linux / macOS)
```bash
cp .env.example .env
pip install -r backend/requirements.txt -r requirements.txt
AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth \
AEROTWIN_ALLOW_MOCK_FALLBACK=false \
python3 -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (second terminal)
cd frontend && npm install && npm run dev
```

### Tests & Benchmarks
```powershell
python -m pytest pinn/tests/ scripts/eval/ backend/tests/ -v
cd frontend; npm test; npm run build; cd ..

python -m scripts.eval.run_pinn_vs_reference_benchmark --device cpu --warmup 5 --repeats 20 `
  --out-json results/benchmarks/pinn_vs_reference_metrics.json `
  --out-csv results/benchmarks/pinn_vs_reference_metrics.csv
python -m pinn.benchmarks.benchmark_training --device auto --baseline-epochs 20 --sweep-epochs 15 `
  --batch-sizes 256,1024,2048,4096 --chunk-size 2048
python -m scripts.perf.profile_prediction_api --device cpu --warmup 3 --repeats 10 `
  --out-json results/benchmarks/backend_latency_optimized.json
python -m scripts.perf.stress_prediction_api --device cpu `
  --out-json results/benchmarks/backend_stress_results.json
```

---

## 8. Known Limitations

- **Analytical reference only:** Benchmarks validate against a separable 3D heat equation (**not CFD/FEA** or rig telemetry).
- **CPU-only measurements:** `cuda_available: False` on the benchmark host; GPU VRAM fields are `null` pending a CUDA host.
- **Boundary undershoot (`< 800 K`):** The 100-epoch baseline logs `11,310` evaluations below the `800 K` analytical floor (`0` outside `[300, 1300] K`).
- **Scope exclusions:** Thermal-stress modeling and coupled Navier–Stokes physics are out of scope unless separately approved.
- **Branch note:** `origin/main` PR #70 (`81fc193`) updated `pinn/pinn.py` with unguarded top-level demo code; keep the `if __name__ == "__main__":` guard on `shahab` when reconciling PR #69.
