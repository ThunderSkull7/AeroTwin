# AeroTwin

**3D transient heat-conduction Thermal Digital Twin for a gas turbine blade (`0–10 s`).**
PyTorch PINN · Starlette + Uvicorn + SQLite · React 19 + Three.js + Plotly

**Status:** `68` Python tests passing · `67` Frontend tests passing · CPU-verified (`cuda_available: False`) · **Analytical 3D Heat-Equation Reference (Not CFD)**

---

## Architecture

![AeroTwin System Architecture](./ThunderSkull7-AeroTwin-diagram.png)

*Summary: Auto-generated GitDiagram overview (`gitdiagram.com`) showing core React UI components and legacy 2D airfoil scripts; see [docs/architecture/aerotwin-architecture.md](docs/architecture/aerotwin-architecture.md) for the live 3D Starlette + PINN Mermaid diagram.*

---

## Key Features

- **3D Turbo Heatmap:** Interactive `turbine_blade.stl` viewer with `OrbitControls` and click-to-pick surface probe.
- **Fast `0–10 s` Playback:** 6× STL vertex deduplication (`14,160 → 2,360` unique) plus in-memory timestep caching.
- **Range Toggle:** Live switch between **Auto-scale** and **Fixed (`300–1300 K`)** legend bounds.
- **Plotly Analytics:** Lazy-loaded cooling curve and **PINN vs. Analytical Reference (Not CFD)** chart.
- **Run History (SQLite):** Save and reload point predictions via `backend/data/aerotwin.db`.
- **Inverse `k` API:** Additive `POST /api/v1/inverse/estimate` endpoint with bounded `k ∈ (5, 40) W/(m·K)` and separated loss metrics.

---

## Verified Results (CPU-Only)

Measured on Windows 11 (`16` CPU threads, Python `3.12.10`, `torch 2.15.0+cpu`, `cuda_available: False`, `VRAM: null`).
All accuracy values compare against the **Analytical 3D Heat-Equation Reference (Not CFD)**.

| Category | Metric | Value | Source |
| :--- | :--- | ---: | :--- |
| Accuracy | Grid MAE / RMSE | `4.6002 K` / `6.4516 K` | `results/benchmarks/pinn_vs_reference_metrics.json` |
| Accuracy | Mesh MAE (`turbine_blade.stl`) | `5.8975 K` | `results/benchmarks/pinn_vs_reference_metrics.json` |
| Accuracy | BC MAE / IC MAE / PDE RMS | `4.1856 K` / `8.0856 K` / `3.2690 K/s` | `results/benchmarks/pinn_vs_reference_metrics.json` |
| Bounds | Violations outside `[300, 1300] K` | `0` (`11,310` below `800 K`) | `results/benchmarks/pinn_vs_reference_metrics.json` |
| Speed | Direct p50 (`2,360` STL verts) | `7.597 → 1.265 ms` (`6.01×`) | `results/benchmarks/backend_latency_optimized.json` |
| Speed | Direct p50 (`20,000` max batch) | `53.617 → 9.401 ms` (`5.70×`) | `results/benchmarks/backend_latency_optimized.json` |
| Stress | `c=1,2,4` (`bs=2,360`) & `bs=20,000` | `0` errors (`129.7k–145.2k pts/s`) | `results/benchmarks/backend_stress_results.json` |

*Summary: Active 100-epoch checkpoint reaches 4.60 K analytical grid MAE and 6.01× faster full-blade CPU inference with zero stress-test errors.*

---

## Quickstart

```powershell
# 1. Environment template (never commit .env)
Copy-Item .env.example .env

# 2. Backend (Starlette + Uvicorn + PyTorch, from repo root)
pip install -r backend/requirements.txt
pip install -r requirements.txt
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# 3. Frontend (second terminal)
cd frontend
npm install
npm run dev      # http://localhost:5173 (or `npm run demo` for production preview)
```

```powershell
# Tests & production build
python -m pytest pinn/tests/ scripts/eval/ backend/tests/ -v
cd frontend; npm test; npm run build
```

### Documentation
- [docs/project-documentation.md](docs/project-documentation.md) — Concise end-to-end project documentation
- [docs/architecture/aerotwin-architecture.md](docs/architecture/aerotwin-architecture.md) — Live Mermaid architecture & sequence diagrams
- [docs/setup/backend-startup.md](docs/setup/backend-startup.md) — Full env-var table, model config & benchmark commands
- [docs/demo/final-demo-flow.md](docs/demo/final-demo-flow.md) — Text-only manual demo checklist

---

## Team & Provenance

| Member | Branch | Ownership |
| :--- | :--- | :--- |
| Shahab | `shahab` | React dashboard, Three.js 3D viewer, Plotly charts, UI integration |
| Samarth | `samarth` | Mathematics, data preparation, mesh provenance, schemas |
| Sai Ram | `sairam` | Starlette API, validation, run logging, latency optimization |
| Shafi | `shafi` | PINN architecture, training, physics losses, inverse `k` |

*Summary: Four-member Infotact Solutions internship team with clearly separated branch ownership.*

- **Organization:** Infotact Solutions
- **Geometry provenance:** `data/meshes/turbine_blade.stl` from NASA [`pyturbo-aero`](https://github.com/nasa/pyturbo-aero) (**`NASA-1.3`** license, SHA-256 `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459`). Full audit: [docs/data-governance/geometry_provenance.md](docs/data-governance/geometry_provenance.md).
- **Workflow:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/team-ownership.md](docs/team-ownership.md).
