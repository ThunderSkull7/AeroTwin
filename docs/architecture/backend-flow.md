# AeroTwin Backend System Flow & Architecture

**Owner:** Sai Ram (`sairam` branch)  
**Date:** 08 December 2026 (Week 1, Day 1)  
**Physics Scope:** 3D transient heat conduction $(x, y, z, t) \mapsto T$ over $t \in [0, 10]\text{ s}$ (coupled Navier–Stokes and thermal stress excluded unless mentor-approved).

---

## 1. End-to-End System Flow

```mermaid
flowchart LR
    UI["React + Three.js Dashboard<br/>(frontend/ — Shahab)"]
    API["Starlette HTTP API & Validation<br/>(backend/app/api + schemas — Sai Ram)"]
    SVC["Prediction & Simulation Service<br/>(backend/app/services — Sai Ram)"]
    INF["PINN Model Loader & Adapter<br/>(backend/app/inference — Sai Ram)"]
    PINN["PyTorch PINN Model & Weights<br/>(pinn/ & models/ — Shafi)"]
    DB["SQLite Run Metadata Store<br/>(backend/app/db — Sai Ram)"]

    UI -->|"JSON over HTTP<br/>(coords, t, config, or sensor obs)"| API
    API -->|"Validated domain inputs"| SVC
    SVC -->|"Ordered tensor inputs (N, 4)"| INF
    INF -->|"Model state / checkpoint"| PINN
    PINN -->|"Raw or mock T predictions"| INF
    INF -->|"Structured predictions + model state"| SVC
    SVC -->|"Run metadata & separate metrics"| DB
    SVC -->|"Standardized JSON response / error"| API
    API -->|"Temperature field, bounds, metadata"| UI
```

---

## 2. Layer Responsibilities & Boundaries

| Layer | Package (`backend/app/`) | Responsibility | Must NOT Do |
|---|---|---|---|
| **Configuration** | `core/` | Load host, port, log level, model path, and DB path from environment variables (`.env.example`) | Hardcode secrets or machine-specific absolute paths |
| **API & Routing** | `api/` | Expose HTTP routes, parse JSON bodies, enforce HTTP status codes and CORS headers | Contain PyTorch tensor logic, SQL statements, or training code |
| **Validation & Serialization** | `schemas/` | Validate coordinates, `0–10 s` window, finite numbers, batch size limits, `[200, 2000] K` sanity bounds, and uniform error envelopes | Mutate model state or silently coerce invalid scientific inputs |
| **Business Orchestration** | `services/` | Coordinate validation, inference adapter calls, timing/latency metrics, and run logging | Import `pinn/pinn.py` training loops directly at module import time |
| **Model Inference Adapter** | `inference/` | Manage model lifecycle (`not_loaded`, `loading`, `ready`, `failed`), invoke real PINN or clearly labelled mock inference, map exceptions to safe adapter errors | Modify Shafi's PINN architecture, loss functions, or training weights |
| **Persistence** | `db/` | Initialize SQLite tables idempotently and record lightweight simulation-run metadata + separate audit metrics | Store large per-vertex prediction arrays unless explicitly approved |

---

## 3. Request Lifecycle Sequence

1. **Startup / Configuration:** Backend loads runtime settings (`BACKEND_HOST`, `BACKEND_PORT`, `AEROTWIN_ENV`, `LOG_LEVEL`, plus planned `MODEL_PATH` and `DATABASE_PATH`) and initializes the SQLite schema without failing startup if model weights are absent.
2. **Health Check:** Frontend polls the health/status endpoint to update the dashboard `Backend` badge and verify whether the active inference mode is `ready` (trained weights) or `mock` / `unavailable`.
3. **Forward / Batch / Selected-Time Prediction:**
   - React sends `(x, y, z, t)` point(s) or a selected timestamp $t \in [0, 10]\text{ s}$.
   - `schemas/` validates types, finiteness, spatial/temporal bounds, and batch size limits before touching the model.
   - `inference/` checks model state (`ready` vs `mock` vs `failed`), converts inputs to `(N, 4)` float32 tensors in physical `(x, y, z, t)` order, runs inference under `torch.no_grad()`, and preserves input-to-output order.
   - Output is explicitly tagged with `is_mock: true` whenever placeholder inference is used, never disguised as trained PINN output.
4. **Run Logging:** `db/` logs lightweight run metadata (run ID, timestamp, endpoint/mode, model checkpoint identifier, status, and separate metrics where available).
5. **Frontend Consumption:** React updates Three.js vertex colors (`turbine_blade.stl`), the `Temperature & Legend` min/max Kelvin bounds (`t_min_k`, `t_max_k`), `Model & Prediction Info` metadata, and Plotly time-series/residual charts.

---

## 4. Cross-Track Integration Ownership

- **Sai Ram (`sairam`):** `backend/app/`, `backend/tests/`, `docs/api/`, `docs/architecture/backend-flow.md`.
- **Shafi (`shafi`):** `pinn/` architecture, training scripts, physics losses, inverse $k$ training, and `.pth` checkpoint format.
- **Shahab (`shahab`):** `frontend/` React dashboard, Three.js STL viewer, Plotly charts, and `frontend/src/services/` consumer integration.
- **Samarth (`samarth`):** `docs/mathematics/` PDE definitions, `data/meshes/turbine_blade.stl` geometry bounds, SI units, and unified JSON naming conventions.
