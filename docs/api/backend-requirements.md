# AeroTwin Backend Requirements & Initial API Outline

**Owner:** Sai Ram (`sairam` branch)  
**Date:** 08 December 2026 (Week 1, Day 1)  
**Status:** Draft for team review with Shafi (`shafi`), Shahab (`shahab`), and Samarth (`samarth`)

---

## 1. Environment, Runtime & Conventions Summary

| Item | Current Repository Finding | Decision / Convention |
|---|---|---|
| **Python runtime** | Python `3.11.4` (`aerotwin_env`) | Use Python 3.11+ |
| **HTTP framework** | `starlette 1.10.0`, `uvicorn 0.55.0`, `jsonschema 4.26.0` already installed in `aerotwin_env` | Use Starlette + Uvicorn (avoids adding unapproved dependencies on Day 1) |
| **Test runner** | `unittest` in Python stdlib (`pytest` not installed in `aerotwin_env`) | Use `unittest` + Starlette `TestClient` (or `anyio`/HTTP tests) |
| **Database** | Python stdlib `sqlite3` | Lightweight SQLite file ignored by Git (`*.db` / `data/` or `outputs/` policy to be confirmed) |
| **Configuration** | `.env.example` defines `AEROTWIN_ENV`, `BACKEND_HOST`, `BACKEND_PORT`, `VITE_API_BASE_URL`, `LOG_LEVEL` | Env-var driven config; no secrets or local absolute paths committed |
| **Branch & PR flow** | `CONTRIBUTING.md`, `docs/team-ownership.md` | Commit only to `sairam`; merge to `main` via reviewed PR; 1 meaningful commit/day target |
| **Legacy files** | Older 2D airfoil scripts exist in `backend/` on `origin/main` | Leave untouched; isolate new backend in `backend/app/` and `backend/tests/` |

---

## 2. Backend Responsibility Checklist

- [ ] **Service Configuration & Startup (`Day 2`):** Reproducible ASGI entrypoint (`uvicorn`), `.env` loading via `backend/app/core/`, CORS configuration for Vite (`http://localhost:5173` / `VITE_API_BASE_URL`).
- [ ] **Health & Readiness (`Day 2`):** Lightweight `GET /health` endpoint returning service status, environment, active inference mode (`mock` / `real` / `unavailable`), and model state without loading weights on every request.
- [ ] **Model Lifecycle & Placeholder Inference (`Day 4`, `Day 8`, `Day 12`):** Isolated inference adapter supporting `not_loaded`, `loading`, `ready`, and `failed` states; clearly labelled mock inference matching `(x, y, z, t) -> T` shape; controlled single-load caching of Shafi's trained `.pth` checkpoint when available.
- [ ] **Input Validation & Error Handling (`Day 3`, `Day 5`, `Day 11`, `Day 20`):** Reject missing fields, wrong types, `NaN`/`Inf`, malformed arrays, out-of-range timestamps outside `[0.0, 10.0] s`, oversized batches, and unphysical Kelvin values outside `[200.0, 2000.0] K` with consistent JSON error envelopes (no stack traces exposed).
- [ ] **Forward Prediction Serving (`Day 6`, `Day 10`, `Day 13`, `Day 18`):** Single-point, batch-coordinate, and selected-timestamp (`t in [0, 10] s`) predictions preserving exact coordinate-to-temperature ordering.
- [ ] **SQLite Simulation-Run Logging (`Day 9`):** Idempotent schema initialization; create/read run metadata (`run_id`, `created_at`, `mode`, `model_version`, `status`, `duration_ms`, and separate audit metrics: `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, `reference_error`).
- [ ] **Inverse Discovery Support (`Day 15–17`):** Accept validated mock sensor observations and inverse config, invoke Shafi's inverse interface without blocking `/health`, and return recovered thermal conductivity `thermal_conductivity` ($k \in [5.0, 40.0]\text{ W/(m}\cdot\text{K)}$) and training status.
- [ ] **Frontend Integration & Performance (`Day 19`, `Day 21–28`):** Align all JSON keys and units with Shahab's React dashboard and Samarth's `notation_and_parameters.md`; profile latency, optimize batching, stress-test limits, and document clean startup.

---

## 3. Domain & Validation Baseline (Aligned with `docs/mathematics/`)

These constants come from Samarth's Day 2–3 math and geometry specs (`governing_pde.md`, `geometry_provenance.md`, `notation_and_parameters.md` on `origin/main`) and must be used verbatim once confirmed across the team:

- **Spatial bounding box (`data/meshes/turbine_blade.stl`, meters):**
  - `x`: `[-0.067045, 0.001000]` m (chord axis)
  - `y`: `[-0.000997, 0.038000]` m (thickness/camber axis)
  - `z`: `[0.000000, 0.020000]` m (span axis: root `0.0`, tip `0.02`)
- **Temporal window:** `t` in `[0.0, 10.0]` s
- **Default material (Inconel 718, 298 K):** `thermal_conductivity` `k = 11.4 W/(m·K)`, `density` `rho = 8190.0 kg/m³`, `specific_heat` `c_p = 435.0 J/(kg·K)`, `thermal_diffusivity` `alpha = 3.200e-6 m²/s`
- **Temperature bounds:** Operating scale `[300.0, 1300.0] K`; API sanity rejection outside `[200.0, 2000.0] K`
- **Scientific integrity rule:** `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, and `reference_error` must always be stored and returned separately—never collapsed into a single blended score.

---

## 4. Initial API Request/Response Outline (Superseded for Forward Prediction by `prediction-contract.md`)

> **Note:** The forward prediction request, validation, success, and error formats are now specified in detail in [prediction-contract.md](prediction-contract.md). Field names follow `notation_and_parameters.md`.

### 4.1 `GET /health` — Service & Model Readiness

```json
{
  "status": "ok",
  "service": "aerotwin-backend",
  "environment": "development",
  "model": {
    "state": "not_loaded",
    "mode": "mock",
    "checkpoint": null,
    "device": "cpu"
  }
}
```

### 4.2 `POST /api/v1/predict` — Single or Batch Forward Prediction (Draft)

**Request:**

```json
{
  "coordinates": [
    { "x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5 },
    { "x": -0.02, "y": 0.010, "z": 0.01, "t": 2.5 }
  ],
  "options": {
    "include_derivatives": false,
    "log_run": true
  }
}
```

**Success Response (`200 OK`):**

```json
{
  "run_id": "run_20261208_0001",
  "is_mock": true,
  "model_state": "mock",
  "units": {
    "coordinates": "m",
    "time": "s",
    "temperature": "K"
  },
  "t_min_k": 310.4,
  "t_max_k": 945.2,
  "predictions": [
    { "x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5, "predicted_temperature": 945.2 },
    { "x": -0.02, "y": 0.010, "z": 0.01, "t": 2.5, "predicted_temperature": 310.4 }
  ],
  "metrics": null
}
```

### 4.3 `POST /api/v1/predict/timestamp` — Selected-Timestamp Mesh Prediction (Week 3 Draft)

**Purpose:** Support Shahab's `0–10 s` time slider by evaluating all requested blade coordinates (or a cached mesh vertex set) at a single scalar `t`.

```json
{
  "t": 5.0,
  "coordinates": [
    { "x": -0.067045, "y": 0.000000, "z": 0.000000 }
  ]
}
```

### 4.4 `POST /api/v1/inverse` — Inverse Conductivity Recovery (Week 3 Draft)

**Request (Draft):** Sensor observations `(x, y, z, t, sensor_temperature)` + inverse config (`initial_k`, `epochs`, fixed `density`, `specific_heat`).  
**Response (Draft):** `job_id` / `run_id`, `status` (`queued` | `running` | `completed` | `failed`), recovered `thermal_conductivity` (`W/(m·K)`), `thermal_diffusivity` (`m²/s`), and separate `metrics`.

### 4.5 `GET /api/v1/runs` & `GET /api/v1/runs/{run_id}` — SQLite Run Logs (Week 2 Draft)

Returns lightweight metadata (`run_id`, `created_at`, `run_type`, `status`, `is_mock`, `checkpoint`, `duration_ms`, `point_count`, `metrics`).

### 4.6 Standard Error Envelope (`400` / `422` / `503` / `500`)

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Timestamp t must be within [0.0, 10.0] seconds.",
    "details": [
      {
        "field": "coordinates[0].t",
        "reason": "out_of_range",
        "allowed_range": [0.0, 10.0]
      }
    ],
    "request_id": "req_01"
  }
}
```

---

## 5. Unresolved Decisions & Team Coordination Questions

### 5.1 Coordination with Shafi (`shafi` — PINN Track)

1. **Import safety in `pinn/pinn.py`:** `pinn/pinn.py` currently executes training on import. Will Shafi separate `AeroTwinModel` into an import-safe module with explicit `load_model(checkpoint_path, device)` and `predict(coords_tensor)` / `run_inverse(...)` entry points?
2. **Coordinate normalization ownership:** Should the PINN checkpoint store `domain_bounds` (`x_min/max`, `y_min/max`, `z_min/max`, `t_min/max`, `T_ref`, `delta_T`) and normalize inside `pinn/`, or should the backend adapter apply the `[-1, 1]` scaling before calling `model.forward(X_hat)`?
3. **Checkpoint format:** Confirm exact `.pth` keys (e.g., `model_state_dict`, `hidden_width`, `hidden_layers`, `domain_bounds`, `temperature_scale`, `material_params`, `model_version`) and agreed checkpoint directory (`models/` vs `pinn/models/`).
4. **Spatial domain validation strictness:** Should API validation check only the axis-aligned STL bounding box (`x, y, z` min/max) or also reject points outside the closed STL solid?
5. **Inverse execution model:** Will Week 3 inverse training run synchronously for small smoke tests or asynchronously in a background task/thread with status polling?

### 5.2 Coordination with Shahab (`shahab` — Frontend / 3D UI Track)

1. **3D heatmap vertex payload:** Does `ThreeViewport.jsx` want to send its `2,360` unique STL vertices (or `14,160` triangle vertices) in `POST /api/v1/predict/timestamp`, or should the backend pre-load `data/meshes/turbine_blade.stl` vertices and accept a `mesh_id` + `t` to minimize payload size?
2. **Coordinate format preference:** List of objects `[{"x": ..., "y": ..., "z": ..., "t": ...}]` vs. flat/columnar numeric arrays `[[x, y, z, t], ...]` for faster Three.js `Float32Array` buffer mapping?
3. **Legend & analytics fields:** Confirm whether `t_min_k` and `t_max_k` per frame (plus fixed global `[300, 1300] K` bounds) and time-series history arrays are sufficient for the `Temperature & Legend` and `Analytics` panels in `App.jsx`.
4. **Error & mock-data display:** Confirm how the UI distinguishes `is_mock: true` responses and `503 MODEL_UNAVAILABLE` from real PINN predictions and empty states.

### 5.3 Coordination with Samarth (`samarth` — Math & Data Track)

1. **SQLite `.gitignore` rule:** Confirm whether local SQLite databases (e.g., `backend/data/aerotwin_runs.db` or `*.db`, `*.sqlite3`) should be added to `.gitignore`.
2. **Mock sensor dataset format:** Confirm the canonical schema/path for Week 3 mock sensor observations (`data/schemas/`).

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-08 | Sai Ram | `sairam` | Initial backend responsibility checklist, draft API outline, and team coordination questions — Week 1 Day 1 deliverable |
