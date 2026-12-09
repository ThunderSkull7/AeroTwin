# AeroTwin Forward Prediction API Contract

**Owner:** Sai Ram (`sairam` branch)  
**Date:** 08 December 2026 (Week 1, Day 3)  
**Status:** Proposed v1 Contract (awaiting final sign-off from Shafi & Shahab)  
**Aligned Standards:** `docs/mathematics/notation_and_parameters.md`, `docs/mathematics/governing_pde.md`, `docs/data-governance/geometry_provenance.md`

---

## 1. Scope & Endpoints Covered

This contract specifies the v1 HTTP JSON interface for forward 3D transient heat-conduction predictions `(x, y, z, t) -> T` over `t in [0.0, 10.0] s` on `data/meshes/turbine_blade.stl`:

| Endpoint | Method | Purpose | Status |
|---|---|---|---|
| `/health` | `GET` | Service & model readiness check | Implemented (Day 2) |
| `/api/v1/predict` | `POST` | Single-point or batch `(x, y, z, t) -> T` prediction | Contract defined (Day 3); mock wiring Day 5–6 |

*(Selected-timestamp `/api/v1/predict/timestamp`, run-history `/api/v1/runs`, and inverse `/api/v1/inverse` contracts will be finalized in Weeks 2–3 per the 28-day roadmap.)*

---

## 2. Scientific & Domain Conventions

All request and response keys match `docs/mathematics/notation_and_parameters.md`:

- **Input tensor order (to PINN):** `float32` tensor of shape `(N, 4)` with columns `[x, y, z, t]`.
- **Output tensor (from PINN):** `float32` tensor of shape `(N, 1)` representing absolute temperature `T` in Kelvin (`K`), mapped 1-to-1 back to each input coordinate in identical order.
- **Physical domain bounds (`turbine_blade.stl`):**
  - `x` (chord, `m`): `[-0.067045, 0.001000]`
  - `y` (thickness/camber, `m`): `[-0.000997, 0.038000]`
  - `z` (span, `m`): `[0.000000, 0.020000]`
  - `t` (simulation time, `s`): `[0.0, 10.0]`
- **Temperature bounds (`K`):**
  - Expected operating range: `[300.0, 1300.0] K`
  - Sanity guard on predictions: `[200.0, 2000.0] K` (non-finite or out-of-range outputs trigger `500 INFERENCE_ERROR`)
- **Mock-data integrity rule:** Every response from the placeholder/mock inference adapter MUST set `"is_mock": true` and `"model": {"mode": "mock", ...}` so mock predictions are never presented as trained PINN outputs.

---

## 3. Request Formats (`POST /api/v1/predict`)

`POST /api/v1/predict` accepts `Content-Type: application/json` in **two** supported shapes:

### 3.1 Single-Point Request

```json
{
  "x": -0.03,
  "y": 0.015,
  "z": 0.01,
  "t": 2.5
}
```

### 3.2 Batch Coordinate Request

```json
{
  "coordinates": [
    { "x": -0.067045, "y": 0.0, "z": 0.0, "t": 0.0 },
    { "x": -0.03, "y": 0.015, "z": 0.01, "t": 5.0 },
    { "x": 0.001, "y": 0.038, "z": 0.02, "t": 10.0 }
  ],
  "options": {
    "allow_mock": true,
    "enforce_domain_bounds": true
  }
}
```

### 3.3 Supported Request Fields

| Field | Type | Required | Constraints | Notes |
|---|---|---|---|---|
| `x`, `y`, `z`, `t` (top-level) | `number` | Required if `coordinates` omitted | Finite float/int (booleans rejected); `t in [0.0, 10.0]` | Cannot be combined with `coordinates` |
| `coordinates` | `array<object>` | Required if top-level `x,y,z,t` omitted | `1 <= len(coordinates) <= 20000` | Sized to accommodate all `14,160` Three.js STL vertices (`4,720 * 3`) or `2,360` unique vertices in one batch |
| `coordinates[i].x` | `number` | Yes | Finite; `[-0.067045, 0.001000]` when `enforce_domain_bounds=true` | Meters (`m`) |
| `coordinates[i].y` | `number` | Yes | Finite; `[-0.000997, 0.038000]` when `enforce_domain_bounds=true` | Meters (`m`) |
| `coordinates[i].z` | `number` | Yes | Finite; `[0.000000, 0.020000]` when `enforce_domain_bounds=true` | Meters (`m`) |
| `coordinates[i].t` | `number` | Yes | Finite; always `0.0 <= t <= 10.0` | Seconds (`s`), strictly enforced |
| `options.allow_mock` | `boolean` | No (default `true` in Week 1) | Must be boolean if present | If `false` and real model is not `ready`, return `503 MODEL_UNAVAILABLE` |
| `options.enforce_domain_bounds` | `boolean` | No (default `true`) | Must be boolean if present | Allows opting out of STL bbox check for synthetic `[0,1]` tests while still enforcing `t in [0, 10]` |

---

## 4. Validation Rules

1. **JSON Parsing:** Request body must be valid UTF-8 JSON representing a top-level JSON object (`dict`). Invalid JSON or non-object bodies (arrays, strings, numbers, `null`) fail with `400 BAD_REQUEST`.
2. **Payload Mode Exclusivity:** Request must provide **either** top-level `x, y, z, t` **or** `coordinates`, never both and never neither (`422 VALIDATION_ERROR`).
3. **Strict Numeric Types:** Every `x`, `y`, `z`, `t` must be `int` or `float`, **excluding `bool`** (`isinstance(v, bool)` is rejected), and `math.isfinite(v)` must be `True` (`NaN`, `Infinity`, `-Infinity` are rejected).
4. **No Unknown/Malformed Batch Elements:** Each item in `coordinates` must be a JSON object containing all four required keys `x`, `y`, `z`, `t`.
5. **Time Window Constraint:** `0.0 <= t <= 10.0` is enforced unconditionally for every point.
6. **Batch Size Limits:** Empty `coordinates: []` and batches exceeding `MAX_BATCH_SIZE = 20000` are rejected with `422 VALIDATION_ERROR` before reaching the inference layer.
7. **Spatial Bounds Constraint:** When `options.enforce_domain_bounds` is `true` (default), `(x, y, z)` must lie within the `turbine_blade.stl` axis-aligned bounding box (`x in [-0.067045, 0.001000]`, `y in [-0.000997, 0.038000]`, `z in [0.000000, 0.020000]`).

---

## 5. Success Response Format (`200 OK`)

Both single-point and batch requests return the same stable top-level envelope so Shahab's frontend client uses one parser:

```json
{
  "request_id": "req_20261208_0001",
  "mode": "batch",
  "count": 3,
  "is_mock": true,
  "model": {
    "state": "not_loaded",
    "mode": "mock",
    "checkpoint": null,
    "device": "cpu",
    "version": "mock-v1"
  },
  "units": {
    "x": "m",
    "y": "m",
    "z": "m",
    "t": "s",
    "predicted_temperature": "K"
  },
  "t_min_k": 300.0,
  "t_max_k": 1124.6,
  "predictions": [
    {
      "index": 0,
      "x": -0.067045,
      "y": 0.0,
      "z": 0.0,
      "t": 0.0,
      "predicted_temperature": 300.0
    },
    {
      "index": 1,
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 5.0,
      "predicted_temperature": 782.4
    },
    {
      "index": 2,
      "x": 0.001,
      "y": 0.038,
      "z": 0.02,
      "t": 10.0,
      "predicted_temperature": 1124.6
    }
  ],
  "metrics": null
}
```

### Key Guarantees for Frontend (`frontend/`)

- `predictions[i].index` and array order strictly match the input order (`0` for single-point requests).
- `t_min_k` and `t_max_k` give the exact min/max Kelvin values across `predictions` for immediate Three.js heatmap color scaling (`Temperature & Legend` panel).
- `model.checkpoint` and `model.state` populate `Model & Prediction Info` in `App.jsx`.
- `is_mock` clearly distinguishes placeholder predictions from trained PINN inference.
- `metrics` is `null` during forward inference without ground-truth/reference targets; when populated in evaluation/inverse runs, it uses separate fields (`sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, `reference_error`).

---

## 6. Error Response Format & Failure Modes

All `4xx` and `5xx` responses follow the uniform error envelope without exposing Python stack traces:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid prediction payload.",
    "details": [
      {
        "field": "coordinates[1].t",
        "reason": "out_of_range",
        "message": "t must be within [0.0, 10.0] seconds.",
        "value": 12.5,
        "allowed_range": [0.0, 10.0]
      }
    ],
    "request_id": "req_20261208_0002"
  }
}
```

### Failure Mode Matrix

| Scenario | HTTP Status | `error.code` | Behaviour |
|---|---|---|---|
| Malformed JSON, wrong body type (`[]` / primitive), empty body | `400` | `BAD_REQUEST` | Rejected before schema/coordinate checks |
| Missing field, non-numeric/bool value, `NaN`/`Inf`, `t` outside `[0, 10]`, spatial bounds violation, empty/oversized batch | `422` | `VALIDATION_ERROR` | Rejected before model adapter; returns per-field `details` |
| Model not loaded/failed and `allow_mock=false` (or real mode required) | `503` | `MODEL_UNAVAILABLE` | Service and `/health` stay online; tells client why model is unavailable |
| Model forward pass raises runtime error, returns mismatched length, or produces non-finite / out-of-range (`<200 K` or `>2000 K`) output | `500` | `INFERENCE_ERROR` | Full exception logged server-side; safe message returned to client |
| Unexpected unhandled exception | `500` | `INTERNAL_ERROR` | Full traceback logged server-side; generic safe message returned |

### Example `503 MODEL_UNAVAILABLE` Response

```json
{
  "error": {
    "code": "MODEL_UNAVAILABLE",
    "message": "Trained PINN model is not ready and mock inference is disabled for this request.",
    "details": [
      {
        "model_state": "not_loaded",
        "checkpoint": null
      }
    ],
    "request_id": "req_20261208_0003"
  }
}
```

---

## 7. Team Review Checklist (Shafi & Shahab)

- [ ] **Shafi (`shafi`):** Confirm `(N, 4)` column order `[x, y, z, t]` in meters/seconds and `(N, 1)` output `T` in Kelvin, and whether coordinate normalization happens inside `pinn/` or in `backend/app/inference/`.
- [ ] **Shahab (`shahab`):** Confirm whether `POST /api/v1/predict` object list `[{"x", "y", "z", "t"}]` + `predictions` array + `t_min_k` / `t_max_k` works cleanly for `ThreeViewport.jsx` (`MAX_BATCH_SIZE = 20000`), or if a compact array format is preferred in Week 2/4.
- [ ] **Team:** Record any agreed contract updates in the Version History below before Week 2 batch/real-PINN integration.

---

## 8. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-08 | Sai Ram | `sairam` | Initial forward prediction API request, success, validation, and error contract — Week 1 Day 3 deliverable |
