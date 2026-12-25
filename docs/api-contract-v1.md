# AeroTwin API v1 Contract (Working)

> **Status:** Working contract, proposed to be frozen as API v1 (Sai Ram); official freeze pending team confirmation; future changes via a versioned update.
>
> **Agreed versions:** Backend service version `0.1.0` (currently **not** returned by `GET /health`), PINN model version `physical-benchmark-v2` (returned in `POST /api/v1/predict` `model.version`, **not** returned by `GET /health` `model`).

Written strictly from the current backend implementation and live responses.

## 1. Environment Variables (`backend/app/core/config.py`)

- `AEROTWIN_MODEL_PATH` (`config.py:119`): Path to the PINN checkpoint (`pinn/models/aerotwin_physical_benchmark.pth`).
- `AEROTWIN_ALLOW_MOCK_FALLBACK` (`config.py:122`): Boolean (`"true"`/`"false"`, default `"true"`). When `"false"` and no real model is loaded, predictions return `503 MODEL_UNAVAILABLE`.
- `CORS_ALLOW_ORIGINS` (`config.py:116-117`): Comma-separated list; defaults to `DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")` (`config.py:12-15`).

## 2. Endpoints

### `GET /health` (`backend/app/api/health.py:9-33`)
Added additively on `2026-12-21`: top-level `version` (`"0.1.0"`) and `model.version` (`"physical-benchmark-v2"` when a real model is loaded and ready; `null` otherwise).

Returns `200 OK`:
```json
{
  "status": "ok",
  "service": "aerotwin-backend",
  "version": "0.1.0",
  "environment": "development",
  "model": {
    "state": "ready",
    "mode": "real",
    "checkpoint": "aerotwin_physical_benchmark.pth",
    "device": "cpu",
    "version": "physical-benchmark-v2"
  }
}
```
- `model` is serialized by `ModelStatus.to_health_dict()` (`backend/app/inference/types.py:42-52`), with `version` attached in `health.py`. Optional `"error"` key appears when `error_message` is set.

### `POST /api/v1/predict` (`backend/app/api/predict.py`, `backend/app/api/validation.py`)
- Accepts either top-level `x, y, z, t` OR `coordinates: [{ x, y, z, t }, ...]` (mutually exclusive).
- Optional `options`: `{ allow_mock?: boolean, enforce_domain_bounds?: boolean }`.
- Limits:
  - `1 <= len(coordinates) <= 20000` (`MAX_BATCH_SIZE = 20000`).
  - `0.0 <= t <= 10.0` seconds (enforced unconditionally).
  - Domain bounds when `enforce_domain_bounds` is true: `x in [-0.067045, 0.001]`, `y in [-0.000997, 0.038]`, `z in [0.0, 0.02]` m.
  - Temperature validity safety guard: `200.0 K` to `2000.0 K`.
  - Standard-operation 3D colour scale: `300.0 K` to `1300.0 K`.
- Success (`200 OK`) includes `status: "success"`, `mode`, `count`, `is_mock`, `predictions: [{ x, y, z, t, temperature_k }]`, and `model` (`state`, `mode`, `checkpoint`, `device`, `version` via `ModelStatus.to_prediction_dict()`, `types.py:54-62`).
- Error shapes (`{"error": {"code", "message", "details"}}`):
  - `400 BAD_REQUEST` (invalid JSON / non-object body)
  - `422 VALIDATION_ERROR` (details reasons: `invalid_batch_size`, `missing_required`, `must_be_finite_number`, `must_be_finite`, `out_of_time_window`, `out_of_domain_bounds`, `unexpected_field`, `must_be_object`, `must_be_boolean`, `mutually_exclusive`, `missing_coordinates`, `must_be_array`)
  - `503 MODEL_UNAVAILABLE` (model not ready & `allow_mock=false`)
  - `500 INFERENCE_ERROR` / `500 INTERNAL_ERROR`

### `POST /api/v1/runs` (`backend/app/api/runs.py:30-112`)
- Required fields: `status` (`"completed"` | `"failed"`), non-empty `coordinates` array, `predictions` array with **`len(coordinates) == len(predictions)`** (`runs.py:69-72`), `model` (JSON object), finite non-negative `duration_ms`. Optional `label` (string or null).
- Returns `201 Created` with `status`, `message`, and saved `run` (`id`, `label`, `status`, `coordinates`, `predictions`, `model`, `duration_ms`, `created_at`).
- Errors return `400` / `404` with `code: "INVALID_SIMULATION_RUN"`.

### `GET /api/v1/runs` (`backend/app/api/runs.py:115-140`)
- Query param: `limit` (default `50`, allowed `1..100`, ordered newest first).
- Returns `200 OK` with `count` and `runs`.

## 3. Not Defined in Current Code
- Dedicated `/api/v1/predict/timestamp` endpoint; selected-time inference is currently expressed through `POST /api/v1/predict` with per-coordinate `t` values.
- Inverse-model execution contract and completed/failed job orchestration; the routes exist but POST submission returns 503 until the adapter is connected.
- Dedicated HTTP `504` timeout error envelope.
- Pagination `offset` or max-runs/max-points DB cap on `/api/v1/runs`.
- Service `version` field in `GET /health` and `model.version` field in `ModelStatus.to_health_dict()`.
