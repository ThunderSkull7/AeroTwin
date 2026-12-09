# AeroTwin Model Artifact & Inference Handling

**Owner:** Sai Ram (`sairam` branch)  
**Date:** 08 December 2026 (Week 1, Day 4)

---

## 1. Separation of Responsibilities

Model loading and inference live exclusively inside `backend/app/inference/` and are decoupled from Starlette HTTP handlers (`backend/app/api/`):

- `BaseModelAdapter` (`backend/app/inference/base.py`): Abstract contract (`load()`, `predict(coordinates)`, `status()`).
- `MockPINNAdapter` (`backend/app/inference/mock_adapter.py`): Deterministic placeholder predictor matching the `(N, 4) -> (N,)` `(x, y, z, t) -> T` contract over `[300.0, 1200.0] K`, always flagged `is_mock = True`.
- `ModelManager` (`backend/app/inference/manager.py`): Thread-safe lifecycle manager tracking model state, validating output counts and `[200.0, 2000.0] K` sanity bounds, and handling unavailable/failed artifacts without crashing the server.

---

## 2. Expected Model Artifact Location & Configuration

Configure model serving via environment variables (no absolute local paths committed):

| Variable | Default | Purpose |
|---|---|---|
| `AEROTWIN_MODEL_PATH` | Unset (`None`) | Relative path to Shafi's trained 3D heat PINN checkpoint (recommended: `models/heat_pinn.pth` or `pinn/models/heat_pinn.pth` once agreed) |
| `AEROTWIN_ALLOW_MOCK_FALLBACK` | `true` | Enables `MockPINNAdapter` when no trained model is ready (`false` forces `ModelUnavailableError` / `503`) |
| `AEROTWIN_DEVICE` | `cpu` | Target inference device (`cpu`, `cuda`, or `auto`) |

> **Note:** Existing `.pth` files in `models/` belong to earlier 2D steady airfoil `(x, y) -> (u, v, p)` prototypes and are **not** compatible with the 3D transient heat `(x, y, z, t) -> T` service.

---

## 3. Model Lifecycle States

| State | Meaning | `/health` `model.mode` | Behaviour |
|---|---|---|---|
| `not_loaded` | No `AEROTWIN_MODEL_PATH` set or `load_model()` not called | `mock` (if fallback enabled) else `unavailable` | Mock predictions returned if allowed; otherwise `ModelUnavailableError` |
| `loading` | `load_model()` currently acquiring/verifying weights | `mock` / `unavailable` | Protected by lock; `/health` remains responsive |
| `ready` | Real adapter loaded and verified | `real` | Predictions execute against trained model with `is_mock: false` |
| `failed` | Missing file, incompatible format, or load exception | `mock` (if fallback enabled) else `unavailable` | Error recorded in server logs and `model.error` summary without crashing startup |
