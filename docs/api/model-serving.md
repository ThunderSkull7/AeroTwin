# AeroTwin Model Artifact and Inference Handling

## 1. Purpose

This document describes how AeroTwin loads, manages, and serves its trained Physics-Informed Neural Network (PINN) model.

The backend supports real model inference, model health reporting, and controlled mock fallback behavior.

## 2. Model Serving Architecture

The model-serving flow is:

1. The API receives a prediction request.
2. The request is validated.
3. The inference manager checks model availability.
4. The physical benchmark adapter loads the configured checkpoint.
5. The model performs inference using PyTorch.
6. The API returns predictions and model status.

| Component | Responsibility |
|---|---|
| API layer | Handles prediction and health requests |
| Validation layer | Validates coordinates, time, and request options |
| Inference manager | Controls model loading, status, and inference |
| Physical benchmark adapter | Loads the checkpoint and performs PINN inference |
| SQLite run storage | Stores prediction run records |

## 3. Configuration

Model serving is configured through environment variables.

| Variable | Purpose |
|---|---|
| `AEROTWIN_MODEL_PATH` | Path to the model checkpoint |
| `AEROTWIN_ALLOW_MOCK_FALLBACK` | Enables or disables mock fallback |
| `AEROTWIN_DEVICE` | Selects the inference device |

### Current local configuration

```env
AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth
AEROTWIN_ALLOW_MOCK_FALLBACK=false
AEROTWIN_DEVICE=cpu
```

The local configuration uses the physical benchmark checkpoint and CPU inference. Mock fallback is disabled.

Do not commit `.env` files or secret configuration values.

## 4. Model Artifact

The configured checkpoint is:

`pinn/models/aerotwin_physical_benchmark.pth`

The physical benchmark adapter uses the AeroTwin model and checkpoint version 2.

The model accepts four input values:

| Input | Description | Unit |
|---|---|---|
| `x` | X coordinate | m |
| `y` | Y coordinate | m |
| `z` | Z coordinate | m |
| `t` | Time | s |

The adapter normalizes inputs before model inference and converts the normalized temperature output into Kelvin:

`temperature_k = 800 + 500 × normalized_temperature`

The physical benchmark output range is 300–1300 K.

## 5. Inference Lifecycle

The inference manager is responsible for:

- Loading the configured model checkpoint.
- Reporting model readiness and serving mode.
- Preventing conflicting model lifecycle and inference operations.
- Running predictions through the configured adapter.
- Reporting model status to the API.

Model loading and prediction operations must remain synchronized to avoid conflicts during model reloads.

## 6. Health Monitoring

The backend exposes:

`GET /health`

The health response reports whether the backend is operational and provides model-serving information.

A successful local verification returned:

- Backend status: `ok`
- Model state: `ready`
- Mode: `real`
- Checkpoint: `aerotwin_physical_benchmark.pth`
- Device: `cpu`

A successful health response confirms model readiness; it does not independently establish prediction accuracy.

## 7. Prediction Endpoints

The backend currently registers these relevant endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend and model health |
| POST | `/api/v1/predict` | Single or batch prediction |
| POST | `/api/v1/runs` | Create a stored prediction run |
| GET | `/api/v1/runs` | List prediction runs |
| GET | `/api/v1/runs/{run_id}` | Retrieve a prediction run |
| POST | `/api/v1/inverse` | Validate inverse observations; returns 503 until model adapter integration is agreed |
| GET | `/api/v1/inverse/jobs` | List inverse jobs |
| GET | `/api/v1/inverse/jobs/{job_id}` | Retrieve an inverse job |

Selected-timestamp prediction is supported through the existing `POST /api/v1/predict` batch contract: each coordinate includes its requested `t` value. A dedicated timestamp endpoint is not registered; the frontend currently uses the existing batch endpoint. Inverse submission and job-management routes are registered, but model execution is deliberately unavailable until Shafi's actual adapter contract is supplied.

Refer to `docs/api/prediction-contract.md` for request fields, response structures, units, validation rules, and error responses.

## 8. Real Model and Mock Fallback

AeroTwin distinguishes between real model inference and mock fallback.

| Mode | Description |
|---|---|
| Real | Uses the configured trained model checkpoint |
| Mock | Uses fallback prediction behavior rather than the trained checkpoint |

The response includes `is_mock` so that clients and tests can distinguish the two modes.

For real-model verification, confirm:

- Model state is `ready`.
- Serving mode is `real`.
- `is_mock` is `false`.
- The expected checkpoint is reported.

Mock-mode tests must not be presented as evidence of trained-model accuracy.

## 9. Local Verification Evidence

The following checks were completed during the Week 2 integration review.

### Health verification

The local `/health` endpoint returned a ready model in real inference mode using the configured checkpoint on CPU.

### Single prediction

Request coordinates:

```json
{
  "x": -0.03,
  "y": 0.015,
  "z": 0.01,
  "t": 2.5
}
```

Observed temperature:

```text
994.6711391210556 K
```

### Batch prediction

| x | y | z | t | Temperature (K) |
|---:|---:|---:|---:|---:|
| -0.03 | 0.015 | 0.01 | 2.5 | 994.6711391210556 |
| -0.02 | 0.01 | 0.01 | 5.0 | 897.3217114806175 |

Both observed predictions were returned with `is_mock=false`.

These values are local verification examples, not universal expected outputs for every model version or checkpoint.

## 10. Testing

The backend integration review includes tests for:

- Configuration loading and environment-variable precedence.
- Model lifecycle reliability.
- Real inference API behavior.
- Single and batch prediction.
- Request validation.
- Prediction run storage and retrieval.

Real-model inference tests and mock-fallback tests must be identified separately.

A test passing with mock fallback does not prove that the trained checkpoint loaded or produced a real prediction.

## 11. Current Limitations and Outstanding Work

- The current local serving configuration uses CPU inference.
- The physical benchmark checkpoint must remain available at the configured path.
- Model accuracy and physical validity require separate evaluation against suitable reference data.
- Inverse request validation and job persistence are implemented, but inverse PINN execution remains pending the model-owner interface.
- Full-suite verification should be recorded separately from targeted test results.

## 12. Ownership and Integration

The backend integration work covers model loading, serving, API integration, validation, and inference reliability.

Training ownership remains with the model owner, Shafi. Changes to training procedures or checkpoint generation should be coordinated with the model owner.

Frontend integration should follow the documented prediction API contract.

---

**Document purpose:** Week 2 model-serving and backend integration reference.

**Checkpoint:** `aerotwin_physical_benchmark.pth`

**Serving device:** CPU

**Verified mode:** Real inference           