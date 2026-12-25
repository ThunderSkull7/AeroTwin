# AeroTwin Prediction API Contract

## 1. Purpose

This document defines the request and response contract for AeroTwin's backend prediction API.

It covers:

- Single-point prediction.
- Batch prediction.
- Input fields and units.
- Validation rules.
- Success and error responses.
- Real-model and mock-mode identification.

## 2. Implemented Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend and model health |
| POST | `/api/v1/predict` | Single or batch temperature prediction |
| POST | `/api/v1/runs` | Create a stored prediction run |
| GET | `/api/v1/runs` | List prediction runs |
| GET | `/api/v1/runs/{run_id}` | Retrieve a prediction run |
| POST | `/api/v1/inverse` | Validate inverse sensor observations; execution remains unavailable until Shafi's adapter contract is connected |
| GET | `/api/v1/inverse/jobs` | List persisted inverse jobs |
| GET | `/api/v1/inverse/jobs/{job_id}` | Retrieve an inverse job |

This document focuses on `/api/v1/predict`.

## 3. Input Contract

The prediction model accepts four input values.

| Field | Description | Unit |
|---|---|---|
| `x` | X coordinate | m |
| `y` | Y coordinate | m |
| `z` | Z coordinate | m |
| `t` | Time | s |

### 3.1 Accepted coordinate bounds

The API validation layer enforces these coordinate limits when `enforce_domain_bounds` is enabled.

| Field | Minimum | Maximum |
|---|---:|---:|
| `x` | -0.0670455 | 0.001 |
| `y` | -0.0009973 | 0.038 |
| `z` | 0 | 0.020 |
| `t` | 0 | 10 |

All values must be finite numeric values. Boolean values are not accepted as numeric inputs.

The API validation bounds are defined by the backend validation layer. The physical benchmark adapter has its own input-domain limits, so the two should not be assumed to be identical.

### 3.2 Single prediction request

**Endpoint:** `POST /api/v1/predict`

Example:

```json
{
  "x": -0.03,
  "y": 0.015,
  "z": 0.01,
  "t": 2.5
}
```

### 3.3 Batch prediction request

The API also accepts a `coordinates` array.

```json
{
  "coordinates": [
    {
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 2.5
    },
    {
      "x": -0.02,
      "y": 0.01,
      "z": 0.01,
      "t": 5.0
    }
  ]
}
```

The maximum accepted batch size is 20,000 coordinate records.

### 3.4 Selected-timestamp playback

There is no separate timestamp route in the current API. The selected-time workflow uses the same batch endpoint and includes the selected scalar time as `t` in every coordinate record. This is the request shape used by the current frontend adapter:

```json
{
  "coordinates": [
    {"x": -0.03, "y": 0.015, "z": 0.01, "t": 5.0},
    {"x": -0.02, "y": 0.01, "z": 0.01, "t": 5.0}
  ],
  "options": {"allow_mock": false}
}
```

The backend validates every `t` in the inclusive 0–10 second window and preserves coordinate order in the response. A dedicated `/api/v1/predict/timestamp` endpoint or mesh-cache protocol remains a separate design decision; it is not silently introduced as a breaking API change.

The single-coordinate fields and `coordinates` array must not be supplied together.

### 3.4 Optional request options

The API supports an optional `options` object.

| Option | Type | Default | Purpose |
|---|---|---|---|
| `allow_mock` | Boolean | `true` | Allows mock fallback when supported by the serving configuration |
| `enforce_domain_bounds` | Boolean | `true` | Enables coordinate-domain validation |

Example:

```json
{
  "x": -0.03,
  "y": 0.015,
  "z": 0.01,
  "t": 2.5,
  "options": {
    "allow_mock": false,
    "enforce_domain_bounds": true
  }
}
```

Unknown fields and invalid option types are rejected.

## 4. Successful Response

A successful prediction returns:

- `status`: request result.
- `mode`: prediction mode, such as `single` or `batch`.
- `count`: number of predictions.
- `is_mock`: indicates whether mock fallback was used.
- `predictions`: prediction records.
- `model`: model-serving metadata.

### 4.1 Single prediction response

Example based on local real-model verification:

```json
{
  "status": "success",
  "mode": "single",
  "count": 1,
  "is_mock": false,
  "predictions": [
    {
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 2.5,
      "temperature_k": 994.6711391210556
    }
  ],
  "model": {
    "state": "ready",
    "mode": "real",
    "checkpoint": "aerotwin_physical_benchmark.pth",
    "device": "cpu",
    "version": "physical-benchmark-v2"
  }
}
```

### 4.2 Batch prediction response

Example based on local real-model verification:

```json
{
  "status": "success",
  "mode": "batch",
  "count": 2,
  "is_mock": false,
  "predictions": [
    {
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 2.5,
      "temperature_k": 994.6711391210556
    },
    {
      "x": -0.02,
      "y": 0.01,
      "z": 0.01,
      "t": 5.0,
      "temperature_k": 897.3217114806175
    }
  ],
  "model": {
    "state": "ready",
    "mode": "real",
    "checkpoint": "aerotwin_physical_benchmark.pth",
    "device": "cpu",
    "version": "physical-benchmark-v2"
  }
}
```

The values above are observed local verification results. They are examples, not guaranteed outputs for other checkpoints or model versions.

## 5. Temperature Output

The prediction field is:

`temperature_k`

The unit is Kelvin (K).

The physical benchmark adapter converts normalized model output into temperature using:

`temperature_k = 800 + 500 × normalized_temperature`

The physical benchmark output range is 300–1300 K.

## 6. Error Responses

Errors use a consistent JSON structure:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed",
    "details": {}
  }
}
```

### 6.1 Error status codes

| HTTP status | Error code | Meaning |
|---|---|---|
| 400 | `BAD_REQUEST` | Invalid request structure |
| 422 | `VALIDATION_ERROR` | Invalid input values or failed validation |
| 503 | `MODEL_UNAVAILABLE` | Model is unavailable for inference |
| 500 | `INFERENCE_ERROR` | Prediction execution failed |
| 500 | `INTERNAL_ERROR` | Unexpected internal server error |

The exact `message` and `details` depend on the error condition.

### 6.2 Validation conditions

The API rejects requests containing:

- Missing required coordinate values.
- Non-numeric coordinate values.
- Boolean coordinate values.
- NaN or infinite values.
- Coordinates outside the enforced domain bounds.
- Invalid time values.
- Both single-point fields and a `coordinates` array.
- Empty or oversized batches.
- Unsupported extra request fields.
- Invalid option values.

## 7. Real Model and Mock Fallback

Clients must use `is_mock` to distinguish real inference from mock fallback.

| Field | Real inference | Mock fallback |
|---|---|---|
| `is_mock` | `false` | `true` |
| `mode` | `real` | `mock` |
| Model source | Configured trained checkpoint | Fallback implementation |

Real-model verification must confirm that the model is ready, the reported mode is real, and `is_mock` is false.

Mock fallback tests must be reported separately from trained-model inference tests.

## 8. Local Integration Verification

The following checks were completed during the Week 2 backend integration review:

| Check | Observed result |
|---|---|
| Health endpoint | `ok` |
| Model state | `ready` |
| Serving mode | `real` |
| Checkpoint | `aerotwin_physical_benchmark.pth` |
| Device | `cpu` |
| Single prediction | Successful |
| Batch prediction | Successful |
| Mock indicator | `false` |

The local single prediction returned `994.6711391210556 K`.

The two-record batch returned `994.6711391210556 K` and `897.3217114806175 K`.

## 9. Integration Notes and Outstanding Work

- Frontend clients should use the request and response structures documented here.
- Prediction temperature must be displayed with Kelvin units.
- Clients should handle non-success HTTP responses using the documented error envelope.
- Clients should inspect `is_mock` before treating a result as trained-model output.
- Batch requests must respect the 20,000-record limit.
- The backend registers health, forward prediction, simulation-run management, and inverse-job routes.
- Selected-time playback is supported through `POST /api/v1/predict` by supplying `t` per coordinate; no dedicated timestamp route is registered.
- Inverse submission and job retrieval/listing routes are registered, but inverse model execution is pending the model-owner adapter contract.
- Model accuracy and physical validity require separate evaluation against suitable reference data.
- Full-suite test results must be recorded separately from targeted integration test results.

## 10. Ownership

Backend integration, API validation, prediction serving, and documentation are part of the backend integration work.

Training ownership remains with the model owner, Shafi. Training changes and checkpoint-generation changes should be coordinated with the model owner.

Frontend integration should follow this API contract.

---

**Document:** AeroTwin Prediction API Contract

**API endpoint:** `/api/v1/predict`

**Output unit:** Kelvin (K)

**Verified serving mode:** Real inference

**Verified device:** CPU