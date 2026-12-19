# AeroTwin Forward Prediction API Contract

**Owner:** Sai Ram (`sairam` branch)
**Review date:** 19 December 2026
**Status:** Implementation reviewed; team sign-off pending
**API version:** v1

---

## 1. Scope and Implemented Endpoints

The backend provides forward temperature predictions for ordered
coordinates `(x, y, z, t)` and simulation-run history.

| Method | Endpoint | Purpose | Status |
|---|---|---|---|
| GET | `/health` | Service and model readiness | Implemented |
| POST | `/api/v1/predict` | Single-point or batch prediction | Implemented |
| POST | `/api/v1/runs` | Save simulation-run metadata and data | Implemented |
| GET | `/api/v1/runs` | List recent saved runs | Implemented |
| GET | `/api/v1/runs/{run_id}` | Retrieve one saved run | Implemented |

Selected-timestamp prediction and inverse conductivity endpoints are
not currently registered in the backend application.

---

## 2. Scientific Conventions and Units

The prediction input order is:

`[x, y, z, t]`

| Field | Meaning | Unit |
|---|---|---|
| `x` | Spatial coordinate along X | metres (m) |
| `y` | Spatial coordinate along Y | metres (m) |
| `z` | Spatial coordinate along Z | metres (m) |
| `t` | Simulation time | seconds (s) |
| `temperature_k` | Predicted absolute temperature | Kelvin (K) |

The simulation time window is `[0.0, 10.0]` seconds.

The API validator currently enforces these spatial bounds when
`options.enforce_domain_bounds` is true:

| Axis | Minimum | Maximum |
|---|---:|---:|
| x | -0.0670455 m | 0.001000 m |
| y | -0.0009973 m | 0.038000 m |
| z | 0.000000 m | 0.020000 m |

The physical benchmark adapter has its own checkpoint coordinate
bounds. The small minimum-bound difference between the API validator
and adapter is recorded as an outstanding integration issue.

The inference manager checks that predictions are finite and within
the broad sanity range `[200, 2000] K`. The physical benchmark adapter
also enforces its model output range `[300, 1300] K`.

---

## 3. Prediction Request

`POST /api/v1/predict` accepts a JSON object in one of two formats.

### 3.1 Single-point request

```json
{
  "x": -0.03,
  "y": 0.015,
  "z": 0.01,
  "t": 2.5
}
### 3.2 Batch request

A batch request sends multiple coordinate points in a single API call.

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