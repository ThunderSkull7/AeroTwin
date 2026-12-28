# AeroTwin Inverse Problem API Contract

**Owner:** Sai Ram (sairam branch)  
**Status:** Backend API and trainer source integrated; runtime/scientific readiness pending  
**Scope:** Estimate effective thermal conductivity from observed turbine-blade temperatures.

## 1. Scientific model

The inverse workflow estimates thermal conductivity k from sensor observations using the transient heat-conduction equation:

\[
\frac{\partial T}{\partial t}=\alpha\nabla^2T,
\qquad
\alpha=\frac{k}{\rho c_p}
\]

The backend uses the project constants:

| Parameter | Value | Unit |
|---|---:|---|
| Conductivity bounds | 5.0–40.0 | W/(m·K) |
| Reference conductivity | 11.4 | W/(m·K) |
| Density (fixed) | 8190.0 | kg/m³ |
| Specific heat (fixed) | 435.0 | J/(kg·K) |
| Reference diffusivity | 3.1998652688 × 10⁻⁶ | m²/s |

Density and specific heat are server-side constants. They are not accepted as request parameters.

## 2. Implemented request contract

**Method:** POST  
**Path:** /api/v1/inverse

The request must contain exactly two top-level fields: observations and config.

\`\`\`json
{
  "observations": [
    {
      "sensor_id": "sensor_001",
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 2.5,
      "sensor_temperature": 850.0
    }
  ],
  "config": {
    "initial_k": 20.0,
    "epochs": 1000
  }
}
\`\`\`

Each observation requires exactly these fields:

| Field | Type | Constraint |
|---|---|---|
| sensor_id | string | Matches ^sensor_[0-9]{3}$ |
| x | number | -0.067045 to 0.001 m |
| y | number | -0.000997 to 0.038 m |
| z | number | 0 to 0.020 m |
| t | number | 0 to 10 s |
| sensor_temperature | number | 200 to 2000 K |

Configuration fields:

The request is limited to 10,000 observations and 5,000 training epochs to bound synchronous API resource use.

| Field | Type | Constraint |
|---|---|---|
| initial_k | number | Strictly greater than 5.0 and strictly less than 40.0 W/(m·K) |
| epochs | integer | 1–5,000 inclusive |

Unknown fields are rejected. Booleans are not accepted as numbers; non-finite numeric values are rejected. The accepted ranges and sensor identifier pattern match data/schemas/mock_sensor_schema.json.

## 3. Implemented routes

| Method and path | Behavior |
|---|---|
| POST /api/v1/inverse | Parses and validates the request. Returns 503 MODEL_UNAVAILABLE when inverse execution is disabled or the trainer/collocation adapter is unavailable. It does not create a job that cannot be executed. |
| GET /api/v1/inverse/jobs | Lists persisted inverse jobs. Optional limit defaults to 50 and must be 1–100. |
| GET /api/v1/inverse/jobs/{job_id} | Retrieves one persisted job; returns 404 when absent. |

The job repository supports queued, running, completed, and failed states with guarded transitions and terminal result/error payloads. The application shares one database instance across its repositories. Tests can inject a temporary database through create_app(database=...).

## 4. Response and error envelopes

Successful job retrieval/listing uses a status: "success" envelope. Job records contain job_id, status, request, result, error, created_at, and updated_at.

Errors use:

\`\`\`json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "details": []
  }
}
\`\`\`

| HTTP status | Code | Meaning |
|---:|---|---|
| 400 | BAD_REQUEST | Malformed JSON or invalid list limit |
| 404 | NOT_FOUND | Requested job does not exist |
| 422 | VALIDATION_ERROR | Request violates the inverse payload schema |
| 429 | INVERSE_BUSY | Another inverse training operation is already running; retry later |
| 429 | INVERSE_BUSY | Another inverse fit is active in this backend process; retry later |
| 503 | MODEL_UNAVAILABLE | Inverse model execution is not available or the feature is disabled |
| 500 | INVERSE_EXECUTION_FAILED | Inverse training or result validation failed |

## 5. Model integration boundary

The backend owns HTTP handling, validation, job persistence, and result serialization. The inverse PINN optimization implementation remains model-owned. The trainer now uses the dimensionless loss scaling specified in `docs/mathematics/inverse_conductivity_formulation.md` §2.3: temperature MSE divided by `DELTA_T²`, and physical PDE residual MSE multiplied by `(DT / DELTA_T)²`. Reported raw metrics retain physical units.

The adapter and authoritative trainer source are now connected on `sairam`. Before execution can be enabled in a deployment, the integration must establish:

- Actual import path and callable/interface.
- Input representation expected by the model.
- Sync or async execution behavior and lifecycle.
- Returned conductivity, derived/returned diffusivity, metrics, and failure format.
- Runtime verification on the supported Python/PyTorch environment, including checkpoint/model initialization policy.
- Approved BC/IC target data if those loss terms are required.
- Resource controls and deployment security before public exposure.

With `AEROTWIN_INVERSE_ENABLED=false` (the default), valid submissions return 503 and no job is created. When explicitly enabled, the adapter still fails closed if PyTorch or the validated collocation bundle is unavailable. The endpoint is not production-ready until runtime and scientific validation are complete.

## 6. Metrics

The result contract should preserve separate model-produced metrics:

- sensor_mse
- pde_residual_mse
- bc_error
- ic_error
- reference_error (only when ground truth is available)

The backend must not invent metric values or combine them into a single score. Optimization terms follow the dimensionless scaling in `docs/mathematics/inverse_conductivity_formulation.md` §2.3; raw metrics retain physical units. Thermal diffusivity is derived as k / (8190.0 * 435.0) unless the model returns a validated value consistent with that calculation.

## 7. Ownership and next integration work

- Backend (Sai Ram): validation, routes, persistence, adapter orchestration, error mapping, and API tests.
- Inverse PINN (Shafi): training/optimization implementation and model-specific output contract.
- Scientific data (Samarth): canonical dataset and physical parameter confirmation.
- Frontend (Shahab): dashboard integration after the response contract is finalized.

The API foundation and route tests are present on the sairam branch. The trainer source is integrated unchanged from `main` and its optimization scaling follows the project formulation. The API request still waits synchronously for the result, but real trainer execution is isolated in a spawned child process with a configurable hard wall-clock timeout and forced termination on expiry. A process-local semaphore rejects overlapping fits with HTTP 429. This is not a durable background queue: there is no cross-replica lock, persistent queue dispatch, cancellation API, lease/heartbeat, or stale-job recovery. The endpoint remains disabled by default. Engineering defaults and validation assumptions are recorded in `docs/reviews/week4/engineering-defaults-and-validation-plan-2026-12-28.md`.
