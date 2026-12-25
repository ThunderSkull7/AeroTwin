# AeroTwin Inverse Problem API Contract

**Project:** AeroTwin â€” Physics-Informed Neural Networks for 3D Turbine Blade Thermal Digital Twin
**Owner:** Sai Ram (`sairam` branch)
**Status:** Draft â€” Pending team review
**Milestone:** Week 3, Day 15
**Proposed endpoint:** `POST /api/v1/inverse`

---

## 1. Purpose

The inverse-problem API will allow AeroTwin to estimate the effective thermal conductivity of a turbine blade material using observed temperature measurements.

Unlike forward prediction, which estimates temperature from coordinates and time, inverse estimation uses temperature observations to recover an unknown physical parameter.

The inverse problem is based on the 3D transient heat conduction equation:

\[
\frac{\partial T}{\partial t}
=
\alpha \nabla^2 T
\]

where:

\[
\alpha = \frac{k}{\rho c_p}
\]

The inverse workflow estimates thermal conductivity \(k\), while density and specific heat remain fixed.

**Important:** The endpoint is proposed and is not currently registered in the backend application.

## 2. Scientific Parameters

The inverse problem follows the project's standardized material parameters.

| Parameter | API field | Value / constraint | Unit |
|---|---|---|---|
| Thermal conductivity | `thermal_conductivity` | Trainable, 5.0â€“40.0 | W/(mÂ·K) |
| Initial conductivity | `initial_k` | Initial optimization estimate | W/(mÂ·K) |
| Density | `density` | Fixed at 8190.0 | kg/mÂ³ |
| Specific heat | `specific_heat` | Fixed at 435.0 | J/(kgÂ·K) |
| Thermal diffusivity | `thermal_diffusivity` | Derived from k/(Ï Ã— cp) | mÂ²/s |

Reference material: Inconel 718 at approximately 298 K.

Reference conductivity:

\[
k_{\text{reference}} = 11.4\ \text{W/(mÂ·K)}
\]

Reference thermal diffusivity:

\[
\alpha_{\text{reference}} = 3.2 \times 10^{-6}\ \text{m}^2/\text{s}
\]

Density and specific heat remain fixed to avoid the parameter-identifiability problem.

## 3. Sensor Observation Format

Each sensor observation represents a temperature measurement at a spatial coordinate and time.

| Field | Type | Description | Unit |
|---|---|---|---|
| `sensor_id` | String | Sensor identifier; pending confirmation | â€” |
| `x` | Number | X coordinate | m |
| `y` | Number | Y coordinate | m |
| `z` | Number | Z coordinate | m |
| `t` | Number | Observation time | s |
| `sensor_temperature` | Number | Measured temperature | K |

### Coordinate limits

| Field | Minimum | Maximum |
|---|---:|---:|
| `x` | -0.067045 | 0.001 |
| `y` | -0.000997 | 0.038 |
| `z` | 0.0 | 0.020 |
| `t` | 0.0 | 10.0 |

Temperature sanity limits for sensor observations:

\[
200 \leq T_{\text{obs}} \leq 2000\ \text{K}
\]

These limits follow the backend requirements and should be confirmed with the scientific team.

## 4. Proposed API Endpoint

**Method:** POST

**Path:** `/api/v1/inverse`

**Purpose:** Submit sensor observations and inverse configuration for thermal conductivity estimation.

This endpoint is a proposed contract. It must not be treated as available until implemented and registered in `main.py`.

### 4.1 Proposed request

```json
{
  "observations": [
    {
      "sensor_id": "sensor_001",
      "x": -0.03,
      "y": 0.015,
      "z": 0.01,
      "t": 2.5,
      "sensor_temperature": 850.0
    },
    {
      "sensor_id": "sensor_002",
      "x": -0.02,
      "y": 0.01,
      "z": 0.01,
      "t": 5.0,
      "sensor_temperature": 820.0
    }
  ],
  "config": {
    "initial_k": 11.4,
    "epochs": 1000
  }
}
```

The example values are illustrative, not actual sensor measurements.

### 4.2 Request configuration

| Field | Type | Description |
|---|---|---|
| `observations` | Array | Sensor temperature measurements |
| `config` | Object | Inverse optimization configuration |
| `initial_k` | Number | Initial thermal conductivity estimate |
| `epochs` | Integer | Number of optimization epochs |

The accepted epoch range, optimization settings, observation count, and sensor identifier requirements must be confirmed with Shafi and Samarth.

## 5. Proposed Response Contract

The response should identify the inverse job, its execution status, recovered material parameters, and evaluation metrics.

### 5.1 Successful response â€” illustrative

```json
{
  "job_id": "inverse_001",
  "status": "completed",
  "recovered_parameters": {
    "thermal_conductivity": 11.4,
    "thermal_diffusivity": 3.2e-6
  },
  "fixed_parameters": {
    "density": 8190.0,
    "specific_heat": 435.0
  },
  "metrics": {
    "sensor_mse": null,
    "pde_residual_mse": null,
    "bc_error": null,
    "ic_error": null,
    "reference_error": null
  }
}
```

Metric values are placeholders. Actual values must come from the inverse model.

### 5.2 Execution statuses

| Status | Meaning |
|---|---|
| `queued` | Job accepted and waiting |
| `running` | Inverse optimization is executing |
| `completed` | Parameter estimation completed successfully |
| `failed` | Inverse optimization failed |

The actual execution model (synchronous or asynchronous) requires confirmation from Shafi.

## 6. Validation Requirements

The backend should validate:

1. The observations array is present and non-empty.
2. Every observation contains the required fields.
3. Coordinate values are finite numeric values.
4. Time is within the 0â€“10 second window.
5. Sensor temperature is finite and within the configured sanity limits.
6. Initial conductivity is positive and within the approved conductivity range.
7. Epoch count is a valid positive integer within the approved limit.
8. Density and specific heat are fixed server-side rather than accepted as arbitrary trainable parameters.
9. Unknown request fields are rejected unless explicitly supported.

Boolean values, NaN, and infinite values must not be accepted as numeric measurements.

## 7. Error Response Contract

Errors should follow the backend's standard error envelope:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Inverse request validation failed",
    "details": []
  }
}
```

### Expected error conditions

| HTTP status | Error code | Meaning |
|---|---|---|
| 400 | `BAD_REQUEST` | Malformed request |
| 422 | `VALIDATION_ERROR` | Invalid observation or configuration |
| 503 | `MODEL_UNAVAILABLE` | Required inverse model unavailable |
| 500 | `INFERENCE_ERROR` | Inverse optimization failed |
| 500 | `INTERNAL_ERROR` | Unexpected backend error |

Exact error mappings must be aligned with the implemented backend handlers.

## 8. Evaluation Metrics

The inverse workflow should preserve separate evaluation metrics.

| Metric | Description |
|---|---|
| `sensor_mse` | Mean squared error against sensor observations |
| `pde_residual_mse` | Mean squared governing PDE residual |
| `bc_error` | Boundary condition error |
| `ic_error` | Initial condition error |
| `reference_error` | Error against known reference data, when available |

These metrics must remain separate. They must not be combined into one blended error score.

## 9. Backend Integration Architecture

The proposed inverse workflow is:

1. Receive an inverse request.
2. Validate sensor observations and inverse configuration.
3. Create or identify an inverse job.
4. Pass validated observations to Shafi's inverse-model interface.
5. Execute the inverse optimization.
6. Retrieve recovered thermal conductivity.
7. Derive thermal diffusivity using fixed density and specific heat.
8. Return job status, recovered parameters, and evaluation metrics.

The backend must not implement or duplicate the inverse PINN training algorithm. That responsibility belongs to the PINN/model owner.

## 10. Proposed Backend Components

The following are potential additions, subject to agreement with the existing architecture:

| Component | Responsibility |
|---|---|
| `backend/app/api/inverse.py` | Inverse API request handling |
| `backend/app/api/inverse_validation.py` | Sensor and configuration validation |
| Inverse adapter/interface | Calls Shafi's inverse-model implementation |
| Inverse job storage | Tracks job identifiers and execution status |
| `backend/tests/test_inverse_api.py` | Inverse API tests |

No files or routes in this table are claimed to exist yet.

## 11. Outstanding Team Decisions

### Shafi â€” PINN Architecture

- Confirm the inverse-model entry point and function signature.
- Confirm how trainable conductivity \(k\) is represented.
- Confirm optimization configuration and supported epoch limits.
- Confirm returned parameters, metrics, and failure information.
- Confirm whether inverse execution is synchronous or asynchronous.

### Samarth â€” Mathematics and Data

- Confirm the canonical mock sensor dataset and schema.
- Confirm sensor observation temperature units and validity limits.
- Confirm fixed density and specific heat values.
- Confirm conductivity bounds and reference values.
- Confirm how ground-truth values will be supplied for testing.

### Shahab â€” Frontend

- Review the proposed inverse request structure.
- Confirm which recovered parameters and metrics the dashboard needs.
- Confirm how job statuses and failures should be displayed.

## 12. Current Implementation Status

| Item | Status |
|---|---|
| Scientific parameter definitions | Documented |
| Conductivity bounds | Documented |
| Sensor request structure | Proposed |
| Inverse response structure | Proposed |
| Validation requirements | Proposed |
| Error contract | Proposed |
| Shafi interface confirmation | Pending |
| Sensor dataset confirmation | Pending |
| Backend inverse endpoint | Not implemented |
| Inverse API tests | Not implemented |

## 13. Day 15 Deliverable

The Day 15 deliverable is a reviewed inverse-problem API contract that defines:

- Sensor observation format.
- Trainable and fixed physical parameters.
- Request and response structures.
- Validation and error handling.
- Integration requirements for the inverse PINN.

**Commit message:**

`docs(api): define inverse problem and parameter exchange contract`

---

**Document owner:** Sai Ram
**Branch:** `sairam` (team workflow target)
**Current document status:** Draft â€” Pending team review
