# Inverse backend adapter execution contract

Status: backend execution boundary and geometry-aware interior sampler implemented. A compatible PyTorch inverse trainer is now present on `main` but is not yet integrated into `sairam`; scientific approval remains outstanding.

## Adapter contract

The backend accepts an adapter on `app.state.inverse_model_adapter` with:

- `status() -> dict` containing `ready: bool` and optional `reason`
- `estimate(observations, config) -> JSON-compatible dict`

The concrete `InversePINNAdapter` is in
`backend/app/inference/inverse_adapter.py`. Its trainer is loaded through an
explicit opt-in factory (`AEROTWIN_INVERSE_ENABLED=true`) and its collocation
sampler reads `data/collocation/sample_collocation.npz` through
`backend/app/inference/inverse_collocation.py`. The sampler uses only the
mesh-derived physical `X_int` points, validates the bundle schema, blade bounds,
time window, valid-face count and exact source mesh SHA-256, then selects a
reproducible subset (default 1,024 points; configurable 1–4,096). It does not
invent points outside the validated blade volume.

The adapter:
1. Converts validated physical sensor coordinates and Kelvin observations
   to float32 tensors on the configured device.
2. Requests collocation coordinates from the injected sampler. The sampler
   must return physical (x, y, z, t) coordinates in the approved blade
   domain.
3. Calls the injected trainer with `coords_are_normalized=False`, so the
   trainer's own normalization function is applied exactly once.
4. Validates finite scalar output, positive diffusivity, strict conductivity
   bounds, and a non-empty final training-history step.
5. Omits the live PyTorch model and training history from public JSON output.

## API job lifecycle

When a ready adapter is injected, `POST /api/v1/inverse` now:
- validates the request,
- persists a queued job,
- transitions it to running,
- executes the adapter in Starlette's worker thread pool,
- persists completed results, or persists a sanitized failed state,
- returns the persisted job representation.

If no ready adapter exists, the endpoint returns HTTP 503 before creating a
job. Execution failures return HTTP 500 while retaining a failed job record.
The endpoint is currently synchronous from the HTTP caller's perspective;
thread-pool execution prevents blocking the ASGI event loop, but does not
provide a durable background queue, cancellation, or request timeout.

## Deliberately unimplemented scientific dependencies

Production execution must remain disabled until all are supplied:

- owner confirmation and selective integration of the compatible trainer source currently present on `main` (`pinn/inverse.py`),
- scientific approval of the trainer's dimensional loss scaling and weights,
- an approved BC/IC policy and, if required, validated target-temperature data,
- a validated geometry-aware collocation sampler,
- approved decision on sensor/PDE/BC/IC loss availability and weighting,
- epoch, observation, collocation and execution-time limits,
- a decision on field-network initialization (fresh weights vs approved
  pretrained weights).

The adapter does not fabricate BC/IC inputs. The authoritative trainer source from `main` (blob `8b0c810b0a2f2a68a0e403987eca3883cf916318`) has now been integrated unchanged at `pinn/inverse.py` on `sairam`. Its imports resolve to the existing `pinn.model` and `pinn.training.losses` modules, and its callable/result shape statically matches the backend adapter. No trainer implementation logic was edited. This removes the missing-module blocker, but does not resolve scientific approval or establish runtime compatibility. Inverse remains disabled by default; do not enable it until the loss-scaling and BC/IC decisions below are approved and runtime validation is completed. The collocation sampler is implemented against the committed validated NPZ bundle.

## Tests

- API tests cover unavailable adapter, ready adapter success, persisted
  completed state, and persisted failed state.
- Adapter tests cover readiness, unavailable execution, safe public result
  shaping, non-finite metrics, and conductivity bounds.
- These tests are committed but have not been executed in this environment.


## Runtime configuration

Defaults keep inverse execution disabled:

```dotenv
AEROTWIN_INVERSE_ENABLED=false
AEROTWIN_INVERSE_COLLOCATION_PATH=data/collocation/sample_collocation.npz
AEROTWIN_INVERSE_COLLOCATION_COUNT=1024
```

Only set `AEROTWIN_INVERSE_ENABLED=true` after the scientific owner has approved dimensionless loss scaling/weights and BC/IC treatment, and runtime validation has been completed. The trainer source is now present on `sairam`; however, integration readiness is not equivalent to scientific or runtime approval.


## Dimensionless optimization loss (implemented)

The trainer now follows `docs/mathematics/inverse_conductivity_formulation.md` §2.3. Sensor, boundary, and initial temperature MSE terms are divided by `DELTA_T**2`. The physical PDE residual is in K/s, so its MSE is multiplied by `(DT / DELTA_T)**2`, equivalent to squaring the documented dimensionless residual `DT * r / DELTA_T`. The optimizer combines these dimensionless terms using the documented unit weights. Public/history metrics continue to report the raw sensor MSE in K² and PDE residual MSE in K²/s² so metric units are not obscured. No BC/IC targets are fabricated; those terms are omitted unless approved target arrays are supplied.


## Concurrency and deployment security

The adapter permits one active inverse fit per backend process. A concurrent submission is rejected immediately with `INVERSE_BUSY` (HTTP 429), and its persisted job is marked failed; it is not left queued. This is a process-local guard, not a distributed lock, rate limiter, or authentication mechanism. Multiple application workers/replicas can still run one fit each. Before public deployment, protect both submission and job-read routes with the project's authentication/authorization layer, add edge-level rate/body limits, and define sensor-data retention and access policy. The current job routes expose stored request observations to any caller who can reach them, so they must not be exposed publicly without access control.
