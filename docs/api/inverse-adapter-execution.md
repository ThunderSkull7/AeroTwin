# Inverse backend adapter execution contract

Status: backend execution boundary implemented; production trainer wiring
blocked on approved collocation source and inverse trainer source availability
on the backend integration ref.

## Adapter contract

The backend accepts an adapter on `app.state.inverse_model_adapter` with:

- `status() -> dict` containing `ready: bool` and optional `reason`
- `estimate(observations, config) -> JSON-compatible dict`

The concrete `InversePINNAdapter` is in
`backend/app/inference/inverse_adapter.py`. It requires an injected trainer
callable and injected geometry-aware collocation sampler. It intentionally
does not supply a default random sampler or import the training module at
backend startup.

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

- authoritative trainer callable/source and dependency set on the backend
  integration ref,
- a validated geometry-aware collocation sampler,
- approved decision on sensor/PDE/BC/IC loss availability and weighting,
- epoch, observation, collocation and execution-time limits,
- a decision on field-network initialization (fresh weights vs approved
  pretrained weights).

The adapter does not fabricate these inputs. The current app factory leaves
`inverse_model_adapter=None` until the integration composition root can
provide both trainer and sampler.

## Tests

- API tests cover unavailable adapter, ready adapter success, persisted
  completed state, and persisted failed state.
- Adapter tests cover readiness, unavailable execution, safe public result
  shaping, non-finite metrics, and conductivity bounds.
- These tests are committed but have not been executed in this environment.
