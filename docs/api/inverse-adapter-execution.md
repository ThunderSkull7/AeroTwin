# Inverse backend adapter execution contract

Status: supervised child-process execution and geometry-aware interior sampler implemented on `sairam`; scientific and deployment approval remain outstanding.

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
- transitions the job to running,
- executes the concrete `InversePINNAdapter` in a supervised, spawn-based
  child process (the process is reconstructed from the collocation path,
  count, device, observations and validated config),
- enforces `AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS` (default 300; allowed
  range 1–3,600 seconds) in the parent process, terminating and then killing
  a worker that exceeds its deadline,
- persists completed results or a sanitized failed/timed-out state,
- returns the persisted job representation.

The real PyTorch adapter is isolated from the ASGI process; injected lightweight
adapters used by tests/development retain the thread-pool execution path. The
HTTP request still waits for the fit to finish. This is **not** a durable
background queue: a server restart can interrupt work, SQLite does not provide
distributed leases, and the one-worker semaphore is process-local. A deployment
with multiple API replicas can still run one worker per replica. No retry,
heartbeat, stale-job recovery, user cancellation, tenant quota or cross-replica
concurrency control is provided.

## Deliberately unimplemented scientific dependencies

Production execution must remain disabled until all are supplied:

- model-owner confirmation that the already-integrated, unchanged `pinn/inverse.py` revision is the approved trainer for this experiment,
- scientific approval of the trainer's dimensional loss scaling and weights,
- an approved BC/IC policy and, if required, validated target-temperature data,
- a validated geometry-aware collocation sampler,
- approved decision on sensor/PDE/BC/IC loss availability and weighting,
- epoch, observation, collocation and execution-time limits,
- a decision on field-network initialization (fresh weights vs approved
  pretrained weights).

The adapter does not fabricate BC/IC inputs. The authoritative trainer source from `main` (blob `8b0c810b0a2f2a68a0e403987eca3883cf916318`) has been integrated unchanged at `pinn/inverse.py` on `sairam` (integration commit `e81e148`). Its imports resolve to the existing `pinn.model` and `pinn.training.losses` modules, and its callable/result shape statically matches the backend adapter. No trainer implementation logic was edited. This removes the missing-module blocker, but does not resolve scientific approval or establish runtime compatibility. Inverse remains disabled by default; do not enable it until the loss-scaling and BC/IC decisions below are approved and runtime validation is completed. The collocation sampler is implemented against the committed validated NPZ bundle.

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


## Supervised worker execution (implemented; runtime verification pending)

The concrete `InversePINNAdapter` now executes in a separate process created
with Python's `spawn` context. The child reconstructs the validated collocation
sampler and trainer adapter rather than attempting to pickle live PyTorch
objects from the API process. The parent waits on a one-way pipe and enforces a
wall-clock deadline. On timeout it terminates the child, escalates to
`kill()` if needed, joins the process and records
`INVERSE_EXECUTION_TIMEOUT` (HTTP 504). A process-local semaphore bounds
concurrent child workers to one per API process.

This provides hard process termination for a stuck fit, but does not make job
submission asynchronous or durable. Production still requires an externally
managed queue/broker and shared durable database with leases, heartbeats,
recovery, quotas, retries and cancellation semantics. The default inverse
feature flag remains false. The worker path must be exercised in the supported
Windows/Linux + Python/PyTorch deployment environments before activation.
