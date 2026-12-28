# Inverse API production-readiness closure plan

**Branch:** `sairam`  
**Review date:** 28 December 2026  
**Status:** Not production-ready; inverse execution remains disabled by default.

This review distinguishes backend work that can be implemented without scientific or deployment-owner decisions from items that require approved inputs or an executable deployment environment. The production data-route fail-closed guard has since been implemented and a CI test has been added; the CI run is pending. No inverse training job or frozen benchmark has been executed.

## 1. Runtime verification

**Status: BLOCKED — requires execution in the supported Python 3.11 / PyTorch environment.**

The adapter imports `pinn.inverse.train_inverse_pinn` lazily and invokes it with physical-coordinate tensors, a geometry-aware collocation sample, `initial_k_w_mk`, `epochs`, and `coords_are_normalized=False`. Static inspection confirms that the trainer accepts those arguments and returns the result keys consumed by the adapter.

This is interface inspection only. It does not establish that PyTorch imports correctly in the deployment image, the collocation NPZ is present and valid, training converges, API requests complete, or resource use is acceptable. The repository's GitHub Actions workflow is separate evidence and must not be treated as a substitute for a runtime smoke test.

**Closure evidence required:** clean Python 3.11 environment; supported PyTorch install; actual checkpoint and collocation artifact; adapter import; one short training run; API submission and job retrieval; persisted success and failure paths; CPU and (if deployed) CUDA profile.

## 2. Fresh versus pretrained initialization

**Finding:** the current adapter does not pass a model to the trainer. The trainer therefore constructs `InverseAeroTwinPINN()`, whose `AeroTwinModel()` field network starts with fresh random weights. This differs from the forward-serving path, which loads `pinn/models/aerotwin_physical_benchmark.pth` and validates checkpoint metadata and state-dict compatibility.

The inverse formulation describes joint optimization of the neural field and conductivity. The evaluation harness also describes a frozen forward-checkpoint baseline and a separate joint-optimization surrogate. Those are distinct experimental protocols; they do not by themselves approve one production initialization policy for the PyTorch inverse API.

**Status: BLOCKED — model-owner decision required.** Do not silently switch to fresh or pretrained weights. Shafi/model owner must approve one of:
- fresh field initialization and joint field/conductivity optimization;
- warm-start from the validated physical benchmark checkpoint and joint fine-tuning; or
- frozen pretrained field weights with conductivity-only optimization.

The selected policy must identify the checkpoint version, training/fine-tuning scope, reproducibility seed, and benchmark protocol. Until approved, inverse execution must remain disabled in production.

## 3. Boundary and initial-condition data

The scientific specification provides a uniform initial condition of 300 K, a cooled-root Dirichlet condition of 300 K, a primary airfoil Robin condition with h = 1000 W/(m²·K) and a gas-temperature ramp from 300 K to 1200 K, and an adiabatic tip Neumann condition. It also documents a simplified ramped-Dirichlet airfoil surrogate (maximum 1150 K) for early verification.

**Finding:** the current trainer accepts coordinate/temperature arrays for optional BC and IC terms only. It has no normal-vector/flux input for the primary Robin airfoil residual or the adiabatic Neumann tip residual. The adapter currently passes neither BC nor IC arrays.

**Status: PARTIALLY SPECIFIED, NOT IMPLEMENTED.** The IC and root Dirichlet target values are documented, but generating points requires the approved blade geometry and sampling method. The airfoil formulation is not a free choice: the primary Robin condition needs surface normals and a flux residual implementation; the simplified Dirichlet surrogate is a different model assumption. The tip Neumann condition cannot be represented by the current temperature-only BC interface.

Samarth/science owner must approve which airfoil formulation is used for the inverse experiment and provide/approve the boundary sampling artifact, normals, and target-generation method. The model owner must implement the matching residual terms. Do not pass fabricated boundary/initial samples or label temperature-only losses as full BC enforcement.

## 4. Authentication and authorization

**Finding:** no identity provider or owner/tenant authorization is configured. The inverse job list and detail routes return persisted request observations; forward run-history routes also expose persisted data.

**Mitigation implemented:** `ProductionDataAccessGuardMiddleware` now returns HTTP 503 (`AUTHENTICATION_NOT_CONFIGURED`) for `/api/v1/runs` and `/api/v1/inverse` in `prod`/`production` environments. Development and test environments retain their current behavior. This is a fail-closed deployment guard, not authentication, and it does not create user identities or tenant isolation.

**Status: PARTIALLY MITIGATED — deployment identity decision still required.** A shared static API key is not equivalent to per-user authorization and does not provide tenant isolation or an auditable identity. Before enabling these routes in production, select the deployment identity provider and define roles/ownership rules. Enforce authentication and authorization on:
- `POST /api/v1/inverse`
- `GET /api/v1/inverse/jobs`
- `GET /api/v1/inverse/jobs/{job_id}`
- `POST /api/v1/runs`
- `GET /api/v1/runs`
- `GET /api/v1/runs/{run_id}`

Job and run reads must be scoped to the authenticated owner/tenant (with an explicitly authorized administrative role for cross-tenant access). Add audit logging, secret rotation, TLS at the deployment edge, and a retention/deletion policy. Do not claim the service is secured merely by hiding the URL or using CORS.

## 5. Hard timeout, cancellation, and distributed concurrency

**Finding:** current execution uses an ASGI thread-pool call and a process-local non-blocking lock. The lock prevents overlapping fits in one process, but does not coordinate multiple workers or replicas. A request timeout around a thread-pool await would not safely stop the already-running Python/PyTorch operation.

**Status: BLOCKED — requires a worker execution architecture.** Production design should use a durable job queue and isolated worker process/container per execution (or a bounded worker pool), with:
- persisted queued/running/cancel-requested/completed/failed/timed-out states;
- wall-clock deadline enforced by the supervisor, which terminates and replaces an over-time worker;
- cooperative cancellation checks inside training for graceful stop, plus process termination as the hard-stop mechanism;
- global concurrency limits and distributed leases/locks across replicas;
- bounded queue depth, per-tenant quotas, retry policy, and idempotent job transitions;
- worker heartbeat and stale-job recovery.

SQLite and an in-process threading lock are not a multi-replica production queue/lock. Do not simulate a hard timeout with `asyncio.wait_for` around the current thread-pool operation.

## 6. Frozen benchmark evaluation

**Status: BLOCKED — no benchmark was executed in this review.**

The repository contains an inverse evaluation harness and documented frozen-checkpoint/sensor/collocation evaluation protocols. The harness includes multiple methods (frozen forward-checkpoint baseline and a separate surrogate); results from those methods must not be represented as validation of the PyTorch inverse API.

Before release, execute the approved frozen validation set with the actual PyTorch inverse trainer and the selected initialization/BC-IC policy. Record dataset and checkpoint hashes, random seeds, device/software versions, run configuration, recovered conductivity error (absolute and relative), sensor MSE, PDE residual MSE, convergence/stability, elapsed time, and repeated-seed variability. Include clean/noisy sensor cases and cross-setup evaluation where the approved benchmark specifies them. Compare against the reference conductivity of 11.4 W/(m·K), without tuning on the held-out validation set.

A successful run must meet numerical acceptance thresholds approved by the science/model owners. No thresholds are invented in this document.

## Release gate

Inverse execution must remain disabled (`AEROTWIN_INVERSE_ENABLED=false`) until all six items have closure evidence. A successful CI run alone is insufficient. The production guard has a dedicated test in `backend/tests/test_production_guard.py`; its GitHub Actions result must be checked before treating it as verified. The inverse trainer/API has not been runtime-smoke-tested, and no frozen benchmark has been executed.


## 28 December follow-up — supervised worker isolation

Implemented on `sairam`: the concrete real inverse adapter now runs in a
spawned child process, with a parent-enforced configurable wall-clock deadline
(default 300 seconds; 1–3,600 seconds). The parent terminates and escalates to
kill a timed-out worker and persists a failed timeout state. The worker rebuilds
the adapter from the validated collocation bundle path/count/device; injected
lightweight test adapters retain their existing execution path.

This closes the specific limitation that a thread-pool timeout cannot stop a
running PyTorch fit. It does **not** provide a durable queue, background
submission, cross-replica lock, worker heartbeat/recovery, retries, cancellation
or tenant quotas. SQLite and the process-local semaphore are not distributed
coordination. Runtime verification of spawn behavior, hard termination,
PyTorch/CUDA cleanup and end-to-end API behavior remains pending. Inverse
remains disabled by default and the production security/scientific owner gates
listed above remain open.
