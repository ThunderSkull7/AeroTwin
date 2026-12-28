# AeroTwin backend execution defaults and validation plan

**Branch:** `sairam`  
**Date:** 2026-12-28  
**Status:** Engineering defaults selected; runtime and production validation remain open.

This document records reversible engineering defaults so backend work can proceed without waiting for model-owner or science-owner approval. It does not claim experimental validation or production readiness.

## 1. Inverse model initialization

- Preserve the current `train_inverse_pinn` behavior: construct a fresh `AeroTwinModel` unless a compatible pretrained state is explicitly wired and verified.
- Do not silently fall back from a requested checkpoint to random initialization.
- Record initialization mode, checkpoint path/hash (when used), seed, device, epoch count, and optimizer settings in every benchmark result.
- Keep the existing trainer source unchanged; backend orchestration owns configuration and execution.

Rationale: the existing inverse trainer accepts an optional model and otherwise creates a fresh `AeroTwinModel`. The forward checkpoint is not automatically interchangeable with a validated inverse checkpoint. This avoids pretending pretrained inverse weights exist.

## 2. Boundary and initial conditions

- Do not synthesize BC/IC temperature targets.
- The current API supplies sensor observations and interior collocation points only; BC/IC losses remain absent unless corresponding measured or analytically specified targets are provided by an explicit dataset contract.
- Report `bc_error` and `ic_error` as null when those terms are not supplied.
- Keep the current geometry and coordinate bounds from the committed schema and collocation bundle.

This is a conservative execution default, not a claim that the physical boundary conditions are fully characterized.

## 3. Conductivity benchmark

Use the repository's existing frozen reference value of **11.4 W/(m·K)** and fixed material constants (density 8190 kg/m³, specific heat 435 J/(kg·K)).

Benchmark levels must be reported separately:

1. **Synthetic/reproducible benchmark:** generated observations with known conductivity and deterministic seed. This verifies recovery mechanics and reproducibility only.
2. **Repository dataset benchmark:** run the committed sensor datasets and report the exact dataset path/hash, noise level, and results.
3. **Experimental validation:** only claim this when measurements are traceable to a real experiment and provenance is recorded.

Report absolute error, relative error, sensor MSE, PDE residual MSE, convergence history, runtime, initialization mode, and seed. Never describe a synthetic or surrogate result as experimental validation.

## 4. Runtime and process controls

- Keep inverse execution disabled by default.
- Run enabled inverse fits only through the spawned worker with the configured hard timeout.
- Keep one inverse fit per backend process until distributed admission control exists.
- Verify worker startup, successful completion, failure propagation, timeout termination, and cleanup on both Linux and Windows.
- Do not report CUDA support as verified until an actual CUDA runtime test has passed.

## 5. Production security defaults

- Keep the production data-route guard enabled until JWT verification and tenant-scoped persistence are implemented and tested.
- Target OIDC JWT verification with signature, issuer, audience, expiry, and not-before validation.
- Require a stable tenant claim from the verified token. Never accept tenant identity solely from request JSON or query parameters.
- Scope every run and inverse-job create/read/list operation by authenticated tenant.
- Use environment-provided issuer, audience, JWKS URL, and tenant-claim name. Do not commit secrets.
- If required identity configuration is absent or invalid, fail closed.

## 6. Durable job architecture

Target PostgreSQL as the authoritative job store and Redis as the broker. The implementation must include atomic job claims, leases, heartbeats, stale-job recovery, idempotent transitions, bounded queue depth, retry/backoff, cancellation, tenant quotas, and tenant-scoped reads. Keep the current SQLite synchronous path for development until the new path has integration tests against real PostgreSQL and Redis.

## 7. Release checklist

- [ ] Current Windows and Ubuntu backend CI runs complete successfully.
- [ ] Add automated inverse-worker smoke coverage using a deterministic test trainer.
- [ ] Run the actual PyTorch inverse trainer against committed sensor/collocation data.
- [ ] Run a deterministic synthetic recovery benchmark and publish machine-readable metrics.
- [ ] Verify timeout, worker termination, and resource cleanup on Linux and Windows.
- [ ] Implement and test OIDC/JWT authentication and tenant isolation.
- [ ] Implement PostgreSQL repository and Redis-backed durable workers.
- [ ] Run integration tests against real PostgreSQL and Redis services.
- [ ] Verify a clean deployment from documented environment configuration.
- [ ] Keep inverse execution disabled in production until all runtime and security checks pass.

## 8. Explicit limitations

No external identity-provider credentials, real experimental sensor provenance, or deployment secrets are assumed to exist. Engineering implementation can proceed with configurable interfaces and synthetic fixtures; final production connectivity and experimental claims require those actual inputs.
