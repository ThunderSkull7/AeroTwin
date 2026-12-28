# AeroTwin Backend — Day 27–28 Static Readiness and Handoff

Date: 2026-12-28
Owner: Sai Ram
Branch: `sairam`

## Scope and verification policy

This review was performed through repository source inspection. Per the owner's instruction, automated tests were not run. The local backend was not started in this review session, and no live HTTP, browser, model-checkpoint, database, memory, or latency checks are claimed.

Frontend source and Shafi's training implementation were not modified.

## Backend review completed

- Inspected application composition, route registration, configuration parsing, model-manager lifecycle, prediction route, SQLite initialization, inverse API validation, inverse job repository, inverse adapter, collocation sampler, CI workflow, environment example, setup guide, and API contracts.
- Confirmed a compatible `pinn/inverse.py` trainer is present on `main` (and was previously observed on `shahab`) but is not present on `sairam`. Static signature/result inspection shows compatibility with the current adapter boundary; scientific loss scaling and BC/IC policy remain unresolved. The backend therefore keeps inverse execution opt-in and returns MODEL_UNAVAILABLE when the adapter cannot be built.
- Confirmed the inverse trainer currently returns conductivity and diffusivity separately, with diffusivity computed from the same fixed density and heat-capacity constants. The adapter now verifies their numerical consistency before persisting a public result.
- Added inverse request guardrails: at most 10,000 sensor observations and 5,000 epochs.
- Updated inverse API documentation to reflect strict-interior conductivity initialization (5.0, 40.0), the epoch and observation caps, and the actual execution-failure code.
- Updated backend setup documentation to explain inverse resource limits and why public exposure still requires a bounded queue, timeout, authentication, and rate limiting.
- Added safe inverse defaults to `.env.example`; inverse execution remains disabled by default.
- Added metadata JSON object validation to the collocation bundle loader.

## Forward prediction evidence available

The owner previously ran local CPU profiling on the checkpoint-equipped Windows laptop. The recorded in-process ASGI median latencies were approximately 1.07 ms (1 point), 1.18 ms (32), 4.53 ms (256), 16.15 ms (1,000), 88.93 ms (5,000), and 310.12 ms (20,000). These include in-process ASGI harness overhead and exclude network, socket, proxy, and browser latency. They are not production end-to-end measurements.

No new profiling was run during this review.

## Additional static integration findings

- Added an ASGI request-body guard with an 8 MiB default, configurable from 1 KiB to 32 MiB. It buffers only up to the configured cap before routing, rejects oversized declared or streamed bodies with HTTP 413 / `REQUEST_BODY_TOO_LARGE`, and keeps the Starlette application object/state intact. `.env.example` and backend setup documentation now describe the setting. Automated/runtime verification was intentionally not performed.

- Repaired the environment-variable table in `docs/backend-setup.md`; the inverse guardrail note is now outside the table, and the database/frontend variables render as table rows.
- Reviewed both prediction and inverse request handlers. Each reads the request body before JSON parsing and validation; the ASGI `RequestBodyLimitMiddleware` now caps the body before either route is invoked. The middleware applies to HTTP requests and checks both a declared Content-Length and the actual streamed byte count. The application-level cap complements, but does not replace, reverse-proxy/server limits. Runtime behaviour remains unverified because automated tests and local startup were not run.
- Rechecked SQLite initialization and inverse job lifecycle transitions. The repository initializes schema during app composition, persists a queued-to-running-to-terminal lifecycle, and rejects invalid transitions. This is process-local synchronous execution with persistence, not a durable worker queue.

## Known blockers and limitations

1. **Inverse trainer scientific/runtime readiness:** `pinn/inverse.py` has been integrated unchanged from `main` onto `sairam` in commit `e81e148`. The source is statically compatible with the adapter, but loss scaling, BC/IC policy, runtime import, and training behaviour remain unverified. The feature remains disabled.
2. **Scientific loss contract:** the trainer combines sensor MSE in K² with PDE residual MSE in (K/s)² using unit weights. The scientific owner must approve a dimensionally justified normalization/weighting strategy.
3. **Boundary and initial conditions:** the trainer supports optional BC/IC tensors, but the backend adapter currently supplies only sensor and PDE collocation points. No BC/IC data contract is invented here.
4. **Model initialization:** the trainer creates a fresh field model unless a model is injected. The backend does not silently substitute the forward checkpoint or alter training ownership.
5. **Long-running execution:** inverse training is currently awaited by the request, offloaded to a worker thread, and persisted as a job lifecycle. It is not a durable background queue and has no cancellation or explicit training timeout.
6. **Operational security:** before public deployment, add authentication/authorization, rate limiting, deployment-specific CORS origins, bounded job scheduling, and retention/cleanup policy for persisted job requests and results. The application-level request-body cap is now present; deployment-level limits still need configuration.
7. **Clean-machine/demo verification:** not performed in this review. Model checkpoint availability, clean installation, startup, health, prediction, selected-time flow, SQLite writes, and frontend integration must be verified on the actual demo machine.
8. **Automated tests:** not run by explicit owner instruction. No test pass or CI pass is claimed.

## Branch state at handoff refresh

- `sairam` head before the current integration-audit documentation commits: `29d455708187904527bef560bfff7f4f46deaff4`.
- `main` currently points to `fee532e1c2bb669d99822c0db69ea52dc92d9666`.
- The current GitHub comparison before this audit's documentation commits reported `sairam` as diverged: 108 commits ahead and 16 behind `main`. The merge base is `11112d3181f07e53b66e195b32eea128c4157568`.
- A selective static audit of the 16 commits behind `main` is recorded in `docs/reviews/week4/backend-main-integration-audit-2026-12-28.md`. It identifies the inverse trainer on `main`, but also substantial frontend changes and unresolved scientific gates.
- No merge, rebase, force update, or PR was performed. `main` remains untouched.

## Release posture

- Forward backend implementation and API contracts are present.
- Local sequential CPU prediction profiling evidence exists, with the measurement limitations above.
- Inverse API foundation exists, but production inverse execution is blocked until the authoritative trainer is integrated and scientific decisions are approved.
- The backend is **not certified production-ready** by this static review.
- No merge, release tag, or pull request was created.
- `main` was not modified.

## Recommended handoff sequence

1. Model owner reviews the unchanged `pinn/inverse.py` integration and confirms it remains the authoritative trainer revision.
2. Scientific owner approves PDE residual scaling and whether BC/IC observations are mandatory.
3. Backend owner completes runtime adapter validation after scientific approval; trainer source remains unchanged.
4. Add bounded asynchronous job execution, timeout/cancellation, authentication, rate limiting, deployment-level request limits, and data retention controls before exposing inverse execution beyond a trusted local demo.
5. Run clean-machine startup and approved integration checks when permitted; capture logs, health/model status, representative predictions, selected timestamps, and SQLite persistence.
6. Review branch divergence with the team before any merge. Do not force-update or merge `main` as part of this handoff.

## Recent backend hardening commits

- `64e8537d72bc01b176f7023b84a0fe3885a52ba1` — validate collocation metadata JSON object.
- `5567b04aa220dca7d21a48258ca66b2c0f34aa12` — bound inverse observation and epoch counts.
- `bdad96503abf4ecb4de227549311ca15f6176493` — verify conductivity/diffusivity consistency.
- `860d4837a9bf34cea4a0b5f20317c207311df3bc` — align inverse API contract with validation.
- `73ae31dcfb864533bdca34dbe840b14bb2151570` — document inverse resource guardrails.
- `830827a2668d22f06423125cc086a9d48f96bf38` — expose safe inverse defaults in environment example.
- `5b92ed77c88adbd5a3e24bb7374ca7142d648455` — repair backend setup environment-variable table formatting.
- `89c78c033b3deefad514263e414d6623dc30f329` — expose request-body limit in the environment example.
- `9179646e45cd28c9dcac863e0d8a4925df40d9fc` — document the HTTP request-body limit.
- `7d78820c3624c2f8c2ff5ffffec6f58370830007` — record the ASGI request-size guard and verification limitation.

Final automated verification status: **not run** (owner instruction).


## Latest inverse hardening update

- The inverse trainer's optimization losses now follow the dimensionless residual scaling explicitly defined in `docs/mathematics/inverse_conductivity_formulation.md` §2.3. Raw physical-unit MSE metrics remain separately reported.
- The adapter now rejects overlapping fits immediately; the API returns HTTP 429 `INVERSE_BUSY` and persists the rejected attempt as failed instead of allowing an unbounded per-process wait queue.
- These are source changes only. Tests and runtime execution were not performed. The feature remains disabled by default. The concurrency guard is process-local and does not replace authentication, distributed rate limiting, timeout/cancellation, or deployment policy.
