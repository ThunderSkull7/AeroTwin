# AeroTwin Backend — Day 21 Status and Evidence

**Date:** 25 December 2026  
**Owner:** Sai Ram  
**Branch:** `sairam`  
**Scope reviewed:** Backend plan Days 1–21  
**Status:** Backend foundation and forward-serving work are present; inverse execution and full end-to-end verification remain blocked or unverified as detailed below.

## Executive summary

The repository contains the Starlette/Uvicorn backend, configuration and health endpoint, forward PINN serving abstraction, mock adapter, physical benchmark adapter, coordinate/batch validation, SQLite simulation-run persistence, inverse request validation and job persistence, and automated test modules. The existing frontend integration calls the current batch prediction endpoint with a time value on each coordinate. No frontend files were changed in this review.

The work below does not claim that tests were executed in this environment. Test files and prior local verification records are distinguished from fresh test execution.

## Day-by-day assessment

| Plan day | Task area | Assessment | Evidence / remaining work |
|---|---|---|---|
| 1 | Backend requirements and API responsibilities | Implemented | `docs/api/backend-requirements.md`, `docs/architecture/backend-flow.md`, and team ownership docs exist. |
| 2 | Environment, configuration, health | Implemented | `backend/app/core/config.py`, `backend/app/main.py`, `backend/app/api/health.py`, `backend/README.md`; configuration and health tests exist. |
| 3 | Prediction API contract | Implemented | `docs/api/prediction-contract.md` and `docs/api-contract-v1.md`; current contract documented against route implementation. Official API v1 freeze still needs team confirmation. |
| 4 | Model loading and placeholder inference | Implemented | Inference manager, adapter interface, mock adapter, physical benchmark adapter, lifecycle tests. Mock output is identified separately from real inference. |
| 5 | Coordinate/time validation | Implemented | Single/batch validation, finite-number and domain/time checks, batch limit, validation tests. Numeric overflow handling was hardened in this review. |
| 6 | Mock temperature predictions | Implemented | Prediction API supports mock mode and identifies it with `is_mock`; API tests cover mock response shape. |
| 7 | Week 1 review and startup | Partially evidenced | Startup guide and health/API tests exist. A fresh clean-environment startup was not executed in this review. |
| 8 | Model integration interface | Implemented for forward serving | The backend inference adapter and physical benchmark adapter are present. Any change to Shafi's training/model interface remains subject to his ownership. |
| 9 | SQLite run logging | Implemented | Simulation-run schema/repository and create/list/get API exist; persistence tests exist. This review tightened JSON serialization to reject NaN/Infinity. |
| 10 | Batch prediction | Implemented | `POST /api/v1/predict` accepts ordered coordinate batches up to 20,000 records; mock and real inference API tests exist. |
| 11 | Collocation and prediction validation | Implemented for public prediction payloads | Coordinate dimensions, numeric values, finite values, time bounds, batch shape/size and unsupported keys are validated. Collocation data validation is maintained in its own data tooling and is not exposed as a public prediction route. |
| 12 | Real PINN inference | Implemented for forward inference | Physical benchmark adapter and checkpoint are present; real inference API tests compare API output with direct adapter output. |
| 13 | Compare API with actual PINN output | Test coverage and prior local evidence present | `backend/tests/test_real_inference_api.py` compares direct and API predictions. Existing Week 2 docs record CPU real-checkpoint observations. Fresh execution was not performed in this review. |
| 14 | Integration review and API docs | Partially complete | Prediction/model-serving docs updated to match currently registered routes. Full backend suite and live frontend browser verification remain unverified. |
| 15 | Define inverse API and parameter format | Implemented as a documented working contract | `docs/api/inverse-problem-contract.md`; scientific constants, units, request fields, errors, and adapter boundary documented. |
| 16 | Mock sensor input and inverse config | Implemented | Sensor schema/data, inverse validation, request tests and inverse job repository exist. |
| 17 | Inverse-training interface | Blocked on model-owner contract | Shafi's actual import path, callable, input/output schema, sync/async behavior and metrics are not yet established in the backend. The route returns 503 rather than invoking an assumed method or persisting a stuck job. |
| 18 | Selected timestamp prediction | Supported through existing endpoint | The frontend uses `POST /api/v1/predict` with the selected `t` included in each coordinate. A dedicated `/api/v1/predict/timestamp` route is not registered; the endpoint/caching choice remains a team decision. |
| 19 | Forward/inverse frontend data wiring | Forward contract aligned; inverse pending | Frontend adapter source and Week 3 Day 4–6 integration notes were reviewed. Existing frontend request body matches the documented batch API. No frontend code was changed. Inverse UI wiring awaits a real model response contract. |
| 20 | Missing weights, invalid inputs, timeouts | Partially complete | Model-unavailable and inference errors have explicit handling; coordinate/time validation is in place. This review added numeric-overflow and deeply nested JSON protections. A dedicated server-side inference timeout policy is not yet implemented or documented as supported. |
| 21 | End-to-end integration test | Not verified in this environment | Forward real-model API test definitions and previous local evidence exist. A fresh integrated frontend → backend → model → dashboard run, selected-time browser checks, and inverse run were not executed here. |

## Changes made during this review

- Forward coordinate validation now converts integers too large for floating-point conversion into a normal validation error instead of allowing an overflow to become a 500.
- Prediction and simulation-run JSON parsing now handles excessively nested JSON as a malformed request.
- Simulation-run status validation now rejects non-string values safely.
- Simulation-run duration validation safely handles integer-to-float overflow.
- SQLite run persistence now serializes coordinates, predictions and model metadata with `allow_nan=False`; non-finite values cannot be stored as JSON.
- Regression tests were added for oversized numeric inputs, deeply nested JSON, invalid UTF-8 bodies, oversized run duration, and non-finite nested run data.
- Real-checkpoint integration coverage now explicitly exercises selected-time batch inference at both inclusive time-window boundaries (0 and 10 seconds), a middle timestamp, and preserves input order while comparing API output to direct model output.
- Prediction and model-serving docs now list the inverse routes and accurately describe selected-time playback through the existing prediction endpoint.
- API v1 working notes now distinguish the selected-time route decision from the currently implemented request format.

## Current API route inventory

| Method | Path | Current behavior |
|---|---|---|
| GET | `/health` | Backend and model readiness |
| POST | `/api/v1/predict` | Single/batch prediction; selected time is carried in each coordinate's `t` |
| POST | `/api/v1/runs` | Persist simulation-run metadata |
| GET | `/api/v1/runs` | List simulation runs |
| GET | `/api/v1/runs/{run_id}` | Retrieve a simulation run |
| POST | `/api/v1/inverse` | Validate request; returns 503 until actual inverse adapter is connected |
| GET | `/api/v1/inverse/jobs` | List inverse jobs |
| GET | `/api/v1/inverse/jobs/{job_id}` | Retrieve inverse job |

## Verification and blockers

### Verification status

- Automated test source exists across configuration, health, inference, validation, run persistence, inverse validation, inverse API and inverse repository modules.
- Prior Week 2 documentation records local CPU real-checkpoint health, single prediction and batch prediction evidence.
- The current session did not have a repository execution runner or configured GitHub Actions test workflow. No claim is made that the current branch passes the full suite.
- Browser-based visual QA is not verified here.

### External dependencies

1. **Shafi:** Confirm inverse-model import path, callable, observation/config representation, sync/async behavior, result fields, metrics, failure format and endpoint conductivity behavior. Forward checkpoint/model ownership remains with Shafi.
2. **Shahab:** Confirm whether the existing per-coordinate `t` batch request is sufficient or a dedicated timestamp/mesh-cache endpoint is required. Frontend source already uses the existing endpoint.
3. **Samarth:** Confirm sensor data provenance and any remaining physical sensor-to-blade mapping decisions. Synthetic mock sensor data must not be represented as validated physical instrumentation.

## Next backend actions

1. Obtain Shafi's real inverse adapter contract and integrate it without changing his training implementation.
2. Obtain and record the actual real-checkpoint test execution result for the new selected-time boundary test and the complete backend suite.
3. Execute the full backend test suite and real-checkpoint tests in the local project environment; record actual output.
4. Run the integrated application and verify selected times at 0, an intermediate value, and 10 seconds; record frontend/browser evidence.
5. Decide with Shafi/Shahab whether a dedicated timestamp endpoint or mesh caching is necessary; do not duplicate the existing working request path without a requirement.
6. Add a measured latency baseline and batch/resource stress results before claiming optimisation.

## Branch and release safety

- All changes in this review target `sairam`.
- `main` is not modified.
- No pull request is created by this work.
- No artificial commits are created to satisfy a daily commit count.
- No frontend files or Shafi-owned PINN training/loss implementation are changed.
