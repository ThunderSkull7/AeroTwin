# Week 4 — Day 25 backend integration and stress-test readiness

Date: 2026-12-25
Branch: `sairam`

## Delivered

- Added `scripts/perf/stress_prediction_api.py` to exercise concurrent
  prediction requests against one shared, loaded real-model manager.
- Added response-integrity checks for success status, exact count, complete
  prediction arrays, and `is_mock=false`.
- Added latency distribution and throughput reporting for each concurrency
  level.
- Added optional process RSS snapshots through `psutil` and Python
  allocation telemetry through `tracemalloc`.
- Added unit coverage for benchmark percentile calculations and response
  validation in `backend/tests/test_stress_prediction_benchmark.py`.
- Documented safe execution, interpretation, and limitations in
  `docs/performance/prediction-profiling.md`.

## Run on the checkpoint-equipped Windows machine

```powershell
python -m scripts.perf.stress_prediction_api --device cpu --batch-size 1000 --concurrency 1,2,4,8 --requests 40
```

Optional RSS support:

```powershell
python -m pip install psutil
```

The report is written to `outputs/perf/prediction-stress.json`.

For maximum-batch testing, start conservatively:

```powershell
python -m scripts.perf.stress_prediction_api --device cpu --batch-size 20000 --concurrency 1,2 --requests 5
```

## Verification status

- The user previously ran two successful sequential CPU latency profiles.
- The concurrent harness and its unit tests are committed, but have not yet
  been executed on the local checkpoint-equipped machine.
- GitHub Actions run #58 for commit `7d78820` was still pending when the
  2026-12-28 handoff review refreshed this note; no job result is claimed.
- The owner has instructed that automated tests are not to be run during
  this continuation. CI status is observed only; it is not treated as a
  substitute for local integration verification.
- No concurrency, RSS, GPU-memory, network-latency, or peak-process-memory
  result is claimed.
- The existing `ModelManager` lock is unchanged. Do not relax it based on
  sequential benchmark results.

## Remaining Day 25 integration work

- Execute the full backend test suite and inspect actual CI results.
- Run concurrent tests at representative batch sizes and inspect all
  response correctness/failure counts.
- Run maximum-batch tests cautiously and capture memory telemetry.
- Verify frontend-to-backend flow with the approved frontend revision when
  available; frontend source is outside this backend change.
- Record Shafi/Shahab integration blockers rather than guessing their
  contracts.


## 2026-12-28 status refresh

The ASGI request-body cap has since been added on `sairam` (8 MiB default; configurable from 1 KiB to 32 MiB). The stress harness itself still has not been executed on the checkpoint-equipped machine. Concurrency, memory, and frontend integration remain outstanding; no results are inferred from the sequential profiling data.
