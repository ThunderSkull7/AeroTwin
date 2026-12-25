# Prediction latency and batch profiling

## Purpose

Use `scripts/perf/profile_prediction_api.py` to collect a repeatable baseline
for the real physical-benchmark checkpoint. The script reports model load
time separately, direct adapter inference time, and in-process ASGI request
time for each batch size.

## Run

From the repository root, with the backend dependencies and checkpoint
installed:

```powershell
python -m scripts.perf.profile_prediction_api --device cpu --warmup 2 --repeats 10
```

Use module mode (`python -m`) from the repository root so imports such as
`backend.app` resolve correctly.

For a CUDA run on a machine where CUDA is configured:

```powershell
python -m scripts.perf.profile_prediction_api --device cuda --warmup 2 --repeats 10 --output outputs/perf/prediction-cuda.json
```

Default batch sizes are 1, 32, 256, 1,000, 5,000 and 20,000. Override with
`--sizes 1,16,128`. The maximum is bounded by the prediction API's current
20,000-coordinate validation limit. The report includes min, median, p95 and
max for each measured case.

## Interpretation

- `model_load_ms_once` is a one-time checkpoint load measurement, not a
  per-request cost.
- `adapter_inference` measures the adapter's prediction call on already
  loaded weights.
- `in_process_asgi_end_to_end` includes request validation, model invocation,
  response construction/serialization and the lightweight ASGI harness.
- ASGI timings are **not** network/production HTTP latency. Use a separately
  deployed server and an HTTP load generator for network latency.
- Run each device/workload on the same machine, checkpoint, Python/PyTorch
  versions and power mode before comparing results.
- Keep raw JSON output with the environment details. Do not compare runs
  from different hardware as if they were controlled before/after results.

## Measured CPU runs — 2026-12-25

Both runs were supplied from the Windows development laptop using the real
`aerotwin_physical_benchmark.pth` checkpoint, CPU device, 2 warmup requests
and 10 measured requests per batch size. Python executable path indicated
Python 3.12; PyTorch version and hardware model were not recorded.

### Run 1

One-time model load: **1.5502 ms**.

| Batch size | Adapter median (ms) | Adapter p95 (ms) | ASGI median (ms) | ASGI p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0329 | 0.0410 | 0.8427 | 0.9520 |
| 32 | 0.2138 | 0.2755 | 1.3897 | 1.5371 |
| 256 | 0.7579 | 0.8627 | 4.4655 | 4.8491 |
| 1,000 | 3.5401 | 3.6729 | 18.8614 | 20.0922 |
| 5,000 | 18.5656 | 18.9173 | 99.7208 | 104.7710 |
| 20,000 | 81.6367 | 128.7745 | 329.8316 | 353.6732 |

### Run 2 (raw JSON requested)

One-time model load: **2.2959 ms**. The command wrote
`outputs/perf/prediction-cpu.json` in the user's local checkout.

| Batch size | Adapter median (ms) | Adapter p95 (ms) | ASGI median (ms) | ASGI p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0313 | 0.0356 | 1.0747 | 1.2081 |
| 32 | 0.2514 | 0.5433 | 1.1797 | 1.2794 |
| 256 | 0.8219 | 1.0083 | 4.5307 | 4.8714 |
| 1,000 | 3.2063 | 3.4233 | 16.1485 | 17.8688 |
| 5,000 | 15.0598 | 16.4840 | 88.9346 | 90.3795 |
| 20,000 | 69.0989 | 117.6128 | 310.1217 | 354.8135 |

### Interpretation

The two runs show broadly similar scaling with batch size. The second run's
ASGI medians are lower for batches 1,000, 5,000 and 20,000, while small-batch
timings differ modestly. At 20,000 rows, adapter p95 remains notably higher
than its median in both runs, suggesting measurement variability worth
investigating. Two ten-sample runs are not enough to establish a stable
service-level objective or justify changing synchronization.

The 20,000-row ASGI medians were approximately 329.8 ms and 310.1 ms in the
two in-process runs. These are not network/production HTTP latency figures.
The raw JSON for Run 2 is saved locally; it has not been committed to GitHub.

## Optimisation decision

The model manager currently serializes prediction calls under its lifecycle
lock. This protects adapter lifecycle and model access. Do not remove or
weaken that synchronization without concurrency tests and measurements on
the actual device. No serving optimization is claimed until a comparable
post-change measurement exists.

## Current evidence status

Two successful local CPU benchmark runs are now recorded. The benchmark
harness is committed as reproducible tooling. Hardware model, memory usage,
PyTorch version, and network/browser latency have not yet been measured.

## CI

The repository defines `.github/workflows/backend-tests.yml` to run
`python -m unittest discover -s backend/tests -v` on pushes to `sairam`
and pull requests targeting `main`. Real-checkpoint integration tests are
skipped only when the checkpoint file is absent from the checkout; they run
when the artifact is present. CI status must be read from the actual workflow
run and must not be inferred from the workflow file's presence.

## Concurrent request and memory stress test

The concurrent stress harness is
`scripts/perf/stress_prediction_api.py`. It shares one loaded real
`ModelManager` across worker threads and checks every response for HTTP
success, exact prediction count, complete prediction records, and
`is_mock=false`. A failed request or incorrect response makes the process
exit non-zero.

Run from the repository root:

```powershell
python -m scripts.perf.stress_prediction_api --device cpu --batch-size 1000 --concurrency 1,2,4,8 --requests 40
```

The default output is `outputs/perf/prediction-stress.json`. For an
optional process RSS snapshot, install `psutil` in the active environment:

```powershell
python -m pip install psutil
```

The report includes latency distribution and throughput for each
concurrency level, request failures, before/after RSS, and Python
`tracemalloc` current/peak allocations. RSS is only sampled before and
after each full run; it is not peak RSS. `tracemalloc` excludes most native
PyTorch tensor allocations, so neither metric alone is total peak process
memory. GPU memory is not measured by this script.

The harness invokes the ASGI application in-process, so it is useful for
checking shared-manager thread safety and application-level contention but
does not represent socket/network latency or a production server worker
configuration. It intentionally does not change the model manager's
lifecycle lock. Test the 20,000-row maximum separately and cautiously, for
example with `--batch-size 20000 --concurrency 1,2 --requests 5`, before
trying higher concurrency at that payload size.

No concurrent benchmark results are claimed until the script is run on the
checkpoint-equipped development machine. The benchmark helper tests cover
percentile calculation and response-integrity checks; execute them with:

```powershell
python -m unittest backend.tests.test_stress_prediction_benchmark -v
```
