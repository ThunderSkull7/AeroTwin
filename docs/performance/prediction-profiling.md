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

## Measured CPU baseline — 2026-12-25

User-run benchmark on the Windows development laptop, using the real
`aerotwin_physical_benchmark.pth` checkpoint, CPU device, 2 warmup requests
and 10 measured requests per batch size. Python executable path indicated
Python 3.12; PyTorch version and hardware model were not recorded.

One-time model load: **1.5502 ms**.

| Batch size | Adapter median (ms) | Adapter p95 (ms) | ASGI median (ms) | ASGI p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0329 | 0.0410 | 0.8427 | 0.9520 |
| 32 | 0.2138 | 0.2755 | 1.3897 | 1.5371 |
| 256 | 0.7579 | 0.8627 | 4.4655 | 4.8491 |
| 1,000 | 3.5401 | 3.6729 | 18.8614 | 20.0922 |
| 5,000 | 18.5656 | 18.9173 | 99.7208 | 104.7710 |
| 20,000 | 81.6367 | 128.7745 | 329.8316 | 353.6732 |

These values are an initial local baseline, not a cross-machine performance
claim. The 20,000-row adapter timing has visibly greater spread than smaller
batches; repeat the run and capture machine/PyTorch details before drawing
optimization conclusions. The 20,000-row ASGI median is approximately
329.8 ms in this in-process harness.

## Optimisation decision

The model manager currently serializes prediction calls under its lifecycle
lock. This protects adapter lifecycle and model access. Do not remove or
weaken that synchronization without concurrency tests and measurements on
the actual device. No serving optimization is claimed until a comparable
post-change measurement exists.

## Current evidence status

The benchmark harness is committed as reproducible tooling. The numeric
baseline above was supplied from a successful user-run command on the local
development machine. The raw JSON report was printed to the terminal but was
not saved as a file. Network/browser latency and memory usage have not been
measured.

## CI

The repository defines `.github/workflows/backend-tests.yml` to run
`python -m unittest discover -s backend/tests -v` on pushes to `sairam`
and pull requests targeting `main`. Real-checkpoint integration tests are
skipped only when the checkpoint file is absent from the checkout; they run
when the artifact is present. CI status must be read from the actual workflow
run and must not be inferred from the workflow file's presence.
