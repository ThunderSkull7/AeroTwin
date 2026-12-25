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
.\\aerotwin_env\\Scripts\\Activate.ps1
python scripts/perf/profile_prediction_api.py --device cpu --warmup 2 --repeats 10
```

For a CUDA run on a machine where CUDA is configured:

```powershell
python scripts/perf/profile_prediction_api.py --device cuda --warmup 2 --repeats 10 --output outputs/perf/prediction-cuda.json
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

## Optimisation decision

The model manager currently serializes prediction calls under its lifecycle
lock. This protects adapter lifecycle and model access. Do not remove or
weaken that synchronization without concurrency tests and measurements on
the actual device. No serving optimization is claimed until a baseline and
comparable post-change measurements exist.

## Current evidence status

The benchmark harness is committed as reproducible tooling. No numeric
latency or memory result is claimed by the repository change itself: run it
on the machine that has the trained checkpoint and record the generated
report. The GitHub source-inspection environment used for this change does
not execute the repository or expose the local checkpoint.

## CI

The repository now defines `.github/workflows/backend-tests.yml` to run
`python -m unittest discover -s backend/tests -v` on pushes to `sairam`
and pull requests targeting `main`. Real-checkpoint integration tests are
skipped only when the checkpoint file is absent from the checkout; they run
when the artifact is present. CI status must be read from the actual workflow
run and must not be inferred from the workflow file's presence.
