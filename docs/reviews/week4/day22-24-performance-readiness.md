# AeroTwin Backend — Week 4 Performance Readiness

**Owner:** Sai Ram  
**Branch:** `sairam`  
**Scope:** Plan Days 22–24  
**Status:** Profiling and stress-test tooling added; measured results and evidence-based optimisation remain pending execution on a checkpoint-equipped machine.

## Day 22 — Prediction latency profiling

### Delivered
- Added `scripts/perf/profile_prediction_api.py`.
- Separates one-time checkpoint load from warmed inference.
- Measures direct adapter inference and full in-process ASGI request handling.
- Reports min, median, p95 and max for batch sizes 1, 32, 256, 1,000, 5,000 and 20,000 by default.
- Allows device, warm-up, repetition, batch-size and JSON output overrides.
- Added `docs/performance/prediction-profiling.md` with execution and interpretation instructions.

### Evidence limits
The ASGI harness is in-process and includes harness overhead. It is not network or browser latency. No numeric baseline is claimed because the GitHub source-editing environment does not execute the repository or expose the local checkpoint. Run the benchmark on the target machine and retain the JSON output plus hardware/runtime details.

## Day 23 — Batching and serving optimisation

**Not yet optimised.** The existing model manager holds its lifecycle lock during prediction, which prevents a concurrent reload from replacing an adapter while it is serving a request. Removing or weakening that synchronization without measured evidence and concurrency regression tests would be unsafe.

The benchmark harness is the prerequisite. Select an optimisation only after identifying a measured bottleneck, then compare the same workloads before and after. The public response contract and 20,000-coordinate request limit must remain intact.

## Day 24 — Batch and resource-limit stress testing

### Delivered
- Added a validation regression test for accepting a batch at the exact configured maximum of 20,000 coordinates.
- Existing validation coverage rejects empty and over-limit batches.
- The profiling harness exercises progressively larger real-model batches through the ASGI app.

### Pending
- Execute repeated small/medium/large requests on the target machine.
- Record peak memory and CPU/GPU utilization; the current harness records latency, not memory telemetry.
- Exercise concurrent real HTTP requests and confirm throughput/resource behavior.
- Capture hardware, Python/PyTorch versions, checkpoint identity and device.
- Coordinate GPU-memory testing with Shafi.

## Backend CI

Added `.github/workflows/backend-tests.yml` to run the backend unittest suite on pushes to `sairam` and pull requests targeting `main`. Real-checkpoint integration tests skip only when the checkpoint artifact is absent; they execute when it is available.

The first observed GitHub Actions run (run #3) was **cancelled during checkout** after subsequent rapid branch updates; Python setup, dependency installation and the test command were skipped. No tests ran in that workflow attempt, so it is neither a pass nor a test failure. The workflow concurrency setting was changed to avoid cancelling an in-progress run on later pushes. A fresh terminal run result is still outstanding.

## Safety and ownership

- Changes target `sairam`; `main` remains unchanged.
- No frontend files or Shafi-owned training/model/loss code were modified.
- No arbitrary performance optimisation or concurrency change was made without measurements.
- No pull request was created.
