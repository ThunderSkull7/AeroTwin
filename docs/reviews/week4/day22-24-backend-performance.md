# Week 4 Days 22–24 — Backend Performance & Optimization Report

**Date:** 2026-12-30 | **Branch:** `shahab` | **Hardware:** Windows 11, 16 CPU threads, Python 3.12.10, `torch 2.15.0+cpu` (`cuda_available: False`)

## Summary of Day 23 Optimization

Vectorized coordinate bounds checking, affine `[-1, 1]` normalization, tensor creation (`torch.from_numpy`), and output finiteness/`[300, 1300] K` range checks inside `backend/app/inference/physical_benchmark_adapter.py` using NumPy while preserving the slow diagnostic path for exact per-row validation error messages and keeping `ModelManager`'s thread-safety lock intact.

## Measured Before vs. After (`scripts/perf/profile_prediction_api.py`)

Sources: `results/benchmarks/backend_latency_baseline.json` (before) and `results/benchmarks/backend_latency_optimized.json` (after), `warmup=3`, `repeats=10`, checkpoint `aerotwin_physical_benchmark.pth` (CPU).

| Batch Size | Baseline Direct p50 (ms) | Optimized Direct p50 (ms) | Direct Speedup | Baseline Throughput (pts/s) | Optimized Throughput (pts/s) | Baseline ASGI p50 (ms) | Optimized ASGI p50 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.050` | `0.081` | `0.62×` (NumPy setup) | `20,000` | `12,346` | `0.764` | `0.730` |
| `32` | `0.340` | `0.488` | `0.70×` | `94,118` | `65,574` | `1.794` | `1.322` |
| `256` | `0.722` | `0.253` | **`2.85×`** | `354,571` | `1,011,858` | `4.165` | `3.539` |
| `1,000` | `2.652` | `0.625` | **`4.24×`** | `377,074` | `1,600,000` | `13.043` | `11.002` |
| **`2,360`** (STL mesh) | `7.597` | **`1.265`** | **`6.01×`** | `310,649` | **`1,865,613`** | `29.292` | **`26.165`** |
| `5,000` | `12.446` | **`2.464`** | **`5.05×`** | `401,736` | **`2,029,221`** | `61.332` | `58.930` |
| **`20,000`** (API max) | `53.617` | **`9.401`** | **`5.70×`** | `373,016` | **`2,127,433`** | `251.079` | **`205.919`** |

## Notes & Limitations
- No GPU/CUDA hardware was present in this environment; all figures are real CPU measurements.
- For tiny batches (`1–32`), NumPy array construction adds ~`0.03–0.15 ms` over plain Python floats, which is well inside sub-millisecond latency; ASGI end-to-end latency improved across every tested batch size.
- Full concurrent and `20,000`-point stress-test outputs are committed in `results/benchmarks/backend_stress_results.json`.
