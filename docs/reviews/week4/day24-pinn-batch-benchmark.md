# Week 4 Day 24 — PINN Training Baseline & Collocation Batch-Size Benchmark

**Date:** 2026-12-30 | **Branch:** `shahab` | **Hardware:** Windows 11, 16 CPU threads, Python 3.12.10, `torch 2.15.0+cpu` (`cuda_available: False`)

> **Honest Provenance:** All runs evaluate the **analytical rectangular-domain 3D transient heat equation benchmark** (`analytical_heat_benchmark_not_cfd`), not CFD/FEA telemetry. No CUDA GPU was available locally, so VRAM fields are recorded as `null` in JSON outputs (never fabricated).

## Baseline Run (`results/benchmarks/pinn_training_baseline.json`)
- **Model:** `AeroTwinModel` (`4 → 64 → 64 → 64 → 1`, `8,705` params) · `batch_size=1024` · `20` epochs · `collocation_chunk_size=2048`
- **Speed:** `12.44 ms/epoch`
- **Validation (`frozen_validation_sets.npz`):** `val_MAE = 29.0345 K` (short 20-epoch timing run, not a production checkpoint)

## Collocation Batch-Size Sweep (`results/benchmarks/pinn_batch_size_benchmark.json`)
Fixed seed (`42`), `15` epochs, `lr = 1e-3`, `chunk_size = 2048` (6 GB VRAM-safe config in `pinn/training/device.py`):

| Interior Batch Size | `ms / epoch` | Throughput (`pts / s`) | `val_MAE` (`K`) | Python Traced Peak (`MB`) | Peak CUDA VRAM |
|---:|---:|---:|---:|---:|---|
| `256` | `9.80` | `26,132.2` | `35.1580` | `0.016` | `null` (CPU) |
| `1,024` | `10.53` | `97,231.4` | `35.2728` | `0.016` | `null` (CPU) |
| **`2,048`** | `15.43` | **`132,721.3`** | `35.6107` | `0.016` | `null` (CPU) |
| `4,096` (2×2048 chunks) | `32.70` | `125,262.6` | `35.8317` | `0.021` | `null` (CPU) |

- **Observation:** `batch_size=2048` achieves the highest CPU throughput (`132,721.3 pts/s`) while staying in a single `2048`-point chunk. Chunking `4096` into two `2048`-point passes kept memory flat (`0.021 MB` Python heap delta) with mathematically identical PDE residual loss (verified by `pinn/tests/test_day25_regression.py`).
