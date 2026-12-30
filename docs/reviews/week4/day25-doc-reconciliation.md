# Week 4 Day 25 — Cross-Track Technical Documentation Reconciliation

**Date:** 2026-12-30 | **Branch:** `shahab`

## Verified Artifacts Committed Under `results/benchmarks/`

All outputs below were generated directly on this machine (`Windows 11`, `16` CPU threads, `Python 3.12.10`, `torch 2.15.0+cpu`, `cuda_available: False`) and explicitly carry provenance label `analytical_heat_benchmark_not_cfd` where applicable:

| Artifact | Producer | Key Verified Metrics |
| :--- | :--- | :--- |
| `results/benchmarks/pinn_vs_reference_metrics.json` & `.csv` | `scripts/eval/run_pinn_vs_reference_benchmark.py` (ported from `origin/samarth` `8e512f9`) | Active `aerotwin_physical_benchmark.pth` (100 epochs) vs. `frozen_validation_sets.npz` (SHA-256 verified): `grid_MAE = 4.6002 K`, `grid_RMSE = 6.4516 K`, `mesh_MAE = 5.8975 K`, `BC_MAE = 4.1856 K`, `IC_MAE = 8.0856 K`, `PDE_RMS = 3.2690 K/s`, `sensor_MSE = 134.9398 K²`, `Rel L₂ total = 0.777%`, `Rel L₂ δT = 12.87%`, `violations_300_1300 = 0`, `batch2360_p50 = 0.37 ms`. |
| `results/benchmarks/pinn_training_baseline.json` | `pinn/benchmarks/benchmark_training.py` | Baseline `bs=1024`, 20 epochs: `12.44 ms/epoch`, `val_MAE = 29.0345 K` (timing baseline; VRAM = `null` on CPU). |
| `results/benchmarks/pinn_batch_size_benchmark.json` | `pinn/benchmarks/benchmark_training.py` | Peak CPU throughput at `bs=2048`: `132,721.3 pts/s` (`15.43 ms/epoch`). |
| `results/benchmarks/backend_latency_baseline.json` | `scripts/perf/profile_prediction_api.py` (pre-opt) | `bs=2360` direct p50 `7.597 ms` (`310,649 pts/s`); `bs=20000` direct p50 `53.617 ms`. |
| `results/benchmarks/backend_latency_optimized.json` | `scripts/perf/profile_prediction_api.py` (post-opt) | `bs=2360` direct p50 **`1.265 ms`** (`1,865,613 pts/s`, **`6.01×`**); `bs=20000` direct p50 **`9.401 ms`** (`5.70×`). |
| `results/benchmarks/backend_stress_results.json` | `scripts/perf/stress_prediction_api.py` | Concurrent (`c=1,2,4`, `bs=2360`, 24 reqs) + single `20,000`-point max-batch integrity verification. |

## Reconciliation Notes
- **Active vs. legacy synthetic datasets:** `data/synthetic/benchmark_summary.json` uses a different analytical solution (`T_0 = 300 K`, `A = 800 K`) than the active checkpoint (`T_ref = 800 K`, `A = 250 K`) and must remain excluded from live model comparison charts.
- **Separated metrics SOP:** Sensor MSE, PDE Residual MSE, BC Error, IC Error, and Reference Error remain strictly separated across all JSON/CSV artifacts and UI views.
- **Design spec synced:** `frontend/DESIGN.md` updated to match the live Sandstone & Copper tokens in `frontend/src/index.css`.
- **Known remaining hardware/runtime limits:**
  - CUDA GPU training and 6 GB VRAM telemetry code (`pinn/training/device.py`) is implemented and tested on CPU; physical CUDA VRAM numbers remain pending execution on a GPU-equipped host.
  - Live-browser visual QA across `1440×900`, `1024×768`, `768×1024`, and `390×844` remains pending Chrome remote debugging availability.
  - Active checkpoint remains the 100-epoch Week 2 baseline (`below_800k_count = 11,310` boundary undershoot evaluations vs. the `800 K` analytical maximum-principle floor, zero violations outside `[300, 1300] K`).
