# Multi-Timestep PINN Physical Bounds & Smoothness Verification (0–10 s)

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Verification & Data Governance)  
**Date:** 26 Dec 2026 (backfilling Week 3, Day 19 — planned 23 Dec 2026)  
**Generator:** [`scripts/eval/check_physical_bounds.py`](../../scripts/eval/check_physical_bounds.py)  
**Machine-Readable Log:** [`docs/audits/timeseries_bounds_check.json`](timeseries_bounds_check.json)  
**Target Artifact:** [`pinn/models/aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) (the committed 100-epoch Week-2 forward checkpoint currently served by `backend/` and consumed by `frontend/`'s 1 s slider over $t \in [0, 10]\text{ s}$)

---

## 1. Test Domain & Sanity Summary

- **Evaluated spatial grid:** `2000` interior blade points + `1200` airfoil/root/tip boundary points = **`3200` total points/timestep** across all `11` discrete frontend playback steps (`t = 0, 1, ..., 10 s`, highlighting key checkpoints `0, 2, 4, 6, 8, 10 s`).
- **Finite & API safety checks:** **`0` NaN / Inf / non-positive Kelvin values**, **`0` violations** of the `[300.0, 1300.0] K` physical model operating window (`global predicted span = [777.80, 1034.33] K`).
- **Heat-equation maximum principle (`[800.0, 1050.0] K`):** `0` points exceed `1050.0 K`, while **`3849` point-step evaluations** undershoot `800.0 K` near cooled outer edges (`max undershoot = 22.20 K`, `global_min = 777.80 K`) due to incomplete 100-epoch MLP boundary convergence.

---

## 2. Per-Timestamp Bounds & Maximum-Principle Verification (`t = 0..10 s`)

| $t$ [s] | Key | Pred Min [K] | Pred Max [K] | Exact Range [K] | MAE [K] | RMSE [K] | `< 800 K` Pts | `> 1050 K` Pts | Out `[300,1300]` | Status |
|---:|:---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 0 | **KEY** | 777.80 | 1034.33 | [800.00, 1045.04] | 8.68 | 10.45 | 203 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 1 | step | 778.06 | 1022.47 | [800.00, 1020.28] | 5.65 | 7.18 | 277 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 2 | **KEY** | 778.99 | 1009.63 | [800.00, 998.01] | 4.19 | 5.60 | 335 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 3 | step | 779.59 | 995.91 | [800.00, 978.00] | 3.79 | 5.25 | 387 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 4 | **KEY** | 779.71 | 981.40 | [800.00, 960.01] | 3.74 | 5.31 | 432 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 5 | step | 780.64 | 966.24 | [800.00, 943.84] | 3.69 | 5.23 | 507 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 6 | **KEY** | 782.30 | 950.52 | [800.00, 929.30] | 3.51 | 4.86 | 499 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 7 | step | 784.59 | 934.52 | [800.00, 916.23] | 3.16 | 4.23 | 446 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 8 | **KEY** | 787.38 | 918.14 | [800.00, 904.49] | 2.70 | 3.53 | 363 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 9 | step | 790.53 | 901.39 | [800.00, 893.93] | 2.56 | 3.20 | 224 | 0 | 0 | `WARN_MAX_PRINCIPLE` |
| 10 | **KEY** | 790.95 | 884.25 | [800.00, 884.43] | 3.41 | 3.94 | 176 | 0 | 0 | `WARN_MAX_PRINCIPLE` |

---

## 3. Temporal Smoothness & Monotonic Cooling Check (`1 s` Playback Steps)

In the zero-source cooling benchmark, every point must cool smoothly (`mean_delta_k <= 0`) with zero sharp spikes.

| Transition | Pred Mean $\Delta T$ [K] | Exact Mean $\Delta T$ [K] | Max $|\Delta T|$ [K] | Exact Max $|\Delta T|$ [K] | Max Upward Spike [K] | Warming $>0.5\text{ K}$ [%] |
|---|---:|---:|---:|---:|---:|---:|
| 0 → 1 s | -7.36 | -7.04 | 12.36 | 24.77 | +0.26 | 0.00% |
| 1 → 2 s | -6.63 | -6.33 | 12.98 | 22.26 | +0.93 | 0.12% |
| 2 → 3 s | -5.89 | -5.69 | 13.79 | 20.01 | +1.53 | 0.41% |
| 3 → 4 s | -5.16 | -5.12 | 14.54 | 17.99 | +2.06 | 2.75% |
| 4 → 5 s | -4.50 | -4.60 | 15.18 | 16.17 | +2.51 | 7.09% |
| 5 → 6 s | -3.96 | -4.14 | 15.73 | 14.54 | +2.88 | 13.63% |
| 6 → 7 s | -3.59 | -3.72 | 16.20 | 13.07 | +3.30 | 18.03% |
| 7 → 8 s | -3.41 | -3.34 | 16.60 | 11.75 | +3.56 | 22.66% |
| 8 → 9 s | -3.45 | -3.00 | 16.96 | 10.56 | +3.57 | 19.41% |
| 9 → 10 s | -3.72 | -2.70 | 17.30 | 9.49 | +3.32 | 15.38% |

---

## 4. Probe Coordinates vs. 3D Blade Surface Range (Chart vs. STL Mesh Reconciliation)

Evaluates both the **blade interior centroid** (`(-0.044262, 0.018594, 0.010678) m`) and the **domain bounding-box midpoint** (`(-0.033022, 0.018502, 0.010000) m`, where the sinusoidal amplitude peaks) against the blade surface (`X_bc`) across $t \in [0, 10]\text{ s}$:

| $t$ [s] | Blade Interior Centroid [K] | BBox Midpoint [K] | Blade Surface Min [K] | Blade Surface Max [K] | BBox Midpoint > Surface Max? |
|---:|---:|---:|---:|---:|---|
| 0 | 1001.87 | 1039.96 | 777.80 | 1034.17 | Yes |
| 1 | 989.89 | 1028.05 | 778.06 | 1022.33 | Yes |
| 2 | 977.45 | 1015.10 | 778.99 | 1009.51 | Yes |
| 3 | 964.70 | 1001.21 | 779.59 | 995.80 | Yes |
| 4 | 951.76 | 986.48 | 779.71 | 981.32 | Yes |
| 5 | 938.73 | 971.04 | 780.64 | 966.17 | Yes |
| 6 | 925.65 | 955.00 | 782.30 | 950.50 | Yes |
| 7 | 912.51 | 938.43 | 784.59 | 934.52 | Yes |
| 8 | 899.24 | 921.42 | 787.38 | 918.14 | Yes |
| 9 | 885.73 | 904.02 | 790.53 | 901.39 | Yes |
| 10 | 871.86 | 886.25 | 790.95 | 884.25 | Yes |

### Advisories for Shafi (PINN) & Shahab (Frontend Visualization)

1. **No API-breaking bounds failures (`0` violations outside `[300, 1300] K`):** Safe for Sai Ram's `/api/v1/predict` contract and Shahab's 1 s slider (`0` NaN/Inf, global range `[777.80, 1034.33] K`).
2. **Maximum-principle boundary undershoot (`3849` point-steps `< 800 K`, min `777.80 K`):** The 100-epoch Week-2 checkpoint undershoots the `800 K` baseline near outer blade boundaries by up to `22.20 K`; as those cold-biased outer points relax back upward toward `800 K` over $t \in [5, 10]\text{ s}$, localized upward steps up to `+3.57 K` occur. Shafi should train longer with tighter BC weighting before Week 4 benchmarking.
3. **Chart probe vs. 3D blade surface at `t = 5 s`:** The domain bounding-box midpoint reads **`971.04 K`** vs. blade surface range **`[780.64, 966.17] K`** (while the curved blade's interior centroid reads `938.73 K`). Any chart probe queried at the bounding-box midpoint (`971 K`) naturally sits near the spatial sine peak and can exceed curved STL surface vertices without indicating an API bug, while the `~778–781 K` surface minimum traces directly to boundary undershoot in the 100-epoch checkpoint.
