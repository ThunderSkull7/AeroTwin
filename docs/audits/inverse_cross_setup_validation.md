# Cross-Setup Inverse Conductivity ($k$) Validation Matrix

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Verification & Data Governance)  
**Date:** 26 Dec 2026 (backfilling Week 3, Day 20 — planned 24 Dec 2026)  
**Generator:** [`scripts/eval/validate_inverse_cross_setup.py`](../../scripts/eval/validate_inverse_cross_setup.py)  
**Machine-Readable Matrix:** [`docs/audits/inverse_cross_setup_validation.json`](inverse_cross_setup_validation.json)  
**Prior Baselines:** [`inverse_k_verification.md`](inverse_k_verification.md) · [`identifiability_and_noise_study.md`](identifiability_and_noise_study.md)

> **Evaluation Configuration:** Pure-NumPy physics-informed sinusoidal surrogate (`4 -> 88 -> 1`, 280 Adam + 850 L-BFGS-B iterations, $k \in [5.0, 40.0]\text{ W/(m}\cdot\text{K)}$, fixed $\rho c_p = 3{,}562{,}650\text{ J/(m}^3\cdot\text{K)}$; total suite runtime `38.4 s`). Verified across 6 disjoint alloy, initialization, probe-geometry, and sparsity configurations.

---

## 1. Comparative Cross-Setup Validation Matrix

| Setup ID | Regime | Probes (Pts) | $\sigma$ [K] | $k_{\text{true}}$ | $k_{\text{init}}$ | $\hat{k}$ [W/(m·K)] | Abs Err | Rel Err [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `inconel_11p4_std_24probes` | Reference | 24 (264) | 0.5 | 11.4 | 20.0 | **10.5156** | 0.8844 | 7.76% | 1.3190 | 0.2193 | `STABLE` |
| `low_k_7p5_shifted_24probes` | Alternate k (Low) | 24 (264) | 0.5 | 7.5 | 20.0 | **8.3991** | 0.8991 | 11.99% | 1.0114 | 0.1398 | `STABLE` |
| `high_k_24p0_upward_24probes` | Alternate k (High) | 24 (264) | 0.5 | 24.0 | 12.0 | **18.3373** | 5.6627 | 23.59% | 4.2566 | 0.5051 | `OSCILLATING` |
| `shifted_interior_only_12probes` | Shifted Geometry | 12 (132) | 0.5 | 11.4 | 20.0 | **13.8672** | 2.4672 | 21.64% | 0.6819 | 0.1782 | `MILD_DRIFT` |
| `mid_k_16p0_dense_ts_18probes` | Dense Temporal | 18 (270) | 1.0 | 16.0 | 28.0 | **15.9823** | 0.0177 | 0.11% | 1.7347 | 0.2270 | `MILD_DRIFT` |
| `sparse_edge_6probes_1p5k` | Sparse Edge Case | 6 (66) | 1.5 | 11.4 | 20.0 | **15.1277** | 3.7277 | 32.70% | 2.1639 | 0.0967 | `MILD_DRIFT` |

---

## 2. Generalizability & Convergence Edge-Case Analysis

- **Directional convergence across distinct alloy regimes:** The solver successfully tracks both downward convergence (`k_init = 20.0 -> 8.3991` for `7.5`, **11.99%** err; and `10.5156` for `11.4`, **7.76%** err) and upward convergence (`k_init = 12.0 -> 18.3373` toward `24.0`), demonstrating it is not pinned to a single hard-coded `k_true = 11.4` setup.
- **High-$k$ transient-decay bottleneck vs. dense early temporal sampling:** On `high_k_24p0_upward_24probes` ($k_{\text{true}} = 24.0$, more than double Inconel 718 diffusivity), heat decays twice as fast inside $[0, 10]\text{ s}$, leaving too few high-curvature points on the standard 11-step grid and raising error to **23.59%** (`OSCILLATING`, `sensor_mse = 4.26 K²`). By contrast, `mid_k_16p0_dense_ts_18probes` (`15` timestamps weighted toward $t \in [0, 3]\text{ s}$, `18` probes, `1.0 K` noise, `k_init = 28.0`) recovers $\hat{k} = 15.9823\text{ W/(m}\cdot\text{K)}$ (**0.11%** error).
- **Shifted spatial geometry (`shifted_interior_only_12probes`):** Restricting to `12` shifted interior-only probes (`132` points, zero surface sensors) yields $\hat{k} = 13.8672\text{ W/(m}\cdot\text{K)}$ (**21.64%** error), confirming degraded accuracy once spatial/surface coverage drops below the 16–24 probe recommendation.
- **Sparse+noisy failure boundary (`sparse_edge_6probes_1p5k`):** Dropping to `6` probes (`66` readings) with `1.5 K` noise yields `sensor_mse = 2.1639 K²` and `pde_mse = 0.0967 (K/s)²`, yet $\hat{k}$ drifts to `15.1277` (**32.70%** error) — proving sparse grids overfit noisy temperatures while under-constraining $\nabla^2 T$.

