# Week 2 Initial PINN vs. Analytical Reference Comparison

**Project:** AeroTwin — PINN Thermal Digital Twin  
**Author:** Samarth (`samarth` branch — Mathematics, Data & Governance)  
**Date:** 17 Dec 2026 (Week 2, Day 13)  
**Evaluated Checkpoint:** `pinn/models/aerotwin_physical_benchmark.pth` (`AeroTwinModel`, `100` epochs, `lr=0.001`)  
**Reference Truth:** Exact separable 3D transient heat analytical solution (`T_ref=800.0 K`, `A=250.0 K`, Inconel 718 $\alpha = 3.200 \times 10^{-6}\text{ m}^2/\text{s}$)

> **Scientific Integrity Note:** All accuracy metrics (`MAE`, `RMSE`, `Rel L2`, `Max Error`) and physics residuals (`PDE Residual MSE/RMS`) are reported separately below. This benchmark compares against an analytical box-domain heat solution (`analytical_rectangular_domain_heat_equation`), not a CFD solver.

---

## 1. Overall Held-Out Grid Performance (`t ∈ [0, 10] s`)

Evaluated on `13,182` held-out grid coordinates (`13 × 13 × 13` spatial grid × `6` timestamps):

| Metric | Value | Units |
|---|---:|---|
| **MAE** | `4.6901` | `K` |
| **RMSE** | `6.5392` | `K` |
| **Relative $L_2$ Error (total $T$ in K)** | `0.007857` (`0.786%`) | dimensionless |
| **Relative $L_2$ Error (perturbation $\delta T = T - 800\text{ K}$)** | `0.125326` (`12.53%`) | dimensionless |
| **Max Pointwise Error** | `30.8228` | `K` |
| **PDE Residual MSE (physical)** | `10.9174` | `(K/s)^2` |
| **PDE Residual RMS (physical)** | `3.3041` | `K/s` |
| **PDE Residual MSE (normalized $\hat{r}_{\text{PDE}}$)** | `4.3669e-05` | `s^-2` |

**Worst Pointwise Error Location:** `30.823 K` at `(x=-0.067045 m, y=-0.000997 m, z=0.020000 m, t=2.00 s)` (`T_pred=769.18 K` vs. `T_exact=800.00 K`).

---

## 2. Time-Step Breakdown Across `0–10 s`

| Timestamp `t` (s) | MAE (K) | RMSE (K) | Rel $L_2$ (total K) | Rel $L_2$ ($\delta T$) | Max Error (K) | PDE Residual MSE `(K/s)^2` | PDE Residual RMS `(K/s)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `9.1023` | `10.9989` | `0.012909` | `14.03%` | `30.3205` | `18.5909` | `4.3117` |
| `2.0` | `4.8230` | `6.5840` | `0.007822` | `10.39%` | `30.8228` | `12.6564` | `3.5576` |
| `4.0` | `3.8979` | `5.6613` | `0.006792` | `11.06%` | `27.8358` | `9.2678` | `3.0443` |
| `6.0` | `3.3689` | `4.7756` | `0.005775` | `11.55%` | `23.0777` | `7.8918` | `2.8092` |
| `8.0` | `2.9569` | `3.8177` | `0.004646` | `11.42%` | `15.6722` | `7.4404` | `2.7277` |
| `10.0` | `3.9912` | `4.7762` | `0.005843` | `17.68%` | `13.0391` | `9.6568` | `3.1075` |

---

## 3. Spatial Region & Error Hotspot Analysis

| Spatial Region | Points | MAE (K) | RMSE (K) | Max Error (K) | PDE Residual MSE `(K/s)^2` |
|---|---:|---:|---:|---:|---:|
| Interior core (`max(|x_hat,y_hat,z_hat|) < 0.7`) | `4,374` | `3.4660` | `4.8238` | `23.2330` | `11.7008` |
| Outer shell (`0.7 <= max(|x_hat,y_hat,z_hat|) < 1.0`) | `3,612` | `3.5332` | `4.4454` | `13.6589` | `8.6460` |
| Domain boundary faces (`max(|x_hat,y_hat,z_hat|) == 1.0`) | `5,196` | `6.5247` | `8.6694` | `30.8228` | `11.8368` |
| Leading-edge proximity (`x_hat <= -0.7`) | `2,028` | `5.4085` | `7.3287` | `30.8228` | `7.6640` |
| Trailing-edge proximity (`x_hat >= 0.7`) | `2,028` | `5.6757` | `7.6625` | `29.2947` | `6.6950` |
| Root/tip span ends (`|z_hat| >= 0.8`) | `4,056` | `5.7663` | `7.8112` | `30.8228` | `15.4229` |

### Blade STL Collocation Domain Check (`sample_collocation.npz`)

- **STL Interior (`N_f=8,000`):** MAE `3.4687 K`, RMSE `4.6897 K`, Max Error `25.2612 K`, PDE Residual MSE `10.7557 (K/s)^2` (`RMS 3.2796 K/s`).
- **STL Boundary (`N_b=2,400`):** MAE `4.4621 K`, RMSE `6.2958 K`, Max Error `27.1164 K`, PDE Residual MSE `13.1985 (K/s)^2`.
- **STL Initial (`N_0=1,600`, $t=0$):** MAE `8.2995 K`, RMSE `9.8921 K`, Max Error `28.0170 K`.

---

## 4. Key Findings & Tuning Recommendations for Shafi (`shafi` Branch)

1. **Elevated Initial-Time & Boundary/Edge Error:** Pointwise error peaks at $t = 0.0\text{ s}$ (`MAE = 9.10 K`, `RMSE = 11.00 K`) and on domain boundary faces (`RMSE = 8.67 K` vs. interior core `4.82 K`), with worst error `30.82 K` at a domain corner (`x=-0.067045, y=-0.000997, z=0.02`). Perturbation relative $L_2$ rises to `17.68%` at $t = 10.0\text{ s}$ as the thermal signal decays.
2. **Non-Zero PDE Residual (`10.92 (K/s)^2`, `RMS = 3.30 K/s`):** Although total-Kelvin relative $L_2$ looks small (`0.79%` due to the `800 K` offset), perturbation relative $L_2$ is `12.53%` and PDE residual peaks at `18.59 (K/s)^2` ($t=0$) and `15.42 (K/s)^2` at the root/tip span ends (`|z_hat| >= 0.8`) where $(2/\Delta z)^2 = 10{,}000\text{ m}^{-2}$ amplifies curvature error.
3. **Recommended Week 2/3 Training Adjustments:**
   - Train on [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz) using [`pinn/training/losses.py`](../../pinn/training/losses.py) with explicit $\mathcal{L}_{\text{PDE}}$, $\mathcal{L}_{\text{BC}}$, and $\mathcal{L}_{\text{IC}}$ terms.
   - Apply dimensionless PDE scaling $\tau = 10.0\text{ s}$ (`(tau * r_pde_norm)^2`) and recommended weights ($w_{\text{data}}=1.0, w_{\text{PDE}}=1.0, w_{\text{BC}}=2.0, w_{\text{IC}}=2.0$) from [`loss_function_audit.md`](loss_function_audit.md) to reduce $t=0$ and boundary/edge error.
   - Increase training budget beyond `100` epochs (`1000–3000` Adam steps with cosine/ReduceLROnPlateau schedule) once physics losses are active.

---

## 5. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-17 | Samarth | `samarth` | Evaluated initial Week 2 PINN checkpoint against analytical reference across 0–10 s and spatial regions — Day 13 deliverable |
