# Week 2 Independent Physics Audit (Unseen Collocation Verification)

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Auditor:** Samarth (`samarth` branch — Mathematics, Data & Governance)  
**Date:** 18 Dec 2026 (Week 2, Day 14)  
**Audited Model Artifact:** [`pinn/models/aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) (`AeroTwinModel`, `100` epochs, `lr=0.001`)  
**Related Docs:** [`loss_function_audit.md`](loss_function_audit.md) · [`week2_reference_comparison.md`](week2_reference_comparison.md) · [`mid_viva_sync_notes.md`](../reviews/mid_viva_sync_notes.md)

---

## 1. Audit Scope, Reproducibility & Honest Labeling

- **Unseen Collocation Test Set:** Independently generated fresh collocation coordinates (`seed=999`, disjoint from committed `seed=42` [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz)) via [`generate_collocation_points.py`](../../data/scripts/generate_collocation_points.py):
  - `X_int`: `2,000` strictly interior blade points ($t \in (0, 10]\text{ s}$)
  - `X_bc`: `600` surface boundary points (`airfoil: 420`, `root: 90`, `tip: 90`)
  - `X_ic`: `400` initial-condition points strictly at $t = 0.0\text{ s}$
- **Upstream Status Check (`origin/shafi` @ `544b68b`):** Shafi has not yet committed a standalone Day 14 physics audit run on `origin/shafi`, and [`pinn/pinn.py`](../../pinn/pinn.py) still carries missing imports (`models.pinn_model`, `physics.heat_equation`) documented in [`loss_function_audit.md`](loss_function_audit.md). Therefore, this audit independently verifies the active Week 2 checkpoint [`aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) and the modular loss library [`pinn/training/losses.py`](../../pinn/training/losses.py) using [`compare_week2_pinn_reference.py`](../../scripts/eval/compare_week2_pinn_reference.py).
- **Honest Benchmark Labeling:** All comparisons below evaluate against the **analytical rectangular-domain 3D heat benchmark** (`T_ref = 800.0 K`, `A = 250.0 K`, Inconel 718 $\alpha = 3.200 \times 10^{-6}\text{ m}^2/\text{s}$) — **not** a CFD or finite-element solver.

---

## 2. Independent Metrics on Unseen Collocation Points (`seed=999`)

All five Infotact Scientific Integrity metric categories are measured and reported **separately** in physical Kelvin (`K` / `K^2`) and PDE residual units (`(K/s)^2` / `s^-2`):

| Metric Category | Subset (`seed=999`) | Points | MSE (`K^2` or `(K/s)^2`) | MAE (`K`) | RMSE (`K` or `K/s`) | Max Error (`K`) | Rel $L_2$ (Total / $\delta T$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`reference_error` (Interior)** | `X_int` | `2,000` | `22.8586 K^2` | `3.5568` | `4.7811 K` | `22.3551` | `0.005619` / `7.14%` |
| **`pde_residual_mse` (Interior)** | `X_int` | `2,000` | `10.8766 (K/s)^2` (`4.3506e-05 s^-2` norm) | — | `3.2980 K/s` | — | — |
| **`bc_error` (All Surface)** | `X_bc` | `600` | `40.7021 K^2` | `4.4872` | `6.3798 K` | `24.0201` | `0.007691` / `13.05%` |
| `bc_error` (`airfoil`, tag `0`) | `X_bc[0]` | `420` | `23.2247 K^2` | `3.4970` | `4.8192 K` | `19.7848` | — |
| `bc_error` (`root`, tag `1`) | `X_bc[1]` | `90` | `92.1897 K^2` | `7.8835` | `9.6015 K` | `24.0201` | — |
| `bc_error` (`tip`, tag `2`) | `X_bc[2]` | `90` | `70.7760 K^2` | `5.7120` | `8.4128 K` | `21.8073` | — |
| **`ic_error` ($t = 0.0\text{ s}$)** | `X_ic` | `400` | `100.3134 K^2` | `8.4196` | `10.0157 K` | `28.1157` | `0.011394` / `9.82%` |
| `pde_residual_mse` (BC / IC slices) | `X_bc` / `X_ic` | `600` / `400` | `13.8140` / `26.8514 (K/s)^2` | — | — | — | — |

*(Note: `sensor_mse` is identical to `reference_error` here because no separate physical sensor observations exist in Week 2; mock/noisy sensor MSE will be tracked separately starting Week 3 Day 16.)*

---

## 3. Physical Consistency & Frontend Observation Verification

During Week 2 integration testing, Shahab observed:
- Single-point time-series chart predictions of **`~1040 K` (`t=0`), `~971 K` (`t=5`), `~886 K` (`t=10`)**, while the 3D blade STL surface at `t=5` spanned **`~778 to 967 K`**.

Independent evaluation of [`aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) confirms this behavior quantitatively:
- **AABB Center (`(-0.0330, 0.0185, 0.010)`):** Predicted **`[1039.96, 971.04, 886.25] K`** at `t = [0, 5, 10] s` (analytical reference: `[1050.00, 946.75, 886.14] K`).
- **Unique STL Surface Vertices (`2,360` points at `t = 5.0 s`):** Predicted **`[777.67, 967.17] K`** (analytical reference: `[800.00, 944.31] K`).
- **Why `971 K > 967 K`:** The chart queries the **interior/center** point where the sinusoidal thermal distribution peaks, whereas the 3D Three.js mesh renders only the **outer surface vertices** closer to the domain boundaries. Physically, an interior point of a cooling solid is expected to remain hotter than the outer surface. The slight overshoot below `800 K` (`777.67 K`) and above `946.75 K` (`971.04 K`) reflects the `~4.8–10.0 K` approximation error of the initial `100`-epoch benchmark checkpoint before full `L_BC`/`L_IC`/`L_PDE` training.

---

## 4. Audit Conclusions & Week 3 Entry Conditions

1. **Reproducibility & Separation:** ✅ Verified on unseen `seed=999` collocation points; all error metrics are cleanly separated without blending.
2. **Code Integration Gap (`pinn/pinn.py`):** ⚠️ [`pinn/pinn.py`](../../pinn/pinn.py) still needs to be consolidated onto [`pinn/model.py`](../../pinn/model.py) + [`pinn/training/losses.py`](../../pinn/training/losses.py) (with `tau = 10.0 s` PDE scaling and `L_BC`/`L_IC` active on [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz)) so Week 2 physics training replaces the initial `100`-epoch checkpoint cleanly.
3. **Hotspot Summary:** Errors remain highest at `t = 0` (`ic_error RMSE = 10.02 K`) and at the `root`/`tip` faces (`RMSE = 9.60 K` / `8.41 K`), confirming the Day 12–13 recommendation to train with $w_{\text{BC}} = 2.0$, $w_{\text{IC}} = 2.0$, and dimensionless $\tau \hat{r}_{\text{PDE}}$.

---

## 5. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-18 | Samarth | `samarth` | Completed independent unseen-point (`seed=999`) Week 2 physics audit and verified surface vs. interior predictions — Day 14 deliverable |
