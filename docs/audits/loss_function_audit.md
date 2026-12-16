# Composite PINN Loss Function, Dimensional & Weighting Audit

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Auditor:** Samarth (`samarth` branch — Mathematics, Data & Governance)  
**Target Module:** [`pinn/pinn.py`](../../pinn/pinn.py) (`ba31a4a` / `63e646a`) · [`pinn/model.py`](../../pinn/model.py) · [`pinn/tests/test_pinn.py`](../../pinn/tests/test_pinn.py)  
**Date:** 16 Dec 2026 (Week 2, Day 12)  
**Audit Status:** **ACTION REQUIRED BEFORE DAY 13 TRAINING** (Dimensional Imbalance + Missing BC/IC Losses + Missing Submodule Imports)

---

## 1. Executive Summary

A formal mathematical and dimensional audit of Shafi's composite PINN loss implementation in [`pinn/pinn.py`](../../pinn/pinn.py) against [`notation_and_parameters.md`](../mathematics/notation_and_parameters.md), [`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md), [`pde_residual_verification.md`](../mathematics/pde_residual_verification.md), and [`physical_benchmark_adapter.py`](../../backend/app/inference/physical_benchmark_adapter.py) identified **five critical issues**:

1. **Dimensional Unit Mismatch & Gradient Imbalance:** `train_week2_pinn` sums raw Kelvin `Data MSE` [$\text{K}^2$] and raw `Physics MSE` [$(\text{K/s})^2$] with equal default weights `1.0` (`lines 63–64, 335–336, 368`), causing data-loss gradients to dominate PDE-residual gradients by $\mathcal{O}(10^2\text{–}10^4\times)$.
2. **Missing $\mathcal{L}_{\text{BC}}$ and $\mathcal{L}_{\text{IC}}$ Terms:** `dde.data.TimePDE` (`lines 312–320`) receives only `[data_bc]` (`PointSetBC`). Although `num_boundary=500` and `num_initial=500` are passed, no DeepXDE `BC` or `IC` objects are attached, so **boundary and initial conditions are not enforced or logged**.
3. **Cuboid vs. Turbine Blade Geometry:** `TimePDE` samples a rectangular `dde.geometry.Cuboid` (`line 301`) rather than the validated STL collocation bundle [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz).
4. **Uncommitted Imports & Broken Unit Tests:** `pinn/pinn.py` imports `models.pinn_model` and `physics.heat_equation` (`lines 28–36`), neither of which exists in the repository; `pinn/tests/test_pinn.py` fails to collect because `ALPHA, DT, DX, analytical_temperature, calculate_physics_residual` were removed from `pinn/pinn.py`.
5. **Architecture & Output Scaling Divergence from Backend Contract:** `pinn/pinn.py` uses `week2_hidden_layers=(64, 64, 64, 64)` (`model_type="AeroTwinPINN"`) with dataset-specific `t_mean, t_std` (`lines 56, 322–330`), whereas `AeroTwinModel` (`pinn/model.py`, 3 hidden layers `(64, 64, 64)`) and `PhysicalBenchmarkAdapter` (`strict=True`) expect fixed `[-1, 1]` scaling (`T_ref = 800.0 K`, `delta_T = 500.0 K`).

---

## 2. Term-by-Term Dimensional Audit

The target composite loss for AeroTwin is:

$$\mathcal{L}_{\text{total}} = w_{\text{data}}\mathcal{L}_{\text{data}} + w_{\text{PDE}}\mathcal{L}_{\text{PDE}} + w_{\text{BC}}\mathcal{L}_{\text{BC}} + w_{\text{IC}}\mathcal{L}_{\text{IC}}$$

### 2.1 Current Implementation in `pinn/pinn.py` vs. Required Dimensionless Standard

| Loss Term | Current `pinn/pinn.py` Form | Current Units & Scale | Audit Verdict | Required Dimensionless Formulation |
|---|---|---|---|---|
| **$\mathcal{L}_{\text{data}}$** | `PointSetBC(X_train, T_train)` (`line 306`) on raw Kelvin `T_train` | **$\text{K}^2$** ($\sim 10^4\text{ K}^2$ at `100 K` error) | **FAIL (unit scale)** | $\mathcal{L}_{\text{data}} = \frac{1}{N_{\text{data}}}\sum \left(\frac{T_\theta - T_{\text{obs}}}{\Delta T}\right)^2 = \frac{\text{MSE}_{\text{data}}}{\Delta T^2}$ (**`1`**) |
| **$\mathcal{L}_{\text{PDE}}$** | `make_deepxde_pde(cfg)` (`line 309`); physical $r_{\text{PDE}} = T_t - \alpha\nabla^2 T$ | **$({\text{K/s}})^2$** ($\sim 25\text{ (K/s)}^2$ at `5 K/s` residual) | **FAIL (mixed units)** | $\mathcal{L}_{\text{PDE}} = \frac{1}{N_f}\sum \left(\tau\, \hat{r}_{\text{PDE}}\right)^2 = \left(\frac{\tau}{\Delta T}\right)^2 \text{MSE}_{\text{PDE}}$ (**`1`**) |
| **$\mathcal{L}_{\text{BC}}$** | *Not implemented* (`num_boundary=500` only samples PDE points) | Missing | **FAIL (missing)** | $\frac{1}{N_b}\left(\sum_{\Gamma_{\text{root}}} r_{\text{root}}^2 + \sum_{\Gamma_{\text{airfoil}}} r_{\text{airfoil}}^2 + \sum_{\Gamma_{\text{tip}}} r_{\text{tip}}^2\right)$ (**`1`**) |
| **$\mathcal{L}_{\text{IC}}$** | *Not implemented* (`num_initial=500` only samples PDE points) | Missing | **FAIL (missing)** | $\mathcal{L}_{\text{IC}} = \frac{1}{N_0}\sum_{t=0} \left(\frac{T_\theta(x,y,z,0) - T_0}{\Delta T}\right)^2$ (**`1`**) |
| **$\mathcal{L}_{\text{total}}$** | `1.0 * Data [K^2] + 1.0 * Physics [(K/s)^2]` (`lines 63–64, 368`) | **Inconsistent (`K^2 + K^2/s^2`)** | **FAIL** | Pure dimensionless scalar $\mathcal{O}(10^{-3}\text{–}10^0)$ |

*(Characteristic normalization constants from [`notation_and_parameters.md`](../mathematics/notation_and_parameters.md) & [`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md): $\Delta T = 500.0\text{ K}$, $T_{\text{ref}} = 800.0\text{ K}$, $\tau = t_{\max} - t_{\min} = 10.0\text{ s}$, $L_z = 0.020\text{ m}$.)*

### 2.2 Explicit Dimensionless Boundary Residuals (`bc_mask` from `sample_collocation.npz`)

Using the region tags and outward unit normals $\mathbf{n}$ verified on Day 11:

- **Root Dirichlet (`bc_mask == 1`, $z=0$):** $r_{\text{root}, i} = \dfrac{T_\theta(x_i,y_i,0,t_i) - T_{\text{root}}}{\Delta T}$ (dimensionless)
- **Airfoil Surface (`bc_mask == 0`):**
  - *Convective Robin:* $r_{\text{airfoil}, i}^{\text{Robin}} = \dfrac{k\,(\nabla T_\theta \cdot \mathbf{n}_i) + h\,\big(T_\theta - T_\infty(t_i)\big)}{h\,\Delta T}$ (dimensionless, numerator & denominator both in $\text{W/m}^2$)
  - *Dirichlet Surrogate:* $r_{\text{airfoil}, i}^{\text{Dir}} = \dfrac{T_\theta - T_{\text{BC,airfoil}}}{\Delta T}$ (dimensionless)
- **Tip Neumann (`bc_mask == 2`, $z=L_z$):** $r_{\text{tip}, i} = \dfrac{L_z}{\Delta T}\dfrac{\partial T_\theta}{\partial z}(x_i,y_i,L_z,t_i)$ (dimensionless, $\frac{\text{m}}{\text{K}}\cdot\frac{\text{K}}{\text{m}} = 1$)

### 2.3 Quantified Imbalance Diagnostic

Comparing a representative `100 K` temperature error against a `5 K/s` transient PDE residual:
- **Current raw units (`w_data = 1.0, w_physics = 1.0`):** $\mathcal{L}_{\text{data}} = 10{,}000.0\text{ K}^2$ vs. $\mathcal{L}_{\text{PDE}} = 25.0\text{ (K/s)}^2 \implies$ **`400.0×` data dominance** (ignoring physics constraints during early Adam steps).
- **Non-dimensionalized ($\Delta T = 500\text{ K}, \tau = 10\text{ s}$):** $\mathcal{L}_{\text{data}} = (100/500)^2 = 0.0400$ vs. $\mathcal{L}_{\text{PDE}} = (5 \times 10 / 500)^2 = 0.0100 \implies$ **`4.00×` natural ratio** (both terms $\mathcal{O}(10^{-2})$, well-conditioned for `Adam`).

---

## 3. Recommended Loss Weights & Rationale

### Option A (Recommended): Fully Non-Dimensionalized Loss Training

Compute all four MSE losses in dimensionless form ($\hat{T}, \tau\hat{r}_{\text{PDE}}, r_{\text{BC}}, r_{\text{IC}}$) with initial baseline weights:

| Weight | Recommended Value | Rationale |
|---|---:|---|
| $w_{\text{data}}$ | **`1.0`** | Baseline dimensionless data/sensor anchor ($\mathcal{O}(1)$). |
| $w_{\text{PDE}}$ | **`1.0`** | With $\tau = 10\text{ s}$ included in $\tau \hat{r}_{\text{PDE}}$, PDE gradients match $\mathcal{O}(1)$ scale without drowning out IC/BC. (Sweep `{0.5, 1.0, 2.0}` if residual stalls.) |
| $w_{\text{BC}}$ | **`2.0`** | Slightly elevated (`2.0`) so hot-gas airfoil heating and cooled-root Dirichlet anchoring ($z=0$) do not lag behind interior diffusion across the thin `20 mm` span. |
| $w_{\text{IC}}$ | **`2.0`** | Slightly elevated (`2.0`) to lock $T(x,y,z,0) = 300\text{ K}$ strictly before forward-in-time propagation over $t \in (0, 10]\text{ s}$. |

### Option B (Compatibility Bridge): If Keeping Raw `K^2` / `(K/s)^2` in DeepXDE

If `train_week2_pinn` temporarily keeps raw Kelvin `PointSetBC` (`K^2`) and raw `K/s` `pde_fn` (`(K/s)^2`), scaling equivalence requires:

$$w_{\text{PDE}}^{\text{raw}} = \tau^2 \left(\frac{w_{\text{PDE}}^{\text{norm}}}{w_{\text{data}}^{\text{norm}}}\right) w_{\text{data}}^{\text{raw}} = 100.0 \times w_{\text{data}}^{\text{raw}} \qquad (\text{for } w_{\text{PDE}}^{\text{norm}} = w_{\text{data}}^{\text{norm}} = 1.0)$$

i.e., set **`data_loss_weight = 1.0`** and **`physics_loss_weight = 100.0`** (instead of `1.0`), and scale `BC` / `IC` weights by `1.0` (Dirichlet/IC in `K^2`) or `(Delta_T / (h * Delta_T))^2` equivalents. Option A remains strongly preferred because fixed dimensionless bounds keep Adam step sizes (`lr = 1e-3`) stable across datasets.

---

## 4. Infotact Scientific Integrity Logging Audit

Per the project SOP, **Sensor MSE, PDE Residual MSE, BC Error, IC Error, and Reference Error** must be logged and reported **separately**.

| Required Metric | Current Status in `pinn/pinn.py` | Required Remediation |
|---|---|---|
| `sensor_mse` ($\text{K}^2$) | Logged as `data_loss` / `Data MSE` (`lines 385, 394`) | Rename/alias explicitly as `sensor_mse` when trained on sensor observations |
| `pde_residual_mse` ($(\text{K/s})^2$) | Logged as `physics_loss` / `Physics MSE` (`lines 386, 395`) | Rename/alias as `pde_residual_mse` alongside `final_pde_residual_rms` |
| `bc_error` ($\text{K}^2$ / flux) | **Missing** | Evaluate and log unweighted BC MSE separately on `X_bc` (`bc_mask` regions `0, 1, 2`) |
| `ic_error` ($\text{K}^2$) | **Missing** | Evaluate and log unweighted IC MSE separately on `X_ic` ($t = 0$) |
| `reference_error` ($\text{K}$ / rel $L_2$) | **Missing** (`val_data_loss` only checks 20% CSV split) | Evaluate against independent `T_exact` (`benchmark_3d_heat.npz` or numerical reference) on Day 13 |

---

## 5. Remediation Checklist for Shafi (`shafi` Branch)

Before running the Day 13 reference benchmark comparison:

1. **Restore runnable imports:** Commit missing `models/pinn_model.py` & `physics/heat_equation.py` (or standardize directly on `pinn/model.py`'s `AeroTwinModel` with `T_ref=800.0, delta_T=500.0`) and restore `pinn/tests/test_pinn.py` pass status.
2. **Use validated STL collocation points:** Load `X_int_hat`, `X_bc_hat`, `bc_mask`, `bc_normals`, and `X_ic_hat` from [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz) instead of `dde.geometry.Cuboid`.
3. **Add $\mathcal{L}_{\text{BC}}$ and $\mathcal{L}_{\text{IC}}$:** Attach region-tagged BC and $t=0$ IC losses per [`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md).
4. **Fix unit/weight imbalance:** Adopt dimensionless Option A (`w_data=1.0, w_pde=1.0, w_bc=2.0, w_ic=2.0` with $\tau=10\text{ s}, \Delta T=500\text{ K}$) or set `physics_loss_weight = 100.0` under Option B.
5. **Log all 5 SOP metrics separately** in `history`, console summaries, and checkpoint `metadata`.

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-16 | Samarth | `samarth` | Completed formal dimensional, weighting, and SOP logging audit of `pinn/pinn.py` — Day 12 deliverable |
