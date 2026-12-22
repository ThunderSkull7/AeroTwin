# Inverse Conductivity ($k$) Identifiability & Sensor Noise Sensitivity Study

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Mathematics, Verification & Data Governance)  
**Date:** 22 Dec 2026 (Week 3, Day 18)  
**Generator:** [`scripts/eval/study_identifiability_and_noise.py`](../../scripts/eval/study_identifiability_and_noise.py)  
**Machine-Readable Summary:** [`docs/audits/identifiability_and_noise_study.json`](identifiability_and_noise_study.json)  
**Formulation Basis:** [`docs/mathematics/inverse_conductivity_formulation.md`](../mathematics/inverse_conductivity_formulation.md)

> **Solver & Budget:** Pure-NumPy sinusoidal PINN (`4 -> 80 -> 1`, 250 Adam + 700 L-BFGS-B iterations, $k_{\text{true}} = 11.4000\text{ W/(m}\cdot\text{K)}$, fixed $\rho c_p = 3{,}562{,}650\text{ J/(m}^3\cdot\text{K)}$; total study runtime `86.1 s`).

---

## 1. Sensor Measurement Noise Sensitivity (0.0 K – 5.0 K)

All 24 probes (`264` total readings) with zero-mean Gaussian noise $\mathcal{N}(0, \sigma^2)$ at $k_{\text{init}} = 20.0\text{ W/(m}\cdot\text{K)}$, $(w_{\text{data}}, w_{\text{pde}}) = (10, 1)$:

| Experiment | Points | $\sigma_{\text{noise}}$ | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `clean` | 264 | 0.0 K | **11.3647** | 0.0353 | 0.31% | 0.9142 | 0.1562 | `MILD_DRIFT` |
| `noise_0p5k` | 264 | 0.5 K | **11.2228** | 0.1772 | 1.55% | 1.2469 | 0.1606 | `STABLE` |
| `noise_1p0k` | 264 | 1.0 K | **11.6168** | 0.2168 | 1.90% | 1.8580 | 0.1715 | `STABLE` |
| `noise_2p0k` | 264 | 2.0 K | **11.3231** | 0.0769 | 0.67% | 4.2547 | 0.1488 | `STABLE` |
| `noise_5p0k_stress` | 264 | 5.0 K | **11.3218** | 0.0782 | 0.69% | 19.7771 | 0.2199 | `STABLE` |

## 2. Spatial Sensor Placement Sensitivity

Comparing full-blade coverage against interior-only, airfoil-surface-only, root-clustered ($z \le 0.005\text{ m}$), and single-corner spatial clustering (`noise = 0.5 K` baseline):

| Experiment | Points | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---|
| `well_spread_24_full` | 264 | **11.2228** | 0.1772 | 1.55% | 1.2469 | 0.1606 | `STABLE` |
| `interior_only_16` | 176 | **12.3714** | 0.9714 | 8.52% | 0.5756 | 0.1563 | `STABLE` |
| `surface_only_8` | 88 | **13.8967** | 2.4967 | 21.90% | 0.2633 | 0.0972 | `STABLE` |
| `root_clustered_z_le_0p005` | 99 | **13.9479** | 2.5479 | 22.35% | 0.2506 | 0.0310 | `STABLE` |
| `single_corner_cluster_8` | 88 | **12.9606** | 1.5606 | 13.69% | 0.4088 | 0.1013 | `STABLE` |

## 3. Sensor Count Sensitivity (Farthest-Point Probes, $\sigma = 0.5\text{ K}$)

Testing $N_{\text{probes}} \in \{4, 8, 12, 16, 24\}$ across 11 timestamps ($44$ to $264$ total observations):

| Experiment | Points | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---|
| `4_probes` | 44 | **13.7631** | 2.3631 | 20.73% | 0.2510 | 0.0739 | `STABLE` |
| `8_probes` | 88 | **13.5915** | 2.1915 | 19.22% | 0.3218 | 0.0813 | `STABLE` |
| `12_probes` | 132 | **12.9424** | 1.5424 | 13.53% | 0.5548 | 0.1503 | `STABLE` |
| `16_probes` | 176 | **12.3714** | 0.9714 | 8.52% | 0.5756 | 0.1563 | `STABLE` |
| `24_probes` | 264 | **11.2228** | 0.1772 | 1.55% | 1.2469 | 0.1606 | `STABLE` |

## 4. Initialization Sensitivity ($k_{\text{init}} \in [6, 35]\text{ W/(m}\cdot\text{K)}$)

Evaluating basin-of-attraction robustness on `sensors_noise_0p5k.npz` ($k_{\text{true}} = 11.4$):

| Experiment | Points | $k_{\text{init}}$ | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `k_init_6` | 264 | 6.0 | **6.5567** | 4.8433 | 42.49% | 3.8207 | 0.4924 | `MILD_DRIFT` |
| `k_init_15` | 264 | 15.0 | **10.7355** | 0.6645 | 5.83% | 1.5254 | 0.2203 | `STABLE` |
| `k_init_20` | 264 | 20.0 | **11.2228** | 0.1772 | 1.55% | 1.2469 | 0.1606 | `STABLE` |
| `k_init_35` | 264 | 35.0 | **15.2076** | 3.8076 | 33.40% | 1.6249 | 0.2590 | `OSCILLATING` |

## 5. Loss Weight Balance ($w_{\text{data}}$ vs. $w_{\text{pde}}$) on `sensors_noise_0p5k.npz`

Varying the relative weight ratio $w_{\text{data}} / w_{\text{pde}}$ from $10^3$ (data-dominated) down to $10^{-2}$ (PDE-dominated):

| Experiment | Points | $w_{\text{data}}:w_{\text{pde}}$ | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `w_100_to_0.1` | 264 | `100:0.1` | **8.9636** | 2.4364 | 21.37% | 0.6387 | 5.6436 | `STABLE` |
| `w_10_to_0.1` | 264 | `10:0.1` | **10.6295** | 0.7705 | 6.76% | 0.9544 | 0.9659 | `MILD_DRIFT` |
| `w_10_to_1` | 264 | `10:1` | **11.2228** | 0.1772 | 1.55% | 1.2469 | 0.1606 | `STABLE` |
| `w_1_to_1` | 264 | `1:1` | **12.2612** | 0.8612 | 7.55% | 8.5225 | 0.0784 | `MILD_DRIFT` |
| `w_1_to_10` | 264 | `1:10` | **12.3824** | 0.9824 | 8.62% | 57.2779 | 0.0516 | `OSCILLATING` |
| `w_0.1_to_10` | 264 | `0.1:10` | **13.9787** | 2.5787 | 22.62% | 624.4545 | 0.0192 | `STABLE` |

## 6. Low-Gradient / Near-Steady Identifiability Failure Modes ($\nabla^2 T \approx 0$)

Testing what happens when thermal curvature $\nabla^2 T$ and decay rate $\partial T/\partial t$ vanish or drop near/below the sensor noise floor:

| Experiment | Points | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |
|---|---:|---:|---:|---:|---:|---:|---|
| `zero_curvature_uniform_800K` | 264 | **14.2369** | 2.8369 | 24.89% | 0.0048 | 0.0007 | `STABLE` |
| `weak_excitation_5K_amp_1K_noise` | 264 | **14.2366** | 2.8366 | 24.88% | 0.7019 | 0.0057 | `STABLE` |
| `late_window_t_ge_6p5s` | 72 | **11.0795** | 0.3205 | 2.81% | 0.6904 | 0.1299 | `OSCILLATING` |

---

## 7. Quantitative Findings & Practical Engineering Guidance

### Observed Sensitivity Summary
- **Zero-mean Gaussian noise resilience vs. data-fit floor:** With full 24-probe spatio-temporal coverage (`264` points), i.i.d. zero-mean noise up to `2.0 K` keeps $\hat{k}$ within **1.90%** while `sensor_mse` climbs monotonically with noise variance (up to **4.25 K²** at `2.0 K` and **19.78 K²** at `5.0 K`, where $\hat{k} = 11.32\text{ W/(m}\cdot\text{K)}$, 0.69% error due to smooth spatial averaging across 24 probes).
- **Spatial coverage matters more than raw point count:** Full-spread 24 probes achieve **1.55%** error (`k_hat = 11.22`), whereas root-clustered sensors (`99` pts, $z \le 0.005\text{ m}$) degrade to **22.35%** (`k_hat = 13.95`) and single-corner clustering (`88` pts) degrades to **13.69%** (`k_hat = 12.96`).
- **Initialization & loss-balance sensitivity:** Starting too close to the lower sigmoid bound (`k_init = 6.0` $\to$ `6.56`, **42.49%** error) or extreme upper bound (`k_init = 35.0` $\to$ `15.21`, **33.40%** error, `OSCILLATING`) shows local trapping within a fixed 950-step budget; similarly, `w_pde`-dominated weighting (`0.1:10`) collapses `pde_mse` (`0.0192`) at the expense of blowing up `sensor_mse` (**624.45 K²**, **22.62%** error).
- **Deceptive low-residual trap when $\nabla^2 T \approx 0$:** In `zero_curvature_uniform_800K`, both `sensor_mse` (**0.0048 K²**) and `pde_residual_mse` (**0.0007 (K/s)²**) vanish, yet $\hat{k}$ stalls at **14.24 W/(m·K)** (**24.89%** error) because $\partial \mathcal{L}_{\text{PDE}} / \partial k \propto \nabla^2 T \equiv 0$. Weak excitation (`weak_excitation_5K_amp_1K_noise`) similarly stalls at **14.24** (**24.88%** error), while late-window-only sampling (`late_window_t_ge_6p5s`) triggers `OSCILLATING` late-iteration behavior.

### Recommended Production & Training Guidelines for AeroTwin

| Design Axis | Practical Recommendation | Rationale from Study |
|---|---|---|
| **Minimum Sensor Count** | **$\ge 16$ 3D probes** ($\ge 176$ spatio-temporal samples for $< 10\%$ error); **24 probes recommended** for $< 2\text{–}4\%$ accuracy | Across Section 3, 4–12 probes show `13.5%–20.7%` error under 0.5 K noise; 16 probes drop error to `8.52%` and 24 probes achieve `1.55%`. |
| **Spatial Placement** | **3D farthest-point span + interior/surface mix** (root, mid-span, tip; suction & pressure chord + core interior) | Avoid root-only clustering ($z \le 0.005\text{ m}$) or one-corner arrays; curvature along all three second-derivative axes ($T_{xx}, T_{yy}, T_{zz}$) suppresses directional bias. |
| **Temporal Sampling** | Emphasize **early-to-mid transient ($t \in [0, 5]\text{ s}$)** plus anchor points out to `10 s` | Peak $|T_t|$ and $|\nabla^2 T|$ occur early; late near-steady samples alone suffer from SNR collapse. |
| **Loss Weight Balance** | **$w_{\text{data}} : w_{\text{pde}} \approx 10 : 1$** in AeroTwin's normalized dimensionless formulation (acceptable band `[1:1, 10:1]`) | Excessive $w_{\text{data}} \gg w_{\text{pde}}$ (`100:0.1`) starves the $k$ gradient; excessive $w_{\text{pde}} \gg w_{\text{data}}$ (`0.1:10`) pulls the field toward overly smooth/low-amplitude solutions and spikes `sensor_mse`. |
| **Initialization & Bounds** | Bounded sigmoid **$k \in [5.0, 40.0]\text{ W/(m}\cdot\text{K)}$**, fixed $\rho c_p$, test multiple $k_{\text{init}}$ (e.g., `15, 20, 30`) | Prevents negative $k$ instability and catches flat-loss / local-minima traps via multi-start agreement. |
