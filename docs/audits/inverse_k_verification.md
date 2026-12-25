# Inverse Thermal Conductivity ($k$) Verification Report

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Verification & Data Governance)  
**Date:** 22 Dec 2026 (Week 3, Day 17)  
**Generator:** [`scripts/eval/evaluate_inverse_k.py`](../../scripts/eval/evaluate_inverse_k.py)  
**Machine-Readable Summary:** [`docs/audits/inverse_k_verification.json`](inverse_k_verification.json)  
**Contract / Formulation:** [`docs/mathematics/inverse_conductivity_formulation.md`](../mathematics/inverse_conductivity_formulation.md) · [`docs/api/backend-requirements.md`](../api/backend-requirements.md)

---

## 1. Repository Readiness & Honest Scope Disclosure

- **External PyTorch inverse PINN checkpoint/history status:** None committed yet on `main`, `origin/shafi`, `origin/sairam`, or `origin/shahab` as of evaluation time (`pinn/` currently holds only the Week-2 forward checkpoint [`aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth)).
- **Verification strategy used today:** Because Samarth's scope excludes modifying `pinn/`, `evaluate_inverse_k.py` supports `--history-json` for immediate drop-in verification once Shafi pushes his inverse trainer, **and** verifies two reproducible baselines directly today:
  1. **Frozen Week-2 Forward Checkpoint Baseline:** Holds [`aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) network weights fixed and optimizes bounded-sigmoid $k(\theta_k) \in [5, 40]\text{ W/(m}\cdot\text{K)}$ over the PDE residual on [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz).
  2. **Pure-NumPy Physics-Informed Joint Surrogate Baseline:** Trains a `4 -> 96 -> 1` sinusoidal PINN jointly with bounded-sigmoid $k(\theta_k)$ (Adam warm-up + L-BFGS-B with analytic PDE/data gradients) across all four Day 16 mock sensor datasets (`clean`, `noise_0p5k`, `noise_1p0k`, `noise_2p0k`), strictly labeled as an independent NumPy surrogate rather than Shafi's PyTorch MLP.

---

## 2. Ground-Truth Recovery & Separate Loss Breakdown

Ground-truth conductivity is **$k_{\text{true}} = 11.4000\text{ W/(m}\cdot\text{K)}$** (Inconel 718, with fixed $\rho = 8190.0\text{ kg/m}^3$, $c_p = 435.0\text{ J/(kg}\cdot\text{K)}$, $k_{\text{init}} = 20.0\text{ W/(m}\cdot\text{K)}$).
`sensor_mse`, `pde_residual_mse`, and parameter errors are logged separately below:

| Run / Dataset | Method | $\sigma_{\text{noise}}$ [K] | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE Residual MSE [(K/s)²] | Tail Std [W/(m·K)] | Stability |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sensors_clean.npz` | Frozen Week-2 Checkpoint + Bounded-Sigmoid Adam on theta_k | 0.0 | **9.3383** | 2.0617 | 18.09% | 134.1861 | 8.9730 | 0.00000 | `STABLE` |
| `sensors_clean.npz` | Joint Sinusoidal PINN (4->96->1, Adam+1000 L-BFGS-B) | 0.0 | **10.9996** | 0.4004 | 3.51% | 0.5462 | 0.0952 | 0.02471 | `STABLE` |
| `sensors_noise_0p5k.npz` | Joint Sinusoidal PINN (4->96->1, Adam+1000 L-BFGS-B) | 0.5 | **10.9652** | 0.4348 | 3.81% | 0.7542 | 0.1001 | 0.00433 | `STABLE` |
| `sensors_noise_1p0k.npz` | Joint Sinusoidal PINN (4->96->1, Adam+1000 L-BFGS-B) | 1.0 | **11.1560** | 0.2440 | 2.14% | 1.3811 | 0.1033 | 0.03788 | `STABLE` |
| `sensors_noise_2p0k.npz` | Joint Sinusoidal PINN (4->96->1, Adam+1000 L-BFGS-B) | 2.0 | **11.0191** | 0.3809 | 3.34% | 3.9059 | 0.1134 | 0.02397 | `STABLE` |

### Key Findings from Section 2

- **Joint inverse PINN recovery (2.14%–3.81% error across 0–2 K noise):** Starting from $k_{\text{init}} = 20.0\text{ W/(m}\cdot\text{K)}$ (+75.4% above truth), the joint physics-informed surrogate converges cleanly into **$10.97\text{–}11.16\text{ W/(m}\cdot\text{K)}$**.
- **Noise floor separates cleanly in `sensor_mse`:** Observed `sensor_mse` scales strictly with injected Gaussian noise variance ($\sigma^2 = 0.0, 0.25, 1.0, 4.0\text{ K}^2 \implies$ observed `0.55, 0.75, 1.38, 3.91 K²`), whereas `pde_residual_mse` stays tightly bounded (`0.095–0.113 (K/s)²`), confirming the PDE regularizer separates smooth thermal curvature from zero-mean sensor noise.
- **Why freezing the Week-2 checkpoint under-predicts $k$ (`9.34 W/(m·K)`, 18.09% error):** The committed 100-epoch Week-2 forward checkpoint has `sensor_mse = 134.19 K²` on the Day 16 probe set and smoothed spatial second derivatives $\nabla^2 T$; holding neural weights $\theta$ fixed forces $\alpha$ downward (`9.34 W/(m·K)`), confirming why Week 3 requires **joint** $(\theta, \theta_k)$ optimization.

---

## 3. Epoch / Iteration Convergence Stability & Oscillation Detection

Stability thresholds evaluated over the final 20% of optimization steps (`STABLE` requires `tail_k_std <= 0.05 W/(m·K)` and `tail_k_ptp <= 0.15 W/(m·K)`):

| Run ID | Steps | Tail Window | Tail Std [W/(m·K)] | Tail Peak-to-Peak [W/(m·K)] | Mean Step $|\Delta k|$ | Runtime [s] | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `frozen_ckpt_sensors_clean` | 500 | last 100 | 0.000000 | 0.000000 | 0.000000 | 0.06 | `STABLE` |
| `sin_pinn_sensors_clean` | 1300 | last 260 | 0.024707 | 0.072804 | 0.000296 | 7.94 | `STABLE` |
| `sin_pinn_sensors_noise_0p5k` | 1300 | last 260 | 0.004331 | 0.012416 | 0.000075 | 8.44 | `STABLE` |
| `sin_pinn_sensors_noise_1p0k` | 1300 | last 260 | 0.037880 | 0.116824 | 0.000464 | 8.57 | `STABLE` |
| `sin_pinn_sensors_noise_2p0k` | 1300 | last 260 | 0.023966 | 0.072130 | 0.000280 | 7.56 | `STABLE` |

### Selected Trajectory Snapshots (`clean` Joint Surrogate vs. Frozen Checkpoint)

#### `frozen_ckpt_sensors_clean` (Frozen Week-2 Checkpoint + Bounded-Sigmoid Adam on theta_k)

| Step | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE Residual MSE [(K/s)²] | Total Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.0000 | 8.6000 | 75.44% | 134.1861 | 57.6810 | 2.307242e-02 |
| 50 | 9.9289 | 1.4711 | 12.90% | 134.1861 | 9.1225 | 3.648992e-03 |
| 125 | 9.3353 | 2.0647 | 18.11% | 134.1861 | 8.9730 | 3.589196e-03 |
| 250 | 9.3383 | 2.0617 | 18.09% | 134.1861 | 8.9730 | 3.589195e-03 |
| 375 | 9.3383 | 2.0617 | 18.09% | 134.1861 | 8.9730 | 3.589195e-03 |
| 450 | 9.3383 | 2.0617 | 18.09% | 134.1861 | 8.9730 | 3.589195e-03 |
| 500 | 9.3383 | 2.0617 | 18.09% | 134.1861 | 8.9730 | 3.589195e-03 |

#### `sin_pinn_sensors_clean` (Joint Sinusoidal PINN (4->96->1, Adam+1000 L-BFGS-B))

| Step | $\hat{k}$ [W/(m·K)] | $|\hat{k}-k_{\text{true}}|$ | Rel. Error [%] | Sensor MSE [K²] | PDE Residual MSE [(K/s)²] | Total Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.0000 | 8.6000 | 75.44% | 53434.3132 | 5199.3017 | 4.217102e+00 |
| 130 | 13.6916 | 2.2916 | 20.10% | 13.8197 | 2.5474 | 1.580121e-03 |
| 325 | 13.0508 | 1.6508 | 14.48% | 4.9171 | 0.8471 | 5.438661e-04 |
| 650 | 11.6853 | 0.2853 | 2.50% | 1.5487 | 0.3194 | 1.980051e-04 |
| 975 | 10.9383 | 0.4617 | 4.05% | 0.7870 | 0.1441 | 9.739438e-05 |
| 1170 | 10.9565 | 0.4435 | 3.89% | 0.5794 | 0.1171 | 7.831216e-05 |
| 1300 | 10.9996 | 0.4004 | 3.51% | 0.5462 | 0.0952 | 6.821463e-05 |

