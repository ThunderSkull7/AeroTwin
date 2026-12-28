# Inverse Thermal Conductivity ($k$) PDE Formulation & Constraints

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Mathematics, Data & Governance)  
**Date:** 19 Dec 2026 (Week 3, Day 15)  
**Related Docs:** [`governing_pde.md`](governing_pde.md) · [`notation_and_parameters.md`](notation_and_parameters.md) · [`pde_residual_verification.md`](pde_residual_verification.md) · [`loss_function_audit.md`](../audits/loss_function_audit.md) · [`backend-requirements.md`](../api/backend-requirements.md)  
**Target PINN Module:** [`pinn/training/losses.py`](../../pinn/training/losses.py) · [`pinn/model.py`](../../pinn/model.py)

---

## 1. Inverse Problem Statement

In Week 3, AeroTwin extends from forward temperature prediction ($k$ known) to **inverse parameter discovery**: given sparse, potentially noisy thermocouple/sensor measurements $\{(x_i, y_i, z_i, t_i, T_{\text{obs}, i})\}_{i=1}^{N_{\text{sens}}}$ over the 3D blade and $t \in [0, 10]\text{ s}$, jointly train the neural field $\hat{T}_\theta(\hat{x}, \hat{y}, \hat{z}, \hat{t})$ and recover the unknown effective thermal conductivity $k$ [$\text{W/(m}\cdot\text{K)}$].

---

## 2. Explicit Dependence of the PDE Residual on $k$

Starting from the general control-volume energy balance with Fourier's law $\mathbf{q} = -k \nabla T$ in [`governing_pde.md`](governing_pde.md), under isotropic, constant effective properties and zero internal heat generation ($q''' = 0$):

$$\rho c_p \frac{\partial T}{\partial t} = k \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right)$$

### 2.1 Volumetric Energy Residual ($\text{W/m}^3$)

$$r_{\text{PDE}}(x, y, z, t; k) := \rho c_p \frac{\partial T}{\partial t} - k \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right) \qquad [\text{W/m}^3]$$

### 2.2 Temperature-Rate Form ($\text{K/s}$)

Dividing through by the positive volumetric heat capacity $\rho c_p > 0$ ($\alpha(k) = k / (\rho c_p)$):

$$r_{\text{PDE}}^{(T)}(x, y, z, t; k) := \frac{\partial T}{\partial t} - \frac{k}{\rho c_p} \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right) \qquad [\text{K/s}]$$

### 2.3 Dimensionless Normalized Residual (for [`pinn/training/losses.py`](../../pinn/training/losses.py))

With normalized coordinates $\hat{\mathbf{X}} \in [-1, 1]^4$ (`scale_u = s_u = 2 / delta_u`), normalized output $T = T_{\text{ref}} + \Delta T\,\hat{T}$ ($T_{\text{ref}} = 800.0\text{ K}$, $\Delta T = 500.0\text{ K}$), and characteristic time window $\tau = \Delta t = 10.0\text{ s}$:

$$\hat{r}_{\text{PDE}}(\hat{\mathbf{X}}; k) = s_t \frac{\partial \hat{T}}{\partial \hat{t}} - \frac{k}{\rho c_p}\left(s_x^2 \frac{\partial^2 \hat{T}}{\partial \hat{x}^2} + s_y^2 \frac{\partial^2 \hat{T}}{\partial \hat{y}^2} + s_z^2 \frac{\partial^2 \hat{T}}{\partial \hat{z}^2}\right) \qquad [\text{s}^{-1}]$$

$$\tilde{r}_{\text{PDE}}(\hat{\mathbf{X}}; k) = \tau \, \hat{r}_{\text{PDE}}(\hat{\mathbf{X}}; k) \qquad [\text{dimensionless}]$$

Using $\mathcal{L}_{\text{PDE}}(k, \theta) = \frac{1}{N_f}\sum_{j=1}^{N_f} \big(\tilde{r}_{\text{PDE}}(\hat{\mathbf{X}}_j; k)\big)^2$ keeps $\mathcal{L}_{\text{PDE}}$ dimensionless (`1`) and balanced against $\mathcal{L}_{\text{data}}$, $\mathcal{L}_{\text{BC}}$, and $\mathcal{L}_{\text{IC}}$ per [`loss_function_audit.md`](../audits/loss_function_audit.md).

*(Note on Robin BC coupling: If convective boundary conditions $-k\,\nabla T \cdot \mathbf{n} = h\,(T - T_\infty(t))$ are active on $\Gamma_{\text{airfoil}}$ with known $h$, $k$ also enters $r_{\text{airfoil}}^{\text{Robin}}$ linearly as $k(\nabla T_\theta \cdot \mathbf{n})$.)*

---

## 3. Fixed Known Parameters vs. Trainable Inverse Parameter

| Symbol | Name | Role in Week 3 | Value / Bounds | SI Unit |
|---|---|---|---|---|
| **$\rho$** | Material density | **Fixed known** | `8190.0` (Inconel 718 @ 298 K) | `kg/m³` |
| **$c_p$** | Specific heat capacity | **Fixed known** | `435.0` (Inconel 718 @ 298 K) | `J/(kg·K)` |
| **$\rho c_p$** | Volumetric heat capacity | **Fixed known** | `3,562,650.0` | `J/(m³·K)` |
| **$\Omega, \partial\Omega, t$** | Blade STL bounds & time horizon | **Fixed known** | `turbine_blade.stl` bbox, $t \in [0, 10]$ | `m`, `s` |
| **$T_{\text{ref}}, \Delta T$** | Output scaling constants | **Fixed known** | `800.0`, `500.0` | `K` |
| **IC / BC specs** | Initial & boundary conditions | **Fixed known** | Per [`ic_bc_specifications.md`](ic_bc_specifications.md) | `K` / flux |
| **$k$** | **Effective thermal conductivity** | **Trainable inverse parameter** | Bounded $k \in [5.0,\; 40.0]$ (default truth `11.4`) | `W/(m·K)` |
| **$\alpha(k)$** | Derived thermal diffusivity | **Derived function of $k$** | $\alpha(k) = k / (\rho c_p)$ | `m²/s` |

---

## 4. Identifiability Condition (Why $\rho$ and $c_p$ Must Remain Fixed)

1. **Scale Degeneracy of Homogeneous Conduction:**
   With $q''' = 0$ and temperature observations $T_{\text{obs}}$, the PDE depends on $(k, \rho, c_p)$ **only through the single ratio** $\alpha = \frac{k}{\rho c_p}$. For any multiplier $c > 0$:
   $$r_{\text{PDE}}(x,y,z,t; c k, c\rho, c_p) = c\,r_{\text{PDE}}(x,y,z,t; k, \rho, c_p) = 0$$
   and Dirichlet/Neumann BCs and ICs are invariant to $(k, \rho, c_p) \mapsto (ck, c\rho, c_p)$. Consequently, optimizing $k, \rho, c_p$ simultaneously creates an infinite manifold of equivalent solutions and makes $k$ **non-identifiable**.
2. **Bijective Recovery with Fixed $\rho c_p$:**
   Holding $\rho = 8190.0\text{ kg/m}^3$ and $c_p = 435.0\text{ J/(kg}\cdot\text{K)}$ fixed ($\rho c_p = 3{,}562{,}650.0\text{ J/(m}^3\cdot\text{K)}$) makes $k = \rho c_p\,\alpha$ uniquely recoverable from transient temperature data.
3. **Excitation Requirement (Transient Curvature):**
   In the temperature-rate residual $T_t - \frac{k}{\rho c_p}\nabla^2 T = 0$, $k$ is identifiable only when the sampled thermal field exhibits non-zero transient spatial curvature ($\nabla^2 T \neq 0$ and $T_t \neq 0$). At thermal steady state ($\nabla^2 T = 0, T_t = 0$), the PDE residual vanishes identically for every $k > 0$, destroying gradient signal $\partial \mathcal{L}_{\text{PDE}} / \partial k$. Therefore, mock sensors in Day 16 must span the early-to-mid transient decay window where $\nabla^2 T$ is large.

---

## 5. Positivity-Enforcing Parameterization for PyTorch (for Shafi)

Training an unconstrained `nn.Parameter(k)` can step into $k \le 0$ (backward-in-time ill-posed heat diffusion) when gradients spike early in optimization. Three smooth parameterizations enforce $k(\theta_k) > 0$:

| Parameterization | Formula | Range | Derivative $dk/d\theta_k$ | Assessment |
|---|---|---|---|---|
| **Exponential** | $k = \exp(\theta_k)$ | $(0, \infty)$ | $k$ | Simple, positive, but unbounded above (can overshoot on noisy sensors) |
| **Shifted Softplus** | $k = k_{\min} + \text{softplus}(\theta_k)$ | $(k_{\min}, \infty)$ | $\sigma(\theta_k) \in (0, 1)$ | Smooth, linear gradient near target, but unbounded above |
| **Bounded Sigmoid (Recommended)** | $k = k_{\min} + (k_{\max} - k_{\min})\,\sigma(\theta_k)$ | $(k_{\min}, k_{\max})$ | $(k_{\max}-k_{\min})\sigma(\theta_k)(1-\sigma(\theta_k))$ | **Strictly positive AND bounded inside superalloy range `[5.0, 40.0] W/(m·K)`** |

### 5.1 Recommended Bounded Sigmoid Setup (`[5.0, 40.0] W/(m·K)`)

With $k_{\min} = 5.0\text{ W/(m}\cdot\text{K)}$ and $k_{\max} = 40.0\text{ W/(m}\cdot\text{K)}$:
- Initialize from an arbitrary `initial_k` (matching `POST /api/v1/inverse` in [`backend-requirements.md`](../api/backend-requirements.md)), distinct from `k_true = 11.4` to test genuine convergence:
  $$\theta_k^{(0)} = \ln\!\left(\frac{k_{\text{init}} - k_{\min}}{k_{\max} - k_{\text{init}}}\right)$$
  For example, $k_{\text{init}} = 20.0\text{ W/(m}\cdot\text{K)} \implies \theta_k^{(0)} = -0.287682$ ($\frac{dk}{d\theta_k}\big|_0 = 8.5714$) and $k_{\text{init}} = 15.0\text{ W/(m}\cdot\text{K)} \implies \theta_k^{(0)} = -0.916291$ ($\frac{dk}{d\theta_k}\big|_0 = 7.1429$).
- **Optimizer Tip:** Use a separate parameter group for $\theta_k$ (e.g., `lr_k = 1e-2` with Adam, vs. `lr_net = 1e-3` for `AeroTwinModel`) because $\theta_k$ is a single global scalar receiving averaged residual gradients.

### 5.2 Reference PyTorch Snippet (Compatible with [`pinn/training/losses.py`](../../pinn/training/losses.py))

```python
import math
import torch
import torch.nn as nn

RHO_FIXED = 8190.0  # kg/m^3 (Inconel 718, fixed)
C_P_FIXED = 435.0   # J/(kg*K) (Inconel 718, fixed)
RHO_CP_FIXED = RHO_FIXED * C_P_FIXED  # 3,562,650.0 J/(m^3*K)

class ConductivityParameter(nn.Module):
    """Positivity- and bounds-preserving trainable thermal conductivity k [W/(m*K)]."""

    def __init__(self, initial_k: float = 20.0, k_min: float = 5.0, k_max: float = 40.0) -> None:
        super().__init__()
        if not (k_min < initial_k < k_max):
            raise ValueError(f"initial_k={initial_k} must lie strictly inside ({k_min}, {k_max}).")
        self.k_min = k_min
        self.k_max = k_max
        p0 = (initial_k - k_min) / (k_max - k_min)
        self.theta_k = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32))

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(self.theta_k)
        alpha = k / RHO_CP_FIXED
        return k, alpha
```

> **Logging Requirement:** During inverse training, log recovered `k` (`W/(m·K)`), derived `alpha` (`m²/s`), and separate `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, and `reference_error` at every checkpoint interval.

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-19 | Samarth | `samarth` | Derived inverse conductivity PDE formulation, identifiability proof, and bounded positivity parameterization — Week 3 Day 15 deliverable |


## 7. Backend implementation note (28 Dec 2026)

The backend inverse trainer implements the dimensionless optimization terms specified in §2.3:

- Sensor, boundary, and initial temperature MSE are divided by `DELTA_T²`.
- The trainer's PDE residual is reported in K/s. Its squared loss is multiplied by `(DT / DELTA_T)²`, which is the squared dimensionless residual `DT * r / DELTA_T`.
- History/API metrics retain raw physical-unit sensor MSE (K²) and PDE residual MSE (K²/s²); only the optimization terms are nondimensionalized.
- Boundary and initial-condition losses are included only when their corresponding coordinate and target-temperature arrays are supplied. The backend currently supplies no invented BC/IC target data.

This implements the documented normalization but does not by itself establish conductivity identifiability for arbitrary sensor layouts or validate training convergence. Runtime evaluation against the frozen benchmark protocol remains necessary.
