# Standardized PDE Notation, Material Parameters, and Scaling Conventions

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 07 Dec 2026 (Week 1, Day 3)  
**Related Docs:** [`governing_pde.md`](governing_pde.md) · [`geometry_provenance.md`](../data-governance/geometry_provenance.md)  
**Aligned Code:** [`pinn/pinn.py`](../../pinn/pinn.py) · [`frontend/src/features/viewer/ThreeViewport.jsx`](../../frontend/src/features/viewer/ThreeViewport.jsx)

---

## 1. Purpose

This document locks in **one unified symbol, variable-name, and unit standard** across all four AeroTwin tracks:

- **Mathematics & Data (`samarth`):** PDE derivations, collocation generators, synthetic benchmarks, physics audits.
- **PINN Architecture (`shafi`):** PyTorch autograd, model inputs/outputs, loss functions, inverse $k$ training.
- **Backend & API (`sairam`):** JSON request/response payloads, input validation, SQLite run logging.
- **Frontend & 3D UI (`shahab`):** Three.js blade viewer, temperature heatmap legends, 0–10 s time slider, metric charts.

---

## 2. Unified Symbol-to-Code Mapping

### 2.1 Spatio-Temporal Coordinates & Axis Alignment

| Math Symbol | Python / PyTorch (`pinn/`, `data/`) | API JSON Key (`backend/`) | UI Label (`frontend/`) | SI Unit | Domain / Notes |
|---|---|---|---|---|---|
| $x$ | `x` | `x` | `X (Chord, m)` | `m` | Blade chord axis: $x \in [-0.067045,\; 0.001000]$ on `turbine_blade.stl` |
| $y$ | `y` | `y` | `Y (Thickness, m)` | `m` | Blade camber/thickness axis: $y \in [-0.000997,\; 0.038000]$ on `turbine_blade.stl` |
| $z$ | `z` | `z` | `Z (Span, m)` | `m` | Blade root-to-tip span axis: $z \in [0.000000,\; 0.020000]$ (root $z=0$, tip $z=0.02$) |
| $t$ | `t` | `t` | `Time (s)` | `s` | Transient window $t \in [0.0,\; 10.0]$ |
| $\mathbf{X} = (x, y, z, t)$ | `X` or `coords` (`shape (N, 4)`) | `coordinates` | — | `(m, m, m, s)` | Matches `X = torch.cat((x, y, z, t), dim=1)` in `pinn/pinn.py` |
| $\hat{x}, \hat{y}, \hat{z}, \hat{t}$ | `x_hat`, `y_hat`, `z_hat`, `t_hat` | `x_norm`, `y_norm`, `z_norm`, `t_norm` | — | `dimensionless` | Normalized inputs in $[-1, 1]$ (default) |
| $\hat{\mathbf{X}}$ | `X_hat` (`shape (N, 4)`) | — | — | `dimensionless` | Direct input to `AeroTwinModel.forward(X_hat)` |

> **Axis Alignment Note:** In [`governing_pde.md`](governing_pde.md), the Laplacian $\nabla^2 T = T_{xx} + T_{yy} + T_{zz}$ is rotation-invariant. With [`turbine_blade.stl`](../../data/meshes/turbine_blade.stl) selected on Day 2, the raw STL orientation defines **$z$ as the span axis** ($z=0$ root, $z=0.02\text{ m}$ tip) and **$(x, y)$ as the airfoil cross-section plane**. All tracks use this native STL orientation consistently.

### 2.2 Field Variable & Normalization Constants

| Math Symbol | Python / PyTorch (`pinn/`, `data/`) | API JSON Key (`backend/`) | UI Label (`frontend/`) | SI Unit | Notes |
|---|---|---|---|---|---|
| $T(x, y, z, t)$ | `T` | `temperature_k` | `Temperature (K)` | `K` | Physical absolute temperature |
| $T_{\text{pred}}$ | `T_pred` | `predicted_temperature` | `Predicted T (K)` | `K` | Model output in physical Kelvin |
| $T_{\text{exact}}$ | `T_exact` | `reference_temperature` | `Reference T (K)` | `K` | Analytical or numerical reference |
| $T_{\text{obs}}$ | `T_obs` | `sensor_temperature` | `Sensor T (K)` | `K` | Synthetic/mock sensor observation |
| $\hat{T}$ | `T_hat` | — | — | `dimensionless` | Normalized network output in $[-1, 1]$ or $[0, 1]$ |
| $T_{\min}, T_{\max}$ | `T_min`, `T_max` | `t_min_k`, `t_max_k` | `T Min / Max (K)` | `K` | Scale bounds (recommended `[300.0, 1300.0]`) |
| $T_0$ | `T_0` | `initial_temperature_k` | `Initial T₀ (K)` | `K` | Initial temperature at $t = 0\text{ s}$ |

### 2.3 Material & Physics Parameters

| Math Symbol | Python / PyTorch (`pinn/`, `data/`) | API JSON Key (`backend/`) | UI Label (`frontend/`) | SI Unit | Notes |
|---|---|---|---|---|---|
| $k$ | `k` | `thermal_conductivity` | `k [W/(m·K)]` | `W/(m·K)` | Trainable `nn.Parameter` in Week 3 inverse problem |
| $\rho$ | `rho` | `density` | `ρ [kg/m³]` | `kg/m³` | Fixed known constant |
| $c_p$ | `c_p` | `specific_heat` | `cₚ [J/(kg·K)]` | `J/(kg·K)` | Fixed known constant |
| $\alpha = \dfrac{k}{\rho c_p}$ | `alpha` | `thermal_diffusivity` | `α [m²/s]` | `m²/s` | Derived diffusivity (note: fix `"aplha"` typo in `pinn/pinn.py` line 16) |

### 2.4 Derivatives, Residuals, Loss Terms & Audit Metrics

| Math Symbol | Python / PyTorch | API JSON Key | UI Label | SI Unit |
|---|---|---|---|---|
| $\partial T / \partial t$ | `T_t` | `dT_dt` | `∂T/∂t (K/s)` | `K/s` |
| $\partial T / \partial x,\; \partial T / \partial y,\; \partial T / \partial z$ | `T_x`, `T_y`, `T_z` | `dT_dx`, `dT_dy`, `dT_dz` | `∇T (K/m)` | `K/m` |
| $\partial^2 T / \partial x^2,\; \partial^2 T / \partial y^2,\; \partial^2 T / \partial z^2$ | `T_xx`, `T_yy`, `T_zz` | — | `∇²T (K/m²)` | `K/m²` |
| $r_{\text{PDE}} = T_t - \alpha(T_{xx}+T_{yy}+T_{zz})$ | `r_pde` | `pde_residual` | `PDE Residual (K/s)` | `K/s` |
| $\mathcal{L}_{\text{data}},\; \mathcal{L}_{\text{PDE}},\; \mathcal{L}_{\text{BC}},\; \mathcal{L}_{\text{IC}},\; \mathcal{L}_{\text{total}}$ | `L_data`, `L_pde`, `L_bc`, `L_ic`, `L_total` | `loss_data`, `loss_pde`, `loss_bc`, `loss_ic`, `loss_total` | Separate loss curves | — |
| $w_{\text{data}},\; w_{\text{PDE}},\; w_{\text{BC}},\; w_{\text{IC}}$ | `w_data`, `w_pde`, `w_bc`, `w_ic` | `loss_weights` | — | — |
| Sensor MSE, PDE Residual MSE, BC Error, IC Error, Reference Error | `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, `reference_error` | `metrics.{sensor_mse, pde_residual_mse, bc_error, ic_error, reference_error}` | Individual metric cards | `K²` / `(K/s)²` |

> **Scientific Integrity Rule:** Per the project SOP, `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, and `reference_error` must always be logged and displayed **separately**—never collapsed into a single blended error number.

---

## 3. Turbine Blade Material Parameters & Temperature Bounds (SI Units)

Nickel-based superalloys are standard for high-pressure gas turbine blades. For the **core forward problem** (constant material properties), AeroTwin uses **Inconel 718 (298 K baseline)** as the primary default; elevated-temperature Inconel 718 and cast/single-crystal turbine alloys (CMSX-4, Inconel 738LC) are provided for sensitivity checks and Week 3 inverse recovery ranges.

| Material / Condition | $k$ [W/(m·K)] | $\rho$ [kg/m³] | $c_p$ [J/(kg·K)] | $\alpha = \frac{k}{\rho c_p}$ [m²/s] | Role in AeroTwin |
|---|---:|---:|---:|---:|---|
| **Inconel 718 (298 K / 25 °C)** | **11.4** | **8,190** | **435** | **$3.200 \times 10^{-6}$** | **Primary forward-problem default** |
| Inconel 718 (873 K / 600 °C) | 20.6 | 8,070 | 645 | $3.958 \times 10^{-6}$ | Elevated-temperature sensitivity reference |
| CMSX-4 (Single-crystal, ~298 K) | 11.0 | 8,750 | 440 | $2.857 \times 10^{-6}$ | Alternative high-pressure turbine alloy |
| Inconel 738LC (Cast blade, ~298 K) | 11.0 | 8,115 | 430 | $3.152 \times 10^{-6}$ | Alternative cast blade alloy |

### 3.1 Physical Temperature & Parameter Bounds

- **Operating Temperature Range (Validation & Normalization):**
  - Minimum physical bound: $T_{\min} = 300\text{ K}$ (~27 °C, ambient / cooled root baseline)
  - Maximum physical bound: $T_{\max} = 1300\text{ K}$ (~1027 °C, hot-gas airfoil surface exposure, well below nickel superalloy incipient melting $\approx 1533\text{–}1609\text{ K}$)
  - API sanity range for request/response validation (`backend/`): reject unphysical predictions or sensor inputs outside $[200\text{ K},\; 2000\text{ K}]$ or containing `NaN`/`Inf`.
- **Inverse Problem Identifiability (Week 3):**
  - Because the core PDE depends on $\rho, c_p, k$ only through $\alpha = k / (\rho c_p)$ when $q''' = 0$, attempting to train $k$, $\rho$, and $c_p$ simultaneously is non-identifiable.
  - Therefore, **$\rho$ and $c_p$ remain fixed** at their reference constants while **$k$ is the sole trainable material parameter**, constrained to positive physical bounds $k \in [5.0,\; 40.0]\text{ W/(m}\cdot\text{K)}$ during inverse optimization.

---

## 4. Coordinate & Temperature Normalization + Chain-Rule Scaling

### 4.1 Recommended Convention: Symmetric `[-1, 1]` Scaling

Because `AeroTwinModel` in [`pinn/pinn.py`](../../pinn/pinn.py) uses `nn.Tanh()` activations (whose output and optimal input sensitivity sit centered around $0$), the standard AeroTwin convention maps every physical input $u \in [u_{\min}, u_{\max}]$ to $\hat{u} \in [-1, 1]$:

$$\hat{u} = \frac{2u - (u_{\max} + u_{\min})}{\Delta u}, \qquad u = \frac{\Delta u}{2}\hat{u} + \frac{u_{\max} + u_{\min}}{2}, \qquad \Delta u = u_{\max} - u_{\min}$$

Applied to the four independent variables $(x, y, z, t)$:

$$\hat{x} = \frac{2x - (x_{\max}+x_{\min})}{\Delta x}, \quad \hat{y} = \frac{2y - (y_{\max}+y_{\min})}{\Delta y}, \quad \hat{z} = \frac{2z - (z_{\max}+z_{\min})}{\Delta z}, \quad \hat{t} = \frac{2t - (t_{\max}+t_{\min})}{\Delta t} = \frac{t}{5} - 1$$

*(Note: If a synthetic benchmark such as `pinn/pinn.py` uses unit-cube normalization $\tilde{u} = (u - u_{\min})/\Delta u \in [0, 1]$ instead of $[-1, 1]$, replace every factor $2/\Delta u$ below with $1/\Delta u$.)*

### 4.2 Output Temperature Scaling

To keep network outputs $\mathcal{O}(1)$ rather than $\mathcal{O}(10^3)\text{ K}$:

$$\hat{T} = \frac{T - T_{\text{ref}}}{\Delta T}, \qquad T = T_{\text{ref}} + \Delta T \, \hat{T}$$

with $T_{\text{ref}} = \frac{1}{2}(T_{\min} + T_{\max}) = 800\text{ K}$ and $\Delta T = \frac{1}{2}(T_{\max} - T_{\min}) = 500\text{ K}$ (so $T \in [300, 1300]\text{ K} \iff \hat{T} \in [-1, 1]$).

### 4.3 Exact Chain-Rule Derivative Factors

Let the neural network represent $\hat{T}(\hat{x}, \hat{y}, \hat{z}, \hat{t})$. By the chain rule:

$$\frac{\partial T}{\partial t} = \Delta T \left(\frac{2}{\Delta t}\right) \frac{\partial \hat{T}}{\partial \hat{t}}$$

$$\frac{\partial T}{\partial x} = \Delta T \left(\frac{2}{\Delta x}\right) \frac{\partial \hat{T}}{\partial \hat{x}}, \qquad \frac{\partial^2 T}{\partial x^2} = \Delta T \left(\frac{2}{\Delta x}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{x}^2}$$

(and identically for $y$ with $\Delta y$ and $z$ with $\Delta z$).

Substituting into the core PDE residual $r_{\text{PDE}} = \frac{\partial T}{\partial t} - \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right)$:

$$r_{\text{PDE}} = \Delta T \left[ \frac{2}{\Delta t}\frac{\partial \hat{T}}{\partial \hat{t}} - \alpha \left( \left(\frac{2}{\Delta x}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{x}^2} + \left(\frac{2}{\Delta y}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{y}^2} + \left(\frac{2}{\Delta z}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{z}^2} \right) \right]$$

For **dimensionless residual loss training** (preventing $\Delta T^2 = 2.5 \times 10^5\text{ K}^2$ from inflating $\mathcal{L}_{\text{PDE}}$ relative to normalized data/BC/IC losses), divide $r_{\text{PDE}}$ by $\Delta T$ (or compute the residual directly on $\hat{T}$):

$$\hat{r}_{\text{PDE}} = \frac{r_{\text{PDE}}}{\Delta T} = \frac{2}{\Delta t}\frac{\partial \hat{T}}{\partial \hat{t}} - \alpha \left[ \left(\frac{2}{\Delta x}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{x}^2} + \left(\frac{2}{\Delta y}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{y}^2} + \left(\frac{2}{\Delta z}\right)^2 \frac{\partial^2 \hat{T}}{\partial \hat{z}^2} \right] \quad [\text{s}^{-1}]$$

### 4.4 Concrete Scaling Constants for `turbine_blade.stl` & $t \in [0, 10]\text{ s}$

Using the Day 2 raw bounding box of [`data/meshes/turbine_blade.stl`](../../data/meshes/turbine_blade.stl):

| Variable | Min | Max | Span $\Delta u$ | 1st-Deriv Factor $\frac{2}{\Delta u}$ | 2nd-Deriv Factor $\left(\frac{2}{\Delta u}\right)^2$ | $\alpha_{\text{Inconel 718}} \cdot \left(\frac{2}{\Delta u}\right)^2$ |
|---|---:|---:|---:|---:|---:|---:|
| $x$ (`m`) | `-0.067045` | `0.001000` | `0.068045` | `29.3923 m⁻¹` | `863.9081 m⁻²` | `2.764 × 10⁻³ s⁻¹` |
| $y$ (`m`) | `-0.000997` | `0.038000` | `0.038997` | `51.2860 m⁻¹` | `2630.2534 m⁻²` | `8.416 × 10⁻³ s⁻¹` |
| $z$ (`m`) | `0.000000` | `0.020000` | `0.020000` | `100.0000 m⁻¹` | `10000.0000 m⁻²` | `3.200 × 10⁻² s⁻¹` |
| $t$ (`s`) | `0.000000` | `10.000000` | `10.000000` | `0.2000 s⁻¹` | — | — |

> **Why this matters:** Notice that omitting the $(2/\Delta z)^2 = 10{,}000\text{ m}^{-2}$ chain-rule factor causes the $z$-diffusion term to be underweighted by four orders of magnitude. With the scaling factors applied, all normalized residual terms sit cleanly in the $\mathcal{O}(10^{-3}\text{–}10^{-1})\text{ s}^{-1}$ range.

### 4.5 Reference PyTorch Autograd Pattern (for Shafi)

```python
# X_hat: shape (N, 4), columns [x_hat, y_hat, z_hat, t_hat] in [-1, 1], requires_grad=True
T_hat = model(X_hat)  # shape (N, 1)

grad_T_hat = torch.autograd.grad(
    T_hat, X_hat, grad_outputs=torch.ones_like(T_hat), create_graph=True
)[0]

T_x_hat = grad_T_hat[:, 0:1]
T_y_hat = grad_T_hat[:, 1:2]
T_z_hat = grad_T_hat[:, 2:3]
T_t_hat = grad_T_hat[:, 3:4]

T_xx_hat = torch.autograd.grad(T_x_hat, X_hat, grad_outputs=torch.ones_like(T_x_hat), create_graph=True)[0][:, 0:1]
T_yy_hat = torch.autograd.grad(T_y_hat, X_hat, grad_outputs=torch.ones_like(T_y_hat), create_graph=True)[0][:, 1:2]
T_zz_hat = torch.autograd.grad(T_z_hat, X_hat, grad_outputs=torch.ones_like(T_z_hat), create_graph=True)[0][:, 2:3]

sx, sy, sz, st = 2.0 / delta_x, 2.0 / delta_y, 2.0 / delta_z, 2.0 / delta_t
r_pde_norm = st * T_t_hat - alpha * (sx**2 * T_xx_hat + sy**2 * T_yy_hat + sz**2 * T_zz_hat)
```

---

## 5. Cross-Track Integration Notes

- **Shafi (`pinn/`):** Current `pinn/pinn.py` tests a `[0, 1]^4` toy domain with `alpha = 0.01` and data-only `MSELoss`. When moving to Day 4–5 and Week 2, adopt the `[-1, 1]` normalization and chain-rule factors in Section 4, and add `T_ref` / `delta_T` denormalization when returning physical Kelvin `T_pred`.
- **Sai Ram (`backend/`):** Use the exact JSON field names in Section 2 (`x, y, z, t`, `predicted_temperature`, `thermal_conductivity`, `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, `reference_error`) and enforce physical coordinate bounds + `[200, 2000] K` sanity checks.
- **Shahab (`frontend/`):** `ThreeViewport.jsx` initializes the camera at `(0, 1.5, 4)` with `near = 0.1`. Because `turbine_blade.stl` spans only `0.068 m × 0.039 m × 0.020 m` in raw meters, center and scale/frame the loaded mesh to the viewport (keeping physical meters in tooltips/legends as `K` and `m`).

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-07 | Samarth | `samarth` | Standardized cross-track symbols, superalloy SI parameter table, and chain-rule scaling factors — Day 3 deliverable |
