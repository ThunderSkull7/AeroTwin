# Governing PDE: 3D Transient Heat Conduction in a Turbine Blade

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 05 Dec 2026 (Week 1, Day 1)  
**Scope:** Core AeroTwin physics — 3D transient heat equation over a 0–10 s window; isotropic, constant-property form without internal heat generation. Thermal-stress and coupled Navier–Stokes extensions require explicit mentor approval.

---

## 1. First-Principles Derivation

### 1.1 Energy Conservation on a Control Volume

Consider an arbitrary control volume $V$ with closed boundary surface $S$ inside the solid turbine blade material. The first law of thermodynamics (conservation of energy) states that the rate of change of internal energy in $V$ equals the net rate of heat added to $V$ plus the rate of internal heat generation in $V$:

$$\frac{d}{dt} \int_V \rho c_p T  dV = -\oint_S \mathbf{q} \cdot \mathbf{n}  dS + \int_V q'''  dV$$

where:
- $\rho$ = density, [kg/m³]
- $c_p$ = specific heat capacity, [J/(kg·K)]
- $T$ = temperature, [K]
- $\mathbf{q}$ = heat flux vector, [W/m²]
- $\mathbf{n}$ = outward unit normal
- $q'''$ = volumetric heat generation rate, [W/m³]

### 1.2 Fourier's Law of Heat Conduction

$$\mathbf{q} = -k \nabla T$$

where $k$ = thermal conductivity, [W/(m·K)]. The minus sign reflects that heat flows down the temperature gradient (from hot to cold).

### 1.3 Divergence Theorem

Replace the surface flux with a volume flux:

$$\oint_S \mathbf{q} \cdot \mathbf{n}  dS = \int_V \nabla \cdot \mathbf{q}  dV = \int_V \nabla \cdot (-k \nabla T)  dV = -\int_V \nabla \cdot (k \nabla T)  dV$$

### 1.4 Local (Differential) Form of the General Heat Equation

Substitute into the energy balance:

$$\int_V \rho c_p \frac{\partial T}{\partial t}  dV = \int_V \nabla \cdot (k \nabla T)  dV + \int_V q'''  dV$$

Since the control volume $V$ is arbitrary, the integrands must be equal:

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + q''' \quad \text{(General 3D transient heat equation)}$$

### 1.5 Core AeroTwin Scope: Isotropic, Constant Properties, No Internal Generation

For the AeroTwin core scope we assume:
1. **Isotropic material** — $k$ is a scalar.
2. **Constant properties** — $\rho$, $c_p$, $k$ independent of position and time.
3. **No internal heat generation** — $q''' = 0$.

With these, $\nabla \cdot (k \nabla T) = k \nabla^2 T$, giving:

$$\rho c_p \frac{\partial T}{\partial t} = k \nabla^2 T$$

Dividing by $\rho c_p$ and defining the **thermal diffusivity** $\alpha = \dfrac{k}{\rho c_p}$:

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right) \quad \text{(Core AeroTwin PDE)}$$

---

## 2. Variables, Parameters, and Units

### 2.1 Independent Variables (PINN inputs)

| Symbol | Name | Dimension | SI Unit | Physical Range |
|--------|------|-----------|---------|----------------|
| $x$ | coordinate (chord/span) | [L] | m | blade domain bounds |
| $y$ | coordinate (span) | [L] | m | blade domain bounds |
| $z$ | coordinate (thickness) | [L] | m | blade domain bounds |
| $t$ | time | [T] | s | $t \in [0, 10]$ |

### 2.2 Dependent Variable (PINN output)

| Symbol | Name | Dimension | SI Unit |
|--------|------|-----------|---------|
| $T(x,y,z,t)$ | temperature field | [K] | K |

### 2.3 Material Parameters (constant for the forward problem)

| Symbol | Name | Unit | Representative value (Inconel 718, ~25 °C) |
|--------|------|------|------|
| $k$ | thermal conductivity | W/(m·K) | 11.4 |
| $\rho$ | density | kg/m³ | 8190 |
| $c_p$ | specific heat capacity | J/(kg·K) | 435 |
| $\alpha = \dfrac{k}{\rho c_p}$ | thermal diffusivity | m²/s | $3.2 \times 10^{-6}$ |

> **Note:** Real alloys (Inconel 718, CMSX-4, Nimonic) have temperature-dependent $k$, $\rho$, $c_p$. For the forward problem we evaluate them at a representative temperature; the inverse problem (Week 3) recovers an effective $k$ while $\rho$ and $c_p$ stay fixed, avoiding the $\alpha = k/(\rho c_p)$ scale ambiguity.

### 2.4 Derived Quantities (for PINN autograd / residual computation)

| Symbol | Expression | Dimension | SI Unit |
|--------|------------|-----------|---------|
| $T_t = \dfrac{\partial T}{\partial t}$ | temporal derivative | K/s | K/s |
| $T_x = \dfrac{\partial T}{\partial x}$ (similarly $T_y$, $T_z$) | first derivatives | K/m | K/m |
| $T_{xx} = \dfrac{\partial^2 T}{\partial x^2}$ (similarly $T_{yy}$, $T_{zz}$) | second derivatives | K/m² | K/m² |

---

## 3. SI Dimensional Consistency Check

### 3.1 Left-Hand Side: $\rho c_p \dfrac{\partial T}{\partial t}$

| Factor | Dimension |
|--------|-----------|
| $\rho$ | [M/L³] |
| $c_p$ | [L²/(T²·K)] |
| $\dfrac{\partial T}{\partial t}$ | [K/T] |
| **Product** | [M/(L·T³)] = **W/m³** |

### 3.2 Right-Hand Side: $\nabla \cdot (k \nabla T) + q'''$

| Term | Dimension |
|------|-----------|
| $k \nabla T$ | [W/m²] (heat flux) |
| $\nabla \cdot (k \nabla T)$ | [M/(L·T³)] = **W/m³** |
| $q'''$ | [M/(L·T³)] = **W/m³** |

### 3.3 Reduced Form: $\dfrac{\partial T}{\partial t} = \alpha \nabla^2 T$

| Term | Dimension |
|------|-----------|
| $\dfrac{\partial T}{\partial t}$ | [K/T] = **K/s** |
| $\alpha = \dfrac{k}{\rho c_p}$ | [L²/T] = m²/s |
| $\nabla^2 T$ | [K/L²] = K/m² |
| $\alpha \nabla^2 T$ | [K/T] = **K/s** |

✅ **Both sides of the reduced PDE have dimension K/s — dimensionally consistent.**

---

## 4. Domain and Time Window

- **Spatial domain** $\Omega \subset \mathbb{R}^3$: volume enclosed by the imported turbine blade mesh.
- **Time domain**: $t \in [0, 10]$ s (10-second transient window).
- **Boundary** $\partial\Omega$: region-specific boundary conditions (hot-gas exposure on the airfoil surface, fixed temperature at the blade root, etc.) — see the IC/BC specification document.

---

## 5. Normalization and Scaling Conventions

For PINN training stability, inputs are normalized. With physical bounds
$x \in [x_{\min}, x_{\max}]$, $y \in [y_{\min}, y_{\max}]$, $z \in [z_{\min}, z_{\max}]$, $t \in [0, 10]$.

### 5.1 Normalized Coordinates

$$\hat{x} = \frac{2x - (x_{\max} + x_{\min})}{\Delta x}, \quad \hat{y} = \frac{2y - (y_{\min} + y_{\max})}{\Delta y}, \quad \hat{z} = \frac{2z - (z_{\min} + z_{\max})}{\Delta z}, \quad \hat{t} = \frac{t}{5} - 1$$

where $\Delta x = x_{\max} - x_{\min}$, $\Delta y = y_{\max} - y_{\min}$, $\Delta z = z_{\max} - z_{\min}$. All normalized coordinates lie in $[-1, 1]$.

### 5.2 Chain-Rule Scaling Factors

First derivatives:
$$\frac{\partial T}{\partial x} = \frac{\partial T}{\partial \hat{x}} \frac{\partial \hat{x}}{\partial x} = \frac{2}{\Delta x}\frac{\partial T}{\partial \hat{x}}$$

Second derivatives:
$$\frac{\partial^2 T}{\partial x^2} = \left( \frac{2}{\Delta x} \right)^2 \frac{\partial^2 T}{\partial \hat{x}^2}$$

Time:
$$\frac{\partial T}{\partial t} = \frac{\partial T}{\partial \hat{t}} \frac{\partial \hat{t}}{\partial t} = \frac{1}{5}\frac{\partial T}{\partial \hat{t}}$$

### 5.3 Transformed PDE Residual (normalized coordinates)

The core PDE residual is $r_{\text{PDE}} = T_t - \alpha (T_{xx} + T_{yy} + T_{zz})$. Substituting the chain-rule factors:

$$r_{\text{PDE}} = \frac{1}{5}\frac{\partial T}{\partial \hat{t}} - \alpha \left[ \left(\frac{2}{\Delta x}\right)^2 \frac{\partial^2 T}{\partial \hat{x}^2} + \left(\frac{2}{\Delta y}\right)^2 \frac{\partial^2 T}{\partial \hat{y}^2} + \left(\frac{2}{\Delta z}\right)^2 \frac{\partial^2 T}{\partial \hat{z}^2} \right]$$

**Implementation note for Shafi (PINN track):** these scaling factors must be applied exactly as shown when computing autograd derivatives in normalized coordinates; otherwise the residual will not vanish on the analytical benchmark.

---

## 6. Core Scope Assumptions Summary

| Assumption | Status |
|------------|--------|
| 3D transient heat conduction | ✅ Included (core) |
| Isotropic, constant $k$, $\rho$, $c_p$ | ✅ Included (forward problem) |
| No internal heat generation ($q''' = 0$) | ✅ Included |
| Temperature-dependent properties | ❌ Excluded (forward); effective $k$ targeted in inverse |
| Thermal radiation | ❌ Excluded (convection BC only) |
| Coupled fluid flow (Navier–Stokes) | ❌ Excluded (requires mentor approval) |
| Thermal stress / structural coupling | ❌ Excluded (requires mentor approval) |
| Rotational effects (centrifugal, Coriolis) | ❌ Excluded |

---

## 7. References

1. Incropera, F. P., DeWitt, D. P., Bergman, T. L., & Lavine, A. S. *Fundamentals of Heat and Mass Transfer*, 7th Ed. Wiley, 2011.
2. Özisik, M. N. *Heat Conduction*, 2nd Ed. Wiley, 1993.
3. Raissi, M., Perdikaris, P., & Karniadakis, G. E. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *J. Comput. Phys.*, 378:686–707, 2019.

---

## 8. Version History

| Date | Author | Branch | Change |
|------|--------|--------|--------|
| 2026-12-05 | Samarth | samarth | Initial derivation, variables, units, normalization — Day 1 deliverable |

---

*End of `governing_pde.md` — AeroTwin Week 1 Day 1 Mathematics deliverable.*
