# Initial Condition (IC) and Boundary Condition (BC) Specifications

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 09 Dec 2026 (Week 1, Day 5)  
**Related Docs:** [`governing_pde.md`](governing_pde.md) · [`notation_and_parameters.md`](notation_and_parameters.md) · [`mesh_inspection_report.md`](../data-governance/mesh_inspection_report.md) · [`prediction-contract.md`](../api/prediction-contract.md)

---

## 1. Domain and Boundary Partition

The physical spatial domain $\Omega \subset \mathbb{R}^3$ is the interior solid volume enclosed by [`data/meshes/turbine_blade.stl`](../../data/meshes/turbine_blade.stl), over the transient time window $t \in [0, 10]\text{ s}$:

- **Axis-aligned bounding box ($\text{m}$):**
  - $x \in [-0.067045,\; +0.001000]$ (chord, $\Delta x = 0.068045\text{ m}$)
  - $y \in [-0.000997,\; +0.038000]$ (camber/thickness, $\Delta y = 0.038997\text{ m}$)
  - $z \in [0.000000,\; +0.020000]$ (root-to-tip span, $L_z = 0.020000\text{ m}$)
- **Normalized span coordinate:** $\zeta = \dfrac{z}{L_z} \in [0, 1]$.

The closed blade boundary $\partial\Omega$ is partitioned into three disjoint regions:

| Boundary Region | Symbol | Geometric Definition on `turbine_blade.stl` | Physical Interpretation |
|---|---|---|---|
| **Blade Root** | $\Gamma_{\text{root}}$ | $\{(x, y, z) \in \partial\Omega : \|z - 0.0\| \le \varepsilon_z\}$ | Cooled root / rotor-disk attachment interface |
| **Airfoil Surface** | $\Gamma_{\text{airfoil}}$ | $\{(x, y, z) \in \partial\Omega : \varepsilon_z < z < L_z - \varepsilon_z\}$ | Pressure, suction, leading-edge, and trailing-edge surfaces exposed to hot gas |
| **Blade Tip** | $\Gamma_{\text{tip}}$ | $\{(x, y, z) \in \partial\Omega : \|z - L_z\| \le \varepsilon_z\}$ | Blade tip cap at $z = 0.020\text{ m}$ |

*(Tolerance $\varepsilon_z = 10^{-6}\text{ m}$ accommodates float32 STL vertex precision.)*

---

## 2. Governing PDE Recap

Inside $\Omega \times (0, 10]\text{ s}$, temperature $T(x, y, z, t)$ [K] satisfies the constant-property 3D transient heat conduction equation (Inconel 718 forward default: $k = 11.4\text{ W/(m}\cdot\text{K)}$, $\rho = 8190\text{ kg/m}^3$, $c_p = 435\text{ J/(kg}\cdot\text{K)}$, $\alpha = 3.200 \times 10^{-6}\text{ m}^2\text{/s}$):

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right), \qquad (x, y, z) \in \Omega,\; t \in (0, 10]\text{ s}$$

---

## 3. Initial Condition (IC) at $t = 0\text{ s}$

At the start of the 0–10 s transient window, the blade is at a uniform, physically well-posed baseline temperature:

$$T(x, y, z, 0) = T_0 = 300.0\text{ K}, \qquad \forall (x, y, z) \in \bar{\Omega}$$

- **Why uniform $T_0 = 300.0\text{ K}$:** Represents a cold-start / ambient-baseline turbine blade before hot-gas ramp-up, stays strictly within AeroTwin's $[300, 1300]\text{ K}$ operating window, and gives a clean, zero-gradient initial state for $\mathcal{L}_{\text{IC}}$.
- **Optional pre-heated variant (if configured):** A smooth spanwise profile $T(x, y, z, 0) = T_{\text{root}} + \Delta T_{\text{init}} \sin\!\left(\frac{\pi z}{2 L_z}\right)$ may be substituted provided the boundary values at $t = 0$ match it identically (Section 5).

---

## 4. Boundary Conditions (BC) over $t \in [0, 10]\text{ s}$

### 4.1 Blade Root ($\Gamma_{\text{root}},\, z = 0\text{ m}$) — Cooled Dirichlet BC

$$T(x, y, 0, t) = T_{\text{root}} = 300.0\text{ K}, \qquad t \in [0, 10]\text{ s}$$

The rotor disk / root cooling holds the root face at $T_{\text{root}} = T_0 = 300.0\text{ K}$.

### 4.2 Airfoil Surface ($\Gamma_{\text{airfoil}},\, 0 < z < L_z$) — Hot-Gas Heating

AeroTwin supports two well-posed boundary formulations on $\Gamma_{\text{airfoil}}$ depending on whether normal surface vectors $\mathbf{n}$ are evaluated in the loss:

1. **Primary Physical Formulation — Convective (Robin) BC:**
   $$-k \frac{\partial T}{\partial n} = h\,\big(T(x, y, z, t) - T_{\infty}(t)\big), \qquad (x, y, z) \in \Gamma_{\text{airfoil}},\; t \in [0, 10]\text{ s}$$
   where $\frac{\partial T}{\partial n} = \nabla T \cdot \mathbf{n}$ uses the outward unit surface normal $\mathbf{n}$, $h = 1000\text{ W/(m}^2\cdot\text{K)}$ is a representative gas-side convective heat transfer coefficient (typical turbine range $500\text{–}2000\text{ W/(m}^2\cdot\text{K)}$), and the hot-gas temperature ramps smoothly from $T_0$:
   $$T_{\infty}(t) = T_0 + (T_{\text{gas}} - T_0)\left(1 - e^{-t / \tau_r}\right), \qquad T_{\text{gas}} = 1200.0\text{ K},\; \tau_r = 1.0\text{ s}$$

2. **Simplified Baseline Formulation — Smoothly Ramped Dirichlet BC (for early Week 2 verification):**
   $$T(x, y, z, t)\big|_{\Gamma_{\text{airfoil}}} = T_0 + (T_{\text{surf,max}} - T_0)\, s(z)\, r(t)$$
   with $T_{\text{surf,max}} = 1150.0\text{ K}$, spanwise blending factor $s(z) = \sin\!\left(\frac{\pi z}{2 L_z}\right)$, and temporal ramp $r(t) = 1 - e^{-t / \tau_r}$ ($\tau_r = 1.0\text{ s}$).

### 4.3 Blade Tip ($\Gamma_{\text{tip}},\, z = L_z$) — Adiabatic Neumann BC (Default)

$$\frac{\partial T}{\partial n}\bigg|_{\Gamma_{\text{tip}}} = \frac{\partial T}{\partial z}(x, y, L_z, t) = 0, \qquad t \in [0, 10]\text{ s}$$

*(Note: Under the simplified Dirichlet surrogate, $s'(L_z) = \frac{\pi}{2 L_z}\cos\!\left(\frac{\pi}{2}\right) = 0$, so the zero-flux tip condition is consistent with the spanwise profile.)*

---

## 5. IC/BC Mutual Compatibility Verification

A major failure mode in transient PINN training is an **initial-boundary jump discontinuity** at $(x, y, z, t) \in \partial\Omega \times \{0\}$ or a **spatial corner mismatch** at $\Gamma_{\text{root}} \cap \Gamma_{\text{airfoil}}$ ($z = 0$). Both are eliminated by construction:

1. **Temporal Compatibility at $t = 0$ on $\Gamma_{\text{root}}$:**
   $$T_{\text{IC}}(x, y, 0) = T_0 = 300.0\text{ K} = T_{\text{root}} = T_{\text{BC,root}}(x, y, 0, 0)$$
   Exact $C^0$ agreement.

2. **Temporal Compatibility at $t = 0$ on $\Gamma_{\text{airfoil}}$:**
   - **Convective (Robin) BC:** At $t = 0$, $T_{\infty}(0) = T_0$ and $T(x, y, z, 0) = T_0$, so $T - T_{\infty}(0) = 0$ and $\nabla T = \mathbf{0}$, giving $-k\frac{\partial T}{\partial n} = 0 = h(T - T_{\infty}(0))$ identically.
   - **Ramped Dirichlet BC:** At $t = 0$, $r(0) = 1 - e^0 = 0$, so $T_{\text{BC,airfoil}}(x, y, z, 0) = T_0 = T_{\text{IC}}(x, y, z)$. Exact $C^0$ agreement (avoiding an unphysical 850 K step jump).

3. **Spatial Junction Compatibility at $z = 0$ ($\Gamma_{\text{root}} \cap \Gamma_{\text{airfoil}}$):**
   - Under the Dirichlet surrogate, $s(0) = \sin(0) = 0$, so $T_{\text{BC,airfoil}}(x, y, 0, t) = T_0 = T_{\text{root}}$ for all $t \in [0, 10]\text{ s}$.
   - Under the Robin BC, the root Dirichlet condition $T = T_{\text{root}}$ takes precedence on $\Gamma_{\text{root}}$ ($z = 0$), and $h$ is applied only on $\Gamma_{\text{airfoil}}$ ($z > \varepsilon_z$).

4. **Tip Compatibility at $z = L_z$:**
   - Because $T_{\text{IC}}(x, y, z) = T_0$ is spatially constant, $\frac{\partial T_{\text{IC}}}{\partial z}(x, y, L_z) = 0$, matching the adiabatic tip BC $\frac{\partial T}{\partial z}\big|_{\Gamma_{\text{tip}}} = 0$ at $t = 0$.

---

## 6. Modeling Assumptions & Scope Boundaries

| Modeling Assumption | Status in Core AeroTwin Scope | Rationale & Impact |
|---|---|---|
| Isotropic, constant $k, \rho, c_p$ (forward) | Included | Keeps PDE linear with well-defined $\alpha = k/(\rho c_p)$ |
| Effective constant $k$ recovery (inverse) | Included (Week 3) | Fixed $\rho, c_p$ avoids $\alpha = k/(\rho c_p)$ non-identifiability |
| No internal volumetric heat source ($q''' = 0$) | Included | Solid conduction only; no Joule/nuclear/chemical heat sources |
| Solid blade volume (no internal cooling ducts) | Included | Root cooling modeled via $\Gamma_{\text{root}}$ Dirichlet BC |
| Thermal radiation neglected | Excluded | Surface heat exchange modeled via convection/Dirichlet only |
| Temperature-dependent $k(T), c_p(T)$ | Excluded (forward) | Documented as a physical limitation for final evaluation |
| Coupled Navier–Stokes / conjugate CFD | Excluded | Requires explicit mentor confirmation before scope expansion |
| Thermal stress / structural deformation | Excluded | Explicitly out of scope per `README.md` |

---

## 7. PINN Loss Residual Formulations (for Shafi — Week 2)

Let $T_{\theta}(x, y, z, t) = T_{\text{ref}} + \Delta T \, \hat{T}_{\theta}(\hat{x}, \hat{y}, \hat{z}, \hat{t})$ be the denormalized PINN prediction ($T_{\text{ref}} = 800\text{ K}$, $\Delta T = 500\text{ K}$). Define dimensionless residuals by dividing temperature differences by $\Delta T$:

- **IC Loss ($\mathcal{L}_{\text{IC}}$ on $N_0$ points at $t = 0$):**
  $$\mathcal{L}_{\text{IC}} = \frac{1}{N_0} \sum_{i=1}^{N_0} \left( \frac{T_{\theta}(x_i, y_i, z_i, 0) - T_0}{\Delta T} \right)^2$$

- **BC Loss ($\mathcal{L}_{\text{BC}}$ on $N_b = N_{\text{root}} + N_{\text{airfoil}} + N_{\text{tip}}$ boundary points over $t \in [0, 10]$):**
  - Root Dirichlet residual: $r_{\text{root}, i} = \dfrac{T_{\theta}(x_i, y_i, 0, t_i) - T_{\text{root}}}{\Delta T}$
  - Airfoil Robin residual (scaled by $k / L_{\text{char}}$ or $h \Delta T$):
    $$r_{\text{airfoil}, i}^{\text{Robin}} = \frac{k\, (\nabla T_{\theta} \cdot \mathbf{n}_i) + h\,\big(T_{\theta}(x_i, y_i, z_i, t_i) - T_{\infty}(t_i)\big)}{h \, \Delta T}$$
    *(or Dirichlet surrogate residual $r_{\text{airfoil}, i}^{\text{Dir}} = \dfrac{T_{\theta} - T_{\text{BC,airfoil}}}{\Delta T}$)*
  - Tip Neumann residual: $r_{\text{tip}, i} = \dfrac{L_z}{\Delta T} \dfrac{\partial T_{\theta}}{\partial z}(x_i, y_i, L_z, t_i)$

  $$\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \left( \sum_{i \in \Gamma_{\text{root}}} r_{\text{root}, i}^2 + \sum_{i \in \Gamma_{\text{airfoil}}} r_{\text{airfoil}, i}^2 + \sum_{i \in \Gamma_{\text{tip}}} r_{\text{tip}, i}^2 \right)$$

> **Reporting Note:** Keep `ic_error` ($\text{K}^2$ or RMSE in $\text{K}$) and `bc_error` separate from `sensor_mse`, `pde_residual_mse`, and `reference_error` in all Week 2–4 logs.

---

## 8. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-09 | Samarth | `samarth` | Formulated 3D blade IC/BC specs, compatibility proofs, scope boundaries, and dimensionless PINN residuals — Day 5 deliverable |
