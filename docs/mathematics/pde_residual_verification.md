# 3D Heat-Equation PDE Residual & Sign-Convention Verification

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 12 Dec 2026 (Week 2, Day 8)  
**Related Docs:** [`governing_pde.md`](governing_pde.md) · [`notation_and_parameters.md`](notation_and_parameters.md) · [`week1_math_review.md`](../reviews/week1_math_review.md)  
**Target PINN Module:** [`pinn/model.py`](../../pinn/model.py) · **Unit Test:** [`test_pde_residual_verification.py`](../../data/scripts/test_pde_residual_verification.py)

---

## 1. Formal PDE Residual Definition

From energy conservation and Fourier's law of conduction ($\mathbf{q} = -k \nabla T$) in [`governing_pde.md`](governing_pde.md), the core AeroTwin equation is:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right), \qquad \alpha = \frac{k}{\rho c_p} > 0$$

Moving all terms to the left-hand side defines the **physical PDE residual**:

$$r_{\text{PDE}}(x, y, z, t) := \frac{\partial T}{\partial t} - \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right) \qquad [\text{K/s}]$$

At any collocation point $(x_i, y_i, z_i, t_i) \in \Omega \times (0, 10]\text{ s}$, an exact physical solution satisfies $r_{\text{PDE}}(x_i, y_i, z_i, t_i) = 0$.

---

## 2. Sign-Convention Proof (Forward-Time Well-Posedness)

A common PINN implementation bug is writing $T_t + \alpha \nabla^2 T = 0$ instead of $T_t - \alpha \nabla^2 T = 0$. Using Fourier modal stability analysis on a spatial mode $\phi_{\mathbf{k}}(x, y, z) = \sin(k_x \tilde{x})\sin(k_y \tilde{y})\sin(k_z \tilde{z})$ with $\mathbf{k} = (k_x, k_y, k_z) \neq \mathbf{0}$ and trial solution $T_{\mathbf{k}}(x, y, z, t) = A\, \phi_{\mathbf{k}}(x, y, z)\, e^{\sigma t}$:

$$\frac{\partial T_{\mathbf{k}}}{\partial t} = \sigma T_{\mathbf{k}}, \qquad \nabla^2 T_{\mathbf{k}} = -\left(k_x^2 + k_y^2 + k_z^2\right) T_{\mathbf{k}} = -\|\mathbf{k}\|^2 T_{\mathbf{k}}$$

1. **Correct Sign ($r_{\text{PDE}} = T_t - \alpha \nabla^2 T = 0$):**
   $$\sigma - \alpha(-\|\mathbf{k}\|^2) = 0 \implies \sigma = -\alpha \|\mathbf{k}\|^2 < 0$$
   Every spatial mode decays exponentially forward in time ($e^{-\alpha \|\mathbf{k}\|^2 t} \to 0$), smoothing thermal gradients and ensuring **Hadamard well-posedness** and Second-Law thermodynamic dissipation.

2. **Wrong Sign ($T_t + \alpha \nabla^2 T = 0$ — Backward Heat Equation):**
   $$\sigma + \alpha(-\|\mathbf{k}\|^2) = 0 \implies \sigma = +\alpha \|\mathbf{k}\|^2 > 0$$
   Arbitrarily small high-frequency perturbations ($\|\mathbf{k}\| \to \infty$) amplify as $e^{+\alpha \|\mathbf{k}\|^2 t} \to \infty$ for any $t > 0$, making the problem **mathematically ill-posed**.

**Verified Rule:** The residual MUST use a **minus** sign: `r_pde = T_t - alpha * (T_xx + T_yy + T_zz)`.

---

## 3. Exact Transformed Residual in Normalized Coordinates

`AeroTwinModel` in [`pinn/model.py`](../../pinn/model.py) maps normalized inputs $\hat{\mathbf{X}} = (\hat{x}, \hat{y}, \hat{z}, \hat{t}) \in [-1, 1]^4$ to dimensionless output $\hat{T} \in [-1, 1]$:

$$\hat{u} = \frac{2u - (u_{\max} + u_{\min})}{\Delta u}, \qquad s_u := \frac{\partial \hat{u}}{\partial u} = \frac{2}{\Delta u} \quad (u \in \{x, y, z, t\})$$

$$T = T_{\text{ref}} + \Delta T \, \hat{T} \qquad (T_{\text{ref}} = 800.0\text{ K},\; \Delta T = 500.0\text{ K})$$

Applying the chain rule once for time and twice for space:

$$\frac{\partial T}{\partial t} = \Delta T\, s_t\, \frac{\partial \hat{T}}{\partial \hat{t}}, \qquad \frac{\partial^2 T}{\partial u^2} = \Delta T\, s_u^2\, \frac{\partial^2 \hat{T}}{\partial \hat{u}^2} \quad (u \in \{x, y, z\})$$

Substituting into $r_{\text{PDE}}$ and dividing by $\Delta T$ yields the **dimensionless normalized residual**:

$$\hat{r}_{\text{PDE}}(\hat{x}, \hat{y}, \hat{z}, \hat{t}) := \frac{r_{\text{PDE}}}{\Delta T} = s_t \frac{\partial \hat{T}}{\partial \hat{t}} - \alpha \left( s_x^2 \frac{\partial^2 \hat{T}}{\partial \hat{x}^2} + s_y^2 \frac{\partial^2 \hat{T}}{\partial \hat{y}^2} + s_z^2 \frac{\partial^2 \hat{T}}{\partial \hat{z}^2} \right) \qquad [\text{s}^{-1}]$$

with exact scaling constants for [`turbine_blade.stl`](../../data/meshes/turbine_blade.stl) and $t \in [0, 10]\text{ s}$:

- $s_x = 2 / 0.068045 = 29.3923\text{ m}^{-1}$, $\quad s_x^2 = 863.9081\text{ m}^{-2}$
- $s_y = 2 / 0.038997 = 51.2860\text{ m}^{-1}$, $\quad s_y^2 = 2630.2534\text{ m}^{-2}$
- $s_z = 2 / 0.020000 = 100.0000\text{ m}^{-1}$, $\quad s_z^2 = 10000.0000\text{ m}^{-2}$
- $s_t = 2 / 10.0 = 0.2000\text{ s}^{-1}$

Because $\Delta T > 0$ is constant, $\hat{r}_{\text{PDE}} = 0 \iff r_{\text{PDE}} = 0$, while keeping $\mathcal{L}_{\text{PDE}} = \frac{1}{N_f}\sum_{i=1}^{N_f} \hat{r}_{\text{PDE},i}^2$ free of $\Delta T^2 = 2.5 \times 10^5\text{ K}^2$ scale inflation.

---

## 4. Algebraic Zero-Residual Proof on the Day 6 Analytical Benchmark

In [`generate_synthetic_benchmark.py`](../../data/scripts/generate_synthetic_benchmark.py), the analytical benchmark is:

$$T_{\text{exact}}(x, y, z, t) = T_0 + A \sin(k_x \tilde{x})\sin(k_y \tilde{y})\sin(k_z \tilde{z}) e^{-\lambda t}$$

where $\tilde{u} = u - u_{\min}$, $k_u = \pi / L_u$, and $\lambda = \alpha (k_x^2 + k_y^2 + k_z^2)$. Let $\delta T = T_{\text{exact}} - T_0$. Differentiating analytically:

$$\frac{\partial T_{\text{exact}}}{\partial t} = -\lambda\, \delta T, \qquad \frac{\partial^2 T_{\text{exact}}}{\partial x^2} = -k_x^2\, \delta T, \qquad \frac{\partial^2 T_{\text{exact}}}{\partial y^2} = -k_y^2\, \delta T, \qquad \frac{\partial^2 T_{\text{exact}}}{\partial z^2} = -k_z^2\, \delta T$$

Substituting into both residual forms:

$$r_{\text{PDE}} = -\lambda\, \delta T - \alpha\big(-(k_x^2 + k_y^2 + k_z^2)\,\delta T\big) = \big(-\lambda + \alpha(k_x^2 + k_y^2 + k_z^2)\big)\,\delta T \equiv 0$$

And in normalized coordinates, since $\hat{T}_{\text{exact}} = (T_{\text{exact}} - T_{\text{ref}})/\Delta T$ and $\frac{\partial \tilde{u}}{\partial \hat{u}} = \frac{1}{s_u}$:

$$s_t \frac{\partial \hat{T}_{\text{exact}}}{\partial \hat{t}} = \frac{1}{\Delta T}\frac{\partial T_{\text{exact}}}{\partial t} = -\frac{\lambda}{\Delta T}\delta T, \qquad s_u^2 \frac{\partial^2 \hat{T}_{\text{exact}}}{\partial \hat{u}^2} = \frac{1}{\Delta T}\frac{\partial^2 T_{\text{exact}}}{\partial u^2} = -\frac{k_u^2}{\Delta T}\delta T$$

Hence $\hat{r}_{\text{PDE}} = \frac{1}{\Delta T}\big(-\lambda + \alpha(k_x^2 + k_y^2 + k_z^2)\big)\delta T \equiv 0$ identically.

**Numerical Verification:** Executed via [`test_pde_residual_verification.py`](../../data/scripts/test_pde_residual_verification.py) on all `2,000` samples in [`benchmark_3d_heat.npz`](../../data/synthetic/benchmark_3d_heat.npz), confirming $|r_{\text{PDE}}| < 10^{-12}\text{ K/s}$ and $|\hat{r}_{\text{PDE}}| < 10^{-12}\text{ s}^{-1}$.

---

## 5. Mathematical Verification Checklist for Shafi (Week 2 Integration)

Before training with physics losses on [`pinn/model.py`](../../pinn/model.py), confirm all five items:

1. **Input Leaf Gradient:** Create `X_hat` with `requires_grad_(True)` prior to `T_hat = model(X_hat)` so first and second autograd passes traverse the full computation graph.
2. **Graph Retention on First Derivatives:** Call `torch.autograd.grad(T_hat, X_hat, grad_outputs=torch.ones_like(T_hat), create_graph=True)[0]` so second derivatives (`T_xx_hat`, `T_yy_hat`, `T_zz_hat`) do not return `None` or zero.
3. **Exact Sign & Axis Factors:** Compute `r_pde_norm = st * T_t_hat - alpha * (sx**2 * T_xx_hat + sy**2 * T_yy_hat + sz**2 * T_zz_hat)` with `alpha = 3.2e-6` (Inconel 718 forward default) and exact `sx, sy, sz, st = 2.0 / delta_u`.
4. **Autograd Benchmark Check:** Evaluate your PyTorch autograd derivative helper on `X_hat` from `data/synthetic/benchmark_3d_heat.npz` (with an analytical wrapper or fitted field) and assert `max(|r_pde_norm|) < 1e-12` (float64) / `< 1e-5` (float32).
5. **Separate Metric Logging:** Log `pde_residual_mse = torch.mean(r_pde**2)` separately from `sensor_mse`, `bc_error`, `ic_error`, and `reference_error`.

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-12 | Samarth | `samarth` | Verified 3D heat PDE residual, sign convention, normalized chain-rule identity, and unit test — Day 8 deliverable |
