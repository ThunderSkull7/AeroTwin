# AeroTwin Loss Equations, Units & Weighting Audit

**Scope:** Audit of `pinn/training/losses.py` and `pinn/pinn.py` against `docs/mathematics/notation_and_parameters.md` and `docs/mathematics/ic_bc_specifications.md`.

## 1. Loss Equations & Dimensions

| Term | Code Function | Mathematical Form | Output Units |
| --- | --- | --- | --- |
| `L_data` | `data_loss` | $\frac{1}{N_d}\sum (\hat{T}_{\text{pred}} - \hat{T}_{\text{obs}})^2$ | dimensionless |
| `L_pde` | `pde_residual_loss` | $\frac{1}{N_r}\sum \left(\frac{2}{\Delta t}\hat{T}_{\hat{t}} - \alpha\left(\frac{4}{\Delta x^2}\hat{T}_{\hat{x}\hat{x}} + \frac{4}{\Delta y^2}\hat{T}_{\hat{y}\hat{y}} + \frac{4}{\Delta z^2}\hat{T}_{\hat{z}\hat{z}}\right)\right)^2$ | $(\text{s}^{-1})^2$ |
| `L_bc` | `bc_loss` | $\frac{1}{N_b}\sum (\hat{T}_{\text{pred}} - \hat{T}_{\text{BC}})^2$ | dimensionless |
| `L_ic` | `ic_loss` | $\frac{1}{N_0}\sum (\hat{T}_{\text{pred}} - \hat{T}_0)^2$ | dimensionless |

## 2. Weighting Scheme

`weighted_total_loss` computes:
$$\mathcal{L}_{\text{total}} = w_{\text{data}}\mathcal{L}_{\text{data}} + w_{\text{PDE}}\mathcal{L}_{\text{PDE}} + w_{\text{BC}}\mathcal{L}_{\text{BC}} + w_{\text{IC}}\mathcal{L}_{\text{IC}}$$

- Default weights in `DEFAULT_LOSS_WEIGHTS` are `1.0` for all four terms (`w_data`, `w_pde`, `w_bc`, `w_ic`) and are configurable via the `weights` dict.
- All four loss terms are returned separately in the output dictionary (`L_data`, `L_pde`, `L_bc`, `L_ic`, `total`) per the `notation_and_parameters.md` scientific integrity rule.
