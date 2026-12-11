# Week 1 Technical Math Walkthrough & Branch Hygiene Review

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Review Date:** 11 Dec 2026 (Week 1, Day 7)  
**Reviewers:** Samarth (`samarth` branch — Mathematics, Data & Governance) & Shafi (`shafi` branch — PINN Architecture & Training)  
**Repository Baseline:** `origin/main` @ `6b33725` (synced into `samarth`)

---

## 1. Scope of Week 1 Review

This sign-off record documents the structured Week 1 walkthrough reconciling:
1. Governing 3D transient heat PDE ([`governing_pde.md`](../mathematics/governing_pde.md))
2. Cross-track notation, SI material parameters, and chain-rule normalization ([`notation_and_parameters.md`](../mathematics/notation_and_parameters.md))
3. Turbine blade mesh bounds and quality checks ([`mesh_inspection_report.md`](../data-governance/mesh_inspection_report.md))
4. IC/BC definitions and compatibility ([`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md))
5. Analytical 3D benchmark and API test payloads ([`generate_synthetic_benchmark.py`](../../data/scripts/generate_synthetic_benchmark.py))
6. Shafi's Week 1 PyTorch implementation ([`pinn/pinn.py`](../../pinn/pinn.py))
7. GitHub branch hygiene and commit cadence across all four member branches

---

## 2. Equation, Unit & Code Reconciliation (`pinn/pinn.py` vs. Math Specs)

| Check Area | Math & Data Specification | Observed in `pinn/pinn.py` (`6b33725`) | Status & Week 2 Action Item |
|---|---|---|---|
| **Governing PDE** | $\frac{\partial T}{\partial t} = \alpha \nabla^2 T$, forward-time sign $r_{\text{PDE}} = T_t - \alpha(T_{xx}+T_{yy}+T_{zz})$ | Header prints `dT/dt = aplha * (d2T/dx2 + d2T/dy2 + d2T/dz2)` (`aplha` typo on line 16); training currently uses data-only `nn.MSELoss()` | **Action (Day 8–10):** Fix typo; compute $T_t, T_{xx}, T_{yy}, T_{zz}$ via `torch.autograd.grad(..., create_graph=True)` and add $\mathcal{L}_{\text{PDE}}$ |
| **Input Tensor Layout** | `X` / `coords` shape `(N, 4)` with columns `[x, y, z, t]` in `(m, m, m, s)` | `X = torch.cat((x, y, z, t), dim=1)` shape `(N, 4)` (`line 32`) | **Aligned** |
| **Spatial & Temporal Domain** | `turbine_blade.stl` bbox: $x \in [-0.067045, 0.001000]$, $y \in [-0.000997, 0.038000]$, $z \in [0, 0.020000]\text{ m}$, $t \in [0, 10]\text{ s}$ | Prototype samples unit hypercube `[0, 1]^4` (`lines 21–24`, `174–180`) | **Action (Day 8–9):** Switch to `turbine_blade.stl` collocation domain + `[-1, 1]` symmetric normalization |
| **Diffusivity & Output Units** | Inconel 718 default $\alpha = 3.200 \times 10^{-6}\text{ m}^2/\text{s}$; $T \in [300, 1300]\text{ K}$ normalized via $\hat{T} = (T - 800)/500$ | Toy `alpha = 0.01`, dimensionless $T \in [0, 1]$ (`lines 14, 28`) | **Action (Day 8–10):** Use Inconel 718 $\alpha = 3.2 \times 10^{-6}\text{ m}^2/\text{s}$ and Kelvin `T_ref=800, delta_T=500` denormalization |
| **Chain-Rule Autograd Factors** | $2/\Delta x = 29.3923$, $2/\Delta y = 51.2860$, $2/\Delta z = 100.0000\text{ m}^{-1}$, $2/\Delta t = 0.2000\text{ s}^{-1}$ | Not yet applied (no autograd PDE residual yet) | **Action (Day 8–10):** Apply $(2/\Delta u)^2$ on 2nd spatial derivatives so $z$-diffusion is not underweighted by $10^4\times$ |
| **IC & BC Residuals** | Uniform IC $T_0=300\text{ K}$, cooled root $z=0$, convective/ramped-Dirichlet airfoil, adiabatic tip | Not yet implemented | **Action (Day 11–12):** Implement $\mathcal{L}_{\text{BC}}$ and $\mathcal{L}_{\text{IC}}$ per `ic_bc_specifications.md` |
| **Scientific Integrity Logging** | Log `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, `reference_error` separately | Prints `MSE`, `MAE`, `RMSE` (printed twice on lines 149–161) | **Action (Day 12):** Report all 5 error metrics separately without blending |
| **Code Hygiene & Reproducibility** | Deterministic RNG seed, non-blocking headless exports, weights saved under `pinn/models/` | No `torch.manual_seed`, `T_grid` shadows `T` for time on line 180, blocking `plt.show()`, saves `aerotwin_heat_model.pth` in CWD | **Action (Day 8):** Rename `T_grid` → `t_grid`, add seed/CLI args, save checkpoints to `pinn/models/` |

---

## 3. Verification Checks Executed on Week 1 Baseline

- **Mesh & Domain Bounds:** `python data/scripts/inspect_mesh.py` confirms `4,720` triangles, `0` boundary edges, outward normals (`1.000000`), and flags 4 zero-area cap triangles + 2 pinched edges for Week 2 collocation filtering.
- **Analytical Derivative Benchmark:** `python data/scripts/generate_synthetic_benchmark.py` generated `2,000` seeded `(x, y, z, t)` samples in `data/synthetic/benchmark_3d_heat.npz` with `max |r_PDE| = 1.421e-14 K/s (< 1e-12 PASS)`, and central finite differences verified analytical 1st/2nd derivatives (`T_zz` relative error `2.06e-07`).
- **Backend Validation Contract:** `data/synthetic/api_predict_request.json` (`50` points) passes `backend/app/api/validation.py` (`validate_prediction_payload`). *(Note: `torch` is not installed in this local environment, so live PyTorch execution of `pinn/pinn.py` was reviewed statically rather than executed.)*

---

## 4. Week 1 Branch Hygiene & Commit Audit (05 Dec – 11 Dec 2026)

Inspection across all remote tracking branches on `2026-12-11` (`origin/main` @ `6b33725`):

| Team Member | Branch | Sync vs. `origin/main` | Member Non-Merge Commits (05–11 Dec) | Distinct Commit Days | Week 1 Status & Notes |
|---|---|---|---|---|---|
| **Sai Ram** | `origin/sairam` | `1` ahead, `2` behind (`081d963` pending PR) | `18` (`Sairam`) + `2` early `05 Dec` config commits | `6` (`05, 07, 08, 09, 10, 11 Dec`) | Active; merge `origin/main` and PR `081d963`; standardize `git config user.name` (early Dec 5 placeholder author fixed) |
| **Shafi** | `origin/shafi` | `0` ahead, `1` behind (PR #28 merged) | `12` (`Shaikshafi29`) | `7` (`05–11 Dec`, all 7 days) | Active all 7 days; pull `origin/main` merge commit `6b33725`; move Day 2–7 scripts cleanly into `pinn/models/` & `pinn/training/` in Week 2 |
| **Shahab** | `origin/shahab` | `2` ahead, `2` behind (`33308e1`, `b68e658` pending PR) | `14` (`ThunderSkull7`) | `7` (`05–11 Dec`, all 7 days) | Active all 7 days; merge `origin/main` and PR pending frontend verification commits |
| **Samarth** | `origin/samarth` | Synced with `origin/main` (`6b33725`) + Day 7 pending | `6` (`Samarth Koli`) prior to Day 7; `7+` with Day 7 | `4` prior (`06, 07, 08, 10 Dec`), `5` incl. `11 Dec` | Completed Days 1–7 milestones; maintain strict **1 commit/day minimum** throughout Weeks 2–4 (zero gaps before Mid-Review `20–27 Dec` and Final Review `05–10 Jan`) |

### Branch Hygiene Recommendations Entering Week 2
1. **Strict Daily Commit Cadence:** Every member must commit on their own branch **every single day** (`≥ 10` distinct commit days in the 14 days prior to `20–27 Dec`, and **20 consecutive days with zero gaps** before `05–10 Jan`).
2. **PR Merge Discipline:** Keep `sairam` and `shahab` synced with `main` via PRs rather than direct pushes to `main`.
3. **Directory Hygiene:** Avoid committing binary model weights (`*.pth`, `*.pt`) or untracked CSVs; keep `pinn/` modular (`models/`, `training/`, `configs/`, `tests/`).

---

## 5. Week 1 Exit Sign-Off

- **Mathematics & Data Readiness:** ✅ Governing PDE, unified notation, material parameters, STL geometry & bounds, IC/BC compatibility, and analytical derivative benchmark verified and ready for Week 2 collocation & PINN physics loss implementation.
- **Sign-Off:** Samarth (Mathematics, Data & Governance — `samarth`) · Technical alignment checklist handed off to Shafi (`shafi`).
