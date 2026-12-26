# Week 3 Mathematics & Governance Review: Estimates, Noise Bounds & Limitations

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Mathematics, Verification & Data Governance)  
**Date:** 26 Dec 2026 (Week 3, Day 21 — planned 25 Dec 2026)  
**Related Week 3 Deliverables:**
- [`docs/mathematics/inverse_conductivity_formulation.md`](../mathematics/inverse_conductivity_formulation.md) (Day 15)
- [`data/sensors/sensors_manifest.json`](../../data/sensors/sensors_manifest.json) · [`scripts/data/generate_mock_sensors.py`](../../scripts/data/generate_mock_sensors.py) (Day 16)
- [`docs/audits/inverse_k_verification.md`](inverse_k_verification.md) · [`scripts/eval/evaluate_inverse_k.py`](../../scripts/eval/evaluate_inverse_k.py) (Day 17)
- [`docs/audits/identifiability_and_noise_study.md`](identifiability_and_noise_study.md) · [`scripts/eval/study_identifiability_and_noise.py`](../../scripts/eval/study_identifiability_and_noise.py) (Day 18)
- [`docs/audits/timeseries_bounds_check.md`](timeseries_bounds_check.md) · [`scripts/eval/check_physical_bounds.py`](../../scripts/eval/check_physical_bounds.py) (Day 19)
- [`docs/audits/inverse_cross_setup_validation.md`](inverse_cross_setup_validation.md) · [`scripts/eval/validate_inverse_cross_setup.py`](../../scripts/eval/validate_inverse_cross_setup.py) (Day 20)
- [`docs/audits/team_commit_tracker.md`](team_commit_tracker.md) (Day 21 Commit Audit)

---

## 1. Executive Summary (Week 3 Quantitative Outcomes)

Week 3 shifted AeroTwin from static forward surrogate validation (Week 2) to **0–10 s transient playback validation** and **inverse thermal conductivity ($k$) discovery** under Inconel 718 reference properties ($\rho = 8190.0\text{ kg/m}^3$, $c_p = 435.0\text{ J/(kg}\cdot\text{K)}$, $\rho c_p = 3{,}562{,}650.0\text{ J/(m}^3\cdot\text{K)}$, target $k_{\text{true}} = 11.4000\text{ W/(m}\cdot\text{K)}$):

| Pillar | Verification Target | Key Quantitative Result | Verdict |
|---|---|---|---|
| **Inverse Formulation (Day 15)** | Identifiability & positivity | Fixed $\rho c_p$; bounded sigmoid $k(\theta_k) \in [5.0, 40.0]\text{ W/(m}\cdot\text{K)}$ eliminates scale degeneracy $(ck, c\rho, c_p)$ and negative-$k$ blowups | Verified |
| **Mock Sensor Benchmark (Day 16)** | 24 3D probes $\times$ 11 steps (`264` pts) | 16 interior + 8 airfoil surface farthest-point probes; 4 variants (`clean`, `0.5 K`, `1.0 K`, `2.0 K`) matched to API & PINN schemas | Verified |
| **Inverse Recovery (Day 17)** | Clean & `0.5–2.0 K` datasets (`H=96`) | Joint NumPy sinusoidal PINN recovers $\hat{k} \in [10.9652, 11.1560]\text{ W/(m}\cdot\text{K)}$ (`2.14%–3.81%` rel. error, `STABLE` convergence tail vs. `18.09%` on frozen Week-2 checkpoint) | Pass (surrogate baseline) |
| **Noise & Placement Bounds (Day 18)** | 28 controlled sensitivity runs | `<= 1.90%` error across `0–2 K` noise with 24 well-spread probes (`H=80`); degrades sharply for root clustering (`22.35%`), poor `k_init=6` (`42.49%`), or `w_pde`-heavy collapse (`624.45 K²` sensor MSE) | Quantified |
| **0–10 s Playback Bounds (Day 19)** | `aerotwin_physical_benchmark.pth` (`3,200` pts $\times$ `11` steps) | `0` NaN/Inf/out-of-`[300, 1300] K` violations; global span `[777.80, 1034.33] K` with localized `< 800 K` boundary undershoot up to `22.20 K` | Safe for API; needs longer training |
| **Cross-Setup Generalization (Day 20)** | 6 alloy/grid configurations | Tracks downward & upward (`k_true = 7.5, 11.4, 16.0, 24.0`), down to `0.11%` error with dense early timestamps; identifies high-$k$ rapid decay & `6`-probe sparse (`32.70%`) limits | Quantified |

---

## 2. Consolidated Inverse Estimates & Confidence / Sensitivity Bounds

1. **Baseline Recovery Band (Joint Physics-Informed Surrogate, $k_{\text{init}} = 20.0\text{ W/(m}\cdot\text{K)}$):**
   - From [inverse_k_verification.md](inverse_k_verification.md) (`4 -> 96 -> 1`, 300 Adam + 1000 L-BFGS-B steps):
     - `clean` ($\sigma = 0.0\text{ K}$): $\hat{k} = 10.9996\text{ W/(m}\cdot\text{K)}$ (`3.51%` err, `sensor_mse = 0.5462 K²`, `pde_mse = 0.0952 (K/s)²`)
     - `noise_0p5k` ($\sigma = 0.5\text{ K}$): $\hat{k} = 10.9652\text{ W/(m}\cdot\text{K)}$ (`3.81%` err, `sensor_mse = 0.7542 K²`, `pde_mse = 0.1001 (K/s)²`)
     - `noise_1p0k` ($\sigma = 1.0\text{ K}$): $\hat{k} = 11.1560\text{ W/(m}\cdot\text{K)}$ (`2.14%` err, `sensor_mse = 1.3811 K²`, `pde_mse = 0.1033 (K/s)²`)
     - `noise_2p0k` ($\sigma = 2.0\text{ K}$): $\hat{k} = 11.0191\text{ W/(m}\cdot\text{K)}$ (`3.34%` err, `sensor_mse = 3.9059 K²`, `pde_mse = 0.1134 (K/s)²`)
   - By contrast, holding Week-2 checkpoint weights frozen (`frozen_ckpt_sensors_clean`) biases $\hat{k} = 9.3383\text{ W/(m}\cdot\text{K)}$ (`18.09%` err, `sensor_mse = 134.1861 K²`), proving **joint optimization of $(\theta, \theta_k)$ is mandatory**.

2. **Operational Sensitivity & Validity Envelope ([identifiability_and_noise_study.md](identifiability_and_noise_study.md) & [inverse_cross_setup_validation.md](inverse_cross_setup_validation.md)):**
   - **Sensor Density:** Need **$\ge 16$ 3D farthest-point probes** ($\le 8.52\%$ error at $0.5\text{ K}$ noise); **24 probes recommended** (`1.55%–3.81%` error). Dropping to 4–12 probes degrades error to `13.53%–20.73%` (and `32.70%` for `6` sparse probes under `1.5 K` noise).
   - **Spatial Geometry:** Avoid root-only clustering ($z \le 0.005\text{ m} \implies 22.35\%$ err) or single-corner placement (`13.69%` err); full 3D chord/camber/span coverage is required so all three second derivatives ($T_{xx}, T_{yy}, T_{zz}$) constrain $\nabla^2 T$.
   - **Loss Weight Balance:** Target $w_{\text{data}} : w_{\text{pde}} \approx 10 : 1$ in normalized dimensionless units (`1.55%` err). Extreme PDE overweighting (`0.1:10`) drives `sensor_mse` to `624.45 K²` (`22.62%` err), whereas data overweighting (`100:0.1`) starves $k$ updates (`21.37%` err).
   - **Transient Signal Requirement ($\nabla^2 T \neq 0$):** Under zero curvature (`zero_curvature_uniform_800K`) or weak excitation (`5 K` amplitude + `1 K` noise), losses vanish (`sensor_mse = 0.0048 K²`) while $\hat{k}$ stalls at `14.24 W/(m·K)` (`~24.9%` err). For high-conductivity regimes ($k \ge 24\text{ W/(m}\cdot\text{K)}$), standard coarse steps (`t` out to `10 s`) decay too quickly (`23.59%` err, `OSCILLATING`), whereas denser early sampling (`t in [0, 3] s`) recovers `16.0 W/(m·K)` to `0.11%` error.

---

## 3. Time-Series Forward Model Audit (`0–10 s` Live Playback Readiness)

From [timeseries_bounds_check.md](timeseries_bounds_check.md) across `3,200` blade points $\times$ `11` integer timestamps (`t = 0..10 s`) using [`pinn/models/aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth):
- **Safety for Live Frontend & API:** `0` NaN, `0` Inf, `0` non-positive Kelvin values, and `0` violations of `[300.0, 1300.0] K` (global range `[777.80, 1034.33] K`).
- **Boundary Undershoot Advisory:** `3,849` point-step evaluations slightly undershoot the `800.0 K` zero-source maximum-principle floor (up to `22.20 K` below `800 K` at curved boundaries). As cold-biased boundary regions relax upward toward `800 K` in `t = 5–10 s`, localized `+0.26` to `+3.57 K` upward transition steps appear.
- **Chart vs. 3D Mesh Reconciliation:** At `t = 5 s`, the bounding-box midpoint reads `971.04 K` (near the sine peak) while the curved blade surface ranges `[780.64, 966.17] K` (and interior blade centroid reads `938.73 K`). Querying probes inside `turbine_blade.stl` removes this geometric discrepancy.

---

## 4. Honest Scope & Modeling Limitations (For Mid-Review & Final Viva)

1. **Mock Analytical Sensor Data vs. Physical Rig Telemetry:** All inverse experiments use synthetic 3D thermocouple readings derived from the analytical heat-equation solution plus controlled i.i.d. Gaussian noise (`0.0–5.0 K`), rather than real industrial jet-engine pyrometer/thermocouple logs with systematic drift or sensor bias.
2. **Constant Isotropic $k$ & Fixed $\rho c_p$:** Assumes homogeneous, temperature-independent isotropic Inconel 718 conductivity ($k \in [5, 40]\text{ W/(m}\cdot\text{K)}$) and fixes $\rho = 8190.0\text{ kg/m}^3$, $c_p = 435.0\text{ J/(kg}\cdot\text{K)}$ (`3,562,650 J/(m^3*K)`) because the unforced heat PDE cannot separately identify $(k, \rho, c_p)$ without flux/source measurements.
3. **Pure Thermal Conduction Scope (0–10 s, No CHT / FSI):** Models solids-only transient heat conduction on `turbine_blade.stl` without external gas-flow Navier-Stokes CFD, radiation, film cooling holes, thermal barrier coatings, or thermo-mechanical blade stress/strain coupling.
4. **Analytical Reference Baseline (Not Full FEA/CFD Validation):** All Week 2–3 accuracy benchmarks compare against the exact separable 3D heat equation analytical benchmark over the blade bounding box—explicitly labeled as analytical/numerical-reference verification, not industrial CFD ground truth.
5. **Cross-Branch Inverse Integration Status (`26 Dec 2026`):** On merged `main`, `pinn/` does not yet contain a PyTorch inverse checkpoint or training history (`origin/shafi` has zero Week 3 commits since `16 Dec 2026`), so Samarth's Week 3 inverse audits benchmark a verified pure-NumPy sinusoidal surrogate + frozen Week-2 checkpoint. Meanwhile, Sai Ram (`origin/sairam`, `POST /api/v1/inverse` returning `503 MODEL_UNAVAILABLE` stub) and Shahab (`origin/shahab`, `pinn/inverse.py`) have unmerged Week 3/4 implementations currently awaiting integration and alignment before Week 4 end-to-end benchmarking.
