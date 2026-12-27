# Week 4 Validation Sets & Benchmarking Protocol

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch — Verification, Evaluation & Data Governance)  
**Date:** 27 Dec 2026 (Week 4, Day 22 — aligned with `origin/main` @ `81dacd3`)  
**Frozen Validation Generator:** [`scripts/eval/freeze_validation_sets.py`](../../scripts/eval/freeze_validation_sets.py)  
**Frozen Split Config (SHA-256 Lock):** [`data/benchmarks/frozen_validation_split.json`](../../data/benchmarks/frozen_validation_split.json)  
**Locked Validation Bundle:** [`data/benchmarks/frozen_validation_sets.npz`](../../data/benchmarks/frozen_validation_sets.npz)  
**Coordination Targets:** Shafi (`pinn/` CPU vs. GPU training & checkpoints) · Sai Ram (`scripts/perf/` inference latency & memory profiling) · Shahab (`frontend/src/features/analytics/` & `viewer/` charts)

---

## 1. Mandatory Honest Benchmark Labeling Rule

Every Week 4 evaluation table, CLI summary, JSON/CSV artifact, and frontend benchmark chart **must** carry the explicit provenance tag `"analytical_heat_benchmark_not_cfd"` and display the notice:

> *Benchmark references compare PINN predictions against the exact separable 3D transient heat conduction analytical solution (`analytical_rectangular_domain_heat_equation`, $k = 11.4\text{ W/(m}\cdot\text{K)}$, $\rho c_p = 3{,}562{,}650\text{ J/(m}^3\cdot\text{K)}$, $\alpha = 3.200 \times 10^{-6}\text{ m}^2/\text{s}$, $T_{\text{ref}} = 800.0\text{ K}$, $\Delta T = 500.0\text{ K}$, $A = 250.0\text{ K}$) over `turbine_blade.stl` / bounding box — **not** full Navier-Stokes CFD or experimental turbine-rig telemetry.*

---

## 2. Locked Held-Out Validation Sets (`frozen_validation_sets.npz`)

To eliminate test-set drift and training-set leakage across CPU vs. GPU and Week 2 vs. Week 4 comparisons, all evaluations **must** load the locked NPZ generated deterministically with `FROZEN_SEED = 20261226`:

- **Locked artifact:** `data/benchmarks/frozen_validation_sets.npz` (`665,865` bytes / `650.3 KB`)
- **Integrity SHA-256:** `59accb521c3fd4e24558f27e5e1a7a8845f303dbc7cc30b2305b30b9623fc1f5`
- **Leakage prevention check:** Every coordinate in `val_interior`, `val_bc`, and `val_ic` was explicitly filtered against all previously generated points in [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz) (`X_int`, `X_bc`, `X_ic`), [`sensors_clean.npz`](../../data/sensors/sensors_clean.npz) (`X_obs`), and [`benchmark_3d_heat.npz`](../../data/synthetic/benchmark_3d_heat.npz) (`X`) with strict minimum separation thresholds (`>= 1e-4 m` in 3D space and `>= 1e-3` in `[-1, 1]^4` normalized space):

| Validation Split Array Key | Count / Shape | Min 3D Dist to Training [m] | Min 4D Norm Dist | Primary Benchmark Role |
|---|---:|---:|---:|---|
| `X_val_int` | `2,000 × 4` | `0.000102` | `0.016633` | Unseen interior PDE residual (`r_PDE`) & interior temperature error |
| `X_val_bc` | `800 × 4` (`554` airfoil, `117` root, `129` tip) | `0.000102` | `0.009080` | Region-resolved boundary condition accuracy (`val_bc_mask`, `val_bc_normals`) |
| `X_val_ic` | `600 × 4` (`480` interior, `120` surface @ `t=0`) | `0.000108` | `0.006163` | Initial-condition fidelity at `t = 0.0 s` |
| `X_val_grid` | `14,641 × 4` (`11³ × 11` steps `0..10 s`) | Regular grid (API-clamped) | N/A | Full 4D numerical-reference error breakdown (`MAE`, `RMSE`, `Rel L2`) |
| `val_mesh_xyz` + `T_val_mesh_exact` | `2,360 × 3` × `11` steps (`25,960` evals) | STL surface vertices | N/A | Exact `ThreeViewport.jsx` deduplicated STL playback accuracy & latency |
| `X_val_probes` | `3 × 11` steps (`33` rows) | Selected from `X_val_int` | N/A | Multi-probe `0–10 s` time-series curve vs. analytical truth for `TemperatureChart` |
| `data/sensors/sensors_*.npz` | `4 × 264` rows (`24` probes × `11` steps) | Mock sensor suite | N/A | Inverse conductivity $k$ recovery (`clean`, `0.5 K`, `1.0 K`, `2.0 K`) |

*(Note: Both `X_val_grid` and `val_mesh_xyz` are clamped identically to [`ThreeViewport.jsx`](../../frontend/src/features/viewer/ThreeViewport.jsx) and `PhysicalBenchmarkAdapter.EXPECTED_BOUNDS` `x ∈ [-0.067045, 0.001000]`, `y ∈ [-0.000997, 0.038000]`, `z ∈ [0.0, 0.020]`, `t ∈ [0.0, 10.0]` so batches under `20,000` pass `POST /api/v1/predict` validation cleanly.)*

---

## 3. Separated Accuracy Metrics (SOP Anti-Blending Rule)

Per [`loss_function_audit.md`](../audits/loss_function_audit.md) and [`inverse-problem-contract.md`](../api/inverse-problem-contract.md), Week 4 evaluation scripts **must report each objective and physical error metric independently** (never collapsed into a single blended score):

| Metric Key | Split Evaluated | Unit | Formula / Definition |
|---|---|---|---|
| `sensor_mse_k2` / `sensor_mae_k` | Mock sensor suite (`sensors_*.npz`) | `K²` / `K` | Error against noisy sensor readings $T_{\text{obs}}$ (`[K]`) |
| `pde_residual_mse_k2_s2` | `X_val_int` | `(K/s)²` | $\text{mean}\big((T_t - \alpha \nabla^2 T)^2\big)$ in physical units |
| `pde_residual_norm_s2` | `X_val_int` | `s⁻²` | $\text{mean}\big((\hat{r}_{\text{PDE}})^2\big)$ matching [`losses.py`](../../pinn/training/losses.py) `pde_residual_loss` (`DELTA_T`-scaled without $\tau$) |
| `pde_residual_dimless` | `X_val_int` | `dimensionless` | $\text{mean}\big((\tau \hat{r}_{\text{PDE}})^2\big)$ with $\tau = 10.0\text{ s}$ matching [`loss_function_audit.md`](../audits/loss_function_audit.md) |
| `bc_mse_k2`, `bc_mae_k`, `bc_max_k` | `X_val_bc` (+ per-region `airfoil/root/tip`) | `K²`, `K` | Deviation against analytical $T_{\text{exact}}$ on `turbine_blade.stl` surfaces |
| `ic_mse_k2`, `ic_mae_k`, `ic_max_k` | `X_val_ic` ($t = 0.0\text{ s}$) | `K²`, `K` | Deviation against analytical $T_{\text{exact}}(x,y,z,0)$ |
| `reference_mse_k2`, `reference_rmse_k`, `reference_mae_k`, `reference_max_k` | `X_val_grid`, `val_mesh_xyz`, `X_val_probes` | `K²`, `K` | Pointwise error against $T_{\text{exact}}$ across $t \in [0, 10]\text{ s}$ |
| `rel_l2_total`, `rel_l2_perturbation` | `X_val_grid` | `dimensionless` | $\|T_{\text{pred}}-T_{\text{exact}}\|_2 / \|T_{\text{exact}}\|_2$ and vs. $\delta T = T_{\text{exact}} - 800\text{ K}$ |
| `k_hat_w_mk`, `k_abs_err_w_mk`, `k_rel_err_pct`, `tail_k_std_w_mk` | Inverse checkpoints / runs | `W/(m·K)`, `%` | Recovered $\hat{k}$ vs. $k_{\text{true}} = 11.4$ & final-20% step stability |
| `max_principle_below_800k_count`, `violations_300_1300` | `X_val_int`, `X_val_bc`, `val_mesh_xyz` | `count` | Sanity count checking `[300, 1300] K` window & `>= 800 K` cooling floor |

### Model Interface Normalization Alignment (For Shafi & Day 23 Script)

Because merged `origin/main` (`81dacd3`) contains **two** distinct PyTorch forward conventions, the Day 23 benchmark script must dispatch cleanly based on model type:
1. **Normalized-input models (`[-1, 1]^4 -> T_hat`):** [`AeroTwinModel`](../../pinn/model.py), [`InverseAeroTwinPINN`](../../pinn/inverse.py), and [`aerotwin_physical_benchmark.pth`](../../pinn/models/aerotwin_physical_benchmark.pth) receive `X_val_*_hat` and convert `T_K = 800.0 + 500.0 * T_hat` (using physical chain-rule factors `2 / delta_u` for derivatives).
2. **Physical-SI-input models (`(x, y, z, t) [m, s] -> T_K`):** [`AeroTwinPINN`](../../models/pinn_model.py), [`BasicHeatNN`](../../models/pinn_model.py), [`predict_multi_timestep`](../../pinn/inverse.py), and [`PhysicalBenchmarkAdapter`](../../backend/app/inference/physical_benchmark_adapter.py) accept raw physical SI coordinates directly and output Kelvin.

---

## 4. CPU vs. GPU Performance & Memory Protocol (Aligned with `pinn/` & `scripts/perf/`)

To ensure fair CPU vs. GPU comparisons without timing skew or GPU async illusions:

1. **Inference Latency Sweep Matrix:**
   - **Batch sizes:** `[1, 32, 256, 1000, 2360, 5000, 20000]`
     - `1`: live single-probe chart point query
     - `1000`: `pinn/inverse.py:predict_multi_timestep` default chunk size
     - `2360`: exact `ThreeViewport.jsx` deduplicated STL single-timestep frame (`BATCH_SIZE = 2500` handles all `2,360` unique blade vertices in 1 batch)
     - `20000`: `POST /api/v1/predict` `MAX_BATCH_SIZE` ceiling
   - **Timing discipline:** `warmup = 5` untimed passes, `repeats = 50` timed passes using `time.perf_counter()`, calling **`torch.cuda.synchronize()` before start AND after end** on CUDA runs so kernel execution is never excluded.
   - **Reported latency statistics (aligning with Sai Ram's `profile_prediction_api.py` + adding `p99_ms`):** `model_load_ms_once`, `min_ms`, `median_ms` (`p50_ms`), `p95_ms`, `p99_ms`, `max_ms`, and `throughput_pts_per_s`.
2. **Memory & Training Telemetry:**
   - **GPU (`cuda`):** Reset peak stats per configuration via `torch.cuda.reset_peak_memory_stats()`, then log `peak_vram_allocated_mb` (`max_memory_allocated()`) and `peak_vram_reserved_mb` (`max_memory_reserved()`).
   - **CPU (`cpu`):** Log `rss_before_mb`, `rss_peak_delta_mb` (via `psutil` where installed), and Python traced peak (`tracemalloc`).
   - **Training benchmark (Shafi CPU vs. GPU runs):** Record `wall_clock_total_s`, `ms_per_epoch`, `epochs_completed`, `device_name`, `torch_dtype`, and confirm **zero accuracy regression** (`|MAE_gpu - MAE_cpu|`, `|k_hat_gpu - k_hat_cpu|`).

---

## 5. Frontend Chart & Benchmark Export Schema (Aligned with Shahab's UI)

Week 4 Day 23–24 exports (`results/benchmarks/pinn_vs_reference_metrics.json` and `.csv`) must mirror `frontend/src/features/analytics/chartData.js` and `frontend/DESIGN.md` conventions so Shahab's Day 24 dashboard renders comparisons without format adapters:

- **Canonical units & bounds:** Time `t` in `s` (`[0, 10]`, discrete `1 s` steps `0..10`), Temperature in `K` (validity guard `[200, 2000] K`, thermal color scale `[300, 1300] K`), Conductivity $k$ in `W/(m·K)`.
- **Approved UI labels:** `"Live PINN"` (for `T_pred`), `"Numerical Reference"` / `"Reference T (K)"` (for `T_exact`), `"Sensor T (K)"` (for `T_obs`).
- **Required JSON top-level structure for Day 23 (`pinn_vs_reference_metrics.json`):**
  ```json
  {
    "schema_version": "1.0",
    "benchmark_label": "analytical_heat_benchmark_not_cfd",
    "validation_npz_sha256": "59accb521c3fd4e24558f27e5e1a7a8845f303dbc7cc30b2305b30b9623fc1f5",
    "models": [
      {
        "model_id": "week2_forward_100ep",
        "label": "Live PINN (Week 2 Baseline)",
        "device": "cpu",
        "accuracy_metrics": {
          "sensor_mse_k2": 0.0,
          "pde_residual_mse_k2_s2": 0.0,
          "bc_mse_k2": 0.0,
          "ic_mse_k2": 0.0,
          "reference_mae_k": 0.0,
          "reference_rmse_k": 0.0,
          "rel_l2_total": 0.0,
          "rel_l2_perturbation": 0.0,
          "max_error_k": 0.0
        },
        "inverse_metrics": {
          "k_true_w_mk": 11.4,
          "k_hat_w_mk": null,
          "k_rel_err_pct": null
        },
        "performance_metrics": {
          "model_load_ms_once": 0.0,
          "peak_vram_mb": 0.0,
          "batch_latencies": [
            { "batch_size": 2360, "min_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0 }
          ]
        },
        "per_timestep_series": [
          { "t_s": 0.0, "mae_k": 0.0, "rmse_k": 0.0, "max_err_k": 0.0, "pred_min_k": 0.0, "pred_max_k": 0.0, "exact_min_k": 0.0, "exact_max_k": 0.0 }
        ],
        "probe_curves": [
          {
            "probe_id": "1_blade_interior_centroid",
            "points": [
              { "x": 0.0, "predicted_k": 0.0, "reference_k": 0.0 }
            ]
          }
        ]
      }
    ]
  }
  ```
- **CSV Companion (`results/benchmarks/pinn_vs_reference_metrics.csv`):** Flat per-model × per-timestamp tidy table (`model_id,device,t_s,reference_mae_k,reference_rmse_k,reference_max_k,pde_residual_mse_k2_s2,bc_mae_k,ic_mae_k,probe_centroid_pred_k,probe_centroid_exact_k,batch_2360_median_ms,peak_vram_mb,benchmark_label`) with leading `# benchmark_label=analytical_heat_benchmark_not_cfd` provenance comment.

---

## 6. Verification Checklist for Days 23–24

1. Verify `frozen_validation_sets.npz` SHA-256 matches `59accb521c3fd4e24558f27e5e1a7a8845f303dbc7cc30b2305b30b9623fc1f5` before running any benchmark.
2. Never combine `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, or `reference_error` into a single aggregate score.
3. Run the identical script across CPU and CUDA GPU (`--device cpu` / `--device cuda`) to prove speedups preserve numerical accuracy with zero regression before handing off CSV/JSON outputs to Shahab on Day 24.
