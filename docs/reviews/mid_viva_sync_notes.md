# Mid-Review Readiness & 15-Minute Mid-Viva Synchronization Notes

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Meeting Lead:** Samarth (`samarth` branch — Mathematics, Data & Governance)  
**Date:** 18 Dec 2026 (Week 2, Day 14) · **Target Window:** Mid-Project Review (`20–27 Dec 2026`, 35 Marks)  
**Related Audits:** [`week2_independent_physics_audit.md`](../audits/week2_independent_physics_audit.md) · [`loss_function_audit.md`](../audits/loss_function_audit.md) · [`week2_reference_comparison.md`](../audits/week2_reference_comparison.md)

---

## 1. Weeks 1–2 Deliverable Readiness Checklist

| Track & Owner | Weeks 1–2 Key Deliverables | Branch Status (18 Dec 2026) | Readiness |
|---|---|---|---|
| **Math, Data & Governance** (Samarth, `samarth`) | Governing 3D heat PDE, standardized SI notation (`K, m, s`), NASA `pyturbo-aero` STL mesh (`4,720` tris), STL inspection, IC/BC specs, analytical benchmark, LHS+ray-cast collocation (`sample_collocation.npz`), geometric validation, loss audit, Day 13–14 audits | Synced with `origin/main` (`b76832d`); Day 14 commit pending push | **READY** |
| **PINN Architecture & Training** (Shafi, `shafi`) | `AeroTwinModel` (`4→64→64→64→1` `Tanh`), `aerotwin_physical_benchmark.pth` (`100` epochs, `loss=9.01e-05`), `pinn/training/losses.py` & `test_losses.py` | `origin/shafi` (`544b68b`) is **11 behind `origin/main`**; no commits `17–18 Dec`; `pinn/pinn.py` imports uncommitted modules | **ACTION NEEDED** (sync branch, commit today, consolidate `pinn/pinn.py`) |
| **Backend & Integration** (Sai Ram, `sairam`) | FastAPI/Starlette endpoints (`/health`, `POST /api/v1/predict`, `POST/GET /api/v1/runs`), SQLite persistence, `PhysicalBenchmarkAdapter`, strict bounds & `[200, 2000] K` / `[300, 1300] K` guards | `origin/sairam` (`8673050`) is **3 ahead, 2 behind `origin/main`** (PR pending for `test_real_inference_api.py`) | **AT RISK ON SOP COMMITS** (merge PR + daily commits) |
| **Frontend & 3D UI** (Shahab, `shahab`) | React + Vite Nordic Technical dashboard, Three.js `STLLoader` (`14,160` verts), Turbo `[300, 1300] K` vertex heatmap, time-series chart, `ModelInfoPanel`, run history wiring | `origin/shahab` (`564b89b`) is **6 ahead, 0 behind `origin/main`** (Week 2 fixes ready for PR) | **READY** (merge `564b89b` PR) |

---

## 2. GitHub SOP Compliance Audit (Mid-Review Rule: `>= 10` Distinct Days in Prior 14 Days)

Evaluated across `2026-12-05` to `2026-12-18` (`85` unique non-merge commits across all branches; all timestamps `+05:30` IST):

| Member | Active Dates (`05–18 Dec`) | Distinct Days (`05–18 Dec`) | Distinct Days (`06–18 Dec`) | Non-Merge Commits | Mid-Review SOP Status |
|---|---|---:|---:|---:|---|
| **Shahab** (`ThunderSkull7`) | `05–18 Dec` (all 14 days) | **14** | **13** | `32` | ✅ **Compliant** |
| **Samarth** (`Samarth Koli`) | `06–08, 10–17 Dec` (+ `18 Dec` today) | **11** (`12` w/ today) | **11** (`12` w/ today) | `13` (+1 today) | ✅ **Compliant** (keep daily commits `19–27 Dec`) |
| **Shafi** (`Shaikshafi29`) | `05–12, 14–16 Dec` (missed `17, 18 Dec`) | **11** | **10** | `17` | ⚠️ **At Threshold** (if review is `21+ Dec`, `12-06` rolls out — commit today/daily!) |
| **Sairam** (`Sairam`) | `05, 07–12, 17 Dec` (missed `06, 13–16, 18 Dec`) | **8** (`7` on `main`) | **7** (`6` on `main`) | `23` | ❌ **Below 10-Day Rule** (cannot hit `10` in `06–19 Dec`; must commit daily immediately & schedule review late in `20–27 Dec` if window allows) |

---

## 3. 15-Minute Mid-Viva Sync Agenda & Team Talking Points

| Time | Speaker | Core Talking Points |
|---|---|---|
| **0:00–3:30** | **Samarth** (Math & Data) | 3D transient heat PDE $\partial T/\partial t = \alpha \nabla^2 T$ over $t \in [0, 10]\text{ s}$ (Inconel 718 $\alpha = 3.2\times 10^{-6}\text{ m}^2/\text{s}$, Kelvin); NASA `pyturbo-aero` STL (`4,720` tris, `NASA-1.3`); LHS + 3-ray parity collocation (`8,000 / 2,400 / 1,600`, `100%` validated); Day 13–14 unseen audit (`MAE 3.56 K` interior, `PDE MSE 10.88 (K/s)^2`); **honest benchmark label** (analytical reference, no CFD). |
| **3:30–7:00** | **Shafi** (PINN) | `AeroTwinModel` (`4→64→64→64→1` `Tanh`, `[-1, 1]` normalization); `pinn/training/losses.py` autograd residual with chain-rule $(2/\Delta u)^2$ scaling; Day 14 cleanup plan (retrain on `sample_collocation.npz` with `L_BC`/`L_IC` + `tau=10 s` scaling to cut `t=0` and boundary error). |
| **7:00–10:30** | **Sai Ram** (Backend) | FastAPI/Starlette endpoints (`/health`, `/api/v1/predict`, `/api/v1/runs` SQLite logging); `PhysicalBenchmarkAdapter` (`"physical-benchmark-v2"`) + `MockPINNAdapter` (`"mock-v1"`); strict `t in [0, 10]`, STL bbox, and `[200, 2000] K` / `[300, 1300] K` validation; confirm backend version `"0.1.0"`. |
| **10:30–14:00** | **Shahab** (Frontend & Demo) | Three.js STL blade viewer (`14,160` verts), `[300, 1300] K` Turbo vertex-color heatmap, `0–10 s` chart & run history; explain interior probe (`971 K`) vs. surface max (`967 K`) physics; Week 2 live demo flow & Mid-Review clip. |
| **14:00–15:00** | **All** (Sync & Sign-Off) | Merge pending PRs (`origin/shahab` `564b89b`, `origin/sairam` `8673050`), sync `origin/shafi`, enforce daily zero-gap commits into Week 3. |

---

## 4. Technical Contract Confirmations & Groupchat Decisions

1. **Time Unit & Window:** `t` is in **seconds (`s`)** over **`[0.0, 10.0] s`** (`validation.py:12–13`), enforced unconditionally.
2. **Temperature Range & Color Scale:**
   - **Standard operating & Turbo color-scale range:** **`300.0 K` to `1300.0 K`** (`PhysicalBenchmarkAdapter`, `notation_and_parameters.md`, `temperatureMapping.js`).
   - **Backend safety guard:** **`200.0 K` to `2000.0 K`** in `ModelManager._run_adapter()` (`manager.py:23–24`). Frontend should reject non-finite values and flag/warn outside `[300, 1300] K` (or reject `< 200 K` / `> 2000 K` consistent with backend).
3. **API Error Codes (`POST /api/v1/predict` & global handlers):**
   - `400 BAD_REQUEST` (invalid UTF-8 JSON or non-object body)
   - `422 VALIDATION_ERROR` (with `details[].reason`: `invalid_batch_size`, `missing_required`, `must_be_finite_number`, `must_be_finite`, `out_of_time_window`, `out_of_domain_bounds`, `unexpected_field`, `must_be_object`, `must_be_boolean`, `mutually_exclusive`, `missing_coordinates`, `must_be_array`)
   - `503 MODEL_UNAVAILABLE` (model not ready & `allow_mock=false`)
   - `500 INFERENCE_ERROR` / `500 INTERNAL_ERROR` (and `404`/`405` via global Starlette handler; no dedicated HTTP `504` timeout envelope exists in backend yet, so frontend should handle network/AbortController timeouts client-side).
4. **`/api/v1/runs` Contract & Limits:**
   - `POST /api/v1/runs` requires `status` (`"completed"` | `"failed"`), non-empty `coordinates`, equal-length `predictions`, `model` (dict), finite `duration_ms >= 0` (optional `label`). Returns `201`. Errors use `400` / `404` `INVALID_SIMULATION_RUN`.
   - `GET /api/v1/runs` supports `limit` (default `50`, allowed `1..100`, ordered newest first, no `offset`). **No max-runs or max-points limit is enforced in DB yet** (recommended to align `MAX_BATCH_SIZE = 20000` in Week 3).
5. **Versioning:**
   - **Backend service version:** Confirmed **`"0.1.0"`** (note: `/health` currently omits a service version and `ModelStatus.to_health_dict()` omits `version`, causing UI `"Unknown"` — Sai Ram to expose `"0.1.0"` in `config.py` / `/health` and Shahab to keep `"physical-benchmark-v2"` strictly for the PINN model).
6. **Why Chart (`971 K` at `t=5`) > 3D Blade Mesh Max (`967 K` at `t=5`):**
   - `INITIAL_INPUT = (-0.0330225, 0.0185015, 0.01)` is the **AABB bounding-box midpoint**, which lies **outside the concave side of the curved STL blade** (`points_inside_closed_mesh == False`) and sits at the peak of the box-domain analytical sinusoid (`1039.96 K`, `971.04 K`, `886.25 K`). Meanwhile, STL surface vertices span `[777.67, 967.17] K` at `t=5`.
   - **Nothing is wrong with how Shahab calls the model.** Recommended Week 3 probe default: the verified interior **STL centroid `(-0.037875, 0.015851, 0.01)`** (`inside STL == True`, giving `1026.52 K`, `959.43 K`, `880.92 K`).

---

## 5. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-18 | Samarth | `samarth` | Completed Mid-Review SOP branch audit, 15-min Mid-Viva sync notes, and technical contract confirmations — Day 14 deliverable |
