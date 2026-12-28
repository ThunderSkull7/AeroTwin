# Week 4 Day 3 — PINN vs. Analytical Reference Comparison Chart

**Date:** 28 December 2026 | **Branch:** `shahab` | **Owner:** Shahab

## 1. Initial Git & Chart Architecture

- Starting branch: `shahab` at `fee532e` (aligned with `origin/main` and `origin/shahab` after PRs `#61`, `#62`, and `#63` merged).
- Preserved untracked screenshots untouched: `docs/reviews/week2/day11-empty-state.png`, `day11-partial-invalid.png`, `day11-status-waiting.png`.
- Committed the existing surface-locking, click-to-pick raycasting, and depth-accurate two-layer 3D probe work cleanly first as **`3b79126`** (`fix(viewer): snap predictions to STL blade surface, add click-to-pick raycasting, and depth-accurate probe`).
- Existing chart architecture prior to Day 3:
  - `TemperatureChart.jsx` + `ChartContainer.jsx` + `chartData.js` using lazy-loaded `plotly.js-dist-min`, cached `plotlyModuleRef`, `ResizeObserver` reuse, and `buildChartRenderSignature()` redraw gating.
  - No comparison view existed between live/audited PINN outputs and an approved numerical/analytical reference.

## 2. Data Sources Inspected & Team Coordination Notes

| Artifact | Owner / Status | Comparable to Active Checkpoint? | Notes |
| :--- | :--- | :--- | :--- |
| `docs/audits/timeseries_bounds_check.json` | Samarth (`PR #62`, merged) | **Yes** | Evaluates exact active checkpoint `pinn/models/aerotwin_physical_benchmark.pth` vs. exact separable 3D transient heat analytical reference (`T_ref = 800.0 K`, `A = 250.0 K`, `α = 3.200e-6 m²/s`) across all `11` discrete steps (`0..10 s`) at both Blade Interior Centroid and Domain BBox Midpoint. |
| `docs/audits/week2_reference_comparison.json` | Samarth (merged) | **Yes (metrics only)** | Same checkpoint & benchmark over `13,182` held-out grid points (`13×13×13×6`, `t = 0, 2, 4, 6, 8, 10 s`). Provides separated metrics (`MAE`, `RMSE`, `Max Error`, `Rel L₂ total`, `Rel L₂ δT`, `PDE Residual MSE/RMS`). Contains no paired pointwise `(T_pred, T_exact)` arrays. |
| `docs/audits/week2_independent_physics_audit.md` | Samarth (merged) | Reference context | Independently confirms `seed=999` collocation errors and explains why interior/bbox midpoint peaks exceed curved STL surface max at `t = 5 s`. |
| `data/benchmarks/frozen_validation_sets.npz` & `docs/benchmarks/week4_benchmark_plan.md` | Samarth (`PR #63`, merged) | Pending Day 23 export | Defines locked validation coordinates, `analytical_heat_benchmark_not_cfd` provenance label, separated metrics SOP, and future `results/benchmarks/pinn_vs_reference_metrics.json` schema. No model-export JSON exists yet. |
| `data/synthetic/benchmark_summary.json` | Samarth (synthetic) | **No — excluded** | Uses a **different** analytical benchmark (`T_0 = 300.0 K`, `amplitude = 800.0 K`, `t_exact ∈ [300.04, 1004.49] K`). Excluded to prevent scientifically invalid cross-benchmark comparison. |

## 3. Data Compatibility & Validation Checks

Implemented in pure JS (`frontend/src/features/analytics/comparisonData.js`, zero React/CSS/Plotly imports):
- **Unit compatibility:** Requires both `pinnUnit === 'K'` and `referenceUnit === 'K'`; rejects incompatible units (e.g., `°C` vs. `K`).
- **Benchmark compatibility:** Rejects mismatched `pinnBenchmarkId` / `referenceBenchmarkId`.
- **Coordinate alignment:** Checks `{ x, y, z }` match within `1e-5 m` tolerance whenever coordinates are supplied (never assumes matching array lengths imply matching locations).
- **Timestamp alignment & ordering:** Verifies `|p.t - r.t| <= 1e-6 s` per entry and sorts validated points chronologically.
- **Finite numeric checks:** Omits partial non-finite samples with an explicit count; rejects empty, missing, or all-invalid datasets with honest unavailable/invalid status.
- **Stale-response protection:** `getComparisonViewState()` rejects responses where `responseDatasetKey !== activeDatasetKey`.
- **Scientific integrity labeling:** Always labels reference data as **Analytical Reference (3D heat equation benchmark — not CFD/FEA ground truth)** with provenance tag `analytical_heat_benchmark_not_cfd` — never "CFD ground truth".

## 4. Comparison Chart Implementation & Verified Metrics

- **Component:** `frontend/src/features/analytics/ComparisonChart.jsx`
  - Uses existing `SectionPanel`, `StatusBadge`, `EmptyState`, lazy `import('plotly.js-dist-min')` cached in `plotlyModuleRef`, `ResizeObserver` reuse, and `buildComparisonRenderSignature()` redraw gating (`Plotly.react`).
  - Flat Sandstone & Copper styling (`frontend/src/features/analytics/Analytics.css`):
    - **PINN Prediction:** solid copper `#B87550`, circle markers.
    - **Analytical Reference:** dashed slate-cobalt `#3D5A80`, diamond markers.
    - Subtle dotted vertical line synced to the `0–10 s` playback slider (`activeTimeS`).
  - **Dataset selector tabs:**
    - `Blade Centroid`: `(-0.0443, 0.0186, 0.0107) m` (default, interior blade centroid).
    - `BBox Midpoint`: `(-0.0330, 0.0185, 0.0100) m` (sinusoidal peak / historical midpoint).
    - `Current Form Point`: Honest **Unavailable** empty state explaining no approved analytical reference endpoint exists for arbitrary user-picked `(x, y, z)` coordinates (without affecting any other panel).
- **Verified Separated Metrics Displayed** (source: `docs/audits/week2_reference_comparison.json`, `13,182` held-out grid pts, `t ∈ [0, 10] s`; never blended into one score):
  - `MAE`: **`4.69 K`**
  - `RMSE`: **`6.54 K`**
  - `Max Error`: **`30.82 K`**
  - `Rel L₂ (total T)`: **`0.786%`**
  - `Rel L₂ (δT vs 800 K)`: **`12.53%`**
  - `PDE Residual RMS`: **`3.30 K/s`**
  - `PDE Residual MSE`: **`10.92 (K/s)²`**
  - Metrics with missing/null/non-finite values are automatically omitted by `buildComparisonMetricsView()`.
  - `sensor_mse`, `bc_error`, and `ic_error` are intentionally omitted from this held-out grid strip because `week2_reference_comparison.json`'s `overall_heldout_grid` object does not report them (they belong to separate collocation/sensor subsets).

## 5. Regression Issue Fixed During Review

- **`frontend/src/app/App.jsx` (`updateInput`):** Editing `x`, `y`, or `z` manually after clicking the 3D blade previously left `pickedPreviewPoint` pointing at the old clicked coordinate. Updated `updateInput` to clear `pickedPreviewPoint` when any spatial coordinate field changes manually.
- **`frontend/src/features/analytics/ComparisonChart.jsx`:** Removed unused `eyebrow` prop when calling `SectionPanel` (matching `SectionPanel.jsx`'s actual prop contract).

## 6. Files Modified & Added

- Added:
  - `frontend/src/features/analytics/comparisonData.js`
  - `frontend/src/features/analytics/comparisonData.test.js`
  - `frontend/src/features/analytics/ComparisonChart.jsx`
  - `docs/reviews/week4/day3-pinn-reference-comparison.md`
- Modified:
  - `frontend/src/app/App.jsx`
  - `frontend/src/features/analytics/Analytics.css`

## 7. Verification Results

- **Unit tests (`cd frontend; npm test`):** **67 passed, 0 failed** (`162.81 ms`), including 7 new tests in `comparisonData.test.js` (fixture validation, missing/empty/invalid handling, unit/timestamp/coordinate/benchmark mismatch rejection, stale-response guard, metric filtering/formatting, redraw signature stability, and real audit JSON integration).
- **Production build (`cd frontend; npm run build`):** Passed in `9.83s` (`63 modules transformed`)
  - `dist/index.html`: `0.49 kB` (`gzip: 0.30 kB`)
  - `dist/assets/turbine_blade-DuDHIf3r.stl`: `236.08 kB`
  - `dist/assets/index-B_Lt963P.css`: `25.08 kB` (`gzip: 4.88 kB`)
  - `dist/assets/index-Ciy0saYS.js`: `301.71 kB` (`gzip: 94.68 kB`)
  - `dist/assets/three-vendor-C01vkUrn.js`: `551.75 kB` (`gzip: 137.85 kB`)
  - `dist/assets/plotly.min-BBSHR4GZ.js`: `4,789.17 kB` (`gzip: 1,486.32 kB`) — lazy loaded
- **Diff check (`git diff --check`):** Passed (exit code `0`).
- **Dev server startup (`npm run dev -- --port 5173 --strictPort`):** Ready in `340 ms`, responded `HTTP 200` (`560` bytes), stopped cleanly afterward.

## 8. Browser QA Status

**Pending — blocked by unavailable Chrome DevTools connection.**
The browser subagent could not connect to Google Chrome (`ENOENT: C:\Users\shaha\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). Viewports `1440×900`, `1024×768`, `768×1024`, and `390×844`, tab switching, and console error inspection were **not** performed and are not claimed as verified.

## 9. Missing Data, External Dependencies & Next Steps

- **Implemented:** Audited Week 2/3 paired comparison (`Blade Centroid`, `BBox Midpoint`), honest unavailable state for arbitrary user-picked points, separated held-out grid metrics, strict unit/coordinate/timestamp/stale-response validation.
- **Blocked / Pending Team Work:**
  - Live per-point analytical/numerical reference endpoint for arbitrary user-picked `(x, y, z)` coordinates (Sai Ram / Samarth).
  - Week 4 Day 23 locked benchmark export `results/benchmarks/pinn_vs_reference_metrics.json` on `data/benchmarks/frozen_validation_sets.npz` (Samarth / Shafi).
  - Updated Week 4 trained checkpoint replacing the 100-epoch Week 2 baseline (Shafi).
  - Live-browser QA at `1440×900`, `1024×768`, `768×1024`, and `390×844` once Chrome remote debugging is enabled.
