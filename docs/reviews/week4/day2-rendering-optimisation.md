# Week 4 Day 2 — 3D Mesh Rendering Optimisation & Issue Resolution

**Date:** 27 December 2026 | **Branch:** `shahab` | **Owner:** Shahab

## 1. Initial Git & Architecture State

- Starting branch: `shahab` (head `330ed6b`, pushed to `origin/shahab`, ahead of `47b68ad` — Day 1 — by commits `80b4022`, `ee7e19e`, and `330ed6b`).
- Untracked files preserved untouched: `docs/reviews/week2/day11-empty-state.png`, `day11-partial-invalid.png`, `day11-status-waiting.png`.
- Baseline before Day 2 edits:
  - `ThreeViewport.jsx` already had STL vertex deduplication (`14,160 → 2,360`), `BATCH_SIZE = 2500`, an in-memory timestep cache, and `three-vendor` code splitting from `330ed6b`.
  - **However**, all Three.js setup, mesh loading, vertex deduplication, and prediction fetching lived inside a **single monolithic `useEffect`** depending on `[meshUrl, timeSeconds, refreshKey, modelKey, dataSource, mockHeatmapMessage]`.

## 2. Existing Issues Discovered & Fixed

| Issue | Location | Root Cause | Fix Applied |
| :--- | :--- | :--- | :--- |
| Full WebGL scene, renderer, camera, `OrbitControls`, lights, STL mesh, and probe rebuilt on every `timeSeconds` / `refreshKey` / `dataSource` change | `frontend/src/features/viewer/ThreeViewport.jsx` | Single `useEffect` owned mount setup, STL loading, and per-timestep prediction fetching | Split into decoupled effects: (1) mount-only scene/renderer/camera/controls/RAF/`ResizeObserver`, (2) STL load/normals/bounds/framing/deduplication keyed on `[meshUrl]`, (3) prediction/cache/color-attribute updates keyed on `[meshVersion, meshUrl, timeSeconds, refreshKey, modelKey, dataSource, mockHeatmapMessage]`, (4) in-place color-scale recolor, (5) probe sync on `[probePoint, meshVersion]` |
| GPU/memory leak if component unmounts during async `STLLoader.load()` | `frontend/src/features/viewer/ThreeViewport.jsx` | Cleanup ran before `loader.load` resolved, then `if (disposed) return` exited without disposing `loadedGeometry` | Immediately call `loadedGeometry.dispose()` when `disposed` is true after `STLLoader` resolves |
| Redundant `buildVertexColorBuffer()` double pass & per-update `BufferAttribute` allocation | `frontend/src/features/viewer/ThreeViewport.jsx`, `frontend/src/features/viewer/temperatureMapping.js` | `loadAndPredict()` called `buildVertexColorBuffer()` once just for `{ min, max }` and discarded the `169,920`-byte `Float32Array`, then `applyVertexColors()` allocated another `169,920`-byte buffer and replaced the `BufferAttribute` | Validated once via `validateTemperatureSamples()`, added optional backwards-compatible `targetBuffer` parameter to `buildVertexColorBuffer()`, reused the existing `color` `BufferAttribute` via `needsUpdate = true`, and skipped redundant `material.needsUpdate` |
| `TimePlaybackBar` lost previously displayed timestamp (`Displayed: None`) while loading a new timestep | `frontend/src/features/viewer/ThreeViewport.jsx` | Loading branch always sent `loadedTimeS: null` and tore down the displayed mesh | Tracked `displayedTimeRef` across loads on the same mesh/model context so `loading` preserves `loadedTimeS` while keeping the prior heatmap visible; cleared heatmap and reset `displayedTimeRef` on error, mock mode, or context change |
| Explicit heatmap clear missing on `live → mock` switch once mesh persists | `frontend/src/features/viewer/ThreeViewport.jsx` | Previously masked by full scene teardown | Added `clearMeshHeatmap(geometry, material)` and called it on mock switch, cache-context change, and errors |
| Discarded `livePlaybackProbe` state firing unused `POST /api/v1/predict` on every `playbackTime` change and every 10 s `health` poll | `frontend/src/app/App.jsx` | UI readout was removed in `80b4022`, leaving `const [, setLivePlaybackProbe] = useState(...)` and its effect active | Removed dead state and unused effect (no user-facing functionality changed) |
| Redundant `App` re-renders from 10 s health poll and unnecessary Plotly redraws on unrelated state updates | `frontend/src/app/App.jsx`, `frontend/src/features/analytics/chartData.js`, `frontend/src/features/analytics/TemperatureChart.jsx` | `setHealth(nextHealth)` always stored a new object reference, `mapPredictionToChartPoints()` created a new array every render, and `TemperatureChart` always called `import('plotly.js-dist-min')` + `Plotly.react()` and rebuilt `ResizeObserver` | Guarded `setHealth` with JSON equality check; memoized `liveSweepChartPoints` and mock lookups; cached Plotly module in a ref; added pure `buildChartRenderSignature()` to skip `Plotly.react()` when `(container, signature)` is unchanged; reused `ResizeObserver` across redraws and cleaned it up on purge/unmount |
| Stale time-sweep responses could overwrite newer runs | `frontend/src/app/App.jsx` | `fetchTimeSweepForPoint()` lacked request sequencing | Reused existing `createRequestSequencer()` via `sweepSeqRef` in `fetchTimeSweepForPoint`, `runPrediction`, and `openRun` |

## 3. Files Changed

- `frontend/src/features/viewer/ThreeViewport.jsx`
- `frontend/src/features/viewer/temperatureMapping.js`
- `frontend/src/features/viewer/temperatureMapping.test.js`
- `frontend/src/features/analytics/TemperatureChart.jsx`
- `frontend/src/features/analytics/chartData.js`
- `frontend/src/features/analytics/chartData.test.js`
- `frontend/src/app/App.jsx`
- `docs/reviews/week4/day2-rendering-optimisation.md`

## 4. Verification & Measurements

### Test Conditions & Dataset
- Representative mesh on disk: `data/meshes/turbine_blade.stl` (`236,084` bytes, `4,720` triangles, `14,160` unindexed vertices, **`2,360` unique vertices** at `1e-6 m` precision).
- No fabricated larger datasets were introduced.
- Backend model verified locally on CPU: `aerotwin_physical_benchmark.pth` (`mode: real`, `version: physical-benchmark-v2`, `backend version: 0.1.0`).

### CPU Buffer & Validation Micro-Benchmark (Node.js, 100 iterations)
Using real `turbine_blade.stl` vertex coordinates and a synthetic linear ramp solely for CPU timing (not PINN output and **not** WebGL GPU frame time):

| Path | Before (per update) | After (per update) | Result |
| :--- | :--- | :--- | :--- |
| Uncached timestep CPU path (`copy + dedup + expand + 2× color` vs. `cached dedup + expand + 1× validate + reused color buffer`) | `4.244 ms` (`424.44 ms` / 100 iters), `509,760` bytes temp allocations | `0.502 ms` (`50.23 ms` / 100 iters), `0` bytes copy/color allocations | **`8.45×` faster** CPU JS update |
| Recolor / cache-hit CPU path (`Auto-scale ↔ Fixed` or cached scrub) | `0.472 ms` (`47.17 ms` / 100 iters), `169,920` bytes color allocation | `0.424 ms` (`42.44 ms` / 100 iters), `0` bytes color allocation | Eliminates `169.9 KB` allocation per toggle/scrub |

### Live Backend Inference Timing (CPU, real `turbine_blade.stl`, `t = 5 s`)
Measured against `http://127.0.0.1:8000` with `aerotwin_physical_benchmark.pth` (`isMock: false`, blade range `777.67–967.17 K`):

| Request Strategy | Total Latency | Speedup |
| :--- | :--- | :--- |
| `14,160` vertices in `15` batches (`batchSize = 1000`, pre-`330ed6b`) | `220.6 ms` | baseline |
| `2,360` unique vertices in `1` batch (`batchSize = 2500`, current) | `23.7 ms` | **`9.32×` faster** |

> Note: WebGL GPU shader frame times, draw-call timings, and heap retention during live browser rotation remain **unmeasured** because Chrome DevTools remote debugging was unavailable.

### Automated Checks
- `cd frontend; npm test`: **59 passed, 0 failed** (`134.48 ms`), including 2 new unit tests:
  - `buildVertexColorBuffer reuses matching targetBuffer in-place and reallocates on length mismatch`
  - `buildChartRenderSignature is stable for identical inputs and changes on data, time, or theme updates`
- `cd frontend; npm run build`: **passed** (`10.17s`)
  - `dist/index.html`: `0.49 kB` (`gzip: 0.30 kB`)
  - `dist/assets/turbine_blade-DuDHIf3r.stl`: `236.08 kB`
  - `dist/assets/index-Byi38VLX.css`: `22.17 kB` (`gzip: 4.45 kB`)
  - `dist/assets/index-BDtXlplY.js`: `273.23 kB` (`gzip: 85.29 kB`)
  - `dist/assets/three-vendor-D27ojIAL.js`: `550.51 kB` (`gzip: 137.50 kB`)
  - `dist/assets/plotly.min-BBSHR4GZ.js`: `4,789.17 kB` (`gzip: 1,486.32 kB`) — lazy loaded
- `git diff --check`: **passed** (exit code `0`).
- Startup smoke checks:
  - Frontend preview (`http://localhost:5173/`): `HTTP 200` (`486` bytes).
  - Backend health (`http://127.0.0.1:8000/health`): `{"status":"ok","service":"aerotwin-backend","version":"0.1.0","model":{"state":"ready","mode":"real","checkpoint":"aerotwin_physical_benchmark.pth","device":"cpu","version":"physical-benchmark-v2"}}`.

## 5. Browser & Responsive QA Status

**Pending — blocked by unavailable Chrome DevTools connection.**
The browser subagent could not attach to Google Chrome (`ENOENT: C:\Users\shaha\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). Viewports `1440 × 900`, `1024 × 768`, `768 × 1024`, and `390 × 844`, interactive OrbitControls camera preservation, and live visual checks were **not** executed and are not claimed as verified.

To unblock live QA: start Google Chrome, enable remote debugging at `chrome://inspect/#remote-debugging`, and re-run the browser checks on `http://localhost:5173/`.

## 6. Resource-Management Observations

- Scene, camera, renderer, lights, `OrbitControls`, `ResizeObserver`, and RAF loop mount once and dispose on unmount.
- STL `BufferGeometry`, `MeshStandardMaterial`, and probe `SphereGeometry`/`MeshBasicMaterial` instances are explicitly removed from the scene and disposed when replaced or unmounted — including the async `STLLoader` race when unmounted mid-load.
- `color` `BufferAttribute` is mutated in-place on updates of identical vertex count, avoiding repeated GPU buffer allocation.
- `TemperatureChart` disconnects its `ResizeObserver`, purges Plotly DOM state, and clears cached render signatures on state exit and unmount.

## 7. Remaining Concerns & Team Dependencies

- **Unused legacy CSS in `ThreeViewport.css`:** `.temperature-legend`, `.legend-heading`, `.legend-gradient`, `.legend-values`, and `.legend-range` remain after the floating legend JSX was removed in `80b4022`. Left untouched to avoid unrelated cleanup.
- **Mapping & deduplication precision dependency (Samarth / Shafi):** Vertex deduplication assumes coordinates within `1e-6 m` (`0.001 mm`) share the same predicted temperature, and `expandUniqueTemperatures()` preserves exact index mapping for the unindexed STL vertex buffer.
- **Unresolved external dependencies:** Physical sensor-to-blade validation (Samarth), API v1 freeze and server-side caching/timestamp contract (Sai Ram / Shafi), checkpoint metadata (`P21`, Shafi), and live-browser QA across all four target viewports.
