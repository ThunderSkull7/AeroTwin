# Week 3 Day 1 — Time-Series Playback Design & Notes

**Date:** 19 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. Design Decisions

- **Playback range & step:** `0–10 s` with discrete `1 s` steps (`PLAYBACK_STEP_S = 1`), matching the existing `buildTimeSweepCoordinates` sweep (`t = 0..10 s`) and `validation.py` `[0.0, 10.0] s` bound.
- **No silent interpolation:** Slider-to-sample mapping uses exact requested timestamps via `POST /api/v1/predict` for the `14,160` STL vertices. Continuous vs. discrete/nearest-sample playback remains pending owner sign-off.
- **Selected vs. displayed timestamp separation:** `TimePlaybackBar` renders both `Selected time` and `Displayed prediction` separately so pending or failed requests never claim the newly selected timestamp is displayed.
- **Component reuse:** Reused `StatusBadge` (`frontend/src/components/StatusBadge.jsx`) and existing theme tokens (`--surface-2`, `--border`, `--accent`, `--text`, `--muted`, `--danger`).
- **Decoupled from form typing:** `ThreeViewport` now tracks `playbackTime` instead of `input.t` directly, preventing accidental batch mesh requests while typing in the Run Simulation form.

## 2. Assumptions & Open Owner Decisions

- **Sai Ram (Backend):** Confirm whether a dedicated `/api/v1/predict/timestamp` endpoint, response caching, or expected latency SLA will be provided for continuous scrubbing, and confirm `version` exposure in `/health` (currently `"Unknown"` in Model Information; Samarth's `mid_viva_sync_notes.md` notes `"0.1.0"`).
- **Shafi (PINN):** Confirm whether the model is intended for continuous `t in [0.0, 10.0] s` evaluation or fixed discrete steps, and address the Week 2 independent audit findings (`pinn/pinn.py` missing imports and boundary/IC error reduction).
- **Physics scope:** Treated strictly as transient 3D heat conduction `(x, y, z, t) -> T`. Coupled Navier–Stokes remains unimplemented pending mentor confirmation.

## 3. Files Added / Modified

- Added `frontend/src/features/playback/playbackState.js`
- Added `frontend/src/features/playback/playbackState.test.js`
- Added `frontend/src/features/playback/TimePlaybackBar.jsx`
- Added `frontend/src/features/playback/TimePlaybackBar.css`
- Modified `frontend/src/features/viewer/ThreeViewport.jsx` (`onPlaybackStateChange`)
- Modified `frontend/src/app/App.jsx` (`playbackTime`, `playbackViewer`, `<TimePlaybackBar />`)
