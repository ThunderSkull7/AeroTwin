# Week 4 Day 1 — Dashboard Usability Audit & Visual Fixes

**Date:** 26 Dec 2026 | **Branch:** `shahab` | **Owner:** Shahab

## Issues Identified & Fixed

1. **Missing vertical gap above playback scrubber (`frontend/src/app/App.css`):** `.viewer-panel` lacked `gap`, causing `TimePlaybackBar` to touch the bottom border of `ThreeViewport`. Added `gap: 12px`.
2. **Awkward KPI capitalization (`frontend/src/app/App.css`):** `.kpi-value` applied `text-transform: capitalize`, turning technical backend states like `not_loaded` into `Not_loaded`. Removed `text-transform: capitalize`.
3. **Hard-coded warning colors (`frontend/src/app/App.css`):** `.feedback-warning` used hard-coded `rgba(180, 83, 9, 0.1)` and `var(--color-warning)` instead of semantic theme tokens (`var(--warning-tint)`, `var(--warning)`, `var(--warning-border)`).
4. **Cramped tablet/mobile layout (`frontend/src/app/App.css`):** `.input-grid` stayed 4 columns down to `700px` and `.header h1` stayed `32px` on narrow viewports. Switched `.input-grid` to 2 columns at `<= 900px` and scaled `.header h1` to `26px` at `<= 700px`.
5. **Narrow-screen 3D viewport crowding (`frontend/src/features/viewer/ThreeViewport.css`):** On screens `<= 520px`, the floating `.temperature-legend` overlay overlapped the blade alongside `Reset view`. Hid the duplicate floating legend below `520px` (the sidebar `Temperature Range` panel remains visible) and allowed `.three-viewport-overlay` to use full available width.

## Data Presentation & States Reviewed

- Temperature units (`K`), time units (`s`), `0–10 s` playback window, `200–2000 K` validity limits, and `300–1300 K` fixed colour scale are consistent across `App.jsx`, `ThreeViewport.jsx`, `TimePlaybackBar.jsx`, and `chartData.js`.
- Live PINN predictions vs. mock/demo data remain explicitly distinguished; 3D mesh stays neutral when per-vertex data is unavailable; sensor markers remain `Pending validation`.

## Remaining Issues / Limitations

- Live-browser visual QA across desktop/tablet/mobile viewports requires a browser environment with Chrome debugging enabled (unavailable in this session).
- Duplicate floating legend vs. sidebar legend at desktop widths could be consolidated once approved as a design change.
- Unresolved team items remain unchanged: physical sensor-to-blade validation (Samarth), API v1 freeze and timestamp/caching endpoint (Sai Ram / Shafi), and checkpoint metadata (`P21`, Shafi).
