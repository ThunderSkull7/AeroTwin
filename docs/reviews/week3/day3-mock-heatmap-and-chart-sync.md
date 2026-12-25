# Week 3 Day 3 — Mock Playback Chart Sync & Neutral 3D Mesh

**Date:** 21 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. What Updates at Each Timestamp (Mock Mode)

- **Selected time vs. displayed prediction:** `TimePlaybackBar` matches the selected timestamp via exact match (`getExactMockSample`). Missing/invalid samples report `Missing sample` / `Invalid sample` with `displayedTimeS: null` (no interpolation, no nearest-sample fallback).
- **Temperature chart:** `buildMockPlaybackChartPoints()` drives `TemperatureChart` with cumulative exact mock points `{ x: t, y: probeTempK }` up to and including `selectedTimeS`, labeled **`Mock data — not a PINN prediction`**.
- **3D heatmap:** **Unavailable in mock mode.** `MOCK_PLAYBACK_SAMPLES` contains aggregate/probe values (`minK`, `maxK`, `probeTempK`) and **no** validated per-vertex temperatures matching the `14,160`-vertex STL mesh. `getMockHeatmapAvailability()` returns `available: false`, and `ThreeViewport` preserves a **neutral blade mesh** with an explicit status message. No vertex values are fabricated.
- **Scene stability:** In mock mode, `ThreeViewport` receives a constant `timeSeconds` (`INITIAL_INPUT.t`) so scrubbing the slider does **not** reload the STL, reset camera position, or disturb orbit controls.
- **Colour scale & limits:** Unchanged — `300–1300 K` standard-operation colour scale (`TEMP_COLOR_SCALE_K`), `200–2000 K` validity limits (`TEMP_VALIDITY_LIMITS_K`). Endpoint saturation within `200–2000 K` remains permitted (`P19`).

## 2. Pre-Change State

- PR #52 (Day 2 labeled mock playback) is already **`MERGED`** in `origin/main` (`cdb2799`).
- No open PR exists for `shahab`, so Day 3 opens a new draft PR to `main`.

## 3. Verification & Open Decisions

- Automated checks: `cd frontend; npm test`, `npm run build`, `git diff --check` (reported in PR).
- Live-browser visual/interactive verification: **Unverified** (no browser tooling available).
- Pending owner decisions: live timestamp semantics (Sai Ram / Shafi), official API v1 contract freeze (`docs/api-contract-v1.md`), and fixed-point chart probe meaning (Shafi).
