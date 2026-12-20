# Week 3 Day 2 — Labeled Mock Playback & Day 1 Audit

**Date:** 20 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. Day 1 Audit (against `origin/main` @ `fa4df65`)

- **PR #49 & PR #48:** Both **`MERGED`** in `origin/main`.
- **Selected vs. displayed timestamps:** **Complete** (`TimePlaybackBar.jsx` + `playbackState.js`).
- **Loading, error, unavailable, out-of-sync states:** **Complete** (`ThreeViewport.jsx` emits `loading` before STL load and clamps `requestedTime` once).
- **Keyboard interaction:** **Complete** (native `<input type="range" min={0} max={10} step={1} />` with `<label>` + `aria-label`).
- **Decoupled from Run Simulation typing:** **Complete** (`ThreeViewport` tracks `playbackTime`, not `input.t`).
- **Live-browser visual verification:** **Unverified** (no browser tooling in this environment).

## 2. Day 2 Implementation

- **Mock dataset:** `frontend/src/features/playback/mockPlaybackData.js` (`MOCK_PLAYBACK_SAMPLES`, exact integer `0–10 s` steps, labeled **`Mock data — not a PINN prediction`** in code and UI).
- **Exact selection only:** `getExactMockSample()` matches `item.t === targetTimeS` only — **no interpolation** and **no nearest-sample fallback**. Missing or invalid samples (`< 200 K`, `> 2000 K`, non-finite, or `minK > maxK`) return explicit `missing` / `invalid` states.
- **UI integration:** `TimePlaybackBar` adds a `Live API` / `Mock data` toggle (`aria-pressed`), defaulting to `Live API` so mock data is never mistaken for live PINN output. Mock mode does not overwrite or masquerade as live `ThreeViewport` / `Run Simulation` data.
- **Scope:** Transient 3D heat conduction only; no coupled Navier–Stokes or thermal-stress support implied.

## 3. Open Owner Decisions

- **Sai Ram / Shafi:** Confirm whether live playback should use exact discrete timestamps, nearest samples, continuous evaluation, or a dedicated `/api/v1/predict/timestamp` endpoint.
- **API v1 freeze:** `docs/api-contract-v1.md` remains a working contract pending team freeze confirmation.
- **Shafi:** Physical meaning of the fixed-point chart probe and why its value exceeds the blade surface range.
