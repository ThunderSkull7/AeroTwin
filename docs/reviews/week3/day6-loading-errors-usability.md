# Week 3 Day 6 — Loading, Error States & Playback Usability

**Date:** 24 Dec 2026  
**Branch:** `shahab` (changes kept local and uncommitted for review)  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. Completed Improvements

- **Playback bar cleanup (`TimePlaybackBar.jsx`):**
  - Removed the `Live API` / `Mock data` toggle from the primary scrubber bar.
  - Removed unfinished sprint/owner-confirmation wording from the UI footer (`"Discrete 1 s steps (0–10 s)"`).
  - Slider remains non-blocking and keyboard-accessible during loading; selected and displayed timestamps stay distinct across loading, error, and recovery states.
- **UI copy & usability (`App.jsx`, `App.css`):**
  - Replaced jargon with domain labels: **Point Inference**, **Run Prediction**, **Run History** (removed `SQLite`, `Real Model`, decorative `PINN Prediction` tag, and redundant prose).
  - Added mesh-bound hints (`−0.067 to 0.001 m`, `−0.001 to 0.038 m`, `0 to 0.020 m`, `0 to 10 s`) and `:focus-visible` outlines on editable inputs.
  - Made **Run History** rows show `#id · T K · t s · duration ms` inside a scrollable container (`max-height: 280px; overflow-y: auto`).
  - Auto-clears successful `"Simulation saved..."` inline notices after 5 seconds.
- **Tests:** Added error → recovery test in `playbackState.test.js`.
- **Scientific scope preserved:** `200–2000 K` validity limits, `300–1300 K` fixed colour scale, neutral 3D mesh without per-vertex data, and mock labeling unchanged.

## 2. Deferred Suggestions & Blockers

- Auto-fit colour scale or alternate colormap (requires team approval).
- Play/Pause, step buttons, synchronized chart cursor (deferred pending data/latency contract).
- Physical sensor-to-blade validation (Samarth).
- Official API v1 freeze (`docs/api-contract-v1.md`), dedicated timestamp/caching endpoint (Sai Ram / Shafi), and fixed-point chart probe meaning (Shafi).

## 3. Verification Status

- Automated checks: `cd frontend; npm test`, `npm run build`, `git diff --check` (see final report).
- Live-browser QA: **Unverified** (no browser tooling in this environment).
