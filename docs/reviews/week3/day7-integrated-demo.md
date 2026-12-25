# Week 3 Day 7 — Integrated 3D Time-Series Dashboard Demo

**Date:** 25 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. End-to-End Flow Verification

Flow: **timestamp selection → request or exact mock sample → response validation → chart & displayed timestamp update → supported 3D update**

### Automated Frontend Checks (rerun on `9d79e38`)
- `cd frontend; npm test`: **50 passed, 0 failed** (covers request serialization `options.allow_mock: false`, monotonic stale-response rejection, `0–10 s` validation, `200–2000 K` validity limits, `300–1300 K` colour scale, exact mock matching, neutral 3D mesh gating, sensor-marker gating, error → recovery transition, and `/health` version mapping).
- `cd frontend; npm run build`: **built in 10.35s** (`dist/assets/index-BKaOkMA4.js` 820.44 kB; lazy `plotly.min` 4,789.17 kB).
- `git diff --check`: clean.

### Live Backend Spot-Check (`TestClient`, real checkpoint loaded)
- `AEROTWIN_MODEL_PATH = pinn/models/aerotwin_physical_benchmark.pth`, `AEROTWIN_ALLOW_MOCK_FALLBACK = false`
- `GET /health` → `200 OK`: `version = "0.1.0"`, `model.state = "ready"`, `model.mode = "real"`, `model.version = "physical-benchmark-v2"`.
- `POST /api/v1/predict` at `(-0.0330225, 0.0185015, 0.01)` with `options.allow_mock: false`:
  - `t = 0.0 s` → `200 OK`, `is_mock = False`, `temperature_k = 1039.961 K`
  - `t = 5.0 s` → `200 OK`, `is_mock = False`, `temperature_k = 971.043 K`
  - `t = 10.0 s` → `200 OK`, `is_mock = False`, `temperature_k = 886.25 K`

## 2. Concise Demo Script (for Team Lead / Reviewer)

1. Start backend with `AEROTWIN_MODEL_PATH` and `AEROTWIN_ALLOW_MOCK_FALLBACK=false` (`README.md`).
2. Start frontend (`cd frontend; npm run dev` or `npm run demo`).
3. Confirm header shows **Backend connected**, Model Information shows **Backend version: `0.1.0`** and **Model version: `physical-benchmark-v2`**.
4. Scrub the `0–10 s` playback slider (`0 s`, `5 s`, `10 s`) — confirm **Selected time** updates immediately and **Displayed** updates only after the response completes; camera and orbit controls remain stable.
5. Submit **Run Prediction** — confirm single-point readout updates, **Run History** records the run, and the chart plots `Time (s)` vs `Temperature (K)`.
6. Stop the backend to confirm honest **Offline / Unavailable** state and neutral blade mesh; restart and re-run to confirm recovery.

## 3. Limitations, Unverified Items & Open Owner Decisions

- **Live-browser visual QA & screenshots:** **Unverified** (no browser tooling available in this environment). No screenshots or video clips were fabricated or reused.
- **Sensor markers:** Kept in `Pending validation` state (`data/sensors/sensors_manifest.json` defines 24 synthetic/mock probes aligned with `mock_sensor_schema.json`).
- **3D mock heatmap:** Kept neutral (no per-vertex mock predictions exist).
- **Open owner decisions:**
  - **Samarth:** Physical blade-to-sensor mapping validation before enabling 3D sensor markers.
  - **Sai Ram / Shafi:** Dedicated timestamp/caching endpoint decision; official freeze of `docs/api-contract-v1.md`.
  - **Shafi:** Physical meaning of the fixed-point chart probe and checkpoint metadata (`AeroTwinModel` / `2` vs `physical-benchmark-v2`, logged as `P21`).
- **Physics scope:** Transient 3D heat conduction only; coupled Navier–Stokes and thermal stress remain out of scope pending mentor confirmation.
