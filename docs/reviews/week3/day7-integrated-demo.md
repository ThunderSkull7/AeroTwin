# Week 3 Day 7 — Integrated 3D Time-Series Dashboard Demo

**Date:** 25 Dec 2026 | **Branch:** `shahab` | **Owner:** Shahab

## End-to-End Verification

Flow: **timestamp selection → request or exact mock sample → response validation → chart & displayed timestamp update → supported 3D update**

### Automated Frontend Checks (on `9d79e38`)
- `cd frontend; npm test` — **50 passed, 0 failed** (request serialization `options.allow_mock: false`, stale-response rejection, `0–10 s` bounds, `200–2000 K` validity limits, `300–1300 K` colour scale, exact mock matching, neutral 3D mesh gating, sensor-marker gating, error recovery, and `/health` version mapping).
- `cd frontend; npm run build` — **built in 10.35s** (`index` ~820 kB; lazy `plotly.min` ~4.79 MB).
- `git diff --check` — clean.

### Live Backend Spot-Check (`TestClient`, real checkpoint)
With `AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth` and `AEROTWIN_ALLOW_MOCK_FALLBACK=false`:
- `GET /health` → `200 OK`, `version = "0.1.0"`, `model.state = "ready"`, `model.mode = "real"`, `model.version = "physical-benchmark-v2"`.
- `POST /api/v1/predict` at `(-0.0330225, 0.0185015, 0.01)` with `options.allow_mock: false`:
  - `t = 0.0 s` → `200 OK`, `is_mock = False`, `1039.961 K`
  - `t = 5.0 s` → `200 OK`, `is_mock = False`, `971.043 K`
  - `t = 10.0 s` → `200 OK`, `is_mock = False`, `886.25 K`

## Demo Walkthrough

1. Start the backend using the commands in `README.md`.
2. Start the frontend (`cd frontend; npm run dev` or `npm run demo`).
3. Confirm the header shows **Backend connected**, **Backend version: `0.1.0`**, and **Model version: `physical-benchmark-v2`**.
4. Move the `0–10 s` slider across `0 s`, `5 s`, and `10 s`. Confirm **Selected time** updates immediately, **Displayed** updates only after the response completes, and camera/orbit controls stay steady.
5. Submit **Run Prediction** and verify the readout, **Run History** entry, and `Time (s)` vs `Temperature (K)` chart.
6. Stop the backend to verify the **Offline / Unavailable** state and neutral mesh, then restart and re-run to confirm recovery.

## Limitations & Open Decisions

- **Browser QA & screenshots:** Not performed (no browser tooling available in this environment).
- **Sensor markers:** Pending physical validation (`data/sensors/sensors_manifest.json` contains 24 synthetic/mock probes).
- **Mock 3D heatmap:** Mesh stays neutral because no per-vertex mock predictions exist.
- **Open owner items:**
  - **Samarth:** Validate physical blade-to-sensor mapping.
  - **Sai Ram / Shafi:** Confirm dedicated timestamp/caching endpoint and freeze `docs/api-contract-v1.md`.
  - **Shafi:** Confirm fixed-point probe meaning and checkpoint metadata (`AeroTwinModel` / `2` vs `physical-benchmark-v2`, `P21`).
- **Scope:** 3D transient heat conduction only; coupled Navier–Stokes and thermal stress require mentor approval.
