# Week 3 Day 5 — Request-Shape Verification, Temperature Range & Sensor Markers

**Date:** 23 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. Live Request-Shape Verification (Resolved)

- **Concern:** Day 4 summary noted `buildLivePlaybackRequest()` returns `{ coordinates, allowMock: false }` whereas `docs/api-contract-v1.md` expects `options.allow_mock`.
- **Verified in code (`frontend/src/services/predictionApi.js:88-91`):** `requestPrediction()` **intentionally translates** camelCase `allowMock` into the exact backend HTTP JSON schema:
  ```json
  {
    "coordinates": [{ "x": -0.03, "y": 0.01, "z": 0.01, "t": 4 }],
    "options": { "allow_mock": false }
  }
  ```
- **Test added:** `livePlaybackController.test.js` now captures and asserts the **serialized HTTP request body** via `requestPrediction({ ...buildLivePlaybackRequest(...), fetchImpl })`, confirming `options.allow_mock === false` and `'allowMock' in body === false`.

## 2. Temperature Range & Sensor Markers

- **`predictionSummary.js`:**
  - `computeTemperatureRange()` computes min/max strictly from valid finite values inside `200–2000 K` (never substituting default `300–1300 K` bounds when empty).
  - `getSensorMarkersState()` gates 3D sensor markers behind explicit `validated: true` and `mappingVerified: true` flags.
- **Sensor marker status:** **Pending.** `data/sensors/sensors_manifest.json` defines 24 **synthetic/mock** probes (`aligned_contracts` references `data/schemas/mock_sensor_schema.json`) for the inverse-conductivity benchmark — not validated physical blade instrumentation. `App.jsx` displays `Sensor markers: Pending validation` without plotting unvalidated markers.
- **3D mesh:** Remains neutral when no valid per-vertex predictions and verified mapping exist; colour scale (`300–1300 K`) and validity limits (`200–2000 K`) unchanged.

## 3. Pre-Change State & Open Decisions

- **PR #56:** Already **`MERGED`** in `origin/main` (`7ab7d8e`); Day 5 opens a new draft PR to `main`.
- **Unverified:** Live-browser visual/interactive verification (no browser tooling available).
- **Pending owner decisions:** Physical sensor-to-blade validation (Samarth), official API v1 freeze (`docs/api-contract-v1.md`), dedicated timestamp/caching endpoint (Sai Ram / Shafi), and fixed-point chart probe meaning (Shafi).
