# Week 3 Day 4 — Live Backend Playback Integration

**Date:** 22 Dec 2026  
**Branch:** `shahab`  
**Owner:** Shahab (Frontend, 3D Viewer & Visual Integration)

## 1. Verified Backend Endpoint Behavior

- **Endpoint used:** Existing `POST /api/v1/predict` (no dedicated `/api/v1/predict/timestamp` endpoint exists in `backend/app/api/`).
- **Request shape:** `{ coordinates: [{ x, y, z, t }], options: { allow_mock: false } }` via existing `requestPrediction()`.
- **Validation & limits:** `0–10 s` time window, `200–2000 K` validity limits, `300–1300 K` standard-operation colour scale.
- **Mock rejection:** Responses with `is_mock: true` or `model.mode === 'mock'` are rejected by `extractLivePlaybackPoint()`.

## 2. Frontend Safeguards Implemented

- **`frontend/src/features/playback/livePlaybackController.js`:**
  - `buildLivePlaybackRequest()`: validates finite `x, y, z, t` and `0 <= t <= 10 s` before sending.
  - `createRequestSequencer()`: monotonic request ID prevents stale/out-of-order responses from overwriting a newer slider selection (paired with `AbortController`).
  - `extractLivePlaybackPoint()`: validates live response shape, rejects mock fallback, enforces `200–2000 K`.
  - `classifyPlaybackError()`: distinguishes `aborted`, `timeout`, `unavailable` (`503`), `validation` (`422`), and general errors.
- **`App.jsx`:** Triggers live probe request only when `playbackSource === 'live'` and backend `health` is connected. Keeps `Selected time` distinct from `Displayed prediction time` until the current request succeeds. Keeps `Mock data — not a PINN prediction` toggle available.
- **3D mesh:** Remains neutral when no valid per-vertex data with verified mapping exists; no fabricated vertices.

## 3. Pre-Change State & Pending Decisions

- **PR #54:** Already **`MERGED`** in `origin/main` (`6c01e2f`); Day 4 opens a new draft PR to `main`.
- **Unverified:** Live-browser visual/interactive verification (no browser tooling available).
- **Pending owner decisions:** Official API v1 freeze (`docs/api-contract-v1.md`), dedicated timestamp/caching endpoint decision (Sai Ram / Shafi), and fixed-point chart probe meaning (Shafi).
