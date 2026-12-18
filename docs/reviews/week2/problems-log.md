# AeroTwin Week 2 — Problems & Open Questions Log

| ID | Date found | Area / File | Problem | Impact | Status | Owner / Notes |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | 2026-12-15 | `frontend/src/app/App.jsx` | Run Simulation errors such as "Failed to fetch" render in a success-styled (green) box. | Misleads users into thinking a failed request succeeded. | open | Shahab (deferred to final optimisation week) |
| P2 | 2026-12-15 | `frontend/src/app/App.jsx` | 3D Visualization subtitle reads "Real PINN temperature predictions across mesh vertices" even when the backend is offline and a neutral mesh is shown. | Implies live PINN output when no prediction is loaded. | open | Shahab (deferred to final optimisation week) |
| P3 | 2026-12-15 | `frontend/src/features/analytics/TemperatureChart.jsx` | Temperature chart subtitle "1D temperature slice / trend preview" asserts a meaning while axes are unconfirmed. | Suggests an unconfirmed spatial/temporal slice meaning. | fixed | Shahab (updated Day 14 to "Temperature vs time at fixed point (x, y, z)") |
| P4 | 2026-12-15 | `frontend/src/features/analytics/chartData.js` | Chart axis meaning and temperature units unconfirmed. | Chart remains in pending-confirmation state. | fixed | Confirmed by Shahab Day 14: Time (s), Temperature (K); team confirmation not yet recorded |
| P5 | 2026-12-15 | `frontend/src/features/viewer/ThreeViewport.jsx` | Legend range "300–1300 K" is an early default, unconfirmed. | Colour scale bounds may not match final trained PINN range. | open | Shafi, Samarth |
| P6 | 2026-12-15 | `docs/api/prediction-contract.md` | API error/validation response shape unconfirmed. | Frontend unavailable-state UI uses a plain `message` string only. | open | Sai Ram |
| P7 | 2026-12-15 | `frontend/src/features/viewer/temperatureMapping.js` | Out-of-range temperature limits not defined by the team. | Out-of-range checks apply only when an authoritative range is explicitly supplied. | open | Shafi, Samarth |
| P8 | 2026-12-15 | `frontend/src/features/analytics/Analytics.css` | Status panel leaves large empty space beside the taller chart panel at wide widths. | Minor visual imbalance on wide viewports. | open | Shahab (deferred to final optimisation week) |
| P9 | 2026-12-15 | `frontend/dist/assets/plotly.min-*.js` | Plotly chunk is about 4.8 MB (about 1.5 MB gzip), lazy-loaded. | Large bundle chunk when chart is first rendered. | open | Shahab |
| P10 | 2026-12-15 | `frontend/package.json` | No component-level test runner; component rendering verified manually only. | React UI states are not covered by automated DOM tests. | open | Shahab |
| P11 | 2026-12-15 | Git (`shahab` vs `origin/main`) | `origin/main` is ahead of `shahab`. | Merge to be handled by Shahab. | open | Shahab |
| P12 | 2026-12-16 | `frontend/src/features/viewer/ThreeViewport.jsx` | No dev-only UI fixture to inject invalid/partial/mismatched temperature arrays into `ThreeViewport` without editing code or mocking `fetch`. | Manual browser testing of invalid/partial 3D arrays requires mocking `POST /api/v1/predict` or passing test data in dev. | open | Shahab |
| P13 | 2026-12-18 | `frontend/src/app/App.jsx` | Hard-coded `API_URL` previously duplicated `VITE_API_BASE_URL`; now handled by `getApiBaseUrl()` in `predictionApi.js`. | Resolved. | fixed | Shahab |
| P14 | 2026-12-18 | `backend/app/main.py` | Running backend on `:8000` without `MODEL_PATH` returns `503 MODEL_UNAVAILABLE` when `allow_mock: false`. | Time-sweep live test requires starting backend with `MODEL_PATH` set. | open | Sai Ram / Shahab |
