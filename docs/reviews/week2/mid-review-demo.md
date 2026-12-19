# AeroTwin Week 2 — Mid-Review Demo & Verification Evidence

## 1. Run Instructions (2 Terminals)

**Terminal 1 — Backend** (from `D:\Infotact Project\PINN\AeroTwin`):
```powershell
cd "D:\Infotact Project\PINN\AeroTwin"
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend (Dev or Demo)** (from `D:\Infotact Project\PINN\AeroTwin\frontend`; do not run `dev` and `demo` together, as both bind port `5173` allowed by `DEFAULT_CORS_ORIGINS`):
```powershell
cd "D:\Infotact Project\PINN\AeroTwin\frontend"
npm run dev
# Or for production-style preview on the CORS-allowed port 5173:
npm run demo
```

## 2. Verification Checklist

| Item | Expected | Observed by Agent | Manual Check for Shahab |
| --- | --- | --- | --- |
| **3D mesh** | `turbine_blade.stl` (14,160 vertices) loads and renders | Bundled in `dist/assets/turbine_blade-*.stl` | Open `http://localhost:5173`, confirm blade renders |
| **Heatmap** | Vertex colours applied only when `status === 'valid'` | Unit-tested (`temperatureMapping.test.js`) | Confirm Turbo colours appear when backend has `MODEL_PATH` |
| **Legend (K, range)** | Shows `Min`/`Max` in `K` or `Temperature range unavailable` | Unit-tested (`getLegendDisplayState`) | Confirm `Temperature range unavailable` when offline |
| **Temperature display** | Shows `K` readout on `Run Simulation` | Wired in `App.jsx` | Submit `Run Simulation` and check readout |
| **Chart (Time s vs T K)** | `Time (s)` vs `Temperature (K)` with 11-pt sweep `t=0..10` | Unit-tested (`buildTimeSweepCoordinates`, `resolveChartAxes`) | Confirm no `"Axes/units pending"` note appears |
| **Model status** | `waiting`, `loading`, `available`, `error` | Unit-tested (`getModelStatusMeta`) | Trigger offline/online states and check badge |
| **Offline error** | Neutral blade + honest error message | `503 MODEL_UNAVAILABLE` observed on `:8000` without `MODEL_PATH` | Stop backend, confirm neutral blade + error |
| **Recovery** | Heatmap & chart recover on next valid prediction | `ThreeViewport.jsx` resets/re-applies attributes | Restart backend with `MODEL_PATH` and re-run |

## 3. Units & Values Check

- `backend/app/api/predict.py` returns `temperature_k` as JSON numbers (verified on `:8011` with `AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth` and `AEROTWIN_ALLOW_MOCK_FALLBACK=false`):
  - `GET /health`: `200`, `model.state = "ready"`, `mode = "real"`, `checkpoint = "aerotwin_physical_benchmark.pth"`, `device = "cpu"`.
  - `POST data/synthetic/api_predict_request.json`: `200`, `is_mock = false`, `count = 50`, `predictions[0].temperature_k = 837.1163710951805`.
  - `POST` 11-point time sweep (`t=0..10` at `x=-0.0330225, y=0.0185015, z=0.01`): `200`, `is_mock = false`, `count = 11`, `T = [1039.961, 1028.047, 1015.097, 1001.205, 986.482, 971.043, 954.997, 938.434, 921.424, 904.017, 886.25]`.
  - 14,160-vertex batch run (15 batches of up to 1,000): `200` for all batches in `0.189 s`.
  - CORS preflight `OPTIONS /api/v1/predict` (`Origin: http://localhost:5173`): `200`, `access-control-allow-origin: http://localhost:5173`.
  - Validation `422` (`{"coordinates":[]}` -> `invalid_batch_size`; missing `t` -> `missing_required`).

## 4. Demo Script

1. **Open dashboard:** `http://localhost:5173` loads with `Backend connected` and neutral/ready 3D viewport.
2. **Show blade:** Point out `turbine_blade.stl` (4,720 triangles / 14,160 vertices) centered in `#302D2A` viewport.
3. **Rotate / zoom:** Orbit and zoom with mouse; click `Reset view` to restore default framing.
4. **Explain heatmap & legend:** Show Turbo colour scale (`300–1300 K` standard operation range) and note validity limits are `200–2000 K`.
5. **Show chart & model status:** Run `Run Simulation` to plot the 11-point `Time (s)` vs `Temperature (K)` sweep and show `ModelStatusPanel` (`available` / `live`).
6. **State limitations honestly:** Note `P10` (no component DOM tests), `P12` (no dev UI fixture for invalid 3D arrays), `P19` (`colormap.js` clamps `200–300` / `1300–2000 K` to end stops), and `P20` (`/health` omits version fields).

## 5. Data Provenance

| Data | Source | Status |
| --- | --- | --- |
| Live `temperature_k` | `POST /api/v1/predict` (`AEROTWIN_MODEL_PATH` loaded) | Live PINN output |
| `AnalyticsDevSwitcher` datasets | `mockTemperatureChartData.js` | Mock (`DEV` only; excluded from `npm run build` / `npm run demo`) |
| `Time (s)` / `Temperature (K)` axes | `DEFAULT_CHART_CONFIG` in `chartData.js` | Confirmed by team (`0–10 s`, `K`) |
| Validity limits `200–2000 K` | `TEMP_VALIDITY_LIMITS_K` in `temperatureMapping.js` | Confirmed by team (separate from colour scale) |
| Standard colour scale `300–1300 K` | `TEMP_COLOR_SCALE_K` in `temperatureMapping.js` | Confirmed by team (`Colour scale: standard operation range (300–1300 K)`) |
| Versions (`0.1.0` / `physical-benchmark-v2`) | Team-agreed (`docs/api-contract-v1.md`) | `GET /health` omits both; `POST /api/v1/predict` returns `model.version` |
| Chart fixed point `(-0.0330225, 0.0185015, 0.01)` | `INITIAL_INPUT` in `App.jsx` | Physical meaning & chart-vs-blade value difference pending Shafi |

## 6. Evidence Checklist for Shahab (`docs/reviews/week2/`)

- `day14-dashboard-live.png`
- `day14-3d-heatmap.png`
- `day14-time-sweep-chart.png`
- `day14-offline-neutral-blade.png`
- `day14-demo-clip.mp4`

## 7. Week 3 Tasks (from Problems Log)

- Fix `Run Simulation` error banner styling (`P1`) and 3D card subtitle (`P2`).
- Obtain Shafi & Samarth sign-off on legend range (`P5`) and out-of-range limits (`P7`).
- Align `/api/v1/runs` SQLite history endpoint with `App.jsx` (`P14` / backend).
- Add Week 3 `0–10 s` time slider reusing `ChartContainer` and `ThreeViewport`.
