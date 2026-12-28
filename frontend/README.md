# AeroTwin Frontend

**Owner:** Shahab (`shahab`)

React dashboard, Three.js turbine-blade viewer, Plotly temperature charts, and 0–10 s playback controls for AeroTwin.

## Stack

- **Runtime / Package Manager:** Node.js, npm
- **UI:** React 19
- **3D Viewer:** Three.js (`OrbitControls`, `STLLoader`)
- **Charts:** `plotly.js-dist-min` (lazy-loaded)
- **Build Tool:** Vite 6

## Commands

Run from `frontend/`:

- `npm install` — Install dependencies
- `npm test` — Run unit tests (`node --test "src/**/*.test.js"`)
- `npm run dev` — Start the dev server on `http://localhost:5173`
- `npm run build` — Build for production (`dist/`)
- `npm run demo` — Build and serve preview on port `5173` (matches default backend CORS; do not run alongside `npm run dev`)

## Structure

- `src/app/` — Dashboard layout, state wiring, and API lifecycle (`App.jsx`, `App.css`)
- `src/components/` — Reusable UI primitives (`StatusBadge`, `SectionPanel`, `MetricItem`, `EmptyState`)
- `src/features/viewer/` — Three.js STL viewer, Turbo colour scale (`300–1300 K`), and validity checks (`200–2000 K`)
- `src/features/analytics/` — Plotly temperature chart, model status panel, and axis/data helpers
- `src/features/playback/` — 0–10 s slider, stale-safe live request controller, labeled mock samples, and sensor-marker gate
- `src/services/` — Backend API client (`/health`, `/api/v1/predict`, run save payload helper)

## Current Scope & Limitations

- Core physics scope is **3D transient heat conduction** over `0–10 s` in Kelvin (`K`). Coupled Navier–Stokes and thermal stress remain out of scope pending mentor approval.
- Validity limits (`200–2000 K`) are kept separate from the fixed Turbo colour scale (`300–1300 K`).
- Mock playback data is explicitly labeled and never presented as live PINN output; the 3D mesh stays neutral when no validated per-vertex predictions exist.
- Sensor markers remain pending physical blade-to-sensor validation (`data/sensors/sensors_manifest.json` contains 24 synthetic/mock probes).
- Automated tests and production builds pass; live-browser visual QA is not available in this environment.
