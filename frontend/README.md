# Frontend

**Owner:** Shahab (`shahab`)

## Tooling & Versions

- **Package manager:** npm `11.6.0` (Node.js `v26.1.0`)
- **Framework:** React `^19.0.0` (`react`, `react-dom`)
- **3D Engine:** Three.js (`three` with `OrbitControls` addon)
- **Build tool:** Vite `^6.2.0` (`@vitejs/plugin-react` `^4.3.4`)

## Commands

Run from `frontend/`:

- `npm install` — Install dependencies
- `npm run dev` — Start the Vite development server
- `npm run build` — Build for production (`dist/`)
- `npm run preview` — Preview the production build locally

## Week 1 Status & Known Limitations

- **Completed (Days 1–7):** React/Vite dashboard shell, reusable UI components, section navigation, Three.js scene with `OrbitControls` and `Reset view`, `data/meshes/turbine_blade.stl` loading with display-only centering, and `ModelInfoPanel` / placeholder temperature & analytics regions.
- **Known Limitations:**
  - Temperature & Legend, Analytics, and Model & Prediction Info remain placeholders until backend API integration in Week 2.
  - `npm run build` and `git diff --check` pass, but live browser inspection (navigation, orbit/zoom/pan, reset view, `ModelInfoPanel` state rendering, error-state recovery, and desktop/narrow-width screenshots) remains pending because Chrome remote debugging (`DevToolsActivePort`) is unavailable in this environment.
- **Week 2 Integration Dependencies:**
  - **Sai Ram (Backend):** Finalize `/api/v1/predict` response shape, `MAX_BATCH_SIZE` (`20000` proposed), and CORS/mock-mode contract in `docs/api/prediction-contract.md`.
  - **Samarth (Math & Data):** Confirm final `turbine_blade.stl` physical bounds, coordinate orientation, and Kelvin (`K`) units.

## Intended Contents

- `public/` — Static public assets.
- `src/app/` — Application shell, routing, and top-level layout.
- `src/components/` — Reusable UI components.
- `src/features/` — Feature modules (dashboard, Three.js 3D viewer, Plotly charts, visualizations).
- `src/services/` — Backend API client and data-fetching services.
