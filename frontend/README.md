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

## Intended Contents

- `public/` — Static public assets.
- `src/app/` — Application shell, routing, and top-level layout.
- `src/components/` — Reusable UI components.
- `src/features/` — Feature modules (dashboard, Three.js 3D viewer, Plotly charts, visualizations).
- `src/services/` — Backend API client and data-fetching services.
