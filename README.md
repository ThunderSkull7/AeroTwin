# AeroTwin

AeroTwin is a team Physics-Informed Neural Network (PINN) project covering the 3D transient heat-conduction equation and Navier–Stokes with heat-transfer equations over the agreed 0–10 second simulation window.

> **Scope note:** Thermal-stress modeling is not included unless separately approved. Coupled Navier–Stokes modeling requires mentor confirmation before expansion.

## Repository Structure

- `backend/` — Backend API, run logging, and frontend integration (Owner: Sai Ram)
- `pinn/` — PINN architecture, training, physics losses, and model evaluation (Owner: Shafi)
- `frontend/` — React dashboard, Three.js viewer, Plotly charts, and visualizations (Owner: Shahab)
- `data/` — Mathematics, data, mesh preparation, scripts, and schemas (Owner: Samarth)
- `docs/` — Architecture, API, mathematics, data governance, reviews, and team ownership

## Quick Start (Fresh Clone)

### 1. Environment Configuration
Copy `.env.example` to `.env` if you use local overrides (never commit `.env`):
```powershell
Copy-Item .env.example .env
```

### 2. Backend (Starlette + SQLite)
From the repository root (note: PyTorch is required when loading `aerotwin_physical_benchmark.pth`):
```powershell
pip install -r backend/requirements.txt
$env:AEROTWIN_MODEL_PATH = "pinn/models/aerotwin_physical_benchmark.pth"
$env:AEROTWIN_ALLOW_MOCK_FALLBACK = "false"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- Detailed backend setup, configuration, startup, database, API, and troubleshooting: [docs/backend-setup.md](docs/backend-setup.md)\n- Verified API contract (working draft): [docs/api-contract-v1.md](docs/api-contract-v1.md)
- Run history DB (`backend/data/aerotwin.db`) is created automatically and gitignored.

### 3. Frontend (React + Vite + Three.js + Plotly)
From `frontend/` (do not run `dev` and `demo` together; both use port `5173`):
```powershell
cd frontend
npm install
npm test
npm run dev      # development server on http://localhost:5173
# Or production-style preview on the CORS-allowed port 5173:
npm run demo
```

### 4. PINN Tests
```powershell
python -m pytest pinn/tests/test_losses.py -v
```

See [docs/team-ownership.md](docs/team-ownership.md) and [CONTRIBUTING.md](CONTRIBUTING.md) for branch ownership, workflow, and contribution guidelines.
