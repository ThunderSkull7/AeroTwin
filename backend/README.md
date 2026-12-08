# Backend

**Owner:** Sai Ram (`sairam`)  
**Runtime:** Python 3.11 (`aerotwin_env`)  
**Stack:** Starlette + Uvicorn + `jsonschema` + Python `sqlite3` + `unittest`

## Scope & Directory Ownership

The backend serves 3D transient heat-conduction PINN predictions `(x, y, z, t) -> T` over the `0–10 s` simulation window on `data/meshes/turbine_blade.stl`, logs lightweight simulation-run metadata to SQLite, and connects Shahab's React/Three.js dashboard to Shafi's PyTorch PINN models.

New backend application code and tests live strictly inside `backend/app/` and `backend/tests/`:

```text
backend/
├── README.md
├── app/
│   ├── api/            # Starlette HTTP route handlers and request parsing
│   ├── core/           # Configuration loading (.env) and structured logging
│   ├── db/             # SQLite connection management and run-metadata repository
│   ├── inference/      # PINN model loader, state lifecycle, and mock/real adapters
│   ├── schemas/        # Input validation rules and response/error serializers
│   └── services/       # Business orchestration (forward, batch, timestamp, inverse)
└── tests/              # Unit, validation, persistence, and API integration tests
```

> **Isolation Note:** Any legacy 2D airfoil prototype scripts present in `backend/` on `main` are left untouched and are not imported by `backend/app/`.

## Documentation

- System flow & layer boundaries: [docs/architecture/backend-flow.md](../docs/architecture/backend-flow.md)
- Backend responsibilities & open team questions: [docs/api/backend-requirements.md](../docs/api/backend-requirements.md)
- Forward prediction API contract (v1): [docs/api/prediction-contract.md](../docs/api/prediction-contract.md)
- Model artifact & inference lifecycle: [docs/api/model-serving.md](../docs/api/model-serving.md)

## Local Setup & Startup

Run commands from the repository root (`AeroTwin/`):

1. **Activate the virtual environment and install backend dependencies:**

   ```powershell
   .\aerotwin_env\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```

2. **Create a local `.env` from the root template (never commit `.env`):**

   ```powershell
   Copy-Item .env.example .env
   ```

   Supported environment variables:
   - `AEROTWIN_ENV` (default: `development`)
   - `BACKEND_HOST` (default: `localhost`)
   - `BACKEND_PORT` (default: `8000`, valid range `1–65535`)
   - `LOG_LEVEL` (default: `INFO`; `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG`)
   - `CORS_ALLOW_ORIGINS` (optional comma-separated list; defaults to `http://localhost:5173,http://127.0.0.1:5173`)

3. **Start the backend server:**

   ```powershell
   python -m uvicorn backend.app.main:app --host localhost --port 8000
   ```

   Or using the `.env` / environment configuration directly:

   ```powershell
   python -m backend.app.main
   ```

4. **Verify health endpoint:**

   ```powershell
   Invoke-RestMethod http://localhost:8000/health
   ```

5. **Run backend tests:**

   ```powershell
   python -m unittest discover -s backend/tests -v
   ```

## Branch & Pull Request Conventions

- Develop and commit exclusively on the `sairam` branch.
- Open a pull request from `sairam` into `main` for review; never push directly to `main`.
- Never commit `.env` files, local SQLite `.db` files, credentials, or large binary artifacts.

