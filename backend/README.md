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
- Backend responsibilities, initial API outline & unresolved team items: [docs/api/backend-requirements.md](../docs/api/backend-requirements.md)

## Branch & Pull Request Conventions

- Develop and commit exclusively on the `sairam` branch.
- Open a pull request from `sairam` into `main` for review; never push directly to `main`.
- Never commit `.env` files, local SQLite `.db` files, credentials, or large binary artifacts.

