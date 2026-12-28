# Week 4 — Day 26 backend setup and startup documentation

Date: 2026-12-25
Branch: `sairam`

## Delivered

- Added `docs/backend-setup.md` covering Windows PowerShell environment
  setup, backend dependencies, separate PyTorch installation, environment
  variables, model artifact configuration, SQLite behaviour, startup,
  health checks, prediction and inverse routes, tests, profiling, and
  troubleshooting.
- Updated the root README to link the detailed setup guide.
- Corrected the README framework label to Starlette; the application uses
  Starlette directly and is served with Uvicorn.
- Documented that the current backend CI reference runtime is Python 3.11.
  Python 3.12 has been used in the local development environment, but no
  claim is made that it is the CI runtime.
- Documented that PyTorch is required by the real model adapter but is not
  currently declared in `backend/requirements.txt`; it must be installed
  separately using the official selector for the target hardware.
- Documented the actual inverse API limitation: routes and persistence
  exist, but the authoritative `pinn/inverse.py` trainer is not present on
  `sairam`. Inverse execution remains disabled by default and returns
  HTTP 503 when the adapter cannot be built.

## Verification and limitations

- Documentation was checked against the current configuration, application
  factory, database layer, model manager, prediction route, requirements
  file, README, .env.example, and .gitignore on `sairam`.
- The guide has not yet been verified from a clean machine/environment.
- A GitHub Actions backend test run was pending after the documentation
  commits; no test result is claimed here.
- The frontend browser flow, production HTTP latency, and inverse model
  execution remain unverified.

## Clean-start verification checklist

1. Create a fresh Python 3.11 virtual environment.
2. Install backend requirements and a compatible PyTorch build.
3. Configure .env with the real checkpoint path and mock fallback disabled.
4. Start Uvicorn from the repository root.
5. Confirm /health reports model.mode=real.
6. Send a representative prediction and verify the returned count and
   temperature records.
7. Confirm SQLite run logging creates the expected local database.
8. Record the exact environment and results without committing local
   databases, secrets, or model artifacts.


## 2026-12-28 status refresh

The setup guide now also documents `AEROTWIN_MAX_REQUEST_BODY_BYTES` (8 MiB default, 1 KiB–32 MiB range) and the HTTP 413 `REQUEST_BODY_TOO_LARGE` response. The guide remains source-reviewed only; clean-machine startup and live API checks have not been performed.
