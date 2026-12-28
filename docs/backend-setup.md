# AeroTwin Backend Setup and Startup

Run all commands from the repository root in Windows PowerShell unless noted.

## Runtime and dependencies

Backend CI currently uses Python 3.11, and the backend requirements file identifies Python 3.11 as the verified environment. Use Python 3.11 for the closest match to CI. The project has also been run locally with Python 3.12.

Create and activate a virtual environment:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
~~~

Install backend dependencies:

~~~powershell
python -m pip install -r backend/requirements.txt
~~~

### PyTorch

PyTorch is not listed in backend/requirements.txt, but the real physical benchmark adapter requires it. Install the build matching your Python version and hardware from the official selector:

https://pytorch.org/get-started/locally/

For an Intel integrated-graphics laptop, use CPU inference. Verify installation:

~~~powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
~~~

Do not install a CUDA build unless a supported NVIDIA GPU and compatible drivers are available.

## Environment configuration

Copy the safe example:

~~~powershell
Copy-Item .env.example .env
~~~

| Variable | Default / example | Purpose |
| --- | --- | --- |
| AEROTWIN_ENV | development | Environment label |
| BACKEND_HOST | localhost | Uvicorn bind host |
| BACKEND_PORT | 8000 | Port, 1–65535 |
| LOG_LEVEL | INFO | CRITICAL, ERROR, WARNING, INFO, DEBUG |
| AEROTWIN_MAX_REQUEST_BODY_BYTES | 8388608 | Maximum HTTP request body size; 1 KiB–32 MiB |
| CORS_ALLOW_ORIGINS | http://localhost:5173,http://127.0.0.1:5173 | Comma-separated browser origins |
| AEROTWIN_MODEL_PATH | unset | Checkpoint path, e.g. pinn/models/aerotwin_physical_benchmark.pth |
| AEROTWIN_ALLOW_MOCK_FALLBACK | true | Whether mock fallback is permitted |
| AEROTWIN_DEVICE | cpu | auto, cpu, or cuda |
| AEROTWIN_INVERSE_ENABLED | false | Opt in to inverse PINN loading; keep false until the trainer source is merged and scientifically approved |
| AEROTWIN_INVERSE_COLLOCATION_PATH | data/collocation/sample_collocation.npz | Mesh-validated collocation bundle |
| AEROTWIN_INVERSE_COLLOCATION_COUNT | 1024 | PDE collocation sample count, 1–4096 |
| AEROTWIN_DB_PATH | backend/data/aerotwin.db | Optional SQLite path; read by database layer |
| VITE_API_BASE_URL | http://localhost:8000 | Frontend variable, not backend setting |

HTTP request bodies are capped at 8 MiB by default before JSON parsing. Configure `AEROTWIN_MAX_REQUEST_BODY_BYTES` between 1 KiB and 32 MiB. Requests exceeding the cap receive HTTP 413 with `REQUEST_BODY_TOO_LARGE`. This is an application-level safety limit, not a substitute for reverse-proxy limits. Inverse request guardrails: at most 10,000 sensor observations and 5,000 training epochs. Training remains synchronous from the client's perspective; do not expose the inverse endpoint publicly until a bounded job queue, authentication/rate limiting, and execution timeout policy are added.

Process environment variables take precedence over .env values. Never commit .env or secrets.

For real-model-only inference, configure:

~~~dotenv
AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth
AEROTWIN_ALLOW_MOCK_FALLBACK=false
AEROTWIN_DEVICE=cpu
~~~

The checkpoint is a model artifact and may be excluded from Git. Obtain it through the team's approved artifact-sharing process. If weights are missing or fail to load with mock fallback disabled, the service can start but model status is unavailable and prediction returns HTTP 503. With fallback enabled, output is explicitly labelled mock and must not be represented as trained PINN output.

## Database behaviour

The SQLite database is initialized by the backend database/repository layer when repositories are constructed. The default path is backend/data/aerotwin.db; its parent directory is created automatically. It stores simulation-run metadata and inverse-job records. Local database files are gitignored.

To override the path in the current PowerShell session:

~~~powershell
$env:AEROTWIN_DB_PATH = "backend/data/aerotwin-dev.db"
~~~

## Start the backend

With the virtual environment active and repository root as the current directory:

~~~powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
~~~

The backend reads settings from .env when the application is imported. Open a second terminal and activate the same environment for checks.

## Health and API endpoints

Health:

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health
~~~

Confirm model.mode is real before treating predictions as trained-model output.

Forward prediction example:

~~~powershell
$body = @{
  coordinates = @(
    @{ x = -0.03; y = 0.015; z = 0.01; t = 2.5 }
  )
  options = @{ allow_mock = $false }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/predict -ContentType "application/json" -Body $body
~~~

Each coordinate includes its own t value. Selected-time playback currently uses this same endpoint with the requested timestamp. The simulation time window is 0–10 seconds.

Run history:
- POST /api/v1/runs
- GET /api/v1/runs
- GET /api/v1/runs/{run_id}

Inverse problem:
- POST /api/v1/inverse
- GET /api/v1/inverse/jobs
- GET /api/v1/inverse/jobs/{job_id}

Inverse request validation, persistent job lifecycle, adapter boundary, and mesh-validated interior collocation sampler are implemented. The trainer is loaded only when AEROTWIN_INVERSE_ENABLED=true and pinn.inverse is importable. That trainer source is not yet present on the sairam integration branch, so keep the setting false; startup will leave the adapter unavailable and POST /api/v1/inverse returns HTTP 503 rather than fabricating a result. The current trainer interface only supplies sensor and PDE losses; BC/IC losses remain unconfigured and require scientific sign-off.

## Tests and profiling

Run backend tests:

~~~powershell
python -m unittest discover -s backend/tests -v
~~~

Real-checkpoint tests require the checkpoint artifact. A skip caused by a missing artifact is not a successful real-model test.

Run profiling tools as modules from the repository root:

~~~powershell
python -m scripts.perf.profile_prediction_api --device cpu --warmup 2 --repeats 10
python -m scripts.perf.stress_prediction_api --device cpu --batch-size 1000 --concurrency 1,2,4,8 --requests 40
~~~

## Troubleshooting

- ModuleNotFoundError for backend: run from repository root and use python -m for project scripts.
- Missing packages: activate the virtual environment, install backend/requirements.txt, and install PyTorch separately from its official selector.
- Port 8000 occupied: stop the existing process or choose another BACKEND_PORT and use that port in the URLs.
- Missing checkpoint/model unavailable: verify AEROTWIN_MODEL_PATH relative to repository root, AEROTWIN_DEVICE, and startup logs. Obtain weights from the approved team artifact source.
- CUDA unavailable: use CPU unless compatible NVIDIA hardware, drivers and PyTorch CUDA build are installed.
- Browser CORS error: add the exact frontend origin, including scheme and port, to CORS_ALLOW_ORIGINS and restart.
- SQLite permission/locking error: verify write access to the database directory and check for another process holding the file.

## Contract references

- docs/api-contract-v1.md
- docs/api/prediction-contract.md
- docs/api/model-serving.md
- docs/api/inverse-problem-contract.md
- docs/api/inverse-adapter-execution.md
- docs/data-governance/collocation_sampling_design.md
- docs/performance/prediction-profiling.md

This guide describes the current backend implementation. It does not claim that browser integration, production network latency, or inverse PINN execution has been verified.
