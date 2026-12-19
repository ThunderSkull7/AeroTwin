# AeroTwin Model Artifact and Inference Handling

**Owner:** Sai Ram (`sairam` branch)
**Review date:** 19 December 2026
**Status:** Implementation reviewed

---

## 1. Purpose

This document describes how the AeroTwin backend loads its trained
physical benchmark model, manages model availability, performs
inference, and handles mock fallback.

Model loading and inference are separated from the HTTP API layer.

---

## 2. Model Serving Architecture

The model-serving implementation is located in:

`backend/app/inference/`

| Component | File | Responsibility |
|---|---|---|
| Base adapter | `base.py` | Defines the model adapter interface |
| Mock adapter | `mock_adapter.py` | Provides placeholder predictions |
| Physical benchmark adapter | `physical_benchmark_adapter.py` | Loads and runs the trained physical benchmark |
| Model manager | `manager.py` | Controls model lifecycle, fallback, and inference |
| Inference types | `types.py` | Defines model states, status objects, and inference exceptions |

The HTTP API communicates with the model manager rather than loading
the checkpoint directly inside prediction handlers.

---

## 3. Configuration

Model serving is configured through environment variables.

| Variable | Purpose |
|---|---|
| `AEROTWIN_MODEL_PATH` | Path to the model checkpoint |
| `AEROTWIN_ALLOW_MOCK_FALLBACK` | Enables or disables mock fallback |
| `AEROTWIN_DEVICE` | Selects the inference device |

Current local configuration:

```env
AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth
AEROTWIN_ALLOW_MOCK_FALLBACK=false
AEROTWIN_DEVICE=cpu