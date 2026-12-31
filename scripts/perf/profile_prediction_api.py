"""Profile AeroTwin PhysicalBenchmarkAdapter & in-process ASGI /api/v1/predict latency.

Separates one-time checkpoint load time from warmed batch inference across
representative sizes (including 2,360 = exact deduplicated STL blade frame
and 20,000 = API MAX_BATCH_SIZE ceiling).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.config import Settings
from backend.app.inference import ModelManager
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "pinn" / "models" / "aerotwin_physical_benchmark.pth"


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _make_coords(batch_size: int, seed: int = 42) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed + batch_size)
    xs = rng.uniform(-0.067045, 0.001, size=batch_size)
    ys = rng.uniform(-0.000997, 0.038, size=batch_size)
    zs = rng.uniform(0.0, 0.02, size=batch_size)
    ts = rng.uniform(0.0, 10.0, size=batch_size)
    return [
        {"x": float(x), "y": float(y), "z": float(z), "t": float(t)}
        for x, y, z, t in zip(xs, ys, zs, ts)
    ]


def _make_tuples(coords: list[dict[str, float]]) -> list[tuple[float, float, float, float]]:
    return [(c["x"], c["y"], c["z"], c["t"]) for c in coords]


def run_profile(
    checkpoint_path: Path,
    batch_sizes: list[int],
    *,
    device: str = "cpu",
    warmup: int = 3,
    repeats: int = 10,
    label: str = "baseline",
) -> dict[str, Any]:
    manager = ModelManager(
        model_path=checkpoint_path,
        device=device,
        allow_mock_fallback=False,
    )
    t_load = time.perf_counter()
    status = manager.load_model()
    load_ms = (time.perf_counter() - t_load) * 1000.0
    if status.state.value != "ready":
        raise RuntimeError(f"Checkpoint failed to load: {status.error_message}")

    settings = Settings(
        model_path=checkpoint_path,
        model_device=device,
        allow_mock_fallback=False,
    )
    app = create_app(settings=settings, model_manager=manager)

    results: list[dict[str, Any]] = []
    for bs in batch_sizes:
        coord_dicts = _make_coords(bs)
        coord_tuples = _make_tuples(coord_dicts)
        payload = {"coordinates": coord_dicts, "options": {"allow_mock": False}}

        # Direct adapter/manager timing
        for _ in range(warmup):
            manager.predict(coord_tuples, allow_mock=False)
        direct_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = manager.predict(coord_tuples, allow_mock=False)
            direct_ms.append((time.perf_counter() - t0) * 1000.0)
            if len(res.temperatures_k) != bs or res.is_mock:
                raise RuntimeError("Direct prediction integrity check failed.")

        # In-process ASGI HTTP round-trip timing
        for _ in range(warmup):
            request_asgi(app, "POST", "/api/v1/predict", json_body=payload)
        asgi_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            resp = request_asgi(app, "POST", "/api/v1/predict", json_body=payload)
            asgi_ms.append((time.perf_counter() - t0) * 1000.0)
            if resp.status_code != 200 or resp.json()["count"] != bs:
                raise RuntimeError(f"ASGI integrity check failed: {resp.status_code}")

        direct_stats = _percentiles(direct_ms)
        asgi_stats = _percentiles(asgi_ms)
        results.append(
            {
                "batch_size": bs,
                "direct_adapter": {
                    **direct_stats,
                    "throughput_pts_per_s": round(bs / max(direct_stats["p50_ms"] / 1000.0, 1e-9), 1),
                },
                "asgi_http": {
                    **asgi_stats,
                    "throughput_pts_per_s": round(bs / max(asgi_stats["p50_ms"] / 1000.0, 1e-9), 1),
                },
            }
        )

    return {
        "schema_version": "1.0",
        "label": label,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path.name),
        "device": status.device,
        "model_version": status.version,
        "model_load_ms_once": round(load_ms, 3),
        "warmup": warmup,
        "repeats": repeats,
        "batches": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile AeroTwin /api/v1/predict latency.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--batch-sizes", default="1,32,256,1000,2360,5000,20000")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    batch_sizes = [int(p.strip()) for p in args.batch_sizes.split(",") if p.strip()]
    report = run_profile(
        args.checkpoint,
        batch_sizes,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
        label=args.label,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"[{args.label}] load={report['model_load_ms_once']} ms | device={report['device']}")
    for row in report["batches"]:
        print(
            f"  bs={row['batch_size']:5d} | direct p50={row['direct_adapter']['p50_ms']:7.3f} ms "
            f"({row['direct_adapter']['throughput_pts_per_s']:10.1f} pts/s) | "
            f"asgi p50={row['asgi_http']['p50_ms']:7.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
