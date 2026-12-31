"""Concurrent & large-batch stress test for AeroTwin backend prediction serving."""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.inference import ModelManager

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "pinn" / "models" / "aerotwin_physical_benchmark.pth"


def compute_latency_summary(samples_ms: list[float]) -> dict[str, float]:
    """Compute latency distribution statistics in milliseconds."""
    if not samples_ms:
        raise ValueError("samples_ms cannot be empty.")
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def validate_prediction_batch_integrity(
    temperatures: list[float],
    expected_count: int,
    *,
    is_mock: bool,
) -> None:
    """Validate response integrity against AeroTwin real-model contract."""
    if is_mock:
        raise RuntimeError("Stress test received mock prediction instead of real model output.")
    if len(temperatures) != expected_count:
        raise RuntimeError(
            f"Count mismatch: expected {expected_count}, received {len(temperatures)}."
        )
    for idx, val in enumerate(temperatures):
        if not math.isfinite(val) or not (300.0 <= val <= 1300.0):
            raise RuntimeError(f"Invalid temperature {val} K at index {idx}.")


def _build_batch(batch_size: int, seed: int = 99) -> list[tuple[float, float, float, float]]:
    rng = np.random.default_rng(seed + batch_size)
    xs = rng.uniform(-0.067045, 0.001, size=batch_size)
    ys = rng.uniform(-0.000997, 0.038, size=batch_size)
    zs = rng.uniform(0.0, 0.02, size=batch_size)
    ts = rng.uniform(0.0, 10.0, size=batch_size)
    return [(float(x), float(y), float(z), float(t)) for x, y, z, t in zip(xs, ys, zs, ts)]


def run_stress(
    checkpoint_path: Path,
    *,
    batch_size: int = 2360,
    concurrencies: list[int] | None = None,
    total_requests: int = 24,
    max_batch_size: int = 20000,
    device: str = "cpu",
) -> dict[str, Any]:
    levels = concurrencies or [1, 2, 4]
    manager = ModelManager(
        model_path=checkpoint_path,
        device=device,
        allow_mock_fallback=False,
    )
    status = manager.load_model()
    if status.state.value != "ready":
        raise RuntimeError(f"Checkpoint failed to load: {status.error_message}")

    batch = _build_batch(batch_size)
    # Warmup
    manager.predict(batch, allow_mock=False)

    scenarios: list[dict[str, Any]] = []
    for conc in levels:
        tracemalloc.start()
        t_wall_start = time.perf_counter()

        def _invoke(_: int) -> float:
            t0 = time.perf_counter()
            res = manager.predict(batch, allow_mock=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            validate_prediction_batch_integrity(
                res.temperatures_k,
                batch_size,
                is_mock=res.is_mock,
            )
            return dt_ms

        with ThreadPoolExecutor(max_workers=conc) as pool:
            latencies = list(pool.map(_invoke, range(total_requests)))

        wall_s = time.perf_counter() - t_wall_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        stats = compute_latency_summary(latencies)
        scenarios.append(
            {
                "batch_size": batch_size,
                "concurrency": conc,
                "total_requests": total_requests,
                "errors": 0,
                "wall_clock_s": round(wall_s, 4),
                "requests_per_s": round(total_requests / max(wall_s, 1e-9), 2),
                "points_per_s": round((total_requests * batch_size) / max(wall_s, 1e-9), 1),
                "python_traced_peak_mb": round(peak_bytes / (1024**2), 3),
                **stats,
            }
        )

    # Single max-batch integrity & latency check (20,000 points)
    max_batch = _build_batch(max_batch_size, seed=777)
    tracemalloc.start()
    t0 = time.perf_counter()
    max_res = manager.predict(max_batch, allow_mock=False)
    max_ms = (time.perf_counter() - t0) * 1000.0
    _, max_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    validate_prediction_batch_integrity(
        max_res.temperatures_k,
        max_batch_size,
        is_mock=max_res.is_mock,
    )

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path.name),
        "device": status.device,
        "model_version": status.version,
        "concurrent_scenarios": scenarios,
        "max_batch_check": {
            "batch_size": max_batch_size,
            "latency_ms": round(max_ms, 3),
            "throughput_pts_per_s": round(max_batch_size / max(max_ms / 1000.0, 1e-9), 1),
            "python_traced_peak_mb": round(max_peak / (1024**2), 3),
            "errors": 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stress-test AeroTwin backend prediction serving.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--batch-size", type=int, default=2360)
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--max-batch-size", type=int, default=20000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    levels = [int(p.strip()) for p in args.concurrency.split(",") if p.strip()]
    report = run_stress(
        args.checkpoint,
        batch_size=args.batch_size,
        concurrencies=levels,
        total_requests=args.requests,
        max_batch_size=args.max_batch_size,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for row in report["concurrent_scenarios"]:
        print(
            f"  bs={row['batch_size']} c={row['concurrency']} | p50={row['p50_ms']} ms | "
            f"p95={row['p95_ms']} ms | {row['points_per_s']} pts/s | errors={row['errors']}"
        )
    mb = report["max_batch_check"]
    print(f"  max_batch={mb['batch_size']} | {mb['latency_ms']} ms | {mb['throughput_pts_per_s']} pts/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
