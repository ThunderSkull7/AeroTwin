"""Concurrent prediction API and process-memory stress benchmark.

Run from the repository root:
    python -m scripts.perf.stress_prediction_api --device cpu

This is an in-process ASGI harness, not a network load test. RSS telemetry is
available when psutil is installed; tracemalloc reports Python allocations.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.inference import ModelManager
from backend.app.inference.physical_benchmark_adapter import PhysicalBenchmarkAdapter
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


DEFAULT_CHECKPOINT = Path("pinn/models/aerotwin_physical_benchmark.pth")


def make_coordinates(count: int) -> list[dict[str, float]]:
    """Create deterministic, valid interior coordinates."""
    rows = []
    for index in range(count):
        fraction = (index % 997) / 996
        rows.append({
            "x": -0.066 + fraction * 0.066,
            "y": 0.001 + fraction * 0.036,
            "z": 0.001 + fraction * 0.018,
            "t": (index % 1001) / 100.0,
        })
    return rows


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile without samples.")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(samples_ms: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "p95_ms": percentile(samples_ms, 0.95),
        "max_ms": max(samples_ms),
    }


def validate_response(payload: dict[str, Any], expected_count: int) -> None:
    """Fail the benchmark on HTTP success with an incomplete/wrong payload."""
    if payload.get("status") != "success":
        raise RuntimeError("Prediction response did not report success.")
    if payload.get("count") != expected_count:
        raise RuntimeError("Prediction response count did not match request.")
    if payload.get("is_mock") is not False:
        raise RuntimeError("Stress benchmark requires real-model predictions.")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != expected_count:
        raise RuntimeError("Prediction response contained an incomplete result list.")


def current_rss_bytes() -> int | None:
    """Return process RSS when optional psutil telemetry is installed."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


def run_level(app: Any, request_body: dict[str, Any], batch_size: int,
              concurrency: int, requests: int) -> dict[str, Any]:
    """Run one concurrency level and preserve every request outcome."""
    latencies: list[float] = []
    failures: list[str] = []
    started_all = time.perf_counter()

    def one_request() -> float:
        started = time.perf_counter()
        response = request_asgi(
            app, "POST", "/api/v1/predict", json_body=request_body
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        if response.status_code != 200:
            raise RuntimeError(
                f"HTTP {response.status_code}: {response.text[:300]}"
            )
        validate_response(response.json(), batch_size)
        return elapsed

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one_request) for _ in range(requests)]
        for future in as_completed(futures):
            try:
                latencies.append(future.result())
            except Exception as exc:
                failures.append(f"{type(exc).__name__}: {exc}")

    elapsed_total = time.perf_counter() - started_all
    return {
        "concurrency": concurrency,
        "requests": requests,
        "successful_requests": len(latencies),
        "failed_requests": len(failures),
        "failures": failures[:10],
        "request_latency": summarize(latencies) if latencies else None,
        "wall_time_seconds": elapsed_total,
        "throughput_requests_per_second": (
            len(latencies) / elapsed_total if elapsed_total else 0.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--requests", type=int, default=40,
                        help="Total requests at each concurrency level.")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/perf/prediction-stress.json"))
    args = parser.parse_args()

    levels = tuple(int(value.strip()) for value in args.concurrency.split(","))
    if not levels or any(level < 1 or level > 64 for level in levels):
        parser.error("--concurrency values must be integers in [1, 64].")
    if not 1 <= args.batch_size <= 20000:
        parser.error("--batch-size must be in [1, 20000].")
    if args.requests < 1:
        parser.error("--requests must be >= 1.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    adapter = PhysicalBenchmarkAdapter(args.checkpoint, device=args.device)
    manager = ModelManager(
        model_path=args.checkpoint,
        device=args.device,
        allow_mock_fallback=False,
        loader_fn=lambda _path, _device: adapter,
    )
    load_started = time.perf_counter()
    status = manager.load_model()
    load_ms = (time.perf_counter() - load_started) * 1000.0
    if status.mode != "real":
        raise RuntimeError(f"Real checkpoint did not become ready: {status}")

    app = create_app(
        settings=Settings(allow_mock_fallback=False, model_device=args.device),
        model_manager=manager,
    )
    request_body = {
        "coordinates": make_coordinates(args.batch_size),
        "options": {"allow_mock": False},
    }

    rss_before = current_rss_bytes()
    tracemalloc.start()
    results = []
    for concurrency in levels:
        results.append(run_level(
            app, request_body, args.batch_size, concurrency, args.requests
        ))
    traced_current, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = current_rss_bytes()

    report = {
        "benchmark": "aerotwin_concurrent_prediction_stress",
        "checkpoint": args.checkpoint.name,
        "device": args.device,
        "model_load_ms_once": load_ms,
        "batch_size_per_request": args.batch_size,
        "concurrency_levels": list(levels),
        "requests_per_level": args.requests,
        "memory": {
            "rss_before_bytes": rss_before,
            "rss_after_bytes": rss_after,
            "rss_delta_bytes": (
                rss_after - rss_before
                if rss_before is not None and rss_after is not None else None
            ),
            "python_traced_current_bytes": traced_current,
            "python_traced_peak_bytes": traced_peak,
            "note": (
                "RSS is process-wide and requires optional psutil. "
                "tracemalloc excludes native allocations such as most PyTorch "
                "tensor memory; this is not total process peak memory."
            ),
        },
        "asgi_measurement_note": (
            "In-process ASGI harness; excludes network, socket, proxy, and browser "
            "latency. Concurrent requests share one ModelManager instance."
        ),
        "results": results,
    }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\\n", encoding="utf-8")
    return 1 if any(item["failed_requests"] for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
