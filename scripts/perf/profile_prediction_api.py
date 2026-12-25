"""Reproducible in-process API and adapter latency benchmark.

Run from the repository root with the real benchmark checkpoint available:
    python scripts/perf/profile_prediction_api.py --device cpu --repeats 10

This uses the project's lightweight ASGI test harness, not a network socket.
Reported API timings therefore measure application dispatch + validation +
inference + serialization + harness overhead; they are not production HTTP
latency. Model load time is reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Callable

from backend.app.core.config import Settings
from backend.app.inference import ModelManager
from backend.app.inference.physical_benchmark_adapter import PhysicalBenchmarkAdapter
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


DEFAULT_CHECKPOINT = Path("pinn/models/aerotwin_physical_benchmark.pth")
DEFAULT_SIZES = (1, 32, 256, 1000, 5000, 20000)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile without samples.")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(samples_ms: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "p95_ms": percentile(samples_ms, 0.95),
        "max_ms": max(samples_ms),
    }


def make_coordinates(count: int) -> list[dict[str, float]]:
    # Interior points avoid relying on tolerance at the physical domain edges.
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


def measure(operation: Callable[[], object], warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - started) * 1000.0)
    return summarize(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sizes = tuple(int(value.strip()) for value in args.sizes.split(","))
    if not sizes or any(size < 1 or size > 20000 for size in sizes):
        parser.error("--sizes must contain integers in [1, 20000].")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats must be >= 1.")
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
    load_status = manager.load_model()
    model_load_ms = (time.perf_counter() - load_started) * 1000.0
    if load_status.mode != "real":
        raise RuntimeError(f"Real checkpoint did not become ready: {load_status}")

    settings = Settings(
        allow_mock_fallback=False,
        model_device=args.device,
    )
    app = create_app(settings=settings, model_manager=manager)

    results = []
    for size in sizes:
        coordinates = make_coordinates(size)
        numeric_rows = [
            [row["x"], row["y"], row["z"], row["t"]]
            for row in coordinates
        ]
        request_body = {
            "coordinates": coordinates,
            "options": {"allow_mock": False},
        }

        direct = measure(
            lambda: adapter.predict(numeric_rows),
            args.warmup,
            args.repeats,
        )

        def api_request():
            response = request_asgi(
                app, "POST", "/api/v1/predict", json_body=request_body
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"API returned {response.status_code}: {response.text[:500]}"
                )
            payload = response.json()
            if payload.get("count") != size or payload.get("is_mock") is not False:
                raise RuntimeError("API response count/mode did not match the benchmark request.")

        api = measure(api_request, args.warmup, args.repeats)
        results.append({
            "batch_size": size,
            "adapter_inference": direct,
            "in_process_asgi_end_to_end": api,
        })

    report = {
        "benchmark": "aerotwin_forward_prediction_latency",
        "checkpoint": args.checkpoint.name,
        "device": args.device,
        "model_load_ms_once": model_load_ms,
        "warmup_requests_per_case": args.warmup,
        "measured_requests_per_case": args.repeats,
        "timing_unit": "milliseconds",
        "asgi_measurement_note": (
            "In-process ASGI harness; includes harness overhead and excludes "
            "network, socket, reverse-proxy, and browser latency."
        ),
        "results": results,
    }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
