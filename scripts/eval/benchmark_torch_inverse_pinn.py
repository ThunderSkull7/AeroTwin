#!/usr/bin/env python3
"""Reproducible multi-seed benchmark for AeroTwin's actual PyTorch inverse PINN.

Uses the production train_inverse_pinn implementation, holds out sensor rows before
training, and records the full PyTorch optimization history plus held-out prediction
metrics. This is a synthetic-data benchmark when the input NPZ is a synthetic bundle;
it is not CFD or experimental validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pinn.inverse import K_REFERENCE_W_MK, train_inverse_pinn  # noqa: E402


def scalar_from_npz(data: Any, key: str) -> float | None:
    if key not in data.files:
        return None
    value = np.asarray(data[key]).reshape(-1)
    return float(value[0]) if value.size else None


def run_one(
    coords: np.ndarray,
    temps: np.ndarray,
    *,
    seed: int,
    epochs: int,
    holdout_fraction: float,
    initial_k: float,
    log_every: int,
    stability_std_limit: float,
    stability_ptp_limit: float,
    k_true: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(coords))
    n_holdout = max(1, int(round(len(coords) * holdout_fraction)))
    test_idx, train_idx = order[:n_holdout], order[n_holdout:]
    if len(train_idx) < 4:
        raise ValueError("At least five sensor observations are required.")

    train_x = torch.as_tensor(coords[train_idx], dtype=torch.float32)
    train_y = torch.as_tensor(temps[train_idx], dtype=torch.float32).reshape(-1, 1)
    holdout_x = torch.as_tensor(coords[test_idx], dtype=torch.float32)
    holdout_y = torch.as_tensor(temps[test_idx], dtype=torch.float32).reshape(-1, 1)

    started = time.perf_counter()
    result = train_inverse_pinn(
        train_x,
        train_y,
        train_x,
        epochs=epochs,
        log_every=log_every,
        initial_k_w_mk=initial_k,
        coords_are_normalized=True,
        seed=seed,
    )
    model = result["model"]
    model.eval()
    with torch.no_grad():
        pred = model.predict_temperature_k(holdout_x)
        holdout_mse = float(F.mse_loss(pred, holdout_y).item())
        holdout_mae = float(torch.mean(torch.abs(pred - holdout_y)).item())

    history = result["history"]
    k_values = np.asarray([float(row["k_estimate_w_mk"]) for row in history])
    tail = k_values[max(0, int(len(k_values) * 0.8)):]
    tail_std = float(np.std(tail))
    tail_ptp = float(np.ptp(tail))
    k_hat = float(result["k_estimate_w_mk"])
    abs_error = abs(k_hat - k_true)
    rel_error_pct = abs_error / k_true * 100.0
    stable = tail_std <= stability_std_limit and tail_ptp <= stability_ptp_limit

    return {
        "seed": seed,
        "status": "completed",
        "training_sensor_count": int(len(train_idx)),
        "heldout_sensor_count": int(len(test_idx)),
        "epochs_requested": epochs,
        "epochs_recorded": len(history),
        "k_true_w_mk": k_true,
        "k_initial_w_mk": initial_k,
        "k_estimate_w_mk": k_hat,
        "k_absolute_error_w_mk": abs_error,
        "k_relative_error_pct": rel_error_pct,
        "conductivity_accuracy_pass": rel_error_pct <= 5.0,
        "convergence_stable": stable,
        "tail_k_std_w_mk": tail_std,
        "tail_k_ptp_w_mk": tail_ptp,
        "heldout_temperature_mse_k2": holdout_mse,
        "heldout_temperature_mae_k": holdout_mae,
        "training_metrics": result["metrics"],
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensors", type=Path, default=ROOT / "data/sensors/sensors_clean.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/benchmarks/torch_inverse_pinn_benchmark.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--initial-k", type=float, default=20.0)
    parser.add_argument("--k-true", type=float, default=None,
                        help="Override only when the dataset's known ground truth is documented.")
    parser.add_argument("--stability-std-limit", type=float, default=0.05)
    parser.add_argument("--stability-ptp-limit", type=float, default=0.15)
    args = parser.parse_args()

    if not args.sensors.is_file():
        parser.error(f"Sensor dataset not found: {args.sensors}")
    if not 0.0 < args.holdout_fraction < 0.5:
        parser.error("--holdout-fraction must be between 0 and 0.5.")

    data = np.load(args.sensors, allow_pickle=False)
    required = {"X_obs_hat", "T_obs"}
    missing = required.difference(data.files)
    if missing:
        parser.error(f"Dataset is missing required arrays: {sorted(missing)}")
    coords = np.asarray(data["X_obs_hat"], dtype=np.float32)
    temps = np.asarray(data["T_obs"], dtype=np.float32).reshape(-1, 1)
    if coords.ndim != 2 or coords.shape[1] != 4 or len(coords) != len(temps):
        parser.error("X_obs_hat must be (N,4) and T_obs must contain N temperatures.")
    if not np.isfinite(coords).all() or not np.isfinite(temps).all():
        parser.error("Sensor data contains non-finite values.")

    embedded_truth = scalar_from_npz(data, "k_true")
    k_true = args.k_true if args.k_true is not None else embedded_truth
    truth_source = "CLI override" if args.k_true is not None else ("NPZ metadata" if embedded_truth is not None else "documented project reference")
    if k_true is None:
        k_true = K_REFERENCE_W_MK
    if not 5.0 < k_true < 40.0:
        parser.error("Ground-truth conductivity must be inside (5, 40) W/(m*K).")

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    runs = [
        run_one(
            coords, temps, seed=seed, epochs=args.epochs,
            holdout_fraction=args.holdout_fraction, initial_k=args.initial_k,
            log_every=args.log_every, stability_std_limit=args.stability_std_limit,
            stability_ptp_limit=args.stability_ptp_limit, k_true=float(k_true),
        )
        for seed in args.seeds
    ]
    errors = [row["k_relative_error_pct"] for row in runs]
    payload = {
        "benchmark": "actual_pytorch_inverse_aerotwin_pinn",
        "implementation": "pinn.inverse.train_inverse_pinn",
        "dataset": str(args.sensors.relative_to(ROOT)) if args.sensors.is_relative_to(ROOT) else str(args.sensors),
        "dataset_kind": "synthetic_or_project_sensor_bundle; inspect provenance before external claims",
        "ground_truth_source": truth_source,
        "k_true_w_mk": float(k_true),
        "acceptance_policy": {
            "conductivity_relative_error_max_pct": 5.0,
            "stability_tail_std_max_w_mk": args.stability_std_limit,
            "stability_tail_ptp_max_w_mk": args.stability_ptp_limit,
            "heldout_prediction_reported_separately": True,
        },
        "aggregate": {
            "run_count": len(runs),
            "mean_recovery_error_pct": float(np.mean(errors)),
            "max_recovery_error_pct": float(np.max(errors)),
            "accuracy_pass_count": sum(bool(row["conductivity_accuracy_pass"]) for row in runs),
            "stable_run_count": sum(bool(row["convergence_stable"]) for row in runs),
        },
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "run_count": len(runs),
        "mean_recovery_error_pct": payload["aggregate"]["mean_recovery_error_pct"],
        "accuracy_pass_count": payload["aggregate"]["accuracy_pass_count"],
        "stable_run_count": payload["aggregate"]["stable_run_count"],
        "truth_source": truth_source,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
