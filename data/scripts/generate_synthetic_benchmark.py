#!/usr/bin/env python3
"""
AeroTwin — Synthetic 3D Heat-Equation Coordinate & Temperature Benchmark
Day 6 Deliverable: Deterministic analytical benchmark for PINN autograd & API testing.

Exact analytical solution over the turbine blade bounding box [x_min, x_max] x
[y_min, y_max] x [z_min, z_max] and t in [0, 10] s:

    T_exact(x, y, z, t) = T_0 + A * sin(kx * x_rel) * sin(ky * y_rel) * sin(kz * z_rel) * exp(-lam * t)

where x_rel = x - x_min, y_rel = y - y_min, z_rel = z - z_min,
      kx = pi / Lx, ky = pi / Ly, kz = pi / Lz,
      lam = alpha * (kx^2 + ky^2 + kz^2).

By construction, r_PDE = T_t - alpha * (T_xx + T_yy + T_zz) == 0 identically.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

# Default physical constants matching docs/mathematics/notation_and_parameters.md
DEFAULT_ALPHA_M2_S = 3.2e-6  # Inconel 718 @ 298 K: k / (rho * c_p) ~ 3.200e-6 m^2/s
DEFAULT_T0_K = 300.0
DEFAULT_AMPLITUDE_K = 800.0  # T in [300, 1100] K (within [300, 1300] K window)
DEFAULT_T_REF_K = 800.0
DEFAULT_DELTA_T_K = 500.0
DEFAULT_TIME_BOUNDS_S = (0.0, 10.0)

# Fallback bounds matching backend/app/api/validation.py (DOMAIN_BOUNDS)
FALLBACK_SPATIAL_BOUNDS: dict[str, tuple[float, float]] = {
    "x": (-0.067045, 0.001000),
    "y": (-0.000997, 0.038000),
    "z": (0.000000, 0.020000),
}


def load_spatial_bounds(summary_path: Path) -> dict[str, tuple[float, float]]:
    """Load mesh bounding box rounded safely inside API validation bounds."""
    if not summary_path.exists():
        return dict(FALLBACK_SPATIAL_BOUNDS)

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    b_min = data.get("bbox_min")
    b_max = data.get("bbox_max")
    if not b_min or not b_max or len(b_min) != 3 or len(b_max) != 3:
        return dict(FALLBACK_SPATIAL_BOUNDS)

    # Round inward slightly (6 decimals) so exported floats always satisfy API validation limits
    return {
        "x": (round(float(b_min[0]) + 1e-6, 6), round(float(b_max[0]) - 1e-6, 6)),
        "y": (round(float(b_min[1]) + 1e-6, 6), round(float(b_max[1]) - 1e-6, 6)),
        "z": (round(float(b_min[2]), 6), round(float(b_max[2]), 6)),
    }


def normalize_to_symmetric(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map physical values in [low, high] to normalized [-1, 1]."""
    span = high - low
    return (2.0 * values - (high + low)) / span


def evaluate_analytical_solution(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    *,
    bounds: dict[str, tuple[float, float]],
    t_bounds: tuple[float, float],
    alpha: float,
    t0: float,
    amplitude: float,
) -> dict[str, np.ndarray | float]:
    """Compute exact 3D transient heat solution, 1st/2nd derivatives, and PDE residual."""
    x_min, x_max = bounds["x"]
    y_min, y_max = bounds["y"]
    z_min, z_max = bounds["z"]

    lx = x_max - x_min
    ly = y_max - y_min
    lz = z_max - z_min

    kx = np.pi / lx
    ky = np.pi / ly
    kz = np.pi / lz
    lam = alpha * (kx**2 + ky**2 + kz**2)

    xr = x - x_min
    yr = y - y_min
    zr = z - z_min

    sx, cx = np.sin(kx * xr), np.cos(kx * xr)
    sy, cy = np.sin(ky * yr), np.cos(ky * yr)
    sz, cz = np.sin(kz * zr), np.cos(kz * zr)
    decay = np.exp(-lam * t)

    spatial = sx * sy * sz
    delta_field = amplitude * spatial * decay

    t_exact = t0 + delta_field
    t_t = -lam * delta_field
    t_x = amplitude * kx * cx * sy * sz * decay
    t_y = amplitude * ky * sx * cy * sz * decay
    t_z = amplitude * kz * sx * sy * cz * decay

    t_xx = -(kx**2) * delta_field
    t_yy = -(ky**2) * delta_field
    t_zz = -(kz**2) * delta_field

    r_pde = t_t - alpha * (t_xx + t_yy + t_zz)

    return {
        "T_exact": t_exact,
        "T_t": t_t,
        "T_x": t_x,
        "T_y": t_y,
        "T_z": t_z,
        "T_xx": t_xx,
        "T_yy": t_yy,
        "T_zz": t_zz,
        "r_pde": r_pde,
        "lambda_decay": float(lam),
    }


def sample_coordinates(
    n_samples: int,
    *,
    bounds: dict[str, tuple[float, float]],
    t_bounds: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample interior-bounded (x, y, z, t) coordinates."""
    rng = np.random.default_rng(seed)

    # Keep coordinates inside strict bounds even after JSON rounding
    x = np.round(rng.uniform(bounds["x"][0], bounds["x"][1], size=n_samples), 6)
    y = np.round(rng.uniform(bounds["y"][0], bounds["y"][1], size=n_samples), 6)
    z = np.round(rng.uniform(bounds["z"][0], bounds["z"][1], size=n_samples), 6)
    t = np.round(rng.uniform(t_bounds[0], t_bounds[1], size=n_samples), 6)

    x = np.clip(x, bounds["x"][0], bounds["x"][1])
    y = np.clip(y, bounds["y"][0], bounds["y"][1])
    z = np.clip(z, bounds["z"][0], bounds["z"][1])
    t = np.clip(t, t_bounds[0], t_bounds[1])
    return x, y, z, t


def build_api_request_payload(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    n_api: int,
) -> dict[str, Any]:
    """Create a strict POST /api/v1/predict request payload matching prediction-contract.md."""
    count = min(n_api, len(x))
    coords = [
        {
            "x": float(x[i]),
            "y": float(y[i]),
            "z": float(z[i]),
            "t": float(t[i]),
        }
        for i in range(count)
    ]
    return {
        "coordinates": coords,
        "options": {
            "allow_mock": True,
            "enforce_domain_bounds": True,
        },
    }


def write_csv(
    csv_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    fields: dict[str, np.ndarray | float],
) -> None:
    """Optionally export coordinates, exact temperature, and derivatives to CSV."""
    cols = ["x", "y", "z", "t", "T_exact", "T_t", "T_x", "T_y", "T_z", "T_xx", "T_yy", "T_zz", "r_pde"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        for i in range(len(x)):
            writer.writerow([
                float(x[i]),
                float(y[i]),
                float(z[i]),
                float(t[i]),
                *(float(fields[k][i]) for k in cols[4:]),
            ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic 3D transient heat-equation benchmark data."
    )
    parser.add_argument("--n-samples", type=int, default=2000, help="Total benchmark samples for NPZ export.")
    parser.add_argument("--n-api", type=int, default=50, help="Number of points in sample API request JSON.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible NumPy RNG seed.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA_M2_S, help="Thermal diffusivity [m^2/s].")
    parser.add_argument("--t0", type=float, default=DEFAULT_T0_K, help="Baseline temperature T_0 [K].")
    parser.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE_K, help="Sinusoidal amplitude A [K].")
    parser.add_argument("--csv", action="store_true", help="Also write CSV export (ignored by Git by default).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    summary_path = repo_root / "docs" / "data-governance" / "mesh_inspection_summary.json"
    out_dir = repo_root / "data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    bounds = load_spatial_bounds(summary_path)
    t_bounds = DEFAULT_TIME_BOUNDS_S

    x, y, z, t = sample_coordinates(
        args.n_samples,
        bounds=bounds,
        t_bounds=t_bounds,
        seed=args.seed,
    )
    fields = evaluate_analytical_solution(
        x, y, z, t,
        bounds=bounds,
        t_bounds=t_bounds,
        alpha=args.alpha,
        t0=args.t0,
        amplitude=args.amplitude,
    )

    max_residual = float(np.max(np.abs(fields["r_pde"])))
    if max_residual >= 1e-12:
        raise AssertionError(f"PDE residual verification failed: max |r_pde| = {max_residual:.3e} >= 1e-12")

    # Normalized arrays in [-1, 1] matching docs/mathematics/notation_and_parameters.md
    x_hat = normalize_to_symmetric(x, *bounds["x"])
    y_hat = normalize_to_symmetric(y, *bounds["y"])
    z_hat = normalize_to_symmetric(z, *bounds["z"])
    t_hat = normalize_to_symmetric(t, *t_bounds)
    t_exact = fields["T_exact"]
    t_hat_out = (t_exact - DEFAULT_T_REF_K) / DEFAULT_DELTA_T_K

    X = np.column_stack([x, y, z, t]).astype(np.float64)
    X_hat = np.column_stack([x_hat, y_hat, z_hat, t_hat]).astype(np.float64)

    npz_path = out_dir / "benchmark_3d_heat.npz"
    np.savez_compressed(
        npz_path,
        X=X,
        X_hat=X_hat,
        T_exact=t_exact[:, None],
        T_hat=t_hat_out[:, None],
        T_t=fields["T_t"][:, None],
        T_x=fields["T_x"][:, None],
        T_y=fields["T_y"][:, None],
        T_z=fields["T_z"][:, None],
        T_xx=fields["T_xx"][:, None],
        T_yy=fields["T_yy"][:, None],
        T_zz=fields["T_zz"][:, None],
        r_pde=fields["r_pde"][:, None],
        alpha=np.array([args.alpha], dtype=np.float64),
        T_0=np.array([args.t0], dtype=np.float64),
        amplitude=np.array([args.amplitude], dtype=np.float64),
        lambda_decay=np.array([fields["lambda_decay"]], dtype=np.float64),
        T_ref=np.array([DEFAULT_T_REF_K], dtype=np.float64),
        delta_T=np.array([DEFAULT_DELTA_T_K], dtype=np.float64),
        bbox_min=np.array([bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=np.float64),
        bbox_max=np.array([bounds["x"][1], bounds["y"][1], bounds["z"][1]], dtype=np.float64),
        seed=np.array([args.seed], dtype=np.int64),
    )

    api_req = build_api_request_payload(x, y, z, t, n_api=args.n_api)
    api_req_path = out_dir / "api_predict_request.json"
    api_req_path.write_text(json.dumps(api_req, indent=2) + "\n", encoding="utf-8")

    n_api = len(api_req["coordinates"])
    summary_payload = {
        "benchmark": "3D transient heat conduction analytical sinusoidal decay",
        "seed": args.seed,
        "n_samples": args.n_samples,
        "n_api_samples": n_api,
        "units": {
            "x": "m",
            "y": "m",
            "z": "m",
            "t": "s",
            "T_exact": "K",
            "T_t": "K/s",
            "T_x": "K/m",
            "T_xx": "K/m^2",
            "alpha": "m^2/s",
        },
        "parameters": {
            "alpha": args.alpha,
            "T_0": args.t0,
            "amplitude": args.amplitude,
            "lambda_decay": fields["lambda_decay"],
            "T_ref": DEFAULT_T_REF_K,
            "delta_T": DEFAULT_DELTA_T_K,
        },
        "domain_bounds": {
            "x": list(bounds["x"]),
            "y": list(bounds["y"]),
            "z": list(bounds["z"]),
            "t": list(t_bounds),
        },
        "verification": {
            "max_abs_pde_residual": max_residual,
            "t_exact_min_k": float(np.min(t_exact)),
            "t_exact_max_k": float(np.max(t_exact)),
        },
        "api_reference_samples": [
            {
                "index": i,
                "x": float(x[i]),
                "y": float(y[i]),
                "z": float(z[i]),
                "t": float(t[i]),
                "T_exact": float(t_exact[i]),
                "T_t": float(fields["T_t"][i]),
                "T_x": float(fields["T_x"][i]),
                "T_y": float(fields["T_y"][i]),
                "T_z": float(fields["T_z"][i]),
                "T_xx": float(fields["T_xx"][i]),
                "T_yy": float(fields["T_yy"][i]),
                "T_zz": float(fields["T_zz"][i]),
            }
            for i in range(n_api)
        ],
    }
    summary_out_path = out_dir / "benchmark_summary.json"
    summary_out_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    if args.csv:
        csv_path = out_dir / "benchmark_3d_heat.csv"
        write_csv(csv_path, x, y, z, t, fields)
        print(f"CSV written to: {csv_path}")

    print(f"NPZ written to: {npz_path} (shape X={X.shape}, T_exact={t_exact[:, None].shape})")
    print(f"API request JSON written to: {api_req_path} ({n_api} points)")
    print(f"Benchmark summary JSON written to: {summary_out_path}")
    print(f"T_exact range: [{np.min(t_exact):.3f}, {np.max(t_exact):.3f}] K")
    print(f"Max |r_PDE| verification: {max_residual:.3e} K/s (< 1e-12 PASS)")


if __name__ == "__main__":
    main()
