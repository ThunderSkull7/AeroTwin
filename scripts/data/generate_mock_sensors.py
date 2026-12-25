#!/usr/bin/env python3
"""
AeroTwin — Mock 3D Thermocouple Sensor Dataset Generator
Week 3, Day 16 Deliverable: Synthesizes multi-timestep 3D sensor readings on/inside
turbine_blade.stl with known ground-truth thermal conductivity k_true (Inconel 718),
exporting clean and controlled Gaussian noise variants formatted for both Sai Ram's
POST /api/v1/inverse API contract and Shafi's inverse PINN training pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.generate_synthetic_benchmark import (  # noqa: E402
    evaluate_analytical_solution,
    normalize_to_symmetric,
)

# Standardized Inconel 718 material constants (docs/mathematics/inverse_conductivity_formulation.md)
DEFAULT_K_TRUE_W_MK = 11.4
DEFAULT_RHO_KG_M3 = 8190.0
DEFAULT_CP_J_KGK = 435.0
DEFAULT_INITIAL_K_W_MK = 20.0
DEFAULT_INVERSE_EPOCHS = 1000

# Thermal field constants matching aerotwin_physical_benchmark.pth & test_losses.py
DEFAULT_T_REF_K = 800.0
DEFAULT_DELTA_T_K = 500.0
DEFAULT_AMPLITUDE_K = 250.0

DEFAULT_TIMESTAMPS_S = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0]
DEFAULT_NOISE_LEVELS_K = [
    ("clean", 0.0),
    ("noise_0p5k", 0.5),
    ("noise_1p0k", 1.0),
    ("noise_2p0k", 2.0),
]


def farthest_point_select(
    candidates_xyz: np.ndarray,
    candidates_norm_xyz: np.ndarray,
    n_select: int,
) -> np.ndarray:
    """Greedily select spatially well-distributed 3D probe locations in normalized coords."""
    if n_select <= 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(candidates_xyz) < n_select:
        raise ValueError(f"Requested {n_select} sensors, but only {len(candidates_xyz)} candidates exist.")

    # Start deterministically from the candidate closest to the normalized centroid
    center = np.mean(candidates_norm_xyz, axis=0, keepdims=True)
    first_idx = int(np.argmin(np.sum((candidates_norm_xyz - center) ** 2, axis=1)))
    chosen = [first_idx]
    min_dist_sq = np.sum((candidates_norm_xyz - candidates_norm_xyz[first_idx : first_idx + 1]) ** 2, axis=1)

    for _ in range(1, n_select):
        next_idx = int(np.argmax(min_dist_sq))
        chosen.append(next_idx)
        d_sq = np.sum((candidates_norm_xyz - candidates_norm_xyz[next_idx : next_idx + 1]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, d_sq)

    selected = candidates_xyz[chosen].copy()
    # Sort probes cleanly from root (low z) to tip (high z), then chord x
    order = np.lexsort((selected[:, 1], selected[:, 0], selected[:, 2]))
    return selected[order]


def build_sensor_probes(
    collocation_npz: Path,
    n_interior_probes: int,
    n_surface_probes: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Select well-distributed 3D blade interior and airfoil-surface thermocouple coordinates."""
    bundle = np.load(collocation_npz, allow_pickle=False)
    b_min = bundle["bbox_min"].astype(np.float64)
    b_max = bundle["bbox_max"].astype(np.float64)
    bounds = {
        "x": (float(b_min[0]), float(b_max[0])),
        "y": (float(b_min[1]), float(b_max[1])),
        "z": (float(b_min[2]), float(b_max[2])),
    }

    int_xyz = bundle["X_int"][:, :3].astype(np.float64)
    int_norm = bundle["X_int_hat"][:, :3].astype(np.float64)

    bc_mask = bundle["bc_mask"]
    airfoil_sel = bc_mask == 0
    surf_xyz = bundle["X_bc"][airfoil_sel, :3].astype(np.float64)
    surf_norm = bundle["X_bc_hat"][airfoil_sel, :3].astype(np.float64)

    # Select spatially diverse probes across interior and airfoil-surface regions
    sel_int = farthest_point_select(int_xyz, int_norm, n_interior_probes)
    sel_surf = farthest_point_select(surf_xyz, surf_norm, n_surface_probes)

    probe_xyz = np.vstack([sel_int, sel_surf])
    is_surface = np.concatenate(
        [
            np.zeros(len(sel_int), dtype=bool),
            np.ones(len(sel_surf), dtype=bool),
        ]
    )
    # Round to 6 decimals and clip safely inside bounds
    for col, key in enumerate(("x", "y", "z")):
        probe_xyz[:, col] = np.clip(np.round(probe_xyz[:, col], 6), bounds[key][0], bounds[key][1])

    return probe_xyz, is_surface, bounds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean and Gaussian-noisy 3D blade mock sensor datasets."
    )
    parser.add_argument(
        "--collocation",
        type=Path,
        default=REPO_ROOT / "data" / "collocation" / "sample_collocation.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "sensors")
    parser.add_argument("--n-interior-probes", type=int, default=16)
    parser.add_argument("--n-surface-probes", type=int, default=8)
    parser.add_argument("--k-true", type=float, default=DEFAULT_K_TRUE_W_MK)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO_KG_M3)
    parser.add_argument("--cp", type=float, default=DEFAULT_CP_J_KGK)
    parser.add_argument("--initial-k", type=float, default=DEFAULT_INITIAL_K_W_MK)
    parser.add_argument("--epochs", type=int, default=DEFAULT_INVERSE_EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.collocation.exists():
        raise FileNotFoundError(f"Collocation bundle not found: {args.collocation}")
    if args.n_interior_probes < 0 or args.n_surface_probes < 0 or (args.n_interior_probes + args.n_surface_probes) < 1:
        raise ValueError("Must request at least 1 probe with non-negative counts.")
    if args.k_true <= 0 or args.rho <= 0 or args.cp <= 0:
        raise ValueError("k_true, rho, and cp must all be strictly positive.")
    if not (5.0 < args.initial_k < 40.0):
        raise ValueError("initial_k must lie strictly inside (5.0, 40.0) W/(m*K).")
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1.")

    alpha_true = float(args.k_true) / (float(args.rho) * float(args.cp))
    t_bounds = (0.0, 10.0)

    probe_xyz, is_surface, bounds = build_sensor_probes(
        args.collocation,
        args.n_interior_probes,
        args.n_surface_probes,
    )
    n_probes = len(probe_xyz)
    timestamps = np.array(DEFAULT_TIMESTAMPS_S, dtype=np.float64)
    n_times = len(timestamps)

    # Cartesian expansion: (n_probes * n_times) observations ordered by sensor then timestamp
    coords_list = []
    sensor_idx_list = []
    is_surf_list = []
    for s_idx in range(n_probes):
        for t_val in timestamps:
            coords_list.append([probe_xyz[s_idx, 0], probe_xyz[s_idx, 1], probe_xyz[s_idx, 2], t_val])
            sensor_idx_list.append(s_idx)
            is_surf_list.append(bool(is_surface[s_idx]))

    X_obs = np.array(coords_list, dtype=np.float64)
    sensor_index = np.array(sensor_idx_list, dtype=np.int64)
    obs_is_surface = np.array(is_surf_list, dtype=bool)

    sol = evaluate_analytical_solution(
        X_obs[:, 0],
        X_obs[:, 1],
        X_obs[:, 2],
        X_obs[:, 3],
        bounds=bounds,
        t_bounds=t_bounds,
        alpha=alpha_true,
        t0=DEFAULT_T_REF_K,
        amplitude=DEFAULT_AMPLITUDE_K,
    )
    t_clean = sol["T_exact"]
    max_abs_res = float(np.max(np.abs(sol["r_pde"])))
    if max_abs_res >= 1e-12:
        raise AssertionError(f"Ground-truth PDE residual check failed: {max_abs_res:.3e}")

    # Normalized inputs [-1, 1]^4
    X_obs_hat = np.column_stack(
        [
            normalize_to_symmetric(X_obs[:, 0], *bounds["x"]),
            normalize_to_symmetric(X_obs[:, 1], *bounds["y"]),
            normalize_to_symmetric(X_obs[:, 2], *bounds["z"]),
            normalize_to_symmetric(X_obs[:, 3], *t_bounds),
        ]
    )
    X_obs_hat = np.clip(X_obs_hat, -1.0, 1.0).astype(np.float32)

    bbox_min = np.array([bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=np.float64)
    bbox_max = np.array([bounds["x"][1], bounds["y"][1], bounds["z"][1]], dtype=np.float64)

    sensor_catalog = [
        {
            "sensor_id": f"sensor_{i + 1:03d}",
            "location_type": "airfoil_surface" if bool(is_surface[i]) else "blade_interior",
            "x_m": float(probe_xyz[i, 0]),
            "y_m": float(probe_xyz[i, 1]),
            "z_m": float(probe_xyz[i, 2]),
        }
        for i in range(n_probes)
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    variant_summaries: list[dict[str, Any]] = []

    for idx_v, (tag, sigma_k) in enumerate(DEFAULT_NOISE_LEVELS_K):
        variant_seed = args.seed + idx_v
        v_rng = np.random.default_rng(variant_seed)
        noise = np.zeros_like(t_clean) if sigma_k == 0.0 else v_rng.normal(0.0, sigma_k, size=len(t_clean))
        t_obs = t_clean + noise
        t_obs_hat = (t_obs - DEFAULT_T_REF_K) / DEFAULT_DELTA_T_K

        npz_path = args.output_dir / f"sensors_{tag}.npz"
        np.savez_compressed(
            npz_path,
            X_obs=X_obs.astype(np.float32),
            X_obs_hat=X_obs_hat,
            T_obs=t_obs[:, None].astype(np.float32),
            T_obs_hat=t_obs_hat[:, None].astype(np.float32),
            T_clean=t_clean[:, None].astype(np.float32),
            sensor_index=sensor_index,
            is_surface=obs_is_surface,
            k_true=np.array([args.k_true], dtype=np.float64),
            rho=np.array([args.rho], dtype=np.float64),
            c_p=np.array([args.cp], dtype=np.float64),
            alpha_true=np.array([alpha_true], dtype=np.float64),
            noise_sigma_k=np.array([sigma_k], dtype=np.float64),
            T_ref=np.array([DEFAULT_T_REF_K], dtype=np.float64),
            delta_T=np.array([DEFAULT_DELTA_T_K], dtype=np.float64),
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            time_bounds=np.array(t_bounds, dtype=np.float64),
            seed=np.array([variant_seed], dtype=np.int64),
        )

        # Strict POST /api/v1/inverse request payload (docs/api/inverse-problem-contract.md)
        api_payload = {
            "observations": [
                {
                    "sensor_id": f"sensor_{int(sensor_index[i]) + 1:03d}",
                    "x": float(X_obs[i, 0]),
                    "y": float(X_obs[i, 1]),
                    "z": float(X_obs[i, 2]),
                    "t": float(X_obs[i, 3]),
                    "sensor_temperature": round(float(t_obs[i]), 4),
                }
                for i in range(len(X_obs))
            ],
            "config": {
                "initial_k": float(args.initial_k),
                "epochs": int(args.epochs),
            },
        }
        api_path = args.output_dir / f"sensors_{tag}_api_request.json"
        api_path.write_text(json.dumps(api_payload, indent=2) + "\n", encoding="utf-8")

        realized_rmse = float(np.sqrt(np.mean((t_obs - t_clean) ** 2)))
        realized_mae = float(np.mean(np.abs(t_obs - t_clean)))
        meta_payload = {
            "schema_version": "1.0",
            "variant": tag,
            "seed": variant_seed,
            "observation_count": int(len(X_obs)),
            "sensor_count": int(n_probes),
            "timestamps_s": DEFAULT_TIMESTAMPS_S,
            "ground_truth": {
                "material": "Inconel 718 reference at 298 K",
                "k_true_w_mk": float(args.k_true),
                "rho_kg_m3": float(args.rho),
                "c_p_j_kgk": float(args.cp),
                "alpha_true_m2_s": alpha_true,
                "max_abs_pde_residual_k_s": max_abs_res,
            },
            "noise": {
                "target_sigma_k": float(sigma_k),
                "realized_rmse_k": round(realized_rmse, 6),
                "realized_mae_k": round(realized_mae, 6),
            },
            "temperature_stats_k": {
                "t_clean_min": round(float(np.min(t_clean)), 4),
                "t_clean_max": round(float(np.max(t_clean)), 4),
                "t_obs_min": round(float(np.min(t_obs)), 4),
                "t_obs_max": round(float(np.max(t_obs)), 4),
            },
            "files": {
                "npz": npz_path.name,
                "api_request_json": api_path.name,
            },
        }
        meta_path = args.output_dir / f"sensors_{tag}_meta.json"
        meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

        variant_summaries.append(meta_payload)
        print(
            f"Generated {tag:10s}: N={len(X_obs)}, sigma={sigma_k:.1f} K "
            f"(realized RMSE={realized_rmse:.4f} K), T_obs=[{np.min(t_obs):.2f}, {np.max(t_obs):.2f}] K"
        )

    manifest = {
        "schema_version": "1.0",
        "owner": "Samarth (samarth branch)",
        "aligned_contracts": [
            "docs/api/inverse-problem-contract.md",
            "docs/mathematics/inverse_conductivity_formulation.md",
            "data/schemas/mock_sensor_schema.json",
        ],
        "sensor_count": int(n_probes),
        "interior_probes": int(args.n_interior_probes),
        "surface_probes": int(args.n_surface_probes),
        "timestamps_s": DEFAULT_TIMESTAMPS_S,
        "sensors": sensor_catalog,
        "variants": variant_summaries,
    }
    manifest_path = args.output_dir / "sensors_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
