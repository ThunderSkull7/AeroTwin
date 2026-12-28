#!/usr/bin/env python3
"""
AeroTwin — Week 4 Frozen Held-Out Validation Set Generator & Lock Verifier
Week 4, Day 22 Deliverable (`samarth` branch).

Generates deterministic, disjoint held-out spatial-temporal validation splits so
all Week 4 CPU vs. GPU and PINN vs. analytical-reference benchmarks evaluate on
the exact same locked coordinates with zero training-set leakage:
  1. val_interior (2,000 x 4): strictly inside turbine_blade.stl, disjoint from X_int/X_obs
  2. val_bc (800 x 4): region-tagged blade surface (airfoil/root/tip), disjoint from X_bc/X_obs
  3. val_ic (600 x 4): t = 0.0 s (80% interior, 20% surface), disjoint from X_ic/X_obs
  4. val_grid_reference (14,641 x 4): 11x11x11 box spatial grid x 11 slider steps [0..10 s]
  5. val_playback_mesh (2,360 unique deduplicated STL vertices x 11 slider steps [0..10 s])
  6. val_probe_timeseries (3 representative blade probes x 11 steps = 33 rows)

Outputs:
  - `data/benchmarks/frozen_validation_sets.npz`
  - `data/benchmarks/frozen_validation_split.json` (split counts, bounds, seed, SHA-256 lock, disjointness proof)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.generate_collocation_points import (  # noqa: E402
    latin_hypercube_1d,
    prepare_mesh_regions,
    sample_boundary_spatial,
    sample_interior_spatial,
)
from data.scripts.generate_synthetic_benchmark import (  # noqa: E402
    evaluate_analytical_solution,
    normalize_to_symmetric,
)
from data.scripts.inspect_mesh import read_binary_stl  # noqa: E402
from scripts.data.generate_mock_sensors import (  # noqa: E402
    DEFAULT_AMPLITUDE_K,
    DEFAULT_DELTA_T_K,
    DEFAULT_K_TRUE_W_MK,
    DEFAULT_RHO_KG_M3,
    DEFAULT_CP_J_KGK,
    DEFAULT_T_REF_K,
)

FROZEN_SEED = 20261226
MIN_DISJOINT_3D_DIST_M = 1.0e-4
MIN_DISJOINT_4D_NORM_DIST = 1.0e-3
DEFAULT_ALPHA_M2_S = DEFAULT_K_TRUE_W_MK / (DEFAULT_RHO_KG_M3 * DEFAULT_CP_J_KGK)
SLIDER_TIMESTAMPS_S = np.arange(0.0, 11.0, 1.0, dtype=np.float64)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for integrity locking."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_4d(coords: np.ndarray, bounds: dict[str, tuple[float, float]], t_bounds: tuple[float, float]) -> np.ndarray:
    """Normalize physical (x, y, z, t) coordinates into [-1, 1]^4."""
    return np.column_stack(
        [
            normalize_to_symmetric(coords[:, 0], *bounds["x"]),
            normalize_to_symmetric(coords[:, 1], *bounds["y"]),
            normalize_to_symmetric(coords[:, 2], *bounds["z"]),
            normalize_to_symmetric(coords[:, 3], *t_bounds),
        ]
    )


def min_pairwise_distances(cand_a: np.ndarray, ref_b: np.ndarray, chunk_size: int = 500) -> float:
    """Compute exact minimum Euclidean distance between candidate rows and reference rows."""
    if len(cand_a) == 0 or len(ref_b) == 0:
        return float("inf")
    min_d2 = float("inf")
    for start in range(0, len(cand_a), chunk_size):
        block = cand_a[start : start + chunk_size]
        diff = block[:, None, :] - ref_b[None, :, :]
        d2 = np.min(np.sum(diff * diff, axis=2))
        if d2 < min_d2:
            min_d2 = float(d2)
    return float(np.sqrt(max(0.0, min_d2)))


def filter_disjoint_candidates(
    coords_phys: np.ndarray,
    ref_xyz: np.ndarray,
    ref_4d_norm: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    t_bounds: tuple[float, float],
    *,
    min_3d_m: float = MIN_DISJOINT_3D_DIST_M,
    min_4d_norm: float = MIN_DISJOINT_4D_NORM_DIST,
    chunk_size: int = 400,
) -> np.ndarray:
    """Return boolean mask keeping points strictly separated in 3D space AND 4D normalized space."""
    coords_norm = normalize_4d(coords_phys, bounds, t_bounds)
    keep = np.ones(len(coords_phys), dtype=bool)
    min_3d_sq = min_3d_m**2
    min_4d_sq = min_4d_norm**2

    for start in range(0, len(coords_phys), chunk_size):
        end = min(start + chunk_size, len(coords_phys))
        xyz_blk = coords_phys[start:end, :3]
        d2_3d = np.min(np.sum((xyz_blk[:, None, :] - ref_xyz[None, :, :]) ** 2, axis=2), axis=1)
        norm_blk = coords_norm[start:end]
        d2_4d = np.min(np.sum((norm_blk[:, None, :] - ref_4d_norm[None, :, :]) ** 2, axis=2), axis=1)
        keep[start:end] = (d2_3d >= min_3d_sq) & (d2_4d >= min_4d_sq)
    return keep


def deduplicate_stl_vertices(mesh_path: Path, precision: float = 1.0e-6) -> np.ndarray:
    """
    Mirror frontend ThreeViewport viewerHelpers.deduplicateMeshVertices at 1e-6 m
    and clamp to PhysicalBenchmarkAdapter / ThreeViewport API bounds so every mesh
    vertex passes POST /api/v1/predict without BoundaryValidation errors.
    """
    _, tris = read_binary_stl(mesh_path)
    verts = tris.reshape(-1, 3).astype(np.float64)
    seen: dict[tuple[int, int, int], int] = {}
    unique_list: list[np.ndarray] = []
    inv_prec = 1.0 / precision
    for v in verts:
        key = (int(round(v[0] * inv_prec)), int(round(v[1] * inv_prec)), int(round(v[2] * inv_prec)))
        if key not in seen:
            seen[key] = len(unique_list)
            unique_list.append(v)
    out = np.asarray(unique_list, dtype=np.float64)
    out[:, 0] = np.clip(out[:, 0], -0.067045, 0.001000)
    out[:, 1] = np.clip(out[:, 1], -0.000997, 0.038000)
    out[:, 2] = np.clip(out[:, 2], 0.000000, 0.020000)
    return out


def build_frozen_validation_sets(
    mesh_path: Path,
    colloc_npz: Path,
    sensor_npz: Path,
    synth_npz: Path,
    out_npz: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Build deterministic frozen validation splits, verify zero leakage, and write NPZ + JSON."""
    rng = np.random.default_rng(FROZEN_SEED)
    colloc = np.load(colloc_npz, allow_pickle=False)
    sensors = np.load(sensor_npz, allow_pickle=False)
    synth = np.load(synth_npz, allow_pickle=False)

    b_min = colloc["bbox_min"].astype(np.float64)
    b_max = colloc["bbox_max"].astype(np.float64)
    t_bounds = (float(colloc["time_bounds"][0]), float(colloc["time_bounds"][1]))
    bounds = {
        "x": (float(b_min[0]), float(b_max[0])),
        "y": (float(b_min[1]), float(b_max[1])),
        "z": (float(b_min[2]), float(b_max[2])),
    }

    # Combine all previously seen training/mock-sensor/week2 points to block leakage
    seen_coords = np.vstack(
        [
            colloc["X_int"].astype(np.float64),
            colloc["X_bc"].astype(np.float64),
            colloc["X_ic"].astype(np.float64),
            sensors["X_obs"].astype(np.float64),
            synth["X"].astype(np.float64),
        ]
    )
    seen_xyz = seen_coords[:, :3]
    seen_4d_norm = normalize_4d(seen_coords, bounds, t_bounds)

    tris, areas, unit_normals, _, regions, mesh_min, mesh_max = prepare_mesh_regions(mesh_path)

    # 1. Held-out interior split (target 2,000 points)
    n_int_target = 2000
    xyz_int_cand = sample_interior_spatial(int(n_int_target * 1.4), tris, mesh_min, mesh_max, rng)
    t_int_cand = latin_hypercube_1d(len(xyz_int_cand), t_bounds[0] + 1e-4, t_bounds[1], rng)
    x_int_cand = np.column_stack([xyz_int_cand, t_int_cand])
    int_keep = filter_disjoint_candidates(x_int_cand, seen_xyz, seen_4d_norm, bounds, t_bounds)
    X_val_int = x_int_cand[int_keep][:n_int_target]
    if len(X_val_int) < n_int_target:
        raise RuntimeError(f"Insufficient disjoint interior validation points: {len(X_val_int)} < {n_int_target}")

    # 2. Held-out BC split (target 800 points, 70% airfoil / 15% root / 15% tip)
    n_bc_target = 800
    xyz_bc_cand, mask_bc_cand, norm_bc_cand = sample_boundary_spatial(
        int(n_bc_target * 1.5), tris, areas, unit_normals, regions, rng
    )
    t_bc_cand = latin_hypercube_1d(len(xyz_bc_cand), t_bounds[0] + 1e-4, t_bounds[1], rng)
    x_bc_cand = np.column_stack([xyz_bc_cand, t_bc_cand])
    bc_keep = filter_disjoint_candidates(x_bc_cand, seen_xyz, seen_4d_norm, bounds, t_bounds)
    X_val_bc = x_bc_cand[bc_keep][:n_bc_target]
    val_bc_mask = mask_bc_cand[bc_keep][:n_bc_target]
    val_bc_normals = norm_bc_cand[bc_keep][:n_bc_target]
    if len(X_val_bc) < n_bc_target:
        raise RuntimeError(f"Insufficient disjoint BC validation points: {len(X_val_bc)} < {n_bc_target}")

    # 3. Held-out IC split at t = 0.0 s (target 600 points: 480 interior + 120 surface)
    n_ic_int = 480
    n_ic_bc = 120
    xyz_ic_int_c = sample_interior_spatial(int(n_ic_int * 1.4), tris, mesh_min, mesh_max, rng)
    x_ic_int_c = np.column_stack([xyz_ic_int_c, np.zeros(len(xyz_ic_int_c), dtype=np.float64)])
    k_ic_i = filter_disjoint_candidates(x_ic_int_c, seen_xyz, seen_4d_norm, bounds, t_bounds)
    x_ic_int = x_ic_int_c[k_ic_i][:n_ic_int]

    xyz_ic_bc_c, _, _ = sample_boundary_spatial(int(n_ic_bc * 1.5), tris, areas, unit_normals, regions, rng)
    x_ic_bc_c = np.column_stack([xyz_ic_bc_c, np.zeros(len(xyz_ic_bc_c), dtype=np.float64)])
    k_ic_b = filter_disjoint_candidates(x_ic_bc_c, seen_xyz, seen_4d_norm, bounds, t_bounds)
    x_ic_bc = x_ic_bc_c[k_ic_b][:n_ic_bc]
    X_val_ic = np.vstack([x_ic_int, x_ic_bc])
    val_ic_is_boundary = np.concatenate(
        [np.zeros(len(x_ic_int), dtype=bool), np.ones(len(x_ic_bc), dtype=bool)]
    )

    # 4. Held-out Cartesian analytical grid strictly inside BOTH STL bbox and PhysicalBenchmarkAdapter bounds (11^4 = 14,641)
    gx = np.round(np.linspace(-0.067045, 0.000999, 11, dtype=np.float64), 6)
    gy = np.round(np.linspace(-0.000997, 0.037999, 11, dtype=np.float64), 6)
    gz = np.round(np.linspace(0.000000, 0.020000, 11, dtype=np.float64), 6)
    mx, my, mz, mt = np.meshgrid(gx, gy, gz, SLIDER_TIMESTAMPS_S, indexing="ij")
    X_val_grid = np.column_stack([mx.ravel(), my.ravel(), mz.ravel(), mt.ravel()])

    # 5. Deduplicated STL surface mesh aligned with frontend ThreeViewport.jsx (2,360 unique vertices x 11 steps)
    val_mesh_xyz = deduplicate_stl_vertices(mesh_path, precision=1.0e-6)
    mesh_t_exact = np.empty((len(SLIDER_TIMESTAMPS_S), len(val_mesh_xyz)), dtype=np.float64)
    for ti, t_val in enumerate(SLIDER_TIMESTAMPS_S):
        sol_m = evaluate_analytical_solution(
            val_mesh_xyz[:, 0],
            val_mesh_xyz[:, 1],
            val_mesh_xyz[:, 2],
            np.full(len(val_mesh_xyz), t_val, dtype=np.float64),
            bounds=bounds,
            t_bounds=t_bounds,
            alpha=DEFAULT_ALPHA_M2_S,
            t0=DEFAULT_T_REF_K,
            amplitude=DEFAULT_AMPLITUDE_K,
        )
        mesh_t_exact[ti] = sol_m["T_exact"]

    # 6. Probe time-series split (3 probes: near-root, interior centroid, near-tip x 11 steps = 33 pts)
    int_pts = X_val_int[:, :3]
    root_probe = int_pts[int(np.argmin(int_pts[:, 2]))]
    centroid = np.mean(int_pts, axis=0, keepdims=True)
    mid_probe = int_pts[int(np.argmin(np.sum((int_pts - centroid) ** 2, axis=1)))]
    tip_probe = int_pts[int(np.argmax(int_pts[:, 2]))]
    probes = np.vstack([root_probe, mid_probe, tip_probe])
    probe_rows = [np.array([p[0], p[1], p[2], t_val], dtype=np.float64) for p in probes for t_val in SLIDER_TIMESTAMPS_S]
    X_val_probes = np.vstack(probe_rows)
    probe_ids = np.repeat(np.array([0, 1, 2], dtype=np.int64), len(SLIDER_TIMESTAMPS_S))

    # Evaluate exact analytical ground truth on vector splits
    def eval_split(coords: np.ndarray) -> dict[str, np.ndarray]:
        sol = evaluate_analytical_solution(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            coords[:, 3],
            bounds=bounds,
            t_bounds=t_bounds,
            alpha=DEFAULT_ALPHA_M2_S,
            t0=DEFAULT_T_REF_K,
            amplitude=DEFAULT_AMPLITUDE_K,
        )
        t_ex = np.asarray(sol["T_exact"], dtype=np.float64).reshape(-1, 1)
        return {
            "X": coords.astype(np.float64),
            "X_hat": normalize_4d(coords, bounds, t_bounds).astype(np.float64),
            "T_exact": t_ex,
            "T_hat_exact": ((t_ex - DEFAULT_T_REF_K) / DEFAULT_DELTA_T_K).astype(np.float64),
            "T_t_exact": np.asarray(sol["T_t"], dtype=np.float64).reshape(-1, 1),
            "lap_T_exact": (np.asarray(sol["T_xx"]) + np.asarray(sol["T_yy"]) + np.asarray(sol["T_zz"])).reshape(-1, 1),
        }

    s_int = eval_split(X_val_int)
    s_bc = eval_split(X_val_bc)
    s_ic = eval_split(X_val_ic)
    s_grid = eval_split(X_val_grid)
    s_probes = eval_split(X_val_probes)

    # Disjointness audit metrics (exact verification!)
    disjoint_audit = {
        "val_interior_min_3d_dist_to_seen_m": min_pairwise_distances(X_val_int[:, :3], seen_xyz),
        "val_interior_min_4d_norm_dist_to_seen": min_pairwise_distances(s_int["X_hat"], seen_4d_norm),
        "val_bc_min_3d_dist_to_seen_m": min_pairwise_distances(X_val_bc[:, :3], seen_xyz),
        "val_bc_min_4d_norm_dist_to_seen": min_pairwise_distances(s_bc["X_hat"], seen_4d_norm),
        "val_ic_min_3d_dist_to_seen_m": min_pairwise_distances(X_val_ic[:, :3], seen_xyz),
        "val_ic_min_4d_norm_dist_to_seen": min_pairwise_distances(s_ic["X_hat"], seen_4d_norm),
        "min_required_3d_dist_m": MIN_DISJOINT_3D_DIST_M,
        "min_required_4d_norm_dist": MIN_DISJOINT_4D_NORM_DIST,
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X_val_int=s_int["X"],
        X_val_int_hat=s_int["X_hat"],
        T_val_int_exact=s_int["T_exact"],
        T_val_int_hat_exact=s_int["T_hat_exact"],
        T_t_val_int_exact=s_int["T_t_exact"],
        lap_T_val_int_exact=s_int["lap_T_exact"],
        X_val_bc=s_bc["X"],
        X_val_bc_hat=s_bc["X_hat"],
        T_val_bc_exact=s_bc["T_exact"],
        T_val_bc_hat_exact=s_bc["T_hat_exact"],
        val_bc_mask=val_bc_mask,
        val_bc_normals=val_bc_normals,
        X_val_ic=s_ic["X"],
        X_val_ic_hat=s_ic["X_hat"],
        T_val_ic_exact=s_ic["T_exact"],
        T_val_ic_hat_exact=s_ic["T_hat_exact"],
        val_ic_is_boundary=val_ic_is_boundary,
        X_val_grid=s_grid["X"],
        X_val_grid_hat=s_grid["X_hat"],
        T_val_grid_exact=s_grid["T_exact"],
        T_val_grid_hat_exact=s_grid["T_hat_exact"],
        val_mesh_xyz=val_mesh_xyz,
        val_playback_timestamps_s=SLIDER_TIMESTAMPS_S,
        T_val_mesh_exact=mesh_t_exact,
        X_val_probes=s_probes["X"],
        X_val_probes_hat=s_probes["X_hat"],
        T_val_probes_exact=s_probes["T_exact"],
        val_probe_ids=probe_ids,
        bbox_min=b_min,
        bbox_max=b_max,
        time_bounds=np.array(t_bounds, dtype=np.float64),
        seed=np.array([FROZEN_SEED], dtype=np.int64),
        k_true=np.array([DEFAULT_K_TRUE_W_MK], dtype=np.float64),
        rho=np.array([DEFAULT_RHO_KG_M3], dtype=np.float64),
        c_p=np.array([DEFAULT_CP_J_KGK], dtype=np.float64),
        alpha_true=np.array([DEFAULT_ALPHA_M2_S], dtype=np.float64),
        T_ref=np.array([DEFAULT_T_REF_K], dtype=np.float64),
        delta_T=np.array([DEFAULT_DELTA_T_K], dtype=np.float64),
    )

    npz_sha256 = sha256_file(out_npz)
    config_payload = {
        "schema_version": "1.0",
        "owner": "Samarth (samarth branch)",
        "day": "Week 4, Day 22",
        "frozen_seed": FROZEN_SEED,
        "locked_npz_path": str(out_npz.relative_to(REPO_ROOT)).replace("\\", "/"),
        "locked_npz_sha256": npz_sha256,
        "locked_npz_bytes": out_npz.stat().st_size,
        "benchmark_label": "analytical_heat_benchmark_not_cfd",
        "benchmark_label_notice": "Exact analytical solution to the 3D transient heat equation over the bounding box (not full Navier-Stokes CFD or experimental rig telemetry).",
        "domain_bounds": {
            "x_m": list(bounds["x"]),
            "y_m": list(bounds["y"]),
            "z_m": list(bounds["z"]),
            "t_s": list(t_bounds),
        },
        "physical_constants": {
            "material": "Inconel 718 @ 298 K",
            "k_true_w_mk": DEFAULT_K_TRUE_W_MK,
            "rho_kg_m3": DEFAULT_RHO_KG_M3,
            "c_p_j_kgk": DEFAULT_CP_J_KGK,
            "alpha_m2_s": DEFAULT_ALPHA_M2_S,
            "T_ref_k": DEFAULT_T_REF_K,
            "delta_T_k": DEFAULT_DELTA_T_K,
            "amplitude_k": DEFAULT_AMPLITUDE_K,
        },
        "splits": {
            "val_interior": {"count": int(len(X_val_int)), "role": "PDE residual & held-out interior accuracy"},
            "val_bc": {
                "count": int(len(X_val_bc)),
                "regions": {
                    "airfoil": int(np.sum(val_bc_mask == 0)),
                    "root": int(np.sum(val_bc_mask == 1)),
                    "tip": int(np.sum(val_bc_mask == 2)),
                },
                "role": "Boundary condition error (STL airfoil/root/tip)",
            },
            "val_ic": {
                "count": int(len(X_val_ic)),
                "interior": int(np.sum(~val_ic_is_boundary)),
                "boundary": int(np.sum(val_ic_is_boundary)),
                "role": "Initial condition t = 0.0 s error",
            },
            "val_grid_reference": {
                "count": int(len(X_val_grid)),
                "grid_shape": [11, 11, 11, 11],
                "timestamps_s": [float(t) for t in SLIDER_TIMESTAMPS_S],
                "role": "Full 4D analytical reference grid (MAE/RMSE/Rel L2)",
            },
            "val_playback_mesh": {
                "unique_stl_vertices": int(len(val_mesh_xyz)),
                "timestamps_s": [float(t) for t in SLIDER_TIMESTAMPS_S],
                "total_frame_evaluations": int(len(val_mesh_xyz) * len(SLIDER_TIMESTAMPS_S)),
                "frontend_batch_size_ref": 2500,
                "role": "3D viewer STL playback frame accuracy & single-batch latency",
            },
            "val_probe_timeseries": {
                "probes": {
                    "0_root_near_interior": [float(v) for v in root_probe],
                    "1_blade_interior_centroid": [float(v) for v in mid_probe],
                    "2_tip_near_interior": [float(v) for v in tip_probe],
                },
                "total_rows": int(len(X_val_probes)),
                "role": "Plotly TemperatureChart PINN vs. Reference line series",
            },
            "val_inverse_sensors": {
                "files": [
                    "data/sensors/sensors_clean.npz",
                    "data/sensors/sensors_noise_0p5k.npz",
                    "data/sensors/sensors_noise_1p0k.npz",
                    "data/sensors/sensors_noise_2p0k.npz",
                ],
                "points_per_variant": 264,
                "role": "Inverse conductivity k recovery & Sensor MSE",
            },
        },
        "disjointness_verification": disjoint_audit,
        "training_leakage_sources_checked": [
            "data/collocation/sample_collocation.npz (X_int, X_bc, X_ic)",
            "data/sensors/sensors_clean.npz (X_obs)",
            "data/synthetic/benchmark_3d_heat.npz (X)",
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    return config_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze deterministic Week 4 validation splits.")
    parser.add_argument("--mesh", type=Path, default=REPO_ROOT / "data/meshes/turbine_blade.stl")
    parser.add_argument("--collocation", type=Path, default=REPO_ROOT / "data/collocation/sample_collocation.npz")
    parser.add_argument("--sensors", type=Path, default=REPO_ROOT / "data/sensors/sensors_clean.npz")
    parser.add_argument("--synthetic", type=Path, default=REPO_ROOT / "data/synthetic/benchmark_3d_heat.npz")
    parser.add_argument("--out-npz", type=Path, default=REPO_ROOT / "data/benchmarks/frozen_validation_sets.npz")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "data/benchmarks/frozen_validation_split.json")
    args = parser.parse_args()

    payload = build_frozen_validation_sets(
        args.mesh, args.collocation, args.sensors, args.synthetic, args.out_npz, args.out_json
    )
    dj = payload["disjointness_verification"]
    print(f"Frozen NPZ : {payload['locked_npz_path']} ({payload['locked_npz_bytes'] / 1024:.1f} KB)")
    print(f"SHA-256    : {payload['locked_npz_sha256']}")
    print(
        f"Disjoint 3D: int={dj['val_interior_min_3d_dist_to_seen_m']:.6f} m, "
        f"bc={dj['val_bc_min_3d_dist_to_seen_m']:.6f} m, "
        f"ic={dj['val_ic_min_3d_dist_to_seen_m']:.6f} m"
    )
    print(
        f"Mesh verts : {payload['splits']['val_playback_mesh']['unique_stl_vertices']} unique "
        f"x {len(payload['splits']['val_playback_mesh']['timestamps_s'])} timestamps"
    )


if __name__ == "__main__":
    main()
