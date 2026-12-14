#!/usr/bin/env python3
"""
AeroTwin — Stratified Spatio-Temporal Collocation Point Generator
Day 10 Deliverable: Reproducible NumPy generator for interior (PDE),
area-weighted boundary (BC), and t=0 initial-condition (IC) point sets.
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

from data.scripts.generate_synthetic_benchmark import normalize_to_symmetric  # noqa: E402
from data.scripts.inspect_mesh import read_binary_stl  # noqa: E402

BC_REGION_TAGS: dict[str, int] = {"airfoil": 0, "root": 1, "tip": 2}


def latin_hypercube_1d(n: int, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
    """Generate stratified 1D Latin Hypercube samples in [low, high]."""
    if n <= 0:
        return np.empty((0,), dtype=np.float64)
    strata = (np.arange(n, dtype=np.float64) + rng.uniform(0.0, 1.0, size=n)) / float(n)
    rng.shuffle(strata)
    return low + strata * (high - low)


def latin_hypercube_box(
    n: int,
    low: np.ndarray,
    high: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate stratified D-dimensional Latin Hypercube samples in [low, high]."""
    dims = len(low)
    pts = np.empty((n, dims), dtype=np.float64)
    for d in range(dims):
        pts[:, d] = latin_hypercube_1d(n, float(low[d]), float(high[d]), rng)
    return pts


def _ray_triangle_intersect_counts(
    origins: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    """Count forward Moller-Trumbore ray-triangle intersections per origin."""
    n_pts = origins.shape[0]
    counts = np.zeros(n_pts, dtype=np.int32)
    eps = 1e-12

    # Precompute h = d x e2 and det = e1 . h (depends only on direction and triangles)
    h = np.cross(direction[None, :], e2)  # (F, 3)
    det = np.einsum("ij,ij->i", e1, h)  # (F,)
    valid_tri = np.abs(det) > eps
    v0_v = v0[valid_tri]
    e1_v = e1[valid_tri]
    e2_v = e2[valid_tri]
    h_v = h[valid_tri]
    inv_det = 1.0 / det[valid_tri]  # (Fv,)

    for start in range(0, n_pts, chunk_size):
        orig = origins[start : start + chunk_size]  # (C, 3)
        # s = orig[:, None, :] - v0_v[None, :, :] -> (C, Fv, 3)
        s = orig[:, None, :] - v0_v[None, :, :]
        u = np.einsum("cfj,fj->cf", s, h_v) * inv_det[None, :]
        mask = (u >= 0.0) & (u <= 1.0)

        q = np.cross(s, e1_v[None, :, :])
        v = np.einsum("cfj,j->cf", q, direction) * inv_det[None, :]
        mask &= (v >= 0.0) & (u + v <= 1.0)

        t_hit = np.einsum("cfj,fj->cf", q, e2_v) * inv_det[None, :]
        mask &= t_hit > 1e-7
        counts[start : start + chunk_size] = np.sum(mask, axis=1)

    return counts


def points_inside_closed_mesh(
    points: np.ndarray,
    tris: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of points strictly inside a closed triangle mesh via 3-ray parity."""
    v0 = tris[:, 0, :].astype(np.float64)
    e1 = tris[:, 1, :].astype(np.float64) - v0
    e2 = tris[:, 2, :].astype(np.float64) - v0

    # Slightly tilted ray directions avoid grazing triangle edges, vertices, and coplanar caps
    raw_dirs = np.array(
        [
            [1.0, 1.37e-5, 1.91e-5],
            [1.73e-5, 1.0, -1.49e-5],
            [-1.0, 1.13e-5, -1.67e-5],
        ],
        dtype=np.float64,
    )
    dirs = raw_dirs / np.linalg.norm(raw_dirs, axis=1, keepdims=True)

    votes = np.zeros(points.shape[0], dtype=np.int32)
    for d in dirs:
        counts = _ray_triangle_intersect_counts(points, d, v0, e1, e2)
        votes += (counts % 2 == 1).astype(np.int32)

    return votes >= 2


def prepare_mesh_regions(
    mesh_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load binary STL, remove degenerate cap triangles, and tag boundary regions."""
    _, raw_tris = read_binary_stl(mesh_path)
    tris_f64 = raw_tris.astype(np.float64)

    v0 = tris_f64[:, 0]
    v1 = tris_f64[:, 1]
    v2 = tris_f64[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms

    valid = areas > 1e-12
    tris = tris_f64[valid]
    areas = areas[valid]
    unit_normals = cross[valid] / norms[valid, None]

    pts_all = tris.reshape(-1, 3)
    bbox_min = pts_all.min(axis=0)
    bbox_max = pts_all.max(axis=0)

    eps_z = 1e-6
    z_min, z_max = float(bbox_min[2]), float(bbox_max[2])
    is_root = np.all(np.abs(tris[:, :, 2] - z_min) <= eps_z, axis=1)
    is_tip = np.all(np.abs(tris[:, :, 2] - z_max) <= eps_z, axis=1)
    is_airfoil = ~(is_root | is_tip)

    regions = {
        "airfoil": np.where(is_airfoil)[0],
        "root": np.where(is_root)[0],
        "tip": np.where(is_tip)[0],
    }
    return tris, areas, unit_normals, valid, regions, bbox_min, bbox_max


def sample_interior_spatial(
    n_target: int,
    tris: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_target points strictly inside the closed mesh using LHS + parity filtering."""
    if n_target <= 0:
        return np.empty((0, 3), dtype=np.float64)

    collected: list[np.ndarray] = []
    total = 0
    oversample = 6.0

    # Shrink candidate box slightly to avoid exact boundary points
    margin = 1e-7 * (bbox_max - bbox_min)
    low = bbox_min + margin
    high = bbox_max - margin

    max_rounds = 12
    for _ in range(max_rounds):
        remaining = n_target - total
        batch_n = max(int(np.ceil(remaining * oversample)), 512)
        candidates = latin_hypercube_box(batch_n, low, high, rng)
        inside_mask = points_inside_closed_mesh(candidates, tris)
        accepted = candidates[inside_mask]
        if len(accepted) > 0:
            collected.append(accepted)
            total += len(accepted)
        if total >= n_target:
            break

    if total < n_target:
        raise RuntimeError(f"Only found {total} interior points out of requested {n_target}.")

    pts = np.vstack(collected)[:n_target]
    rng.shuffle(pts)
    return pts


def sample_boundary_spatial(
    n_target: int,
    tris: np.ndarray,
    areas: np.ndarray,
    unit_normals: np.ndarray,
    regions: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample area-weighted surface points with region tags and outward unit normals."""
    if n_target <= 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
        )

    # Stratified allocation: 15% root, 15% tip, 70% airfoil (minimum floor for small faces)
    n_root = int(round(0.15 * n_target))
    n_tip = int(round(0.15 * n_target))
    n_airfoil = n_target - n_root - n_tip
    counts = {"airfoil": n_airfoil, "root": n_root, "tip": n_tip}

    pts_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    norm_list: list[np.ndarray] = []

    for region_name, count in counts.items():
        if count <= 0:
            continue
        tri_idx_pool = regions[region_name]
        probs = areas[tri_idx_pool]
        probs = probs / probs.sum()
        chosen_tri_idx = rng.choice(tri_idx_pool, size=count, replace=True, p=probs)

        r1 = rng.uniform(0.0, 1.0, size=count)
        r2 = rng.uniform(0.0, 1.0, size=count)
        s1 = np.sqrt(r1)
        w0 = 1.0 - s1
        w1 = s1 * (1.0 - r2)
        w2 = s1 * r2

        sel_tris = tris[chosen_tri_idx]
        sampled_pts = (
            w0[:, None] * sel_tris[:, 0, :]
            + w1[:, None] * sel_tris[:, 1, :]
            + w2[:, None] * sel_tris[:, 2, :]
        )
        pts_list.append(sampled_pts)
        mask_list.append(np.full(count, BC_REGION_TAGS[region_name], dtype=np.int64))
        norm_list.append(unit_normals[chosen_tri_idx])

    pts = np.vstack(pts_list)
    bc_mask = np.concatenate(mask_list)
    bc_normals = np.vstack(norm_list)

    perm = rng.permutation(len(pts))
    return pts[perm], bc_mask[perm], bc_normals[perm]


def normalize_space_time(
    coords: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    t_bounds: tuple[float, float],
) -> np.ndarray:
    """Normalize physical (x, y, z, t) into symmetric [-1, 1]^4 float32."""
    norm = np.empty_like(coords, dtype=np.float64)
    for d in range(3):
        norm[:, d] = normalize_to_symmetric(coords[:, d], float(bbox_min[d]), float(bbox_max[d]))
    norm[:, 3] = normalize_to_symmetric(coords[:, 3], float(t_bounds[0]), float(t_bounds[1]))
    return np.clip(norm, -1.0, 1.0).astype(np.float32)


def summarize_array(arr: np.ndarray, t_bounds: tuple[float, float]) -> dict[str, Any]:
    """Compute coordinate min/max and 5-bin timestamp histogram summary."""
    t_col = arr[:, 3]
    edges = np.linspace(t_bounds[0], t_bounds[1], 6)
    hist, _ = np.histogram(t_col, bins=edges)
    return {
        "count": int(arr.shape[0]),
        "min": [round(float(v), 6) for v in arr.min(axis=0)],
        "max": [round(float(v), 6) for v in arr.max(axis=0)],
        "time_quantiles_s": {
            "min": round(float(np.min(t_col)), 6),
            "q25": round(float(np.quantile(t_col, 0.25)), 6),
            "median": round(float(np.median(t_col)), 6),
            "q75": round(float(np.quantile(t_col, 0.75)), 6),
            "max": round(float(np.max(t_col)), 6),
        },
        "time_histogram_bins_2s": [int(c) for c in hist],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stratified interior, BC, and IC collocation points for AeroTwin."
    )
    parser.add_argument("--mesh", type=Path, default=REPO_ROOT / "data" / "meshes" / "turbine_blade.stl")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "collocation")
    parser.add_argument("--filename", type=str, default="sample_collocation.npz")
    parser.add_argument("--n-interior", type=int, default=8000, help="Interior PDE collocation count (N_f).")
    parser.add_argument("--n-boundary", type=int, default=2400, help="Boundary BC collocation count (N_b).")
    parser.add_argument("--n-initial", type=int, default=1600, help="Initial condition IC count at t=t_min (N_0).")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible NumPy RNG seed.")
    parser.add_argument("--t-min", type=float, default=0.0, help="Start time [s].")
    parser.add_argument("--t-max", type=float, default=10.0, help="End time [s].")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.mesh.exists():
        raise FileNotFoundError(f"Mesh not found: {args.mesh}")
    if args.t_max <= args.t_min:
        raise ValueError("t_max must be strictly greater than t_min.")

    rng = np.random.default_rng(args.seed)
    t_bounds = (float(args.t_min), float(args.t_max))

    tris, areas, unit_normals, valid_mask, regions, bbox_min, bbox_max = prepare_mesh_regions(args.mesh)

    # Split IC into 80% interior + 20% boundary
    n_ic_boundary = int(round(0.20 * args.n_initial))
    n_ic_interior = args.n_initial - n_ic_boundary

    # Sample all required strictly-interior points in one stratified pass, then split into PDE & IC sets
    all_int_xyz = sample_interior_spatial(
        args.n_interior + n_ic_interior,
        tris,
        bbox_min,
        bbox_max,
        rng,
    )
    int_xyz = all_int_xyz[: args.n_interior]
    ic_int_xyz = all_int_xyz[args.n_interior :]

    # Interior timestamps strictly in (t_min, t_max]
    t_int = latin_hypercube_1d(args.n_interior, args.t_min + 1e-4, args.t_max, rng)
    X_int = np.column_stack([int_xyz, t_int]).astype(np.float32)

    # Boundary points + region tags + normals + stratified timestamps in [t_min, t_max]
    bc_xyz, bc_mask, bc_normals = sample_boundary_spatial(
        args.n_boundary, tris, areas, unit_normals, regions, rng
    )
    t_bc = latin_hypercube_1d(args.n_boundary, args.t_min, args.t_max, rng)
    X_bc = np.column_stack([bc_xyz, t_bc]).astype(np.float32)

    # IC boundary subset at t = t_min
    ic_bc_xyz, _, _ = sample_boundary_spatial(
        n_ic_boundary, tris, areas, unit_normals, regions, rng
    )
    ic_xyz = np.vstack([ic_int_xyz, ic_bc_xyz])
    ic_is_boundary = np.concatenate(
        [
            np.zeros(n_ic_interior, dtype=bool),
            np.ones(n_ic_boundary, dtype=bool),
        ]
    )
    ic_perm = rng.permutation(args.n_initial)
    ic_xyz = ic_xyz[ic_perm]
    ic_is_boundary = ic_is_boundary[ic_perm]
    t_ic = np.full(args.n_initial, args.t_min, dtype=np.float64)
    X_ic = np.column_stack([ic_xyz, t_ic]).astype(np.float32)

    # Normalize all sets to [-1, 1]^4
    X_int_hat = normalize_space_time(X_int, bbox_min, bbox_max, t_bounds)
    X_bc_hat = normalize_space_time(X_bc, bbox_min, bbox_max, t_bounds)
    X_ic_hat = normalize_space_time(X_ic, bbox_min, bbox_max, t_bounds)
    X_ic_hat[:, 3] = -1.0  # Exact t_hat = -1.0 for t = t_min

    mesh_sha256 = hashlib.sha256(args.mesh.read_bytes()).hexdigest().upper()
    bc_region_counts = {
        name: int(np.sum(bc_mask == tag)) for name, tag in BC_REGION_TAGS.items()
    }

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "mesh_asset": "data/meshes/turbine_blade.stl",
        "mesh_sha256": mesh_sha256,
        "valid_triangles_used": int(tris.shape[0]),
        "degenerate_triangles_excluded": int(np.sum(~valid_mask)),
        "seed": int(args.seed),
        "time_bounds_s": [float(args.t_min), float(args.t_max)],
        "bbox_min_m": [round(float(v), 6) for v in bbox_min],
        "bbox_max_m": [round(float(v), 6) for v in bbox_max],
        "bc_mask_legend": {str(v): k for k, v in BC_REGION_TAGS.items()},
        "bc_region_counts": bc_region_counts,
        "ic_composition": {
            "interior": int(n_ic_interior),
            "boundary": int(n_ic_boundary),
        },
        "summary": {
            "X_int": summarize_array(X_int, t_bounds),
            "X_bc": summarize_array(X_bc, t_bounds),
            "X_ic": summarize_array(X_ic, t_bounds),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / args.filename
    meta_path = args.output_dir / f"{npz_path.stem}_meta.json"

    np.savez_compressed(
        npz_path,
        X_int=X_int,
        X_int_hat=X_int_hat,
        X_bc=X_bc,
        X_bc_hat=X_bc_hat,
        bc_mask=bc_mask.astype(np.int64),
        bc_normals=bc_normals.astype(np.float32),
        X_ic=X_ic,
        X_ic_hat=X_ic_hat,
        ic_is_boundary=ic_is_boundary,
        bbox_min=bbox_min.astype(np.float64),
        bbox_max=bbox_max.astype(np.float64),
        time_bounds=np.array([args.t_min, args.t_max], dtype=np.float64),
        seed=np.array([args.seed], dtype=np.int64),
        metadata_json=np.array(json.dumps(metadata)),
    )
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Saved collocation NPZ: {npz_path} ({npz_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved metadata JSON:   {meta_path}")
    print(f"Counts -> X_int: {X_int.shape}, X_bc: {X_bc.shape} {bc_region_counts}, X_ic: {X_ic.shape}")


if __name__ == "__main__":
    main()
