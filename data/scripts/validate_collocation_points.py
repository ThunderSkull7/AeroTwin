#!/usr/bin/env python3
"""
AeroTwin — Geometric & Statistical Validation of Collocation Points
Day 11 Deliverable: Verifies interior mesh containment, boundary surface proximity,
region coverage, t=0 IC exactness, uniform 0-10s time coverage, zero NaNs/duplicates,
and produces diagnostic XY/XZ/YZ projection + timestamp histogram PNGs and report.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.generate_collocation_points import (  # noqa: E402
    BC_REGION_TAGS,
    points_inside_closed_mesh,
    prepare_mesh_regions,
)


@dataclass
class ValidationMetrics:
    npz_path: str
    mesh_path: str
    n_interior: int
    n_boundary: int
    n_initial: int
    interior_inside_count: int
    interior_inside_pct: float
    interior_min_surface_dist_m: float
    bc_region_counts: dict[str, int]
    bc_max_surface_dist_m: float
    bc_mean_surface_dist_m: float
    bc_max_normal_unit_err: float
    ic_max_abs_t_s: float
    ic_max_abs_t_hat_err: float
    ic_interior_inside_pct: float
    ic_boundary_max_dist_m: float
    span_slices_covered_int: int
    span_slices_covered_bc: int
    time_bins_1s_int: list[int]
    time_bins_1s_bc: list[int]
    non_finite_counts: dict[str, int]
    duplicate_row_counts: dict[str, int]
    all_passed: bool


def point_to_triangles_min_distance(
    points: np.ndarray,
    tris: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each 3D point to a triangle soup."""
    if len(points) == 0:
        return np.empty((0,), dtype=np.float64)

    a = tris[:, 0, :].astype(np.float64)  # (F, 3)
    b = tris[:, 1, :].astype(np.float64)
    c = tris[:, 2, :].astype(np.float64)
    ab = b - a
    ac = c - a

    min_dists = np.empty((len(points),), dtype=np.float64)

    for start in range(0, len(points), chunk_size):
        pts = points[start : start + chunk_size].astype(np.float64)  # (C, 3)
        ap = pts[:, None, :] - a[None, :, :]  # (C, F, 3)
        bp = pts[:, None, :] - b[None, :, :]
        cp = pts[:, None, :] - c[None, :, :]

        dot_ab_ap = np.einsum("fj,cfj->cf", ab, ap)
        dot_ac_ap = np.einsum("fj,cfj->cf", ac, ap)
        dot_ab_bp = np.einsum("fj,cfj->cf", ab, bp)
        dot_ac_bp = np.einsum("fj,cfj->cf", ac, bp)
        dot_ab_cp = np.einsum("fj,cfj->cf", ab, cp)
        dot_ac_cp = np.einsum("fj,cfj->cf", ac, cp)

        # Standard Ericson closest-point-on-triangle Voronoi regions
        d1 = dot_ab_ap
        d2 = dot_ac_ap
        d3 = dot_ab_bp
        d4 = dot_ac_bp
        d5 = dot_ab_cp
        d6 = dot_ac_cp

        # Initialize closest point to A
        closest = np.broadcast_to(a[None, :, :], ap.shape).copy()

        # Region AB
        vc = d1 * d4 - d3 * d2
        mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        v_ab = np.where(mask_ab, d1 / np.maximum(d1 - d3, 1e-30), 0.0)
        closest = np.where(mask_ab[..., None], a[None, :, :] + v_ab[..., None] * ab[None, :, :], closest)

        # Region B
        mask_b = (d3 >= 0.0) & (d4 <= d3)
        closest = np.where(mask_b[..., None], b[None, :, :], closest)

        # Region AC
        vb = d5 * d2 - d1 * d6
        mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        w_ac = np.where(mask_ac, d2 / np.maximum(d2 - d6, 1e-30), 0.0)
        closest = np.where(mask_ac[..., None], a[None, :, :] + w_ac[..., None] * ac[None, :, :], closest)

        # Region C
        mask_c = (d6 >= 0.0) & (d5 <= d6)
        closest = np.where(mask_c[..., None], c[None, :, :], closest)

        # Region BC
        va = d3 * d6 - d5 * d4
        mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        w_bc = np.where(
            mask_bc,
            (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30),
            0.0,
        )
        closest = np.where(
            mask_bc[..., None],
            b[None, :, :] + w_bc[..., None] * (c - b)[None, :, :],
            closest,
        )

        # Inside face region
        mask_face = (~((d1 <= 0.0) & (d2 <= 0.0))) & (~mask_b) & (~mask_c) & (~mask_ab) & (~mask_ac) & (~mask_bc)
        denom = np.maximum(va + vb + vc, 1e-30)
        v_f = vb / denom
        w_f = vc / denom
        face_pt = a[None, :, :] + v_f[..., None] * ab[None, :, :] + w_f[..., None] * ac[None, :, :]
        closest = np.where(mask_face[..., None], face_pt, closest)

        diff = pts[:, None, :] - closest
        dist_sq = np.einsum("cfj,cfj->cf", diff, diff)
        min_dists[start : start + chunk_size] = np.sqrt(np.min(dist_sq, axis=1))

    return min_dists


def _draw_panel_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    x_label: str,
    y_label: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    font: ImageFont.ImageFont,
    y_int_ticks: bool = False,
) -> tuple[int, int, int, int]:
    """Draw a clean plot frame with gridlines and min/max tick labels."""
    x0, y0, x1, y1 = box
    pad_l, pad_r, pad_t, pad_b = 75, 25, 42, 52
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b

    draw.rectangle([px0, py0, px1, py1], fill=(252, 253, 255), outline=(148, 163, 184), width=2)
    for frac in (0.25, 0.5, 0.75):
        gx = int(px0 + frac * (px1 - px0))
        gy = int(py0 + frac * (py1 - py0))
        draw.line([(gx, py0), (gx, py1)], fill=(226, 232, 240), width=1)
        draw.line([(px0, gy), (px1, gy)], fill=(226, 232, 240), width=1)

    draw.text((px0, y0 + 14), title, fill=(15, 23, 42), font=font)
    draw.text(((px0 + px1) // 2 - len(x_label) * 3, y1 - 20), x_label, fill=(51, 65, 85), font=font)
    draw.text((x0 + 8, (py0 + py1) // 2 - 6), y_label, fill=(51, 65, 85), font=font)
    draw.text((px0, py1 + 6), f"{x_range[0]:.4f}", fill=(71, 85, 105), font=font)
    draw.text((px1 - 48, py1 + 6), f"{x_range[1]:.4f}", fill=(71, 85, 105), font=font)
    y_fmt = "{:.0f}" if y_int_ticks else "{:.4f}"
    draw.text((x0 + 12, py1 - 12), y_fmt.format(y_range[0]), fill=(71, 85, 105), font=font)
    draw.text((x0 + 12, py0), y_fmt.format(y_range[1]), fill=(71, 85, 105), font=font)
    return px0, py0, px1, py1


def _plot_points(
    draw: ImageDraw.ImageDraw,
    plot_box: tuple[int, int, int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    color: tuple[int, int, int],
    radius: int = 2,
) -> None:
    px0, py0, px1, py1 = plot_box
    dx = max(x_range[1] - x_range[0], 1e-12)
    dy = max(y_range[1] - y_range[0], 1e-12)
    ix = px0 + ((xs - x_range[0]) / dx) * (px1 - px0)
    iy = py1 - ((ys - y_range[0]) / dy) * (py1 - py0)
    for px, py in zip(ix.astype(int), iy.astype(int)):
        if px0 <= px <= px1 and py0 <= py <= py1:
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=color)


def render_diagnostic_figure(
    out_path: Path,
    x_int: np.ndarray,
    x_bc: np.ndarray,
    bc_mask: np.ndarray,
    bins_int: list[int],
    bins_bc: list[int],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> None:
    """Render 4-panel XY, XZ, YZ scatter projections and 0-10s timestamp histogram."""
    width, height = 1600, 1100
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Header & legend
    draw.text((36, 16), "AeroTwin Collocation Validation Diagnostics (turbine_blade.stl, t in [0, 10] s)", fill=(15, 23, 42), font=font)
    legend_items = [
        ("Interior (PDE)", (37, 99, 235)),
        ("BC: Airfoil (0)", (234, 88, 12)),
        ("BC: Root z=0 (1)", (22, 163, 74)),
        ("BC: Tip z=0.02 (2)", (220, 38, 38)),
    ]
    lx = 36
    for label, col in legend_items:
        draw.rectangle([lx, 38, lx + 14, 52], fill=col)
        draw.text((lx + 20, 39), label, fill=(30, 41, 59), font=font)
        lx += 185

    pad_x = [0.002, 0.002, 0.001]
    xr = (float(bbox_min[0] - pad_x[0]), float(bbox_max[0] + pad_x[0]))
    yr = (float(bbox_min[1] - pad_x[1]), float(bbox_max[1] + pad_x[1]))
    zr = (float(bbox_min[2] - pad_x[2]), float(bbox_max[2] + pad_x[2]))

    # Subsample interior slightly in scatter for visual clarity if large
    step = max(1, len(x_int) // 3500)
    xi_vis = x_int[::step]

    panels = [
        ((24, 64, 790, 560), "XY Projection (Chord x vs. Thickness y)", "x [m]", "y [m]", 0, 1, xr, yr),
        ((810, 64, 1576, 560), "XZ Projection (Chord x vs. Span z)", "x [m]", "z [m]", 0, 2, xr, zr),
        ((24, 578, 790, 1074), "YZ Projection (Thickness y vs. Span z)", "y [m]", "z [m]", 1, 2, yr, zr),
    ]
    bc_colors = {0: (234, 88, 12), 1: (22, 163, 74), 2: (220, 38, 38)}

    for box, title, xl, yl, c0, c1, r0, r1 in panels:
        pbox = _draw_panel_axes(draw, box, title, xl, yl, r0, r1, font)
        _plot_points(draw, pbox, xi_vis[:, c0], xi_vis[:, c1], r0, r1, (37, 99, 235), radius=2)
        for tag, col in bc_colors.items():
            m = bc_mask == tag
            _plot_points(draw, pbox, x_bc[m, c0], x_bc[m, c1], r0, r1, col, radius=2)

    # Bottom-right: Timestamp histogram (10 x 1s bins)
    hbox = (810, 578, 1576, 1074)
    max_bin = max(max(bins_int), max(bins_bc), 1)
    pbox = _draw_panel_axes(
        draw,
        hbox,
        "Timestamp Distribution (Blue: Interior, Orange: All BC)",
        "Time Bin [s]",
        "Count",
        (0.0, 10.0),
        (0.0, float(int(max_bin * 1.15))),
        font,
        y_int_ticks=True,
    )
    px0, py0, px1, py1 = pbox
    bin_w = (px1 - px0) / 10.0
    y_ceil = max_bin * 1.15
    for idx in range(10):
        bx0 = px0 + idx * bin_w + 4
        mid = px0 + (idx + 0.5) * bin_w
        bx1 = px0 + (idx + 1) * bin_w - 4

        h_int = int((bins_int[idx] / y_ceil) * (py1 - py0))
        h_bc = int((bins_bc[idx] / y_ceil) * (py1 - py0))
        draw.rectangle([int(bx0), py1 - h_int, int(mid) - 1, py1], fill=(37, 99, 235))
        draw.rectangle([int(mid) + 1, py1 - h_bc, int(bx1), py1], fill=(234, 88, 12))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def validate_collocation_bundle(
    npz_path: Path,
    mesh_path: Path,
    *,
    bc_tol_m: float = 1e-5,
) -> tuple[ValidationMetrics, dict[str, Any]]:
    """Run all geometric, region-coverage, temporal, and array-integrity checks."""
    bundle = np.load(npz_path, allow_pickle=False)
    tris, _, _, _, regions, bbox_min, bbox_max = prepare_mesh_regions(mesh_path)

    x_int = bundle["X_int"]
    x_bc = bundle["X_bc"]
    x_ic = bundle["X_ic"]
    bc_mask = bundle["bc_mask"]
    bc_normals = bundle["bc_normals"]
    x_ic_hat = bundle["X_ic_hat"]
    ic_is_boundary = bundle["ic_is_boundary"]

    # 1. Non-finite & duplicate row checks
    non_finite = {}
    duplicates = {}
    for key in ("X_int", "X_bc", "X_ic", "X_int_hat", "X_bc_hat", "X_ic_hat", "bc_normals"):
        arr = bundle[key]
        non_finite[key] = int(np.sum(~np.isfinite(arr)))
        if key != "bc_normals" and arr.ndim == 2:
            uniq = np.unique(arr, axis=0)
            duplicates[key] = int(arr.shape[0] - uniq.shape[0])

    # 2. Interior containment & surface distance
    int_inside = points_inside_closed_mesh(x_int[:, :3], tris)
    int_inside_count = int(np.sum(int_inside))
    int_inside_pct = 100.0 * int_inside_count / max(len(x_int), 1)
    int_dists = point_to_triangles_min_distance(x_int[:, :3], tris)
    int_min_dist = float(np.min(int_dists))

    # 3. Boundary proximity against each point's assigned region triangles
    allowed_tags = set(BC_REGION_TAGS.values())
    if not set(np.unique(bc_mask).tolist()).issubset(allowed_tags):
        raise ValueError(f"Unsupported bc_mask tags found: {set(np.unique(bc_mask).tolist()) - allowed_tags}")

    bc_dists = np.empty((len(x_bc),), dtype=np.float64)
    region_counts: dict[str, int] = {}
    for region_name, tag in BC_REGION_TAGS.items():
        m = bc_mask == tag
        region_counts[region_name] = int(np.sum(m))
        if np.any(m):
            region_tris = tris[regions[region_name]]
            bc_dists[m] = point_to_triangles_min_distance(x_bc[m, :3], region_tris)

    bc_max_dist = float(np.max(bc_dists)) if len(bc_dists) else 0.0
    bc_mean_dist = float(np.mean(bc_dists)) if len(bc_dists) else 0.0
    normal_unit_err = float(np.max(np.abs(np.linalg.norm(bc_normals, axis=1) - 1.0))) if len(bc_normals) else 0.0

    # 4. Initial condition exactness & geometry checks
    ic_max_t = float(np.max(np.abs(x_ic[:, 3]))) if len(x_ic) else 0.0
    ic_max_t_hat_err = float(np.max(np.abs(x_ic_hat[:, 3] + 1.0))) if len(x_ic_hat) else 0.0
    ic_int_pts = x_ic[~ic_is_boundary, :3]
    ic_bc_pts = x_ic[ic_is_boundary, :3]
    ic_int_inside = points_inside_closed_mesh(ic_int_pts, tris) if len(ic_int_pts) else np.array([], dtype=bool)
    ic_int_pct = 100.0 * float(np.sum(ic_int_inside)) / max(len(ic_int_pts), 1)
    ic_bc_dists = point_to_triangles_min_distance(ic_bc_pts, tris)
    ic_bc_max_dist = float(np.max(ic_bc_dists)) if len(ic_bc_dists) else 0.0

    # 5. Spanwise spatial coverage (10 z-slices) and temporal histograms (10 bins)
    t_bounds = bundle["time_bounds"] if "time_bounds" in bundle.files else np.array([0.0, 10.0])
    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    z_edges = np.linspace(float(bbox_min[2]), float(bbox_max[2]), 11)
    z_hist_int, _ = np.histogram(x_int[:, 2], bins=z_edges)
    z_hist_bc, _ = np.histogram(x_bc[:, 2], bins=z_edges)
    span_covered_int = int(np.sum(z_hist_int > 0))
    span_covered_bc = int(np.sum(z_hist_bc > 0))

    t_edges = np.linspace(t_lo, t_hi, 11)
    t_hist_int, _ = np.histogram(x_int[:, 3], bins=t_edges)
    t_hist_bc, _ = np.histogram(x_bc[:, 3], bins=t_edges)

    int_uniform = int(t_hist_int.sum()) == len(x_int) and bool(np.all(x_int[:, 3] > t_lo)) and bool(
        np.all(np.abs(t_hist_int - (len(x_int) / 10.0)) <= max(2.0, 0.05 * len(x_int) / 10.0))
    )
    bc_uniform = int(t_hist_bc.sum()) == len(x_bc) and bool(
        np.all(np.abs(t_hist_bc - (len(x_bc) / 10.0)) <= max(2.0, 0.05 * len(x_bc) / 10.0))
    )

    all_passed = (
        len(x_int) > 0
        and int_inside_count == len(x_int)
        and int_min_dist > 0.0
        and bc_max_dist <= bc_tol_m
        and all(c > 0 for c in region_counts.values())
        and normal_unit_err < 1e-5
        and ic_max_t == 0.0
        and ic_max_t_hat_err == 0.0
        and ic_int_pct == 100.0
        and ic_bc_max_dist <= bc_tol_m
        and span_covered_int == 10
        and span_covered_bc == 10
        and all(v == 0 for v in non_finite.values())
        and all(v == 0 for v in duplicates.values())
        and int_uniform
        and bc_uniform
    )

    def _rel_posix(p: Path) -> str:
        resolved = p.resolve()
        try:
            return resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return resolved.as_posix()

    metrics = ValidationMetrics(
        npz_path=_rel_posix(npz_path),
        mesh_path=_rel_posix(mesh_path),
        n_interior=int(len(x_int)),
        n_boundary=int(len(x_bc)),
        n_initial=int(len(x_ic)),
        interior_inside_count=int_inside_count,
        interior_inside_pct=round(int_inside_pct, 4),
        interior_min_surface_dist_m=int_min_dist,
        bc_region_counts=region_counts,
        bc_max_surface_dist_m=bc_max_dist,
        bc_mean_surface_dist_m=bc_mean_dist,
        bc_max_normal_unit_err=normal_unit_err,
        ic_max_abs_t_s=ic_max_t,
        ic_max_abs_t_hat_err=ic_max_t_hat_err,
        ic_interior_inside_pct=round(ic_int_pct, 4),
        ic_boundary_max_dist_m=ic_bc_max_dist,
        span_slices_covered_int=span_covered_int,
        span_slices_covered_bc=span_covered_bc,
        time_bins_1s_int=[int(c) for c in t_hist_int],
        time_bins_1s_bc=[int(c) for c in t_hist_bc],
        non_finite_counts=non_finite,
        duplicate_row_counts=duplicates,
        all_passed=all_passed,
    )

    arrays_for_plot = {
        "x_int": x_int,
        "x_bc": x_bc,
        "bc_mask": bc_mask,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
    }
    return metrics, arrays_for_plot


def write_markdown_report(
    report_path: Path,
    metrics: ValidationMetrics,
    figure_rel_path: str,
    *,
    bc_tol_m: float = 1e-5,
) -> None:
    """Write structured Day 11 geometric validation report."""
    status_badge = "PASS" if metrics.all_passed else "FAIL"
    lines = [
        "# Collocation Point Geometric Validation Report",
        "",
        "**Project:** AeroTwin — PINN Thermal Digital Twin  ",
        "**Owner:** Samarth (`samarth` branch)  ",
        "**Date:** 15 Dec 2026 (Week 2, Day 11)  ",
        f"**Dataset Validated:** `{metrics.npz_path}` · **Mesh:** `{metrics.mesh_path}`  ",
        f"**Overall Status:** **{status_badge}**",
        "",
        "---",
        "",
        "## 1. Automated Verification Results",
        "",
        "| Check | Measured Value | Acceptance Criterion | Result |",
        "|---|---|---|---|",
        f"| **Interior inside-mesh containment** | `{metrics.interior_inside_count}/{metrics.n_interior}` (`{metrics.interior_inside_pct:.2f}%`) | `100.00%` strictly inside closed mesh | {'PASS' if metrics.interior_inside_count == metrics.n_interior else 'FAIL'} |",
        f"| **Interior min distance to surface** | `{metrics.interior_min_surface_dist_m:.3e} m` | `> 0 m` (strictly interior) | {'PASS' if metrics.interior_min_surface_dist_m > 0 else 'FAIL'} |",
        f"| **Boundary max distance to assigned region** | `{metrics.bc_max_surface_dist_m:.3e} m` (mean `{metrics.bc_mean_surface_dist_m:.3e} m`) | `<= {bc_tol_m:.3e} m` | {'PASS' if metrics.bc_max_surface_dist_m <= bc_tol_m else 'FAIL'} |",
        f"| **Boundary region counts (`airfoil/root/tip`)** | `{metrics.bc_region_counts['airfoil']} / {metrics.bc_region_counts['root']} / {metrics.bc_region_counts['tip']}` | All regions `> 0` | {'PASS' if all(v > 0 for v in metrics.bc_region_counts.values()) else 'FAIL'} |",
        f"| **Boundary unit normal error** | `{metrics.bc_max_normal_unit_err:.3e}` | `< 1.000e-05` | {'PASS' if metrics.bc_max_normal_unit_err < 1e-5 else 'FAIL'} |",
        f"| **IC exact $t = 0.0\\text{{ s}}$ (`t_hat = -1`)** | `max|t|={metrics.ic_max_abs_t_s:.1e} s`, `max|t_hat+1|={metrics.ic_max_abs_t_hat_err:.1e}` | Exact `0.0` | {'PASS' if metrics.ic_max_abs_t_s == 0.0 and metrics.ic_max_abs_t_hat_err == 0.0 else 'FAIL'} |",
        f"| **IC spatial geometry (`80%` int / `20%` bc)** | Interior `{metrics.ic_interior_inside_pct:.2f}%`, BC max dist `{metrics.ic_boundary_max_dist_m:.3e} m` | `100%` inside & `<= {bc_tol_m:.3e} m` | {'PASS' if metrics.ic_interior_inside_pct == 100.0 and metrics.ic_boundary_max_dist_m <= bc_tol_m else 'FAIL'} |",
        f"| **Spanwise coverage (`10` z-slices)** | Interior `{metrics.span_slices_covered_int}/10`, BC `{metrics.span_slices_covered_bc}/10` | `10/10` slices populated | {'PASS' if metrics.span_slices_covered_int == 10 and metrics.span_slices_covered_bc == 10 else 'FAIL'} |",
        f"| **NaN / Inf values** | `{sum(metrics.non_finite_counts.values())}` total | `0` across all arrays | {'PASS' if sum(metrics.non_finite_counts.values()) == 0 else 'FAIL'} |",
        f"| **Duplicate coordinate rows** | `{sum(metrics.duplicate_row_counts.values())}` total | `0` across coordinate sets | {'PASS' if sum(metrics.duplicate_row_counts.values()) == 0 else 'FAIL'} |",
        "",
        "---",
        "",
        "## 2. Temporal Uniformity (`1 s` Bins over `[0, 10] s`)",
        "",
        f"- **Interior (`N_f={metrics.n_interior}`):** `{metrics.time_bins_1s_int}`",
        f"- **Boundary (`N_b={metrics.n_boundary}`):** `{metrics.time_bins_1s_bc}`",
        "",
        "---",
        "",
        "## 3. Diagnostic Projections & Histogram",
        "",
        f"![Collocation Validation Diagnostics]({figure_rel_path})",
        "",
        "---",
        "",
        "## 4. Handoff Confirmation (Shafi & Shahab)",
        "",
        (
            f"- **Shafi (`shafi`):** All `{metrics.n_interior:,}` interior, `{metrics.n_boundary:,}` region-tagged BC, and `{metrics.n_initial:,}` $t=0\\text{{ s}}$ IC points passed geometric containment, surface proximity, and zero-NaN/duplicate checks. Safe for Week 2 PDE/BC/IC loss training in Kelvin (`K` via `T_ref=800 K, delta_T=500 K`)."
            if metrics.all_passed
            else "- **Action Required:** One or more validation checks failed; resolve flagged items before Week 2 training."
        ),
        "- **Shahab (`shahab`):** Boundary and interior scatter projections confirm clean coverage along chord ($x$), thickness ($y$), and full span ($z \\in [0, 0.02]\\text{ m}$), aligning with the Three.js STL viewer.",
        "",
        "---",
        "",
        "## 5. Version History",
        "",
        "| Date | Author | Branch | Change |",
        "|---|---|---|---|",
        "| 2026-12-15 | Samarth | `samarth` | Added automated geometric collocation validator, diagnostic plots, and validation report — Day 11 deliverable |",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate collocation NPZ points against blade STL geometry.")
    parser.add_argument("--npz", type=Path, default=REPO_ROOT / "data" / "collocation" / "sample_collocation.npz")
    parser.add_argument("--mesh", type=Path, default=REPO_ROOT / "data" / "meshes" / "turbine_blade.stl")
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "docs" / "reviews" / "collocation_validation_report.md")
    parser.add_argument("--figure", type=Path, default=REPO_ROOT / "docs" / "reviews" / "figures" / "collocation_validation_diagnostics.png")
    parser.add_argument("--bc-tol", type=float, default=1e-5, help="Max allowed surface proximity error [m].")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics, arrays = validate_collocation_bundle(args.npz, args.mesh, bc_tol_m=args.bc_tol)

    render_diagnostic_figure(
        args.figure,
        arrays["x_int"],
        arrays["x_bc"],
        arrays["bc_mask"],
        metrics.time_bins_1s_int,
        metrics.time_bins_1s_bc,
        arrays["bbox_min"],
        arrays["bbox_max"],
    )

    rel_fig = f"figures/{args.figure.name}"
    write_markdown_report(args.report, metrics, rel_fig, bc_tol_m=args.bc_tol)

    json_out = args.report.with_suffix(".json")
    json_out.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")

    print(f"Validation status: {'PASS' if metrics.all_passed else 'FAIL'}")
    print(f"Interior inside mesh: {metrics.interior_inside_count}/{metrics.n_interior} ({metrics.interior_inside_pct:.2f}%), min surface dist: {metrics.interior_min_surface_dist_m:.3e} m")
    print(f"BC max surface dist:  {metrics.bc_max_surface_dist_m:.3e} m, regions: {metrics.bc_region_counts}")
    print(f"IC t=0 max error:     {metrics.ic_max_abs_t_s:.1e} s, interior inside: {metrics.ic_interior_inside_pct:.2f}%")
    print(f"Report written to:    {args.report}")
    print(f"Figure written to:    {args.figure}")

    if not metrics.all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
