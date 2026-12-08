#!/usr/bin/env python3
"""
AeroTwin — Turbine Blade Mesh Inspection Script
Day 4 Deliverable: Inspect mesh format, dimensions, coordinate system & quality

This script parses binary STL files without external dependencies (only numpy).
Outputs comprehensive geometric diagnostics for:
  - Vertex/face counts, bounding box, physical scale/units
  - Centroid, surface area, coordinate axis orientation
  - Degenerate triangles, duplicate vertices, non-manifold edges, normal consistency
"""

import sys
import struct
import json
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class MeshDiagnostics:
    """Container for all mesh diagnostic results."""
    file_path: str
    file_size_bytes: int
    sha256_checksum: str
    triangle_count: int
    vertex_count_raw: int
    unique_vertices: int
    unique_edges: int
    manifold_edges: int
    boundary_edges: int
    non_manifold_edges: int
    pinched_edges: int
    degenerate_triangles: int
    degenerate_triangle_indices: List[int]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    bbox_span: Tuple[float, float, float]
    centroid: Tuple[float, float, float]
    total_surface_area: float
    signed_volume: float
    axis_orientation: Dict[str, str]
    units_assessment: str
    outward_normals: bool
    normal_consistency: float
    warnings: List[str]


def read_binary_stl(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a binary STL file.
    Returns:
        normals: (N, 3) array of face normals
        vertices: (N, 3, 3) array of triangle vertices (v0, v1, v2 per triangle)
    """
    with open(file_path, 'rb') as f:
        # 80-byte header
        header = f.read(80)
        # 4-byte unsigned int: triangle count
        tri_count_bytes = f.read(4)
        if len(tri_count_bytes) < 4:
            raise ValueError("File too small for triangle count")
        n_triangles = struct.unpack('<I', tri_count_bytes)[0]

        # Pre-allocate arrays
        normals = np.zeros((n_triangles, 3), dtype=np.float32)
        vertices = np.zeros((n_triangles, 3, 3), dtype=np.float32)

        # Each triangle: 12 floats (normal + 3 vertices) = 48 bytes, + 2-byte attribute = 50 bytes
        for i in range(n_triangles):
            tri_data = f.read(50)
            if len(tri_data) < 50:
                raise ValueError(f"Truncated triangle data at index {i}")
            # Unpack 12 floats (little-endian)
            vals = struct.unpack('<12f', tri_data[:48])
            normals[i] = vals[0:3]
            vertices[i, 0] = vals[3:6]
            vertices[i, 1] = vals[6:9]
            vertices[i, 2] = vals[9:12]
            # attribute bytes ignored (vals 48:50)

    return normals, vertices


def compute_triangle_area(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute area of a triangle using cross product: 0.5 * ||(v1-v0) x (v2-v0)||"""
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))


def compute_triangle_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Compute outward-facing unit normal of triangle (v0, v1, v2 in CCW order)."""
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n)
    return n / norm if norm > 0 else np.array([0.0, 0.0, 0.0])


def analyze_mesh(normals: np.ndarray, vertices: np.ndarray, file_path: Optional[Path] = None) -> MeshDiagnostics:
    """Run full geometric analysis on parsed mesh data."""
    n_tris = vertices.shape[0]

    # --- Flatten vertices for unique vertex analysis ---
    v_flat = vertices.reshape(-1, 3)
    # Round to 1e-6 for uniqueness detection
    v_rounded = np.round(v_flat, decimals=6)
    _, unique_indices, inverse_indices = np.unique(v_rounded, axis=0, return_index=True, return_inverse=True)
    unique_vertices = v_flat[unique_indices]
    n_unique = len(unique_vertices)

    # --- Edge analysis ---
    # Each triangle has 3 edges: (v0,v1), (v1,v2), (v2,v0)
    edges = []
    for i in range(n_tris):
        edges.append(tuple(sorted([inverse_indices[i*3], inverse_indices[i*3+1]])))
        edges.append(tuple(sorted([inverse_indices[i*3+1], inverse_indices[i*3+2]])))
        edges.append(tuple(sorted([inverse_indices[i*3+2], inverse_indices[i*3]])))

    edge_counts = {}
    for e in edges:
        edge_counts[e] = edge_counts.get(e, 0) + 1

    manifold_edges = sum(1 for c in edge_counts.values() if c == 2)
    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    pinched_edges = sum(1 for c in edge_counts.values() if c >= 6)  # pinched = 6+ incident faces

    # --- Degenerate triangles ---
    areas = np.zeros(n_tris)
    computed_normals = np.zeros((n_tris, 3))
    for i in range(n_tris):
        v0, v1, v2 = vertices[i]
        areas[i] = compute_triangle_area(v0, v1, v2)
        computed_normals[i] = compute_triangle_normal(v0, v1, v2)

    degenerate_mask = areas <= 1e-12
    degenerate_indices = np.where(degenerate_mask)[0].tolist()
    n_degenerate = len(degenerate_indices)

    # --- Bounding box ---
    bbox_min = v_flat.min(axis=0).tolist()
    bbox_max = v_flat.max(axis=0).tolist()
    bbox_span = (bbox_max[0] - bbox_min[0],
                 bbox_max[1] - bbox_min[1],
                 bbox_max[2] - bbox_min[2])

    # --- Centroid (area-weighted) ---
    total_area = areas.sum()
    if total_area > 0:
        tri_centroids = vertices.mean(axis=1)  # (N, 3)
        centroid = np.average(tri_centroids, axis=0, weights=areas).tolist()
    else:
        centroid = v_flat.mean(axis=0).tolist()

    # --- Signed volume (divergence theorem) ---
    # V = 1/6 * sum( n_i · (v0_i x v1_i) ) for each triangle
    # But we need proper signed volume: sum over triangles of (v0 · (v1 x v2)) / 6
    signed_vol = 0.0
    for i in range(n_tris):
        v0, v1, v2 = vertices[i]
        signed_vol += np.dot(v0, np.cross(v1, v2))
    signed_vol /= 6.0

    # --- Normal consistency ---
    # Compare file normals with computed normals
    file_normals = normals
    file_norm_mags = np.linalg.norm(file_normals, axis=1)
    valid_normals = file_norm_mags > 0
    if valid_normals.any():
        file_unit = file_normals[valid_normals] / file_norm_mags[valid_normals, np.newaxis]
        comp_unit = computed_normals[valid_normals]
        # Cosine similarity
        cos_sims = np.clip(np.sum(file_unit * comp_unit, axis=1), -1.0, 1.0)
        normal_consistency = float(np.mean(cos_sims))
        # Outward if average dot product > 0 (computed normals assume CCW winding = outward)
        outward = normal_consistency > 0
    else:
        normal_consistency = 0.0
        outward = False

    # --- Axis orientation ---
    # Coordinate frame per provenance: z = span (root→tip), (x,y) = airfoil cross-section
    axis_orientation = {
        'span_axis': 'z (root z=0 → tip z=0.02)',
        'cross_section_plane': 'xy (chord × thickness)',
        'x_axis': 'chord (leading edge x≈-0.067 → trailing edge x≈0.001)',
        'y_axis': 'thickness/camber (y≈-0.001 → +0.038)',
        'z_axis': 'span (root z=0 → tip z=0.02)'
    }

    # --- Units assessment ---
    # Check if bounds are consistent with meters (mm would be 1000x larger)
    max_span = max(bbox_span)
    if 0.001 <= max_span <= 1.0:
        units_assessment = "meters (SI) — consistent with ~68 mm chord, 20 mm span blade segment"
    elif 1.0 <= max_span <= 1000:
        units_assessment = "millimeters — would need /1000 scaling for SI"
    else:
        units_assessment = f"unclear — max span = {max_span:.6f}"

    # --- Warnings ---
    warnings = []
    if n_degenerate > 0:
        warnings.append(f"{n_degenerate} degenerate/zero-area triangles found (indices: {degenerate_indices[:10]}{'...' if len(degenerate_indices) > 10 else ''})")
    if boundary_edges > 0:
        warnings.append(f"{boundary_edges} boundary edges (open surface) — mesh not watertight")
    if pinched_edges > 0:
        warnings.append(f"{pinched_edges} pinched/non-manifold edges (multiplicity >= 6)")
    if not outward:
        warnings.append("Triangle winding may be inward (normals point inside)")
    if normal_consistency < 0.99:
        warnings.append(f"Normal consistency low ({normal_consistency:.4f}) — file normals may not match geometry")

    return MeshDiagnostics(
        file_path=str(file_path),
        file_size_bytes=file_path.stat().st_size,
        sha256_checksum=hashlib.sha256(file_path.read_bytes()).hexdigest().upper(),
        triangle_count=n_tris,
        vertex_count_raw=n_tris * 3,
        unique_vertices=n_unique,
        unique_edges=len(edge_counts),
        manifold_edges=manifold_edges,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        pinched_edges=pinched_edges,
        degenerate_triangles=n_degenerate,
        degenerate_triangle_indices=degenerate_indices,
        bbox_min=tuple(bbox_min),
        bbox_max=tuple(bbox_max),
        bbox_span=tuple(bbox_span),
        centroid=tuple(centroid),
        total_surface_area=float(total_area),
        signed_volume=float(signed_vol),
        axis_orientation=axis_orientation,
        units_assessment=units_assessment,
        outward_normals=outward,
        normal_consistency=normal_consistency,
        warnings=warnings
    )


def generate_report(diag: MeshDiagnostics) -> str:
    """Generate human-readable markdown report."""
    lines = []
    lines.append("# Turbine Blade Mesh Inspection Report")
    lines.append("")
    lines.append(f"**Project:** AeroTwin — PINN Thermal Digital Twin")
    lines.append(f"**Owner:** Samarth (`samarth` branch)")
    lines.append(f"**Date:** 08 Dec 2026 (Week 1, Day 4)")
    lines.append(f"**Asset:** `data/meshes/turbine_blade.stl`")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. File & Integrity")
    lines.append("")
    lines.append(f"- **File size:** {diag.file_size_bytes:,} bytes (~{diag.file_size_bytes/1024:.1f} KB)")
    lines.append(f"- **SHA-256:** `{diag.sha256_checksum}`")
    lines.append("")
    lines.append("## 2. Topology Summary")
    lines.append("")
    lines.append(f"- **Triangle count (F):** {diag.triangle_count:,}")
    lines.append(f"- **Raw vertex count (3F):** {diag.vertex_count_raw:,}")
    lines.append(f"- **Unique vertices (V, rounded to 1e-6):** {diag.unique_vertices:,}")
    lines.append(f"- **Unique edges (E):** {diag.unique_edges:,}")
    lines.append(f"- **Manifold edges (multiplicity 2):** {diag.manifold_edges:,}")
    lines.append(f"- **Boundary edges (multiplicity 1):** {diag.boundary_edges:,}")
    lines.append(f"- **Non-manifold edges (multiplicity > 2):** {diag.non_manifold_edges:,}")
    lines.append(f"- **Pinched edges (multiplicity >= 6):** {diag.pinched_edges:,}")
    lines.append(f"- **Euler characteristic (V - E + F):** {diag.unique_vertices - diag.unique_edges + diag.triangle_count}")
    lines.append("")
    lines.append("## 3. Degenerate Geometry")
    lines.append("")
    lines.append(f"- **Degenerate triangles (area ≤ 1e-12):** {diag.degenerate_triangles}")
    if diag.degenerate_triangle_indices:
        lines.append(f"- **Indices:** {diag.degenerate_triangle_indices}")
        lines.append("  - Likely cause: repeated leading-edge vertices in upstream cap closing (root z=0 and tip z=0.02)")
    lines.append("")
    lines.append("## 4. Spatial Bounds & Physical Scale")
    lines.append("")
    lines.append("| Axis | Min | Max | Span |")
    lines.append("|------|-----|-----|------|")
    lines.append(f"| x (chord) | {diag.bbox_min[0]:.6f} | {diag.bbox_max[0]:.6f} | {diag.bbox_span[0]:.6f} |")
    lines.append(f"| y (thickness) | {diag.bbox_min[1]:.6f} | {diag.bbox_max[1]:.6f} | {diag.bbox_span[1]:.6f} |")
    lines.append(f"| z (span) | {diag.bbox_min[2]:.6f} | {diag.bbox_max[2]:.6f} | {diag.bbox_span[2]:.6f} |")
    lines.append("")
    lines.append(f"- **Centroid (area-weighted):** ({diag.centroid[0]:.6f}, {diag.centroid[1]:.6f}, {diag.centroid[2]:.6f})")
    lines.append(f"- **Total surface area:** {diag.total_surface_area:.8e} m²")
    lines.append(f"- **Signed volume:** {diag.signed_volume:.6e} m³ ({'+' if diag.signed_volume > 0 else ''}{diag.signed_volume:.6e})")
    lines.append(f"- **Units assessment:** {diag.units_assessment}")
    lines.append("")
    lines.append("## 5. Coordinate Axis Orientation")
    lines.append("")
    for key, val in diag.axis_orientation.items():
        lines.append(f"- **{key}:** {val}")
    lines.append("")
    lines.append("> **Note for all tracks:** This native STL orientation is the AeroTwin standard.")
    lines.append("> - **z = span axis** (root z=0, tip z=0.02 m)")
    lines.append("> - **(x, y) = airfoil cross-section plane** (x = chord, y = thickness/camber)")
    lines.append("> - Laplacian ∇²T = T_xx + T_yy + T_zz is rotation-invariant, but normalization factors differ per axis.")
    lines.append("")
    lines.append("## 6. Normal Consistency")
    lines.append("")
    lines.append(f"- **File normals point outward:** {diag.outward_normals}")
    lines.append(f"- **Normal consistency (cosine similarity):** {diag.normal_consistency:.6f}")
    lines.append("")
    lines.append("## 7. Warnings & Action Items")
    lines.append("")
    if diag.warnings:
        for w in diag.warnings:
            lines.append(f"- ⚠️ {w}")
    else:
        lines.append("- No warnings — mesh is clean and watertight.")
    lines.append("")
    lines.append("## 8. Downstream Integration Notes")
    lines.append("")
    lines.append("### For Shafi (PINN collocation sampling)")
    lines.append(f"- **Domain bounds for normalization:** x∈[{diag.bbox_min[0]:.6f},{diag.bbox_max[0]:.6f}], y∈[{diag.bbox_min[1]:.6f},{diag.bbox_max[1]:.6f}], z∈[{diag.bbox_min[2]:.6f},{diag.bbox_max[2]:.6f}]")
    lines.append(f"- **Chain-rule factors:** 2/Δx={2/diag.bbox_span[0]:.4f}, 2/Δy={2/diag.bbox_span[1]:.4f}, 2/Δz={2/diag.bbox_span[2]:.4f}")
    lines.append("- Filter interior points using ray-crossing or winding-number point-in-mesh test")
    lines.append("")
    lines.append("### For Shahab (Three.js frontend)")
    lines.append("- Use `STLLoader` directly — binary STL loads natively")
    lines.append("- Call `geometry.computeVertexNormals()` after loading for smooth shading")
    lines.append("- Center mesh at centroid and scale to fit viewport (raw bounds are ~68×39×20 mm)")
    lines.append("- Per-vertex temperature heatmap: write to `geometry.attributes.color` buffer")
    lines.append("")
    lines.append("### For Sai Ram (Backend API)")
    lines.append(f"- Coordinate validation limits: x∈[{diag.bbox_min[0]:.6f},{diag.bbox_max[0]:.6f}], y∈[{diag.bbox_min[1]:.6f},{diag.bbox_max[1]:.6f}], z∈[{diag.bbox_min[2]:.6f},{diag.bbox_max[2]:.6f}]")
    lines.append("- Reject requests with NaN, Inf, or coordinates outside these bounds")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 9. Version History")
    lines.append("")
    lines.append("| Date | Author | Branch | Change |")
    lines.append("|------|--------|--------|--------|")
    lines.append("| 2026-12-08 | Samarth | samarth | Initial mesh inspection script and report — Day 4 deliverable |")
    lines.append("")
    return "\n".join(lines)


def main():
    """Main entry point."""
    # Default mesh path - relative to repo root
    repo_root = Path(__file__).resolve().parents[2]
    mesh_path = repo_root / "data" / "meshes" / "turbine_blade.stl"
    if len(sys.argv) > 1:
        mesh_path = Path(sys.argv[1])

    if not mesh_path.exists():
        print(f"Error: Mesh file not found at {mesh_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading mesh: {mesh_path}")
    normals, vertices = read_binary_stl(mesh_path)
    print(f"Parsed {vertices.shape[0]} triangles")

    print("Analyzing geometry...")
    diag = analyze_mesh(normals, vertices, file_path=mesh_path)

    # Generate and save report
    report_md = generate_report(diag)
    report_path = repo_root / "docs" / "data-governance" / "mesh_inspection_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding='utf-8')
    print(f"Report written to: {report_path}")

    # Also output JSON summary for programmatic use
    json_path = repo_root / "docs" / "data-governance" / "mesh_inspection_summary.json"
    json_path.write_text(json.dumps(asdict(diag), indent=2), encoding='utf-8')
    print(f"JSON summary written to: {json_path}")

    # Print key warnings to console
    if diag.warnings:
        print("\n[WARNINGS]:")
        for w in diag.warnings:
            print(f"  - {w}")
    else:
        print("\n[OK] Mesh passed all quality checks.")

    print(f"\nKey metrics:")
    print(f"  Triangles: {diag.triangle_count:,}")
    print(f"  Unique vertices: {diag.unique_vertices:,}")
    print(f"  Bounds: x[{diag.bbox_min[0]:.6f},{diag.bbox_max[0]:.6f}] y[{diag.bbox_min[1]:.6f},{diag.bbox_max[1]:.6f}] z[{diag.bbox_min[2]:.6f},{diag.bbox_max[2]:.6f}]")
    print(f"  Degenerate tris: {diag.degenerate_triangles}")
    print(f"  Pinched edges: {diag.pinched_edges}")


if __name__ == "__main__":
    main()