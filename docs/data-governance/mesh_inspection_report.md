# Turbine Blade Mesh Inspection Report

**Project:** AeroTwin — PINN Thermal Digital Twin
**Owner:** Samarth (`samarth` branch)
**Date:** 08 Dec 2026 (Week 1, Day 4)
**Asset:** `data/meshes/turbine_blade.stl`

---

## 1. File & Integrity

- **File size:** 236,084 bytes (~230.6 KB)
- **SHA-256:** `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459`

## 2. Topology Summary

- **Triangle count (F):** 4,720
- **Raw vertex count (3F):** 14,160
- **Unique vertices (V, rounded to 1e-6):** 2,360
- **Unique edges (E):** 7,076
- **Manifold edges (multiplicity 2):** 7,074
- **Boundary edges (multiplicity 1):** 0
- **Non-manifold edges (multiplicity > 2):** 2
- **Pinched edges (multiplicity >= 6):** 2
- **Euler characteristic (V - E + F):** 4

## 3. Degenerate Geometry

- **Degenerate triangles (area ≤ 1e-12):** 4
- **Indices:** [116, 117, 4718, 4719]
  - Likely cause: repeated leading-edge vertices in upstream cap closing (root z=0 and tip z=0.02)

## 4. Spatial Bounds & Physical Scale

| Axis | Min | Max | Span |
|------|-----|-----|------|
| x (chord) | -0.067045 | 0.001000 | 0.068045 |
| y (thickness) | -0.000997 | 0.038000 | 0.038997 |
| z (span) | 0.000000 | 0.020000 | 0.020000 |

- **Centroid (area-weighted):** (-0.037875, 0.015851, 0.010000)
- **Total surface area:** 4.43847363e-03 m²
- **Signed volume:** 1.173816e-05 m³ (+1.173816e-05)
- **Units assessment:** meters (SI) — consistent with ~68 mm chord, 20 mm span blade segment

## 5. Coordinate Axis Orientation

- **span_axis:** z (root z=0 → tip z=0.02)
- **cross_section_plane:** xy (chord × thickness)
- **x_axis:** chord (leading edge x≈-0.067 → trailing edge x≈0.001)
- **y_axis:** thickness/camber (y≈-0.001 → +0.038)
- **z_axis:** span (root z=0 → tip z=0.02)

> **Note for all tracks:** This native STL orientation is the AeroTwin standard.
> - **z = span axis** (root z=0, tip z=0.02 m)
> - **(x, y) = airfoil cross-section plane** (x = chord, y = thickness/camber)
> - Laplacian ∇²T = T_xx + T_yy + T_zz is rotation-invariant, but normalization factors differ per axis.

## 6. Normal Consistency

- **File normals point outward:** True
- **Normal consistency (cosine similarity):** 1.000000

## 7. Warnings & Action Items

- ⚠️ 4 degenerate/zero-area triangles found (indices: [116, 117, 4718, 4719])
- ⚠️ 2 pinched/non-manifold edges (multiplicity >= 6)

## 8. Downstream Integration Notes

### For Shafi (PINN collocation sampling)
- **Domain bounds for normalization:** x∈[-0.067045,0.001000], y∈[-0.000997,0.038000], z∈[0.000000,0.020000]
- **Chain-rule factors:** 2/Δx=29.3923, 2/Δy=51.2856, 2/Δz=100.0000
- Filter interior points using ray-crossing or winding-number point-in-mesh test

### For Shahab (Three.js frontend)
- Use `STLLoader` directly — binary STL loads natively
- Call `geometry.computeVertexNormals()` after loading for smooth shading
- Center mesh at centroid and scale to fit viewport (raw bounds are ~68×39×20 mm)
- Per-vertex temperature heatmap: write to `geometry.attributes.color` buffer

### For Sai Ram (Backend API)
- Coordinate validation limits: x∈[-0.067045,0.001000], y∈[-0.000997,0.038000], z∈[0.000000,0.020000]
- Reject requests with NaN, Inf, or coordinates outside these bounds

---

## 9. Version History

| Date | Author | Branch | Change |
|------|--------|--------|--------|
| 2026-12-08 | Samarth | samarth | Initial mesh inspection script and report — Day 4 deliverable |
