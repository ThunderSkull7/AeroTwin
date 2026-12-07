# Turbine Blade Geometry Selection & Provenance

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 06 Dec 2026 (Week 1, Day 2)  
**Primary Asset:** [`data/meshes/turbine_blade.stl`](../../data/meshes/turbine_blade.stl)  
**Collaborator Coordination:** Shahab (`shahab` branch — Three.js 3D viewer) & Shafi (`shafi` branch — PINN collocation domain)

---

## 1. Selection Criteria

To support both **NumPy spatio-temporal collocation sampling** (Week 2) and **real-time Three.js browser rendering with vertex-color temperature heatmaps** (`frontend/`), candidate 3D turbine blade meshes were evaluated against five practical criteria:

1. **Open-Source Licensing:** Explicit, verifiable open-source or permissive license suitable for academic/internship repository distribution and Infotact Solutions review.
2. **Closed Surface Topology:** Zero boundary holes (no open surface gaps) so interior vs. exterior point-in-mesh tests are well-defined.
3. **Browser-Friendly Polycount:** Roughly 2,000–25,000 triangles — dense enough for smooth vertex-color thermal interpolation in Three.js, yet lightweight enough (< 1 MB) for fast HTTP transfer and 60 FPS WebGL rendering.
4. **Turbomachinery Realism:** Cambered, twisted 3D blade profile representative of a turbine/turbomachinery airfoil rather than a primitive block or flat plate.
5. **Format Compatibility:** Direct support in Three.js (`STLLoader`, `OBJLoader`, or `GLTFLoader`) and pure-Python/NumPy parsing.

---

## 2. Candidate Evaluation Matrix

| Candidate Asset | Source / Author | License | Format & Size | Triangles ($F$) | Topology & Geometry Notes | Verdict |
|---|---|---|---|---|---|---|
| **`nasa/pyturbo-aero` (`blade.stl`)** | NASA / Paht Juangphanich | **NASA-1.3** (NOSA) | Binary STL, 236,084 B (~230.5 KB) | 4,720 | Cambered 3D turbomachinery blade across 20 spanwise layers; 0 open boundary edges; 4 zero-area cap triangles & 2 pinched edges noted for Day 4 cleanup | **Selected (Primary)** |
| **`llnl/axom_data` (`quest/naca0012.stl`)** | Lawrence Livermore National Security, LLC | **BSD-3-Clause** | ASCII STL, 181,733 B (~177.5 KB) | 788 | Strictly closed 2-manifold ($V=396, E=1182, F=788, \chi=2$); untwisted symmetric NACA 0012 extrusion; coarse spanwise triangulation for heatmaps | **Backup / Test Fixture** |
| **`nicola-sorace/python-turbine-blade-designer`** | Nicola Sorace | **GPL-3.0** | Python BEM script (generates `.stl`/`.step`) | Configurable | Generates horizontal-axis wind turbine blades via Blade Element Momentum rather than providing a pre-built gas turbine mesh; copyleft license | **Not Selected** |
| **`cedricshan/Optimizing-Turbine-Blade-Design` (`Blade.stl`)** | Yuan Shan | *No explicit LICENSE* | STL | — | Fails open-license audit (no `LICENSE` file in repository; default copyright applies) | **Rejected (License)** |
| **`cacton77/ViewpointGenerationData` (`turbine_blade.stl`)** | Colin Acton | *No explicit LICENSE* | STL | — | Fails open-license audit (no `LICENSE` file in repository; default copyright applies) | **Rejected (License)** |

---

## 3. Selected Asset Provenance Record

| Metadata Field | Value |
|---|---|
| **Local Repository Path** | `data/meshes/turbine_blade.stl` |
| **Upstream Repository** | `https://github.com/nasa/pyturbo-aero` |
| **Upstream File URL** | `https://raw.githubusercontent.com/nasa/pyturbo-aero/main/blade.stl` |
| **Author / Institution** | Paht Juangphanich (`paht.juangphanich@nasa.gov`), NASA |
| **License Type** | NASA Open Source Agreement v1.3 (`NASA-1.3`, `https://opensource.org/licenses/NASA-1.3`) |
| **Download Date** | 2026-12-06 |
| **File Format** | Binary STL (header: `numpy-stl (3.2.0) 2026-03-25 14:12:51.730910 blade.stl`) |
| **File Size** | `236,084` bytes (~230.5 KB) |
| **SHA-256 Checksum** | `B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459` |
| **Git Tracking Exception** | Explicitly whitelisted in `.gitignore` (`!data/meshes/turbine_blade.stl`) per `data/README.md` approval policy |

---

## 4. Initial Geometry & Topology Snapshot (Pre-Day 4 Inspection)

Initial binary inspection on `data/meshes/turbine_blade.stl` yielded:

- **Triangle count ($F$):** `4,720`
- **Unique vertices ($V$, rounded to $10^{-6}$):** `2,360`
- **Unique edges ($E$):** `7,076`
  - Manifold edges (multiplicity `2`): `7,074`
  - Open/boundary edges (multiplicity `1`): `0` (closed lateral shell & caps, no holes)
  - Pinched/non-manifold edges (multiplicity `6`): `2`
- **Bounding Box (raw STL coordinates):**
  - $x \in [-0.067045,\; +0.001000]$ (extent: `0.068045`)
  - $y \in [-0.000997,\; +0.038000]$ (extent: `0.038997`)
  - $z \in [0.000000,\; +0.020000]$ (extent: `0.020000`, 20 spanwise layers)
- **Signed Volume:** `+1.1738e-05` (positive overall outward triangle winding)
- **Degenerate Faces ($\text{area} \le 10^{-12}$):** `4` zero-area cap triangles (`#116`, `#117` at root $z=0.0$; `#4718`, `#4719` at tip $z=0.02$) caused by repeated leading-edge vertices in the upstream `numpy-stl` cap closing.

---

## 5. Preprocessing & Team Coordination Notes

### 5.1 Frontend Coordination (Shahab — Three.js)
- **Loader:** Three.js `STLLoader` (`three/examples/jsm/loaders/STLLoader.js`) reads binary STL directly with zero conversion dependencies.
- **Rendering & Normals:** Call `geometry.computeVertexNormals()` after loading if smooth Gouraud/Phong shading is desired, and center/normalize the geometry around its bounding-box center for camera framing (`OrbitControls`).
- **Thermal Heatmap Mapping:** `STLLoader` yields a non-indexed `BufferGeometry` (`4,720 * 3 = 14,160` vertices) onto which per-vertex RGB `color` buffer attributes can be written directly from PINN temperature predictions $T(x, y, z, t)$.
- **Orientation Notice:** In the raw mesh, **$z \in [0, 0.02]$ is the root-to-tip span axis** and $(x, y)$ is the airfoil cross-section plane.

### 5.2 Math, Backend & PINN Coordination (Day 3–4 Action Items)
- **Day 3 (`notation_and_parameters.md`):** Align spatial axis conventions between [governing_pde.md](../mathematics/governing_pde.md) and the raw STL span/chord axes, and confirm physical unit scale (raw bounds `0.068 × 0.039 × 0.020` correspond to meters for a ~68 mm chord / 20 mm span blade segment, or scaled dimensions if normalized).
- **Day 4 (`inspect_mesh.py` & `mesh_inspection_report.md`):** Programmatically clean or flag the 4 zero-area cap triangles and 2 pinched edges, verify outward normals, and publish exact bounding-box limits for Sai Ram's API validation and Shafi's coordinate normalization.

---

## 6. Upstream Attribution & Disclaimer

This asset originates from NASA's `pyturbo-aero` repository (`https://github.com/nasa/pyturbo-aero`) under the **NASA Open Source Agreement v1.3 (NASA-1.3)**. Per upstream documentation, `pyturbo-aero` geometries are intended for design exploration and research rather than certified flight-hardware manufacturing.

---

## 7. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-06 | Samarth | `samarth` | Selected NASA `pyturbo-aero` `blade.stl`, verified metrics/checksum, and recorded provenance — Day 2 deliverable |
