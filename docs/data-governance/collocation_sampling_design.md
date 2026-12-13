# Stratified Spatio-Temporal Collocation Sampling Design

**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 13 Dec 2026 (Week 2, Day 9)  
**Related Docs:** [`geometry_provenance.md`](geometry_provenance.md) · [`mesh_inspection_report.md`](mesh_inspection_report.md) · [`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md) · [`notation_and_parameters.md`](../mathematics/notation_and_parameters.md)  
**Machine-Readable Schema:** [`data/schemas/collocation_npz_schema.json`](../../data/schemas/collocation_npz_schema.json)

---

## 1. Objectives & Design Constraints

Week 2 PINN training evaluates three distinct physics losses over the 3D blade [`turbine_blade.stl`](../../data/meshes/turbine_blade.stl) and time window $t \in [0, 10]\text{ s}$:

1. **PDE Residual Loss ($\mathcal{L}_{\text{PDE}}$)** on interior space-time points $(x, y, z, t) \in \Omega \times (0, 10]\text{ s}$
2. **Boundary Condition Loss ($\mathcal{L}_{\text{BC}}$)** on region-tagged surface points $(x, y, z, t) \in \partial\Omega \times [0, 10]\text{ s}$
3. **Initial Condition Loss ($\mathcal{L}_{\text{IC}}$)** on volume + surface points strictly at $t = 0\text{ s}$

All sampling strategies and array schemas are designed around:
- **Mesh topology:** `4,720` total triangles (`4,716` valid non-degenerate faces; `4` zero-area cap triangles `#116, #117, #4718, #4719` excluded; `0` boundary holes).
- **Tight geometry fill:** Blade volume $V_{\text{blade}} = 1.1738 \times 10^{-5}\text{ m}^3$ occupies **`22.12%`** of its axis-aligned bounding box ($5.3071 \times 10^{-5}\text{ m}^3$).
- **6 GB VRAM hardware ceiling (Shafi):** Keep mini-batch 2nd-order PyTorch autograd peak memory well below `1.5 GB` and keep committed sample bundles lightweight (`< 2 MB`).

---

## 2. Stratified Sampling Strategy

### 2.1 Interior Collocation Points ($N_f$ / `X_int`)

- **Spatial Sampling Method:** Generate quasi-random / low-discrepancy candidates inside the blade bounding box using **Latin Hypercube Sampling (LHS)** (or Sobol/Halton sequence) with a **`5.5×`–`6.0×` oversampling factor** (justified by the `22.12%` fill fraction $\implies \approx 4.52\times$ raw rejection ratio).
- **Inside-Mesh Containment Filter:**
  1. Exclude the `4` zero-area cap triangles (`area <= 1e-12`).
  2. Test each candidate $(x, y, z)$ with vectorized **ray-casting parity (Möller–Trumbore)** against the closed surface shell (odd crossing count $\implies$ strictly inside $\Omega$).
  3. Apply a **dual-direction / slight-perturbation consensus check** for rays passing close to triangle edges or the 2 pinched edges (`pinched_edges = 2` noted on Day 4) so boundary-grazing misclassification is eliminated.
- **Temporal Pairing:** Assign timestamps $t \in (0, 10.0]\text{ s}$ via stratified LHS across the $N_f$ interior spatial points so every time sub-interval has uniform density.

### 2.2 Boundary Condition Points ($N_b$ / `X_bc`, `bc_mask`, `bc_normals`)

Valid mesh triangles (`4,716` faces, total area $A_{\text{total}} = 4.43847 \times 10^{-3}\text{ m}^2$) partition cleanly into three regions matching [`ic_bc_specifications.md`](../mathematics/ic_bc_specifications.md):

| Region Tag (`bc_mask`) | Region Name | Valid Triangles | Surface Area ($\text{m}^2$) | Area Share | Default Point Share | Applied BC |
|---:|---|---:|---:|---:|---:|---|
| `0` | `airfoil` ($\Gamma_{\text{airfoil}}$) | `4,484` | `3.2646e-03` | `73.55%` | `70%` | Hot-gas convective Robin / ramped Dirichlet |
| `1` | `root` ($\Gamma_{\text{root}}$, $z=0$) | `116` | `5.8691e-04` | `13.22%` | `15%` | Cooled fixed Dirichlet ($T_{\text{root}} = 300\text{ K}$) |
| `2` | `tip` ($\Gamma_{\text{tip}}$, $z=0.02\text{ m}$) | `116` | `5.8691e-04` | `13.22%` | `15%` | Adiabatic Neumann ($\partial T / \partial z = 0$) |

*(Allocation uses a small stratified floor of `15%` for `root` and `tip` so gradient updates on the cooled root and tip remain well-sampled alongside the larger airfoil surface.)*

- **Area-Weighted Surface Sampling:** Within each region, draw triangle indices with probability proportional to triangle area $p_k = A_k / \sum_{j \in \text{region}} A_j$. On each selected triangle $(\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2)$, sample uniform surface points via reflected barycentric coordinates:
  $$\mathbf{p} = (1 - \sqrt{r_1})\,\mathbf{v}_0 + \sqrt{r_1}(1 - r_2)\,\mathbf{v}_1 + \sqrt{r_1} r_2\,\mathbf{v}_2, \qquad r_1, r_2 \sim \mathcal{U}(0, 1)$$
- **Outward Unit Normals (`bc_normals`):** Store each sampled triangle's unit outward normal $\mathbf{n} \in \mathbb{R}^3$ (`shape (N_b, 3)`) so Shafi can evaluate convective Robin ($\nabla T \cdot \mathbf{n}$) and tip Neumann ($\partial T / \partial n$) losses directly without reloading the STL during training.
- **Temporal Pairing:** Sample $t \in [0.0, 10.0]\text{ s}$ via stratified LHS per region.

### 2.3 Initial Condition Points ($N_0$ / `X_ic`)

- **Strict $t = 0$ Slice:** All points satisfy $t = 0.0\text{ s}$ identically (`t_hat = -1.0`).
- **Spatial Composition:** **`80%` interior points** (from the inside-mesh LHS sampler) + **`20%` boundary points** (area-weighted across `airfoil`, `root`, `tip`) so $\mathcal{L}_{\text{IC}}$ anchors both the interior blade core and boundary collar at $t = 0$.

---

## 3. Point Budgets & 6 GB VRAM Sizing

For `AeroTwinModel` (`4 → 64 → 64 → 64 → 1` `Tanh` MLP, `8,577` float32 parameters) in [`pinn/model.py`](../../pinn/model.py), computing 1st and 2nd autograd derivatives (`create_graph=True`) retains intermediate activations on the order of ~`5–8 KB` per collocation sample, plus ~`0.5–1.0 GB` PyTorch/CUDA runtime overhead.

| Profile | $N_f$ (`X_int`) | $N_b$ (`X_bc`) | $N_0$ (`X_ic`) | Total Points | Training Mini-Batch (`int / bc / ic`) | Est. Peak VRAM | Use Case |
|---|---:|---:|---:|---:|---|---|---|
| **Sample Bundle (Git-committed)** | `8,000` | `2,400` | `1,600` | `12,000` | `2,048 / 1,024 / 1,024` | `< 1.1 GB` | Day 10 default bundle, CI & fast smoke runs |
| **Standard Training (Week 2)** | `20,000` | `6,000` | `4,000` | `30,000` | `4,096 / 1,024 / 1,024` | `< 1.3 GB` | Full Week 2 PINN training on 6 GB GPU |
| **Dense Benchmark (Week 4)** | `50,000` | `12,000` | `8,000` | `70,000` | `8,192 / 2,048 / 2,048` | `< 1.8 GB` | Week 4 batch-size vs. accuracy sweep |

---

## 4. Standardized `.npz` Array Schema (Shared with PINN & Backend)

All collocation bundles exported by the Day 10 generator (`data/collocation/sample_collocation.npz`) and its JSON sidecar (`sample_collocation_meta.json`) follow [`data/schemas/collocation_npz_schema.json`](../../data/schemas/collocation_npz_schema.json):

| Array Key | Shape | Dtype | Units / Values | Description |
|---|---|---|---|---|
| `X_int` | `(N_f, 4)` | `float32` | `(m, m, m, s)` | Physical interior coordinates `[x, y, z, t]`, $t \in (0, 10]$ |
| `X_int_hat` | `(N_f, 4)` | `float32` | `[-1, 1]^4` | Normalized interior inputs `[x_hat, y_hat, z_hat, t_hat]` |
| `X_bc` | `(N_b, 4)` | `float32` | `(m, m, m, s)` | Physical boundary coordinates `[x, y, z, t]`, $t \in [0, 10]$ |
| `X_bc_hat` | `(N_b, 4)` | `float32` | `[-1, 1]^4` | Normalized boundary inputs |
| `bc_mask` | `(N_b,)` | `int64` | `{0, 1, 2}` | Region tag: `0=airfoil`, `1=root`, `2=tip` |
| `bc_normals` | `(N_b, 3)` | `float32` | unit vector | Outward surface unit normal `(nx, ny, nz)` |
| `X_ic` | `(N_0, 4)` | `float32` | `(m, m, m, s)` | Physical IC coordinates `[x, y, z, 0.0]` |
| `X_ic_hat` | `(N_0, 4)` | `float32` | `[-1, 1]^3 × {-1}` | Normalized IC inputs (`t_hat == -1.0`) |
| `ic_is_boundary` | `(N_0,)` | `bool` | `{False, True}` | `False` for interior IC points (80%), `True` for boundary IC (20%) |
| `bbox_min` | `(3,)` | `float64` | `m` | Mesh `[x_min, y_min, z_min]` used for normalization |
| `bbox_max` | `(3,)` | `float64` | `m` | Mesh `[x_max, y_max, z_max]` used for normalization |
| `time_bounds` | `(2,)` | `float64` | `s` | `[0.0, 10.0]` |
| `seed` | `(1,)` | `int64` | integer | Reproducible RNG seed |
| `metadata_json` | `()` (0-d str) | `str` | JSON string | Counts per region, mesh SHA-256, schema version `"1.0"` |

### Usage Pattern for Shafi (`pinn/`) & Sai Ram (`backend/`)

- **Shafi:** Load `X_int_hat`, `X_bc_hat`, `bc_mask`, `bc_normals`, `X_ic_hat` directly into PyTorch `TensorDataset` / mini-batch loaders without recomputing mesh ray-casting or normalization.
- **Sai Ram:** Validate any uploaded or logged collocation NPZ against `data/schemas/collocation_npz_schema.json` (checking keys, column dimensions, finite values, `bc_mask in {0, 1, 2}`, and `X_ic[:, 3] == 0.0`).

---

## 5. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-13 | Samarth | `samarth` | Designed stratified interior/BC/IC collocation sampling, 6 GB VRAM budgets, and NPZ schema — Day 9 deliverable |
