# Collocation Point Geometric Validation Report

**Project:** AeroTwin — PINN Thermal Digital Twin  
**Owner:** Samarth (`samarth` branch)  
**Date:** 15 Dec 2026 (Week 2, Day 11)  
**Dataset Validated:** `data/collocation/sample_collocation.npz` · **Mesh:** `data/meshes/turbine_blade.stl`  
**Overall Status:** **PASS**

---

## 1. Automated Verification Results

| Check | Measured Value | Acceptance Criterion | Result |
|---|---|---|---|
| **Interior inside-mesh containment** | `8000/8000` (`100.00%`) | `100.00%` strictly inside closed mesh | PASS |
| **Interior min distance to surface** | `2.533e-07 m` | `> 0 m` (strictly interior) | PASS |
| **Boundary max distance to assigned region** | `3.740e-09 m` (mean `3.508e-10 m`) | `<= 1.000e-05 m` | PASS |
| **Boundary region counts (`airfoil/root/tip`)** | `1680 / 360 / 360` | All regions `> 0` | PASS |
| **Boundary unit normal error** | `5.960e-08` | `< 1.000e-05` | PASS |
| **IC exact $t = 0.0\text{ s}$ (`t_hat = -1`)** | `max|t|=0.0e+00 s`, `max|t_hat+1|=0.0e+00` | Exact `0.0` | PASS |
| **IC spatial geometry (`80%` int / `20%` bc)** | Interior `100.00%`, BC max dist `3.156e-09 m` | `100%` inside & `<= 1.000e-05 m` | PASS |
| **Spanwise coverage (`10` z-slices)** | Interior `10/10`, BC `10/10` | `10/10` slices populated | PASS |
| **NaN / Inf values** | `0` total | `0` across all arrays | PASS |
| **Duplicate coordinate rows** | `0` total | `0` across coordinate sets | PASS |

---

## 2. Temporal Uniformity (`1 s` Bins over `[0, 10] s`)

- **Interior (`N_f=8000`):** `[799, 801, 800, 800, 800, 800, 800, 800, 800, 800]`
- **Boundary (`N_b=2400`):** `[240, 240, 240, 240, 240, 240, 240, 240, 240, 240]`

---

## 3. Diagnostic Projections & Histogram

![Collocation Validation Diagnostics](figures/collocation_validation_diagnostics.png)

---

## 4. Handoff Confirmation (Shafi & Shahab)

- **Shafi (`shafi`):** All `8,000` interior, `2,400` region-tagged BC, and `1,600` $t=0\text{ s}$ IC points passed geometric containment, surface proximity, and zero-NaN/duplicate checks. Safe for Week 2 PDE/BC/IC loss training in Kelvin (`K` via `T_ref=800 K, delta_T=500 K`).
- **Shahab (`shahab`):** Boundary and interior scatter projections confirm clean coverage along chord ($x$), thickness ($y$), and full span ($z \in [0, 0.02]\text{ m}$), aligning with the Three.js STL viewer.

---

## 5. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-15 | Samarth | `samarth` | Added automated geometric collocation validator, diagnostic plots, and validation report — Day 11 deliverable |
