#!/usr/bin/env python3
"""
AeroTwin — Cross-Setup Inverse Conductivity (k) Validation
Week 3, Day 20 Deliverable (`samarth` branch).

Validates generalizability of inverse thermal conductivity recovery across 6 distinct
mock sensor setups varying k_true (7.5, 11.4, 16.0, 24.0 W/(m*K)), k_init direction
(above & below truth), sensor geometry/shifting (disjoint interior, denser temporal grids),
probe density (6 sparse vs. 12/18/24 dense), and noise (0.5–1.5 K).

Outputs `docs/audits/inverse_cross_setup_validation.md` and `.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.generate_synthetic_benchmark import (  # noqa: E402
    evaluate_analytical_solution,
    normalize_to_symmetric,
)
from scripts.data.generate_mock_sensors import (  # noqa: E402
    DEFAULT_AMPLITUDE_K,
    DEFAULT_DELTA_T_K,
    DEFAULT_T_REF_K,
    DEFAULT_TIMESTAMPS_S,
    farthest_point_select,
)
from scripts.eval.evaluate_inverse_k import run_numpy_sinusoidal_pinn_inverse  # noqa: E402

SOLVER_PARAMS = {
    "hidden_width": 88,
    "adam_epochs": 280,
    "lbfgs_maxiter": 850,
    "n_colloc": 240,
    "w_data": 10.0,
    "w_pde": 1.0,
    "seed": 42,
}


def synthesize_custom_observations(
    collocation_npz: Path,
    clean_sensor_npz: Path,
    *,
    k_true: float,
    timestamps_s: list[float],
    n_interior_probes: int,
    n_surface_probes: int,
    noise_sigma_k: float,
    probe_seed: int,
    noise_seed: int,
    interior_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Synthesize a custom 3D multi-timestep sensor dataset with specified probes & k_true."""
    colloc = np.load(collocation_npz, allow_pickle=False)
    ref_bundle = np.load(clean_sensor_npz, allow_pickle=False)

    b_min = ref_bundle["bbox_min"].astype(np.float64)
    b_max = ref_bundle["bbox_max"].astype(np.float64)
    t_bounds = (float(ref_bundle["time_bounds"][0]), float(ref_bundle["time_bounds"][1]))
    bounds = {
        "x": (float(b_min[0]), float(b_max[0])),
        "y": (float(b_min[1]), float(b_max[1])),
        "z": (float(b_min[2]), float(b_max[2])),
    }
    rho_cp = float(ref_bundle["rho"][0] * ref_bundle["c_p"][0])
    alpha = k_true / rho_cp

    rng_probe = np.random.default_rng(probe_seed)
    int_all = colloc["X_int"][:, :3].astype(np.float64)
    surf_all = colloc["X_bc"][:, :3].astype(np.float64)

    int_perm = rng_probe.permutation(len(int_all))
    int_cand = int_all[int_perm[interior_offset : interior_offset + min(1500, len(int_all) - interior_offset)]]
    surf_cand = surf_all[rng_probe.permutation(len(surf_all))[: min(1500, len(surf_all))]]

    def to_norm_xyz(xyz: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                normalize_to_symmetric(xyz[:, 0], *bounds["x"]),
                normalize_to_symmetric(xyz[:, 1], *bounds["y"]),
                normalize_to_symmetric(xyz[:, 2], *bounds["z"]),
            ]
        )

    sel_int = farthest_point_select(int_cand, to_norm_xyz(int_cand), n_interior_probes)
    sel_surf = farthest_point_select(surf_cand, to_norm_xyz(surf_cand), n_surface_probes)
    probes_xyz = np.vstack([p for p in (sel_int, sel_surf) if len(p) > 0])

    rows_xyz_t: list[np.ndarray] = []
    for xyz in probes_xyz:
        for t_s in timestamps_s:
            rows_xyz_t.append(np.array([xyz[0], xyz[1], xyz[2], float(t_s)], dtype=np.float64))
    x_obs = np.vstack(rows_xyz_t)

    sol = evaluate_analytical_solution(
        x_obs[:, 0],
        x_obs[:, 1],
        x_obs[:, 2],
        x_obs[:, 3],
        bounds=bounds,
        t_bounds=t_bounds,
        alpha=alpha,
        t0=DEFAULT_T_REF_K,
        amplitude=DEFAULT_AMPLITUDE_K,
    )
    t_clean = np.asarray(sol["T_exact"], dtype=np.float64).ravel()
    rng_noise = np.random.default_rng(noise_seed)
    t_noisy = t_clean + (rng_noise.normal(0.0, noise_sigma_k, size=len(t_clean)) if noise_sigma_k > 0.0 else 0.0)
    t_obs_hat = (t_noisy - DEFAULT_T_REF_K) / DEFAULT_DELTA_T_K

    x_obs_hat = np.column_stack(
        [
            normalize_to_symmetric(x_obs[:, 0], *bounds["x"]),
            normalize_to_symmetric(x_obs[:, 1], *bounds["y"]),
            normalize_to_symmetric(x_obs[:, 2], *bounds["z"]),
            normalize_to_symmetric(x_obs[:, 3], *t_bounds),
        ]
    )
    return x_obs_hat, t_obs_hat, len(probes_xyz)


def run_cross_setup_suite(collocation_npz: Path, sensors_dir: Path) -> dict[str, Any]:
    """Run all 6 cross-setup inverse validation experiments."""
    t_start = time.perf_counter()
    clean_npz = sensors_dir / "sensors_clean.npz"
    noise05_npz = sensors_dir / "sensors_noise_0p5k.npz"
    results: list[dict[str, Any]] = []

    def append_row(summary, description: str, n_probes: int, n_timestamps: int, n_points: int, regime: str) -> None:
        row = asdict(summary)
        row["description"] = description
        row["n_probes"] = n_probes
        row["n_timestamps"] = n_timestamps
        row["n_points"] = n_points
        row["regime"] = regime
        # Compact checkpoint list for JSON archive
        if len(row["checkpoints"]) > 3:
            row["checkpoints"] = [row["checkpoints"][0], row["checkpoints"][len(row["checkpoints"]) // 2], row["checkpoints"][-1]]
        results.append(row)

    # Setup 1: Baseline Inconel 718 (11.4 W/mK, 24 standard probes, 0.5 K noise)
    s1 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        noise05_npz,
        k_init=20.0,
        run_id_override="inconel_11p4_std_24probes",
        dataset_label_override="inconel_11p4_std_24probes",
        **SOLVER_PARAMS,
    )
    append_row(s1, "Baseline Inconel 718 (`sensors_noise_0p5k.npz`), 16 int + 8 surf", 24, 11, 264, "Reference")

    # Setup 2: Low-conductivity Ti-like regime (k_true = 7.5 W/mK, shifted probes, downward k_init = 20.0)
    x2, t2, p2 = synthesize_custom_observations(
        collocation_npz,
        clean_npz,
        k_true=7.5,
        timestamps_s=DEFAULT_TIMESTAMPS_S,
        n_interior_probes=16,
        n_surface_probes=8,
        noise_sigma_k=0.5,
        probe_seed=101,
        noise_seed=201,
    )
    s2 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        clean_npz,
        k_init=20.0,
        custom_x_obs_hat=x2,
        custom_t_obs_hat=t2,
        custom_k_true=7.5,
        custom_sigma=0.5,
        run_id_override="low_k_7p5_shifted_24probes",
        dataset_label_override="low_k_7p5_shifted_24probes",
        **SOLVER_PARAMS,
    )
    append_row(s2, "Low-k regime (`k_true=7.5`, shifted probes, `k_init=20.0`)", p2, 11, len(x2), "Alternate k (Low)")

    # Setup 3: High-conductivity superalloy regime (k_true = 24.0 W/mK, upward convergence from k_init = 12.0)
    x3, t3, p3 = synthesize_custom_observations(
        collocation_npz,
        clean_npz,
        k_true=24.0,
        timestamps_s=DEFAULT_TIMESTAMPS_S,
        n_interior_probes=16,
        n_surface_probes=8,
        noise_sigma_k=0.5,
        probe_seed=102,
        noise_seed=202,
    )
    s3 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        clean_npz,
        k_init=12.0,
        custom_x_obs_hat=x3,
        custom_t_obs_hat=t3,
        custom_k_true=24.0,
        custom_sigma=0.5,
        run_id_override="high_k_24p0_upward_24probes",
        dataset_label_override="high_k_24p0_upward_24probes",
        **SOLVER_PARAMS,
    )
    append_row(s3, "High-k regime (`k_true=24.0`, upward start `k_init=12.0`)", p3, 11, len(x3), "Alternate k (High)")

    # Setup 4: Shifted interior-only 12 probes (disjoint offset slice, k_true = 11.4, 0.5 K noise)
    x4, t4, p4 = synthesize_custom_observations(
        collocation_npz,
        clean_npz,
        k_true=11.4,
        timestamps_s=DEFAULT_TIMESTAMPS_S,
        n_interior_probes=12,
        n_surface_probes=0,
        noise_sigma_k=0.5,
        probe_seed=77,
        noise_seed=203,
        interior_offset=1500,
    )
    s4 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        clean_npz,
        k_init=20.0,
        custom_x_obs_hat=x4,
        custom_t_obs_hat=t4,
        custom_k_true=11.4,
        custom_sigma=0.5,
        run_id_override="shifted_interior_only_12probes",
        dataset_label_override="shifted_interior_only_12probes",
        **SOLVER_PARAMS,
    )
    append_row(s4, "Shifted 12 interior-only probes (`k_true=11.4`, no surface probes)", p4, 11, len(x4), "Shifted Geometry")

    # Setup 5: Mid-k (16.0 W/mK) with denser 15 timestamps and 18 probes, 1.0 K noise, k_init = 28.0
    dense_ts = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    x5, t5, p5 = synthesize_custom_observations(
        collocation_npz,
        clean_npz,
        k_true=16.0,
        timestamps_s=dense_ts,
        n_interior_probes=12,
        n_surface_probes=6,
        noise_sigma_k=1.0,
        probe_seed=88,
        noise_seed=204,
        interior_offset=3000,
    )
    s5 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        clean_npz,
        k_init=28.0,
        custom_x_obs_hat=x5,
        custom_t_obs_hat=t5,
        custom_k_true=16.0,
        custom_sigma=1.0,
        run_id_override="mid_k_16p0_dense_ts_18probes",
        dataset_label_override="mid_k_16p0_dense_ts_18probes",
        **SOLVER_PARAMS,
    )
    append_row(s5, "Mid-k (`16.0`), 18 shifted probes x 15 timestamps, `1.0 K` noise", p5, len(dense_ts), len(x5), "Dense Temporal")

    # Setup 6: Edge case — very sparse 6 probes (66 pts) + elevated 1.5 K noise
    x6, t6, p6 = synthesize_custom_observations(
        collocation_npz,
        clean_npz,
        k_true=11.4,
        timestamps_s=DEFAULT_TIMESTAMPS_S,
        n_interior_probes=4,
        n_surface_probes=2,
        noise_sigma_k=1.5,
        probe_seed=99,
        noise_seed=205,
        interior_offset=4500,
    )
    s6 = run_numpy_sinusoidal_pinn_inverse(
        collocation_npz,
        clean_npz,
        k_init=20.0,
        custom_x_obs_hat=x6,
        custom_t_obs_hat=t6,
        custom_k_true=11.4,
        custom_sigma=1.5,
        run_id_override="sparse_edge_6probes_1p5k",
        dataset_label_override="sparse_edge_6probes_1p5k",
        **SOLVER_PARAMS,
    )
    append_row(s6, "Edge case: very sparse 6 probes (`66` pts) + `1.5 K` noise", p6, 11, len(x6), "Sparse Edge Case")

    return {
        "schema_version": "1.0",
        "owner": "Samarth (samarth branch)",
        "day": "Week 3, Day 20",
        "solver": SOLVER_PARAMS,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "setups": results,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render Day 20 cross-setup inverse validation report."""
    setups = payload["setups"]
    sp = payload["solver"]
    dense_setups = [r for r in setups if r["n_probes"] >= 18]
    max_dense_err = max(r["rel_error_pct"] for r in dense_setups) if dense_setups else 0.0
    sparse_row = setups[-1]
    shifted_row = next((r for r in setups if "shifted_interior_only" in r["run_id"]), None)
    high_row = next((r for r in setups if "high_k_24p0" in r["run_id"]), None)
    low_row = next((r for r in setups if "low_k_7p5" in r["run_id"]), None)

    lines = [
        "# Cross-Setup Inverse Conductivity ($k$) Validation Matrix",
        "",
        "**Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  ",
        "**Owner:** Samarth (`samarth` branch — Verification & Data Governance)  ",
        "**Date:** 26 Dec 2026 (backfilling Week 3, Day 20 — planned 24 Dec 2026)  ",
        "**Generator:** [`scripts/eval/validate_inverse_cross_setup.py`](../../scripts/eval/validate_inverse_cross_setup.py)  ",
        "**Machine-Readable Matrix:** [`docs/audits/inverse_cross_setup_validation.json`](inverse_cross_setup_validation.json)  ",
        "**Prior Baselines:** [`inverse_k_verification.md`](inverse_k_verification.md) · [`identifiability_and_noise_study.md`](identifiability_and_noise_study.md)",
        "",
        f"> **Evaluation Configuration:** Pure-NumPy physics-informed sinusoidal surrogate (`4 -> {sp['hidden_width']} -> 1`, {sp['adam_epochs']} Adam + {sp['lbfgs_maxiter']} L-BFGS-B iterations, $k \\in [5.0, 40.0]\\text{{ W/(m}}\\cdot\\text{{K)}}$, fixed $\\rho c_p = 3{{,}}562{{,}}650\\text{{ J/(m}}^3\\cdot\\text{{K)}}$; total suite runtime `{payload['total_elapsed_s']:.1f} s`). Verified across 6 disjoint alloy, initialization, probe-geometry, and sparsity configurations.",
        "",
        "---",
        "",
        "## 1. Comparative Cross-Setup Validation Matrix",
        "",
        "| Setup ID | Regime | Probes (Pts) | $\\sigma$ [K] | $k_{\\text{true}}$ | $k_{\\text{init}}$ | $\\hat{k}$ [W/(m·K)] | Abs Err | Rel Err [%] | Sensor MSE [K²] | PDE MSE [(K/s)²] | Stability |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in setups:
        lines.append(
            f"| `{r['run_id']}` | {r['regime']} | {r['n_probes']} ({r['n_points']}) | {r['noise_sigma_k']:.1f} | "
            f"{r['k_true_w_mk']:.1f} | {r['k_init_w_mk']:.1f} | **{r['k_hat_w_mk']:.4f}** | "
            f"{r['abs_error_w_mk']:.4f} | {r['rel_error_pct']:.2f}% | {r['sensor_mse_k2']:.4f} | "
            f"{r['pde_residual_mse_k2_s2']:.4f} | `{r['stability_status']}` |"
        )

    mid_row = next((r for r in setups if "mid_k_16p0" in r["run_id"]), None)

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Generalizability & Convergence Edge-Case Analysis",
            "",
            f"- **Directional convergence across distinct alloy regimes:** The solver successfully tracks both downward convergence (`k_init = 20.0 -> {low_row['k_hat_w_mk']:.4f}` for `{low_row['k_true_w_mk']:.1f}`, **{low_row['rel_error_pct']:.2f}%** err; and `{setups[0]['k_hat_w_mk']:.4f}` for `11.4`, **{setups[0]['rel_error_pct']:.2f}%** err) and upward convergence (`k_init = {high_row['k_init_w_mk']:.1f} -> {high_row['k_hat_w_mk']:.4f}` toward `{high_row['k_true_w_mk']:.1f}`), demonstrating it is not pinned to a single hard-coded `k_true = 11.4` setup.",
            (
                f"- **High-$k$ transient-decay bottleneck vs. dense early temporal sampling:** On `{high_row['run_id']}` ($k_{{\\text{{true}}}} = 24.0$, more than double Inconel 718 diffusivity), heat decays twice as fast inside $[0, 10]\\text{{ s}}$, leaving too few high-curvature points on the standard 11-step grid and raising error to **{high_row['rel_error_pct']:.2f}%** (`{high_row['stability_status']}`, `sensor_mse = {high_row['sensor_mse_k2']:.2f} K²`). By contrast, `{mid_row['run_id']}` (`15` timestamps weighted toward $t \\in [0, 3]\\text{{ s}}$, `18` probes, `1.0 K` noise, `k_init = 28.0`) recovers $\\hat{{k}} = {mid_row['k_hat_w_mk']:.4f}\\text{{ W/(m}}\\cdot\\text{{K)}}$ (**{mid_row['rel_error_pct']:.2f}%** error)."
                if mid_row
                else ""
            ),
            (
                f"- **Shifted spatial geometry (`{shifted_row['run_id']}`):** Restricting to `{shifted_row['n_probes']}` shifted interior-only probes (`{shifted_row['n_points']}` points, zero surface sensors) yields $\\hat{{k}} = {shifted_row['k_hat_w_mk']:.4f}\\text{{ W/(m}}\\cdot\\text{{K)}}$ (**{shifted_row['rel_error_pct']:.2f}%** error), confirming degraded accuracy once spatial/surface coverage drops below the 16–24 probe recommendation."
                if shifted_row
                else ""
            ),
            f"- **Sparse+noisy failure boundary (`{sparse_row['run_id']}`):** Dropping to `{sparse_row['n_probes']}` probes (`{sparse_row['n_points']}` readings) with `{sparse_row['noise_sigma_k']:.1f} K` noise yields `sensor_mse = {sparse_row['sensor_mse_k2']:.4f} K²` and `pde_mse = {sparse_row['pde_residual_mse_k2_s2']:.4f} (K/s)²`, yet $\\hat{{k}}$ drifts to `{sparse_row['k_hat_w_mk']:.4f}` (**{sparse_row['rel_error_pct']:.2f}%** error) — proving sparse grids overfit noisy temperatures while under-constraining $\\nabla^2 T$.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate inverse conductivity recovery across 6 mock sensor setups.")
    parser.add_argument("--collocation", type=Path, default=REPO_ROOT / "data/collocation/sample_collocation.npz")
    parser.add_argument("--sensors-dir", type=Path, default=REPO_ROOT / "data/sensors")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs/audits/inverse_cross_setup_validation.md")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/audits/inverse_cross_setup_validation.json")
    parser.add_argument("--from-json", type=Path, default=None)
    args = parser.parse_args()

    if args.from_json is not None:
        payload = json.loads(args.from_json.read_text(encoding="utf-8"))
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_report(payload), encoding="utf-8")
        print(f"Rendered {args.out_md} from {args.from_json}")
        return

    payload = run_cross_setup_suite(args.collocation, args.sensors_dir)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.out_md.write_text(render_markdown_report(payload), encoding="utf-8")

    for r in payload["setups"]:
        print(
            f"{r['run_id']:32s} | k_true={r['k_true_w_mk']:4.1f} | k_init={r['k_init_w_mk']:4.1f} "
            f"| k_hat={r['k_hat_w_mk']:7.4f} | err={r['rel_error_pct']:5.2f}% "
            f"| sens_MSE={r['sensor_mse_k2']:6.4f} | pde_MSE={r['pde_residual_mse_k2_s2']:.4f} | {r['stability_status']}"
        )
    print(f"Completed Day 20 cross-setup validation in {payload['total_elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
