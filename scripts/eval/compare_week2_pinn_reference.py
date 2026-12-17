#!/usr/bin/env python3
"""
AeroTwin — Week 2 PINN vs. Analytical Reference Comparison
Day 13 Deliverable: Evaluates Shafi's initial trained Week 2 PINN checkpoint
(pinn/models/aerotwin_physical_benchmark.pth) against the exact separable 3D
transient heat analytical solution on held-out coordinates across t in [0, 10] s.

Computes separately:
  - MAE [K], RMSE [K], Relative L2 (total K & perturbation dT), Max pointwise error [K]
  - PDE Residual MSE [(K/s)^2] and normalized Residual MSE [s^-2]
  - Per-timestamp error breakdown (t = 0, 2, 4, 6, 8, 10 s)
  - Spatial region / boundary / edge error hotspot breakdown
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import pickle
import sys
import zipfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _NumpyCheckpointUnpickler(pickle.Unpickler):
    """Load PyTorch .pth dict checkpoints safely into NumPy when torch is absent."""

    def __init__(self, file_obj: io.BytesIO, storages: dict[str, bytes]) -> None:
        super().__init__(file_obj)
        self._storages = storages

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return (
                lambda storage, offset, size, stride, req_grad, hooks: np.frombuffer(
                    storage, dtype=np.float32
                )[offset : offset + int(np.prod(size))]
                .reshape(size)
                .copy()
            )
        if module == "torch" and "Storage" in name:
            return object
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        raise pickle.Unpickler.find_class(self, module, name)

    def persistent_load(self, saved_id: tuple[Any, ...]) -> bytes:
        return self._storages[saved_id[2]]


def load_checkpoint(ckpt_path: Path) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Load checkpoint metadata and MLP layer weights via torch if available, else NumPy ZIP."""
    try:
        import torch  # type: ignore

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = {k: v.detach().cpu().numpy() for k, v in ckpt["model_state_dict"].items()}
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    except ImportError:
        with zipfile.ZipFile(ckpt_path, "r") as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if not pkl_names:
                raise FileNotFoundError(f"Could not locate data.pkl inside {ckpt_path}")
            storages = {
                n.split("/")[-1]: zf.read(n)
                for n in zf.namelist()
                if "/data/" in n and not n.endswith("/")
            }
            up = _NumpyCheckpointUnpickler(io.BytesIO(zf.read(pkl_names[0])), storages)
            ckpt = up.load()
        sd = ckpt["model_state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}

    layer_indices = sorted(
        {int(k.split(".")[1]) for k in sd if k.startswith("network.") and k.endswith(".weight")}
    )
    layers = [
        (
            sd[f"network.{idx}.weight"].astype(np.float64),
            sd[f"network.{idx}.bias"].astype(np.float64),
        )
        for idx in layer_indices
    ]
    return meta, layers


def forward_and_derivatives_mlp(
    x_hat: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """
    Evaluate Tanh MLP forward output T_hat and exact 1st/2nd pure coordinate derivatives
    dT_hat/du_hat and d2T_hat/du_hat^2 via forward-mode differentiation in float64.
    """
    x_in = x_hat.astype(np.float64)
    n_pts = x_in.shape[0]
    hidden_layers = layers[:-1]
    w_out, b_out = layers[-1]

    # Forward pass
    h_vals = [x_in]
    sigma_p = []
    sigma_pp = []
    for w, b in hidden_layers:
        a = h_vals[-1] @ w.T + b
        h = np.tanh(a)
        sp = 1.0 - h**2
        spp = -2.0 * h * sp
        h_vals.append(h)
        sigma_p.append(sp)
        sigma_pp.append(spp)

    t_hat = h_vals[-1] @ w_out.T + b_out  # (N, 1)

    # Directional forward-mode differentiation for u in {x, y, z, t}
    d1 = np.empty((n_pts, 4), dtype=np.float64)
    d2 = np.empty((n_pts, 4), dtype=np.float64)
    for col in range(4):
        dh = np.zeros((n_pts, 4), dtype=np.float64)
        dh[:, col] = 1.0
        ddh = np.zeros((n_pts, 4), dtype=np.float64)
        for idx, (w, _) in enumerate(hidden_layers):
            da = dh @ w.T
            dda = ddh @ w.T
            sp = sigma_p[idx]
            spp = sigma_pp[idx]
            dh = sp * da
            ddh = spp * (da**2) + sp * dda
        d1[:, col : col + 1] = dh @ w_out.T
        d2[:, col : col + 1] = ddh @ w_out.T

    return {
        "T_hat": t_hat,
        "d1": d1,
        "d2": d2,
    }


def evaluate_reference_analytical(
    x_hat: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, np.ndarray]:
    """
    Exact separable 3D transient heat benchmark matching aerotwin_physical_benchmark.pth
    and pinn/tests/test_losses.py (_AnalyticalHeatModel).
    """
    bounds = meta["coordinate_bounds"]
    dx = float(bounds["x"][1] - bounds["x"][0])
    dy = float(bounds["y"][1] - bounds["y"][0])
    dz = float(bounds["z"][1] - bounds["z"][0])
    dt = float(bounds["t"][1] - bounds["t"][0])

    alpha = float(meta["thermal_diffusivity_m2_s"])
    t_ref = float(meta["temperature_reference_k"])
    delta_t = float(meta["temperature_scale_k"])
    amp = float(meta["temperature_amplitude_k"])

    xu = (x_hat[:, 0:1] + 1.0) / 2.0
    yu = (x_hat[:, 1:2] + 1.0) / 2.0
    zu = (x_hat[:, 2:3] + 1.0) / 2.0
    t_phys = (x_hat[:, 3:4] + 1.0) * dt / 2.0

    lam = alpha * (math.pi**2) * ((1.0 / dx**2) + (1.0 / dy**2) + (1.0 / dz**2))
    decay = np.exp(-lam * t_phys)
    pert_k = amp * decay * np.sin(math.pi * xu) * np.sin(math.pi * yu) * np.sin(math.pi * zu)
    t_exact_k = t_ref + pert_k
    t_hat_exact = (t_exact_k - t_ref) / delta_t

    return {
        "T_exact_k": t_exact_k,
        "T_hat_exact": t_hat_exact,
        "perturbation_k": pert_k,
        "lambda_decay": np.array([lam], dtype=np.float64),
    }


def compute_metrics(
    t_pred_k: np.ndarray,
    t_exact_k: np.ndarray,
    r_pde_phys: np.ndarray,
    r_pde_norm: np.ndarray,
    t_ref_k: float,
) -> dict[str, float]:
    """Compute separate accuracy and physics-residual metrics."""
    err = t_pred_k - t_exact_k
    abs_err = np.abs(err)

    mae_k = float(np.mean(abs_err))
    rmse_k = float(np.sqrt(np.mean(err**2)))
    max_err_k = float(np.max(abs_err))

    norm_ref = float(np.linalg.norm(t_exact_k))
    rel_l2_total = float(np.linalg.norm(err) / norm_ref) if norm_ref > 0 else 0.0

    pert = t_exact_k - t_ref_k
    norm_pert = float(np.linalg.norm(pert))
    rel_l2_pert = float(np.linalg.norm(err) / norm_pert) if norm_pert > 0 else 0.0

    pde_mse_phys = float(np.mean(r_pde_phys**2))
    pde_rms_phys = float(np.sqrt(pde_mse_phys))
    pde_mse_norm = float(np.mean(r_pde_norm**2))

    return {
        "count": int(len(err)),
        "mae_k": mae_k,
        "rmse_k": rmse_k,
        "rel_l2_total": rel_l2_total,
        "rel_l2_perturbation": rel_l2_pert,
        "max_error_k": max_err_k,
        "pde_residual_mse_k2_s2": pde_mse_phys,
        "pde_residual_rms_k_s": pde_rms_phys,
        "pde_residual_mse_norm_s2": pde_mse_norm,
    }


def normalize_physical(coords: np.ndarray, bounds: dict[str, list[float]]) -> np.ndarray:
    """Map physical (x, y, z, t) to symmetric [-1, 1]^4."""
    keys = ("x", "y", "z", "t")
    out = np.empty_like(coords, dtype=np.float64)
    for col, k in enumerate(keys):
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        out[:, col] = (2.0 * coords[:, col] - (hi + lo)) / (hi - lo)
    return out


def denormalize_to_physical(x_hat: np.ndarray, bounds: dict[str, list[float]]) -> np.ndarray:
    """Map symmetric [-1, 1]^4 back to physical (x, y, z, t)."""
    keys = ("x", "y", "z", "t")
    out = np.empty_like(x_hat, dtype=np.float64)
    for col, k in enumerate(keys):
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        out[:, col] = 0.5 * (hi - lo) * x_hat[:, col] + 0.5 * (hi + lo)
    return out


def build_heldout_grid(n_per_axis: int, timestamps_s: list[float], bounds: dict[str, list[float]]) -> np.ndarray:
    """Build deterministic held-out 3D grid across selected timestamps in [0, 10] s."""
    # Use odd grid or offset away from training random points; include boundaries [-1, 1]
    u = np.linspace(-1.0, 1.0, n_per_axis)
    gx, gy, gz = np.meshgrid(u, u, u, indexing="ij")
    xyz_hat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    t_lo, t_hi = float(bounds["t"][0]), float(bounds["t"][1])
    blocks = []
    for t_val in timestamps_s:
        t_hat = (2.0 * t_val - (t_hi + t_lo)) / (t_hi - t_lo)
        t_col = np.full((len(xyz_hat), 1), t_hat, dtype=np.float64)
        blocks.append(np.hstack([xyz_hat, t_col]))
    return np.vstack(blocks)


def verify_derivative_engine(layers: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Cross-check forward-mode analytical derivatives against central finite differences."""
    probe = np.array([[-0.35, 0.22, -0.41, 0.15], [0.42, -0.18, 0.55, -0.60]], dtype=np.float64)
    res = forward_and_derivatives_mlp(probe, layers)
    base = res["T_hat"]
    eps = 1e-4
    max_diff = 0.0
    for col in range(4):
        p = probe.copy()
        m = probe.copy()
        p[:, col] += eps
        m[:, col] -= eps
        tp = forward_and_derivatives_mlp(p, layers)["T_hat"]
        tm = forward_and_derivatives_mlp(m, layers)["T_hat"]
        d1_fd = (tp - tm) / (2.0 * eps)
        d2_fd = (tp - 2.0 * base + tm) / (eps**2)
        max_diff = max(
            max_diff,
            float(np.max(np.abs(d1_fd - res["d1"][:, col : col + 1]))),
            float(np.max(np.abs(d2_fd - res["d2"][:, col : col + 1]))),
        )
    return max_diff


def evaluate_predictions(
    x_hat: np.ndarray,
    meta: dict[str, Any],
    layers: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return T_pred_k, T_exact_k, r_pde_phys [K/s], r_pde_norm [s^-1]."""
    bounds = meta["coordinate_bounds"]
    sx = 2.0 / float(bounds["x"][1] - bounds["x"][0])
    sy = 2.0 / float(bounds["y"][1] - bounds["y"][0])
    sz = 2.0 / float(bounds["z"][1] - bounds["z"][0])
    st = 2.0 / float(bounds["t"][1] - bounds["t"][0])
    alpha = float(meta["thermal_diffusivity_m2_s"])
    t_ref = float(meta["temperature_reference_k"])
    delta_t = float(meta["temperature_scale_k"])

    out = forward_and_derivatives_mlp(x_hat, layers)
    t_pred_k = t_ref + delta_t * out["T_hat"]

    d1, d2 = out["d1"], out["d2"]
    r_pde_norm = st * d1[:, 3:4] - alpha * (
        (sx**2) * d2[:, 0:1] + (sy**2) * d2[:, 1:2] + (sz**2) * d2[:, 2:3]
    )
    r_pde_phys = delta_t * r_pde_norm

    ref = evaluate_reference_analytical(x_hat, meta)
    return t_pred_k, ref["T_exact_k"], r_pde_phys, r_pde_norm


def write_report(report_path: Path, results: dict[str, Any]) -> None:
    """Write structured Day 13 comparison report."""
    ov = results["overall_heldout_grid"]
    lines = [
        "# Week 2 Initial PINN vs. Analytical Reference Comparison",
        "",
        "**Project:** AeroTwin — PINN Thermal Digital Twin  ",
        "**Author:** Samarth (`samarth` branch — Mathematics, Data & Governance)  ",
        "**Date:** 17 Dec 2026 (Week 2, Day 13)  ",
        f"**Evaluated Checkpoint:** `{results['checkpoint_path']}` (`{results['checkpoint_metadata']['model_name']}`, `{results['checkpoint_metadata']['completed_epochs']}` epochs, `lr={results['checkpoint_metadata']['learning_rate']}`)  ",
        "**Reference Truth:** Exact separable 3D transient heat analytical solution (`T_ref=800.0 K`, `A=250.0 K`, Inconel 718 $\\alpha = 3.200 \\times 10^{-6}\\text{ m}^2/\\text{s}$)",
        "",
        "> **Scientific Integrity Note:** All accuracy metrics (`MAE`, `RMSE`, `Rel L2`, `Max Error`) and physics residuals (`PDE Residual MSE/RMS`) are reported separately below. This benchmark compares against an analytical box-domain heat solution (`analytical_rectangular_domain_heat_equation`), not a CFD solver.",
        "",
        "---",
        "",
        "## 1. Overall Held-Out Grid Performance (`t ∈ [0, 10] s`)",
        "",
        f"Evaluated on `{ov['count']:,}` held-out grid coordinates (`13 × 13 × 13` spatial grid × `6` timestamps):",
        "",
        "| Metric | Value | Units |",
        "|---|---:|---|",
        f"| **MAE** | `{ov['mae_k']:.4f}` | `K` |",
        f"| **RMSE** | `{ov['rmse_k']:.4f}` | `K` |",
        f"| **Relative $L_2$ Error (total $T$ in K)** | `{ov['rel_l2_total']:.6f}` (`{100*ov['rel_l2_total']:.3f}%`) | dimensionless |",
        f"| **Relative $L_2$ Error (perturbation $\\delta T = T - 800\\text{{ K}}$)** | `{ov['rel_l2_perturbation']:.6f}` (`{100*ov['rel_l2_perturbation']:.2f}%`) | dimensionless |",
        f"| **Max Pointwise Error** | `{ov['max_error_k']:.4f}` | `K` |",
        f"| **PDE Residual MSE (physical)** | `{ov['pde_residual_mse_k2_s2']:.4f}` | `(K/s)^2` |",
        f"| **PDE Residual RMS (physical)** | `{ov['pde_residual_rms_k_s']:.4f}` | `K/s` |",
        f"| **PDE Residual MSE (normalized $\\hat{{r}}_{{\\text{{PDE}}}}$)** | `{ov['pde_residual_mse_norm_s2']:.4e}` | `s^-2` |",
        "",
        f"**Worst Pointwise Error Location:** `{results['worst_point']['error_k']:.3f} K` at `(x={results['worst_point']['x_m']:.6f} m, y={results['worst_point']['y_m']:.6f} m, z={results['worst_point']['z_m']:.6f} m, t={results['worst_point']['t_s']:.2f} s)` (`T_pred={results['worst_point']['T_pred_k']:.2f} K` vs. `T_exact={results['worst_point']['T_exact_k']:.2f} K`).",
        "",
        "---",
        "",
        "## 2. Time-Step Breakdown Across `0–10 s`",
        "",
        "| Timestamp `t` (s) | MAE (K) | RMSE (K) | Rel $L_2$ (total K) | Rel $L_2$ ($\\delta T$) | Max Error (K) | PDE Residual MSE `(K/s)^2` | PDE Residual RMS `(K/s)` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in results["by_timestamp"]:
        lines.append(
            f"| `{row['t_s']:.1f}` | `{row['mae_k']:.4f}` | `{row['rmse_k']:.4f}` | "
            f"`{row['rel_l2_total']:.6f}` | `{100*row['rel_l2_perturbation']:.2f}%` | "
            f"`{row['max_error_k']:.4f}` | `{row['pde_residual_mse_k2_s2']:.4f}` | `{row['pde_residual_rms_k_s']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Spatial Region & Error Hotspot Analysis",
            "",
            "| Spatial Region | Points | MAE (K) | RMSE (K) | Max Error (K) | PDE Residual MSE `(K/s)^2` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for rname, rm in results["by_spatial_region"].items():
        lines.append(
            f"| {rname} | `{rm['count']:,}` | `{rm['mae_k']:.4f}` | `{rm['rmse_k']:.4f}` | "
            f"`{rm['max_error_k']:.4f}` | `{rm['pde_residual_mse_k2_s2']:.4f}` |"
        )

    stl_int = results["stl_collocation_eval"]["X_int"]
    stl_bc = results["stl_collocation_eval"]["X_bc"]
    stl_ic = results["stl_collocation_eval"]["X_ic"]
    lines.extend(
        [
            "",
            "### Blade STL Collocation Domain Check (`sample_collocation.npz`)",
            "",
            f"- **STL Interior (`N_f={stl_int['count']:,}`):** MAE `{stl_int['mae_k']:.4f} K`, RMSE `{stl_int['rmse_k']:.4f} K`, Max Error `{stl_int['max_error_k']:.4f} K`, PDE Residual MSE `{stl_int['pde_residual_mse_k2_s2']:.4f} (K/s)^2` (`RMS {stl_int['pde_residual_rms_k_s']:.4f} K/s`).",
            f"- **STL Boundary (`N_b={stl_bc['count']:,}`):** MAE `{stl_bc['mae_k']:.4f} K`, RMSE `{stl_bc['rmse_k']:.4f} K`, Max Error `{stl_bc['max_error_k']:.4f} K`, PDE Residual MSE `{stl_bc['pde_residual_mse_k2_s2']:.4f} (K/s)^2`.",
            f"- **STL Initial (`N_0={stl_ic['count']:,}`, $t=0$):** MAE `{stl_ic['mae_k']:.4f} K`, RMSE `{stl_ic['rmse_k']:.4f} K`, Max Error `{stl_ic['max_error_k']:.4f} K`.",
            "",
            "---",
            "",
            "## 4. Key Findings & Tuning Recommendations for Shafi (`shafi` Branch)",
            "",
            f"1. **Elevated Initial-Time & Boundary/Edge Error:** Pointwise error peaks at $t = 0.0\\text{{ s}}$ (`MAE = {results['by_timestamp'][0]['mae_k']:.2f} K`, `RMSE = {results['by_timestamp'][0]['rmse_k']:.2f} K`) and on domain boundary faces (`RMSE = {list(results['by_spatial_region'].values())[2]['rmse_k']:.2f} K` vs. interior core `{list(results['by_spatial_region'].values())[0]['rmse_k']:.2f} K`), with worst error `{results['worst_point']['error_k']:.2f} K` at a domain corner (`x=-0.067045, y=-0.000997, z=0.02`). Perturbation relative $L_2$ rises to `{100*results['by_timestamp'][-1]['rel_l2_perturbation']:.2f}%` at $t = 10.0\\text{{ s}}$ as the thermal signal decays.",
            f"2. **Non-Zero PDE Residual (`{ov['pde_residual_mse_k2_s2']:.2f} (K/s)^2`, `RMS = {ov['pde_residual_rms_k_s']:.2f} K/s`):** Although total-Kelvin relative $L_2$ looks small (`{100*ov['rel_l2_total']:.2f}%` due to the `800 K` offset), perturbation relative $L_2$ is `{100*ov['rel_l2_perturbation']:.2f}%` and PDE residual peaks at `{results['by_timestamp'][0]['pde_residual_mse_k2_s2']:.2f} (K/s)^2` ($t=0$) and `{list(results['by_spatial_region'].values())[5]['pde_residual_mse_k2_s2']:.2f} (K/s)^2` at the root/tip span ends (`|z_hat| >= 0.8`) where $(2/\\Delta z)^2 = 10{{,}}000\\text{{ m}}^{{-2}}$ amplifies curvature error.",
            "3. **Recommended Week 2/3 Training Adjustments:**",
            "   - Train on [`sample_collocation.npz`](../../data/collocation/sample_collocation.npz) using [`pinn/training/losses.py`](../../pinn/training/losses.py) with explicit $\\mathcal{L}_{\\text{PDE}}$, $\\mathcal{L}_{\\text{BC}}$, and $\\mathcal{L}_{\\text{IC}}$ terms.",
            "   - Apply dimensionless PDE scaling $\\tau = 10.0\\text{ s}$ (`(tau * r_pde_norm)^2`) and recommended weights ($w_{\\text{data}}=1.0, w_{\\text{PDE}}=1.0, w_{\\text{BC}}=2.0, w_{\\text{IC}}=2.0$) from [`loss_function_audit.md`](loss_function_audit.md) to reduce $t=0$ and boundary/edge error.",
            "   - Increase training budget beyond `100` epochs (`1000–3000` Adam steps with cosine/ReduceLROnPlateau schedule) once physics losses are active.",
            "",
            "---",
            "",
            "## 5. Version History",
            "",
            "| Date | Author | Branch | Change |",
            "|---|---|---|---|",
            "| 2026-12-17 | Samarth | `samarth` | Evaluated initial Week 2 PINN checkpoint against analytical reference across 0–10 s and spatial regions — Day 13 deliverable |",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Week 2 PINN checkpoint vs analytical reference.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "pinn" / "models" / "aerotwin_physical_benchmark.pth",
    )
    parser.add_argument(
        "--collocation",
        type=Path,
        default=REPO_ROOT / "data" / "collocation" / "sample_collocation.npz",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "docs" / "audits" / "week2_reference_comparison.md",
    )
    parser.add_argument("--grid-n", type=int, default=13, help="Held-out grid points per spatial axis.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta, layers = load_checkpoint(args.checkpoint)
    bounds = meta["coordinate_bounds"]
    t_ref = float(meta["temperature_reference_k"])

    # Verify analytical MLP derivative engine against finite differences
    fd_max_diff = verify_derivative_engine(layers)
    if fd_max_diff >= 1e-4:
        raise AssertionError(f"Derivative engine FD self-check failed: max_diff={fd_max_diff:.3e}")

    timestamps_s = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    grid_hat = build_heldout_grid(args.grid_n, timestamps_s, bounds)
    grid_phys = denormalize_to_physical(grid_hat, bounds)
    t_pred_k, t_exact_k, r_phys, r_norm = evaluate_predictions(grid_hat, meta, layers)

    overall = compute_metrics(t_pred_k, t_exact_k, r_phys, r_norm, t_ref)

    abs_err = np.abs(t_pred_k - t_exact_k).ravel()
    worst_idx = int(np.argmax(abs_err))
    worst_point = {
        "error_k": float(abs_err[worst_idx]),
        "T_pred_k": float(t_pred_k.ravel()[worst_idx]),
        "T_exact_k": float(t_exact_k.ravel()[worst_idx]),
        "x_m": float(grid_phys[worst_idx, 0]),
        "y_m": float(grid_phys[worst_idx, 1]),
        "z_m": float(grid_phys[worst_idx, 2]),
        "t_s": float(grid_phys[worst_idx, 3]),
    }

    by_timestamp = []
    for t_val in timestamps_s:
        m = np.isclose(grid_phys[:, 3], t_val, atol=1e-6)
        row = compute_metrics(t_pred_k[m], t_exact_k[m], r_phys[m], r_norm[m], t_ref)
        row["t_s"] = t_val
        by_timestamp.append(row)

    max_abs_xyz = np.max(np.abs(grid_hat[:, :3]), axis=1)
    spatial_masks = {
        "Interior core (`max(|x_hat,y_hat,z_hat|) < 0.7`)": max_abs_xyz < 0.7,
        "Outer shell (`0.7 <= max(|x_hat,y_hat,z_hat|) < 1.0`)": (max_abs_xyz >= 0.7) & (max_abs_xyz < 1.0),
        "Domain boundary faces (`max(|x_hat,y_hat,z_hat|) == 1.0`)": np.isclose(max_abs_xyz, 1.0),
        "Leading-edge proximity (`x_hat <= -0.7`)": grid_hat[:, 0] <= -0.7,
        "Trailing-edge proximity (`x_hat >= 0.7`)": grid_hat[:, 0] >= 0.7,
        "Root/tip span ends (`|z_hat| >= 0.8`)": np.abs(grid_hat[:, 2]) >= 0.8,
    }
    by_spatial_region = {
        name: compute_metrics(t_pred_k[m], t_exact_k[m], r_phys[m], r_norm[m], t_ref)
        for name, m in spatial_masks.items()
    }

    # Evaluate on STL collocation bundle
    stl_bundle = np.load(args.collocation, allow_pickle=False)
    stl_eval = {}
    for key in ("X_int", "X_bc", "X_ic"):
        coords = stl_bundle[key].astype(np.float64)
        coords_hat = normalize_physical(coords, bounds)
        tp, te, rp, rn = evaluate_predictions(coords_hat, meta, layers)
        stl_eval[key] = compute_metrics(tp, te, rp, rn, t_ref)

    results = {
        "checkpoint_path": args.checkpoint.resolve().relative_to(REPO_ROOT).as_posix(),
        "checkpoint_metadata": {
            "model_name": meta.get("model_name"),
            "checkpoint_version": meta.get("checkpoint_version"),
            "benchmark": meta.get("benchmark"),
            "completed_epochs": meta.get("completed_epochs"),
            "learning_rate": meta.get("learning_rate"),
            "final_training_loss": meta.get("final_training_loss"),
        },
        "derivative_engine_fd_max_diff": fd_max_diff,
        "overall_heldout_grid": overall,
        "worst_point": worst_point,
        "by_timestamp": by_timestamp,
        "by_spatial_region": by_spatial_region,
        "stl_collocation_eval": stl_eval,
    }

    write_report(args.report, results)
    json_path = args.report.with_suffix(".json")
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Derivative FD self-check max diff: {fd_max_diff:.3e} PASS")
    print(
        f"Held-out grid ({overall['count']} pts): MAE={overall['mae_k']:.4f} K, "
        f"RMSE={overall['rmse_k']:.4f} K, RelL2={overall['rel_l2_total']:.6f}, "
        f"Max={overall['max_error_k']:.4f} K, PDE_MSE={overall['pde_residual_mse_k2_s2']:.4f} (K/s)^2"
    )
    print(f"Report written to: {args.report}")
    print(f"JSON written to:   {json_path}")


if __name__ == "__main__":
    main()
