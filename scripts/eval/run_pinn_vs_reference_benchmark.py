#!/usr/bin/env python3
"""
AeroTwin — Reproducible PINN vs. Analytical Reference Evaluation Script
Week 4, Day 23 Deliverable (`samarth` branch).

Deterministically evaluates one or more saved PINN checkpoints against the SHA-256
locked Week 4 frozen validation sets (`data/benchmarks/frozen_validation_sets.npz`),
reporting:
  - Separated SOP accuracy metrics (`sensor_mse`, `pde_residual_mse`, `bc_error`,
    `ic_error`, `reference_mae/rmse/max/rel_l2`, deduplicated STL mesh error,
    and optional inverse conductivity `k` recovery error)
  - Per-timestamp (`0..10 s` at `1 s` steps) accuracy & bounds telemetry
  - CPU vs. GPU inference latency (`min`, `median`/`p50`, `p95`, `p99`, `max`,
    `throughput_pts_per_s`) across batch sizes `[1, 32, 256, 1000, 2360, 5000, 20000]`
  - Memory telemetry (CUDA `max_memory_allocated/reserved` when running on GPU;
    process RSS / `tracemalloc` on CPU; honest NumPy fallback flag when PyTorch
    is absent locally)
  - Structured JSON + tidy CSV exports conforming to
    `docs/benchmarks/benchmark_export_schema.json` and Shahab's frontend
    `ComparisonChart.jsx` / `comparisonData.js` schema.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any
import zipfile

import numpy as np

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    psutil = None

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
except ImportError:  # pragma: no cover - CPU NumPy fallback when torch is absent
    torch = None
    nn = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.compare_week2_pinn_reference import (  # noqa: E402
    _NumpyCheckpointUnpickler,
    compute_metrics as compute_ref_metrics,
    forward_and_derivatives_mlp as forward_and_derivatives_numpy,
)

BENCHMARK_PROVENANCE_TAG = "analytical_heat_benchmark_not_cfd"
BENCHMARK_PROVENANCE_NOTICE = (
    "Exact analytical solution to the 3D transient heat equation over the bounding box "
    "(not full Navier-Stokes CFD or experimental rig telemetry)."
)
DEFAULT_BATCH_SIZES = (1, 32, 256, 1000, 2360, 5000, 20000)
CSV_COLUMNS = [
    "model_id",
    "device",
    "t_s",
    "reference_mae_k",
    "reference_rmse_k",
    "reference_max_k",
    "pde_residual_mse_k2_s2",
    "bc_mae_k",
    "ic_mae_k",
    "probe_centroid_pred_k",
    "probe_centroid_exact_k",
    "batch_2360_median_ms",
    "peak_vram_mb",
    "benchmark_label",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch PRNG seeds for deterministic evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _linear_percentile(sorted_vals: list[float], fraction: float) -> float:
    """Linearly interpolated percentile matching scripts/perf/profile_prediction_api.py."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * fraction
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    weight = pos - lo
    return float(sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight)


def summarize_latencies(samples_ms: list[float], batch_size: int) -> dict[str, float | int]:
    """Compute min, median (p50), p95, p99, max latency [ms] and throughput."""
    ordered = sorted(float(x) for x in samples_ms)
    median_ms = _linear_percentile(ordered, 0.50)
    return {
        "batch_size": int(batch_size),
        "min_ms": float(ordered[0]),
        "median_ms": median_ms,
        "p95_ms": _linear_percentile(ordered, 0.95),
        "p99_ms": _linear_percentile(ordered, 0.99),
        "max_ms": float(ordered[-1]),
        "throughput_pts_per_s": float(batch_size / (median_ms / 1000.0)) if median_ms > 0.0 else 0.0,
    }


def load_frozen_validation(
    frozen_npz: Path,
    frozen_json: Path,
    *,
    verify_hash: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load locked NPZ validation bundle and verify SHA-256 against frozen_validation_split.json."""
    split_cfg = json.loads(frozen_json.read_text(encoding="utf-8"))
    actual_sha = sha256_file(frozen_npz)
    expected_sha = split_cfg.get("locked_npz_sha256", "")
    if verify_hash and actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {frozen_npz}: got {actual_sha}, expected {expected_sha} from {frozen_json}"
        )
    bundle = np.load(frozen_npz, allow_pickle=False)
    arrays = {k: bundle[k] for k in bundle.files}
    split_cfg["verified_sha256"] = actual_sha
    return arrays, split_cfg


def _load_state_dict_numpy(ckpt_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load PyTorch .pth dict via NumPy ZIP unpickler when torch is absent."""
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
    sd = {k: np.asarray(v) for k, v in ckpt["model_state_dict"].items()}
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return meta, sd


def _safe_relpath(path: Path) -> str:
    """Return REPO_ROOT-relative POSIX path if inside repo, else normalized absolute path."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def extract_model_layers_and_meta(checkpoint_path: Path) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]], float | None]:
    """
    Extract metadata, linear-layer weights, and optional inverse k_hat from a .pth checkpoint.
    Handles AeroTwinModel (`network.*`), InverseAeroTwinPINN (`field_model.network.*`),
    and AeroTwinPINN/BasicHeatNN (`output_offset` / `output_scale`).
    """
    if torch is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        sd = {k: v.detach().cpu().numpy() for k, v in ckpt["model_state_dict"].items()}
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    else:
        meta, sd = _load_state_dict_numpy(checkpoint_path)

    if any(k.startswith("field_model.network.") for k in sd):
        prefix = "field_model.network."
    elif any(k.startswith("network.") for k in sd):
        prefix = "network."
    else:
        prefix = "net.network." if any(k.startswith("net.network.") for k in sd) else "network."

    idxs = sorted({int(k[len(prefix) :].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
    if not idxs:
        raise KeyError(f"Could not extract MLP weight layers from checkpoint {checkpoint_path} (keys={list(sd.keys())[:6]})")
    layers = [(sd[f"{prefix}{i}.weight"].astype(np.float64), sd[f"{prefix}{i}.bias"].astype(np.float64)) for i in idxs]

    k_hat: float | None = None
    if "k_hat_w_mk" in meta:
        k_hat = float(meta["k_hat_w_mk"])
    elif "conductivity.theta_k" in sd:
        theta_k = float(np.asarray(sd["conductivity.theta_k"]).ravel()[0])
        sig = 1.0 / (1.0 + float(np.exp(-np.clip(theta_k, -35.0, 35.0))))
        k_hat = float(5.0 + 35.0 * sig)

    # Normalize affine metadata keys across AeroTwinModel and AeroTwinPINN/BasicHeatNN
    if "output_offset" in meta and "temperature_reference_k" not in meta:
        meta["temperature_reference_k"] = float(meta["output_offset"])
    if "output_scale" in meta and "temperature_scale_k" not in meta:
        meta["temperature_scale_k"] = float(meta["output_scale"])
    return meta, layers, k_hat


def _build_torch_mlp(layers: list[tuple[np.ndarray, np.ndarray]], device: str) -> Any:
    """Reconstruct a PyTorch Sequential Tanh MLP from extracted checkpoint layers."""
    mods: list[Any] = []
    for i, (w, b) in enumerate(layers):
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(w, dtype=torch.float32))
            lin.bias.copy_(torch.tensor(b, dtype=torch.float32))
        mods.append(lin)
        if i < len(layers) - 1:
            mods.append(nn.Tanh())
    net = nn.Sequential(*mods).to(device)
    net.eval()
    return net


def _forward_mlp_numpy(x_hat: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Fast forward-only Tanh MLP evaluation in NumPy (matches AeroTwinModel.forward)."""
    h = x_hat.astype(np.float64)
    for w, b in layers[:-1]:
        h = np.tanh(h @ w.T + b)
    w_out, b_out = layers[-1]
    return h @ w_out.T + b_out


def evaluate_inputs(
    x_hat: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray]],
    meta: dict[str, Any],
    *,
    device: str = "cpu",
    compute_derivatives: bool = False,
    torch_model: Any | None = None,
) -> dict[str, np.ndarray]:
    """
    Evaluate model predictions (in Kelvin) and optional physical 1st/2nd derivatives
    on normalized `[-1, 1]^4` coordinates using either PyTorch (CPU/CUDA) or NumPy.
    """
    t_ref = float(meta.get("temperature_reference_k", meta.get("output_offset", 800.0)))
    d_t = float(meta.get("temperature_scale_k", meta.get("output_scale", 500.0)))
    bounds = meta["coordinate_bounds"]
    sx = 2.0 / float(bounds["x"][1] - bounds["x"][0])
    sy = 2.0 / float(bounds["y"][1] - bounds["y"][0])
    sz = 2.0 / float(bounds["z"][1] - bounds["z"][0])
    st = 2.0 / float(bounds["t"][1] - bounds["t"][0])
    alpha = float(meta.get("thermal_diffusivity_m2_s", 3.2e-6))

    if torch is not None and torch_model is not None:
        if not compute_derivatives:
            with torch.inference_mode():
                x_t = torch.tensor(x_hat, dtype=torch.float32, device=device)
                t_hat = torch_model(x_t).detach().cpu().numpy().astype(np.float64)
            return {"T_pred_k": t_ref + d_t * t_hat}

        x_t = torch.tensor(x_hat, dtype=torch.float32, device=device, requires_grad=True)
        t_hat = torch_model(x_t)
        grad1 = torch.autograd.grad(t_hat.sum(), x_t, create_graph=True)[0]
        dt_hat = grad1[:, 3:4]
        lap_hat = torch.zeros_like(dt_hat)
        for col, scale in ((0, sx), (1, sy), (2, sz)):
            g_col = grad1[:, col : col + 1]
            g2_col = torch.autograd.grad(g_col.sum(), x_t, retain_graph=(col < 2))[0][:, col : col + 1]
            lap_hat = lap_hat + (scale**2) * g2_col

        r_norm_s = (st * dt_hat - alpha * lap_hat).detach().cpu().numpy().astype(np.float64)
        t_hat_np = t_hat.detach().cpu().numpy().astype(np.float64)
        return {
            "T_pred_k": t_ref + d_t * t_hat_np,
            "r_pde_norm_s": r_norm_s,
            "r_pde_phys_k_s": d_t * r_norm_s,
        }

    # Pure-NumPy fallback via fast forward pass or exact Tanh differentiation
    if not compute_derivatives:
        return {"T_pred_k": t_ref + d_t * _forward_mlp_numpy(x_hat, layers)}

    out = forward_and_derivatives_numpy(x_hat, layers)
    t_pred_k = t_ref + d_t * out["T_hat"]

    d1_hat = out["d1"]
    d2_hat = out["d2"]
    du_dt_hat = st * d1_hat[:, 3:4]
    lap_hat = (sx**2) * d2_hat[:, 0:1] + (sy**2) * d2_hat[:, 1:2] + (sz**2) * d2_hat[:, 2:3]
    r_norm_s = du_dt_hat - alpha * lap_hat
    return {
        "T_pred_k": t_pred_k,
        "r_pde_norm_s": r_norm_s,
        "r_pde_phys_k_s": d_t * r_norm_s,
    }


def benchmark_inference_latency(
    checkpoint_path: Path,
    layers: list[tuple[np.ndarray, np.ndarray]],
    *,
    device: str,
    batch_sizes: tuple[int, ...],
    warmup: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Measure model load time, per-batch inference latencies (p50/p95/p99), and peak memory."""
    rng = np.random.default_rng(seed)
    rss_before = psutil.Process(os.getpid()).memory_info().rss if psutil is not None else 0
    tracemalloc.start()

    t_load0 = time.perf_counter()
    loaded_meta, loaded_layers, _ = extract_model_layers_and_meta(checkpoint_path)
    _ = loaded_meta
    if torch is not None:
        torch_model = _build_torch_mlp(loaded_layers, device)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
    else:
        torch_model = None
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    batch_stats: list[dict[str, float | int]] = []
    peak_vram_alloc_mb = 0.0
    peak_vram_res_mb = 0.0

    for bsz in batch_sizes:
        x_np = rng.uniform(-1.0, 1.0, size=(bsz, 4)).astype(np.float32)
        if torch is not None and torch_model is not None:
            x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            with torch.inference_mode():
                for _ in range(warmup):
                    _ = torch_model(x_t)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(device)
                samples_ms: list[float] = []
                for _ in range(repeats):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _ = torch_model(x_t)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize(device)
                    samples_ms.append((time.perf_counter() - t0) * 1000.0)
            if device.startswith("cuda"):
                peak_vram_alloc_mb = max(peak_vram_alloc_mb, torch.cuda.max_memory_allocated(device) / (1024.0**2))
                peak_vram_res_mb = max(peak_vram_res_mb, torch.cuda.max_memory_reserved(device) / (1024.0**2))
        else:
            x_f64 = x_np.astype(np.float64)
            for _ in range(warmup):
                _ = _forward_mlp_numpy(x_f64, layers)
            samples_ms = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = _forward_mlp_numpy(x_f64, layers)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)

        batch_stats.append(summarize_latencies(samples_ms, bsz))

    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = psutil.Process(os.getpid()).memory_info().rss if psutil is not None else 0
    rss_delta_mb = (rss_after - rss_before) / (1024.0**2) if psutil is not None else 0.0

    return {
        "warmup_repeats": warmup,
        "timed_repeats": repeats,
        "model_load_ms_once": round(load_ms, 4),
        "peak_vram_allocated_mb": round(peak_vram_alloc_mb, 4),
        "peak_vram_reserved_mb": round(peak_vram_res_mb, 4),
        "rss_delta_mb": round(rss_delta_mb, 4),
        "python_traced_peak_mb": round(py_peak_bytes / (1024.0**2), 4),
        "batch_latencies": batch_stats,
    }


def normalize_coords_from_bounds(coords: np.ndarray, bounds: dict[str, Any]) -> np.ndarray:
    """Normalize physical (x, y, z, t) coordinates into [-1, 1]^4."""
    out = np.empty_like(coords, dtype=np.float64)
    for col, key in enumerate(("x", "y", "z", "t")):
        lo, hi = float(bounds[key][0]), float(bounds[key][1])
        out[:, col] = (2.0 * coords[:, col] - (hi + lo)) / (hi - lo)
    return out


def compute_split_errors(t_pred_k: np.ndarray, t_exact_k: np.ndarray) -> dict[str, float]:
    """Compute MSE, MAE, RMSE, and Max pointwise error [K] on a coordinate split."""
    err = t_pred_k.ravel() - t_exact_k.ravel()
    return {
        "mse_k2": float(np.mean(err**2)),
        "mae_k": float(np.mean(np.abs(err))),
        "rmse_k": float(np.sqrt(np.mean(err**2))),
        "max_k": float(np.max(np.abs(err))),
    }


def evaluate_checkpoint(
    *,
    model_id: str,
    label: str,
    checkpoint_path: Path,
    arrays: dict[str, np.ndarray],
    device: str,
    sensor_npz: Path | None,
    batch_sizes: tuple[int, ...],
    warmup: int,
    repeats: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a checkpoint across all frozen validation splits and latency tiers."""
    if device.startswith("cuda") and (torch is None or not torch.cuda.is_available()):
        raise RuntimeError("--device cuda requested, but CUDA PyTorch is unavailable in this Python environment.")

    meta, layers, k_hat_ckpt = extract_model_layers_and_meta(checkpoint_path)
    bounds = meta["coordinate_bounds"]
    t_ref = float(meta.get("temperature_reference_k", meta.get("output_offset", 800.0)))
    tau = float(bounds["t"][1] - bounds["t"][0])
    torch_model = _build_torch_mlp(layers, device) if torch is not None else None
    backend_engine = "pytorch" if torch_model is not None else "numpy_fallback"

    # 1. Held-out interior split -> PDE residual + interior accuracy
    int_res = evaluate_inputs(
        arrays["X_val_int_hat"], layers, meta, device=device, compute_derivatives=True, torch_model=torch_model
    )
    int_errs = compute_split_errors(int_res["T_pred_k"], arrays["T_val_int_exact"])
    r_norm_s = int_res["r_pde_norm_s"].ravel()
    r_phys_k_s = int_res["r_pde_phys_k_s"].ravel()
    pde_mse_k2_s2 = float(np.mean(r_phys_k_s**2))
    pde_rms_k_s = float(np.sqrt(pde_mse_k2_s2))
    pde_mse_norm_s2 = float(np.mean(r_norm_s**2))
    pde_dimless = float(np.mean((tau * r_norm_s) ** 2))

    # 2. Held-out BC split -> global + per-region (airfoil/root/tip)
    bc_res = evaluate_inputs(arrays["X_val_bc_hat"], layers, meta, device=device, torch_model=torch_model)
    bc_errs = compute_split_errors(bc_res["T_pred_k"], arrays["T_val_bc_exact"])
    bc_mask = arrays["val_bc_mask"]
    bc_regions: dict[str, dict[str, float]] = {}
    for code, rname in ((0, "airfoil"), (1, "root"), (2, "tip")):
        sel = bc_mask == code
        bc_regions[rname] = compute_split_errors(bc_res["T_pred_k"][sel], arrays["T_val_bc_exact"][sel])

    # 3. Held-out IC split (t = 0 s)
    ic_res = evaluate_inputs(arrays["X_val_ic_hat"], layers, meta, device=device, torch_model=torch_model)
    ic_errs = compute_split_errors(ic_res["T_pred_k"], arrays["T_val_ic_exact"])

    # 4. Full 4D analytical grid (`X_val_grid` = 14,641 pts across 0..10 s)
    grid_res = evaluate_inputs(
        arrays["X_val_grid_hat"], layers, meta, device=device, compute_derivatives=True, torch_model=torch_model
    )
    grid_summary = compute_ref_metrics(
        grid_res["T_pred_k"],
        arrays["T_val_grid_exact"],
        grid_res["r_pde_phys_k_s"],
        grid_res["r_pde_norm_s"],
        t_ref,
    )

    # Per-timestep grid + mesh accuracy & bounds across `0..10 s`
    grid_t = arrays["X_val_grid"][:, 3]
    timestamps = [float(t) for t in arrays["val_playback_timestamps_s"]]
    mesh_xyz = arrays["val_mesh_xyz"]
    mesh_t_exact = arrays["T_val_mesh_exact"]

    all_mesh_preds: list[np.ndarray] = []
    per_timestep_series: list[dict[str, float]] = []
    below_800k_count = 0
    violations_300_1300 = 0

    for ti, t_val in enumerate(timestamps):
        g_mask = np.isclose(grid_t, t_val, atol=1e-6)
        g_sub = compute_split_errors(grid_res["T_pred_k"][g_mask], arrays["T_val_grid_exact"][g_mask])

        m_coords = np.column_stack([mesh_xyz, np.full(len(mesh_xyz), t_val, dtype=np.float64)])
        m_hat = normalize_coords_from_bounds(m_coords, bounds)
        m_pred = evaluate_inputs(m_hat, layers, meta, device=device, torch_model=torch_model)["T_pred_k"].ravel()
        all_mesh_preds.append(m_pred)

        below_800k_count += int(np.sum(m_pred < 800.0))
        violations_300_1300 += int(np.sum((m_pred < 300.0) | (m_pred > 1300.0)))

        per_timestep_series.append(
            {
                "t_s": t_val,
                "mae_k": round(g_sub["mae_k"], 6),
                "rmse_k": round(g_sub["rmse_k"], 6),
                "max_err_k": round(g_sub["max_k"], 6),
                "pred_min_k": round(float(np.min(m_pred)), 4),
                "pred_max_k": round(float(np.max(m_pred)), 4),
                "exact_min_k": round(float(np.min(mesh_t_exact[ti])), 4),
                "exact_max_k": round(float(np.max(mesh_t_exact[ti])), 4),
            }
        )

    mesh_pred_mat = np.vstack(all_mesh_preds)
    mesh_errs = compute_split_errors(mesh_pred_mat, mesh_t_exact)

    # 5. Probe curves (root_near, blade_interior_centroid, tip_near) + Shahab chart format
    probe_res = evaluate_inputs(arrays["X_val_probes_hat"], layers, meta, device=device, torch_model=torch_model)
    probe_pred = probe_res["T_pred_k"].ravel()
    probe_exact = arrays["T_val_probes_exact"].ravel()
    probe_ids = arrays["val_probe_ids"].ravel()
    probe_coords = arrays["X_val_probes"]
    probe_names = {
        0: "0_root_near_interior",
        1: "1_blade_interior_centroid",
        2: "2_tip_near_interior",
    }

    probe_curves: list[dict[str, Any]] = []
    frontend_datasets: dict[str, Any] = {}
    centroid_points: list[dict[str, float]] = []

    for pid, pname in probe_names.items():
        pm = probe_ids == pid
        pts_t = probe_coords[pm, 3]
        pts_pred = probe_pred[pm]
        pts_exact = probe_exact[pm]
        xyz = probe_coords[pm][0, :3]

        pts_plan = [
            {"x": float(t_v), "predicted_k": float(p_v), "reference_k": float(r_v)}
            for t_v, p_v, r_v in zip(pts_t, pts_pred, pts_exact)
        ]
        probe_curves.append({"probe_id": pname, "points": pts_plan})
        if pid == 1:
            centroid_points = pts_plan

        frontend_datasets[pname] = {
            "id": pname,
            "label": pname.replace("_", " ").title(),
            "locationLabel": f"({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}) m",
            "xLabel": "Time",
            "xUnit": "s",
            "yLabel": "Temperature",
            "pinnUnit": "K",
            "referenceUnit": "K",
            "pinnCoordinates": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])},
            "referenceCoordinates": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])},
            "pinnBenchmarkId": str(meta.get("benchmark", "analytical_rectangular_domain_heat_equation")),
            "referenceBenchmarkId": "analytical_rectangular_domain_heat_equation",
            "checkpoint": _safe_relpath(checkpoint_path),
            "epochs": int(meta["completed_epochs"]) if "completed_epochs" in meta else None,
            "provenanceTag": BENCHMARK_PROVENANCE_TAG,
            "pinnSeries": [
                {
                    "t": float(t_v),
                    "y": float(p_v),
                    "stepMaeK": per_timestep_series[idx]["mae_k"],
                    "stepRmseK": per_timestep_series[idx]["rmse_k"],
                }
                for idx, (t_v, p_v) in enumerate(zip(pts_t, pts_pred))
            ],
            "referenceSeries": [{"t": float(t_v), "y": float(r_v)} for t_v, r_v in zip(pts_t, pts_exact)],
        }

    # 6. Optional sensor MSE & inverse k accuracy
    sensor_mse_k2: float | None = None
    sensor_mae_k: float | None = None
    k_true_val: float | None = float(arrays["k_true"][0]) if "k_true" in arrays else None
    if sensor_npz is not None and sensor_npz.exists():
        sens = np.load(sensor_npz, allow_pickle=False)
        k_true_val = float(sens["k_true"][0])
        s_hat = normalize_coords_from_bounds(sens["X_obs"].astype(np.float64), bounds)
        s_pred = evaluate_inputs(s_hat, layers, meta, device=device, torch_model=torch_model)["T_pred_k"].ravel()
        s_obs = sens["T_obs"].astype(np.float64).ravel()
        sensor_mse_k2 = float(np.mean((s_pred - s_obs) ** 2))
        sensor_mae_k = float(np.mean(np.abs(s_pred - s_obs)))

    k_abs_err = abs(k_hat_ckpt - k_true_val) if (k_hat_ckpt is not None and k_true_val is not None) else None
    k_rel_err = (k_abs_err / k_true_val * 100.0) if (k_abs_err is not None and k_true_val) else None

    # 7. CPU/GPU inference latency & peak memory benchmark
    perf_metrics = benchmark_inference_latency(
        checkpoint_path,
        layers,
        device=device,
        batch_sizes=batch_sizes,
        warmup=warmup,
        repeats=repeats,
        seed=seed,
    )
    b2360 = next((row for row in perf_metrics["batch_latencies"] if row["batch_size"] == 2360), perf_metrics["batch_latencies"][0])

    model_report = {
        "model_id": model_id,
        "label": label,
        "device": device,
        "backend_engine": backend_engine,
        "checkpoint_path": _safe_relpath(checkpoint_path),
        "checkpoint_epochs": int(meta["completed_epochs"]) if "completed_epochs" in meta else None,
        "accuracy_metrics": {
            "sensor_mse_k2": sensor_mse_k2,
            "sensor_mae_k": sensor_mae_k,
            "pde_residual_mse_k2_s2": pde_mse_k2_s2,
            "pde_residual_rms_k_s": pde_rms_k_s,
            "pde_residual_norm_s2": pde_mse_norm_s2,
            "pde_residual_dimless": pde_dimless,
            "interior_mae_k": int_errs["mae_k"],
            "interior_rmse_k": int_errs["rmse_k"],
            "interior_max_k": int_errs["max_k"],
            "bc_mse_k2": bc_errs["mse_k2"],
            "bc_mae_k": bc_errs["mae_k"],
            "bc_rmse_k": bc_errs["rmse_k"],
            "bc_max_k": bc_errs["max_k"],
            "bc_regions": bc_regions,
            "ic_mse_k2": ic_errs["mse_k2"],
            "ic_mae_k": ic_errs["mae_k"],
            "ic_rmse_k": ic_errs["rmse_k"],
            "ic_max_k": ic_errs["max_k"],
            "reference_mse_k2": float(grid_summary["rmse_k"] ** 2),
            "reference_mae_k": float(grid_summary["mae_k"]),
            "reference_rmse_k": float(grid_summary["rmse_k"]),
            "reference_max_k": float(grid_summary["max_error_k"]),
            "rel_l2_total": float(grid_summary["rel_l2_total"]),
            "rel_l2_perturbation": float(grid_summary["rel_l2_perturbation"]),
            "mesh_mae_k": mesh_errs["mae_k"],
            "mesh_rmse_k": mesh_errs["rmse_k"],
            "mesh_max_k": mesh_errs["max_k"],
            "below_800k_count": below_800k_count,
            "violations_300_1300": violations_300_1300,
        },
        "inverse_metrics": {
            "k_true_w_mk": k_true_val,
            "k_hat_w_mk": k_hat_ckpt,
            "k_abs_err_w_mk": k_abs_err,
            "k_rel_err_pct": k_rel_err,
        },
        "performance_metrics": perf_metrics,
        "per_timestep_series": per_timestep_series,
        "probe_curves": probe_curves,
        "frontend_comparison_datasets": frontend_datasets,
    }

    csv_rows: list[dict[str, Any]] = []
    for ts_row, c_pt in zip(per_timestep_series, centroid_points):
        csv_rows.append(
            {
                "model_id": model_id,
                "device": device,
                "t_s": ts_row["t_s"],
                "reference_mae_k": ts_row["mae_k"],
                "reference_rmse_k": ts_row["rmse_k"],
                "reference_max_k": ts_row["max_err_k"],
                "pde_residual_mse_k2_s2": round(pde_mse_k2_s2, 6),
                "bc_mae_k": round(bc_errs["mae_k"], 6),
                "ic_mae_k": round(ic_errs["mae_k"], 6),
                "probe_centroid_pred_k": round(c_pt["predicted_k"], 4),
                "probe_centroid_exact_k": round(c_pt["reference_k"], 4),
                "batch_2360_median_ms": round(float(b2360["median_ms"]), 4),
                "peak_vram_mb": perf_metrics["peak_vram_allocated_mb"],
                "benchmark_label": BENCHMARK_PROVENANCE_TAG,
            }
        )
    return model_report, csv_rows


def write_outputs(payload: dict[str, Any], csv_rows: list[dict[str, Any]], out_json: Path, out_csv: Path) -> None:
    """Write deterministic benchmark JSON and tidy CSV with provenance header."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        f.write(f"# benchmark_label={BENCHMARK_PROVENANCE_TAG}\n")
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible PINN vs. numerical-reference Week 4 benchmark.")
    parser.add_argument(
        "--checkpoint",
        action="append",
        dest="checkpoints",
        default=None,
        help="Model spec as `model_id=path` (or plain path). May be repeated; defaults to Week-2 forward baseline.",
    )
    parser.add_argument(
        "--frozen-npz",
        type=Path,
        default=REPO_ROOT / "data/benchmarks/frozen_validation_sets.npz",
    )
    parser.add_argument(
        "--frozen-json",
        type=Path,
        default=REPO_ROOT / "data/benchmarks/frozen_validation_split.json",
    )
    parser.add_argument(
        "--sensor-npz",
        type=Path,
        default=REPO_ROOT / "data/sensors/sensors_noise_0p5k.npz",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results/benchmarks/pinn_vs_reference_metrics.json",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "results/benchmarks/pinn_vs_reference_metrics.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_deterministic_seed(args.seed)
    arrays, split_cfg = load_frozen_validation(
        args.frozen_npz, args.frozen_json, verify_hash=(not args.skip_hash_check)
    )

    specs = args.checkpoints or ["week2_forward_100ep=pinn/models/aerotwin_physical_benchmark.pth"]
    model_reports: list[dict[str, Any]] = []
    all_csv_rows: list[dict[str, Any]] = []

    for spec in specs:
        if "=" in spec:
            model_id, raw_path = spec.split("=", 1)
        else:
            raw_path = spec
            model_id = Path(raw_path).stem
        ckpt_path = Path(raw_path)
        if not ckpt_path.is_absolute():
            ckpt_path = REPO_ROOT / ckpt_path

        report, csv_rows = evaluate_checkpoint(
            model_id=model_id,
            label=f"PINN ({model_id})",
            checkpoint_path=ckpt_path,
            arrays=arrays,
            device=args.device,
            sensor_npz=args.sensor_npz,
            batch_sizes=DEFAULT_BATCH_SIZES,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
        )
        model_reports.append(report)
        all_csv_rows.extend(csv_rows)

        acc = report["accuracy_metrics"]
        b2360 = next(
            (r for r in report["performance_metrics"]["batch_latencies"] if r["batch_size"] == 2360),
            report["performance_metrics"]["batch_latencies"][0],
        )
        print(
            f"[{model_id} | {args.device} | {report['backend_engine']}] "
            f"grid_MAE={acc['reference_mae_k']:.4f} K | mesh_MAE={acc['mesh_mae_k']:.4f} K | "
            f"BC_MAE={acc['bc_mae_k']:.4f} K | IC_MAE={acc['ic_mae_k']:.4f} K | "
            f"PDE_RMS={acc['pde_residual_rms_k_s']:.4f} K/s | "
            f"batch2360_p50={b2360['median_ms']:.2f} ms"
        )

    payload = {
        "schema_version": "1.0",
        "benchmark_label": BENCHMARK_PROVENANCE_TAG,
        "benchmark_label_notice": BENCHMARK_PROVENANCE_NOTICE,
        "validation_npz_sha256": split_cfg["verified_sha256"],
        "frozen_seed": int(split_cfg["frozen_seed"]),
        "seed": int(args.seed),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": model_reports,
    }
    write_outputs(payload, all_csv_rows, args.out_json, args.out_csv)
    print(f"Exported JSON -> {args.out_json}")
    print(f"Exported CSV  -> {args.out_csv}")


if __name__ == "__main__":
    main()
