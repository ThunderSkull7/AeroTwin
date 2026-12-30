"""Reproducible forward-PINN training baseline & collocation batch-size benchmarks.

Executes on CUDA if available, otherwise CPU, and writes factual measured timing,
memory, and separated loss/error metrics without fabricating GPU/VRAM figures.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pinn.model import AeroTwinModel
from pinn.training.device import (
    VramSafeConfig,
    chunked_pde_residual_loss,
    get_hardware_profile,
    get_peak_memory_mb,
    release_device_cache,
    reset_memory_stats,
)
from pinn.training.losses import (
    ALPHA,
    DEFAULT_LOSS_WEIGHTS,
    DELTA_T,
    DT,
    DX,
    DY,
    DZ,
    T_REF,
    bc_loss,
    data_loss,
    ic_loss,
    normalize_coordinates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COLLOCATION_NPZ = REPO_ROOT / "data" / "collocation" / "sample_collocation.npz"
FROZEN_NPZ = REPO_ROOT / "data" / "benchmarks" / "frozen_validation_sets.npz"
BASELINE_OUT = REPO_ROOT / "results" / "benchmarks" / "pinn_training_baseline.json"
BATCH_OUT = REPO_ROOT / "results" / "benchmarks" / "pinn_batch_size_benchmark.json"


def _analytical_t_hat(x_hat: torch.Tensor, amplitude_k: float = 250.0) -> torch.Tensor:
    """Exact separable 3D transient heat benchmark matching aerotwin_physical_benchmark.pth."""
    xu = (x_hat[:, 0:1] + 1.0) / 2.0
    yu = (x_hat[:, 1:2] + 1.0) / 2.0
    zu = (x_hat[:, 2:3] + 1.0) / 2.0
    t_phys = (x_hat[:, 3:4] + 1.0) * DT / 2.0
    lam = ALPHA * (math.pi**2) * ((1.0 / DX**2) + (1.0 / DY**2) + (1.0 / DZ**2))
    pert = amplitude_k * torch.exp(-lam * t_phys) * torch.sin(math.pi * xu) * torch.sin(math.pi * yu) * torch.sin(math.pi * zu)
    return pert / DELTA_T


def _load_tensors(device: torch.device) -> dict[str, torch.Tensor]:
    coll = np.load(COLLOCATION_NPZ)
    frozen = np.load(FROZEN_NPZ)

    x_int = normalize_coordinates(torch.tensor(coll["X_int"], dtype=torch.float32, device=device))
    x_bc = normalize_coordinates(torch.tensor(coll["X_bc"], dtype=torch.float32, device=device))
    x_ic = normalize_coordinates(torch.tensor(coll["X_ic"], dtype=torch.float32, device=device))
    t_int = _analytical_t_hat(x_int)
    t_bc = _analytical_t_hat(x_bc)
    t_ic = _analytical_t_hat(x_ic)

    x_val_grid = torch.tensor(frozen["X_val_grid_hat"], dtype=torch.float32, device=device)
    t_val_grid_k = torch.tensor(frozen["T_val_grid_exact"], dtype=torch.float32, device=device)
    return {
        "x_int": x_int,
        "t_int": t_int,
        "x_bc": x_bc,
        "t_bc": t_bc,
        "x_ic": x_ic,
        "t_ic": t_ic,
        "x_val_grid": x_val_grid,
        "t_val_grid_k": t_val_grid_k,
    }


def _run_training_run(
    data: dict[str, torch.Tensor],
    config: VramSafeConfig,
    *,
    batch_size: int,
    epochs: int,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if config.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = AeroTwinModel().to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = config.create_grad_scaler()

    n_int = int(data["x_int"].shape[0])
    eff_batch = min(batch_size, n_int)
    n_bc = min(max(eff_batch // 4, 64), int(data["x_bc"].shape[0]))
    n_ic = min(max(eff_batch // 4, 64), int(data["x_ic"].shape[0]))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    release_device_cache(config.device)
    reset_memory_stats(config.device)
    tracemalloc.start()

    if config.device.type == "cuda":
        torch.cuda.synchronize(config.device)
    t_start = time.perf_counter()

    last_losses: dict[str, float] = {}
    for _ in range(epochs):
        idx_int = torch.randperm(n_int, generator=gen)[:eff_batch].to(config.device)
        idx_bc = torch.randperm(int(data["x_bc"].shape[0]), generator=gen)[:n_bc].to(config.device)
        idx_ic = torch.randperm(int(data["x_ic"].shape[0]), generator=gen)[:n_ic].to(config.device)

        bx_int = data["x_int"][idx_int]
        bt_int = data["t_int"][idx_int]
        bx_bc = data["x_bc"][idx_bc]
        bt_bc = data["t_bc"][idx_bc]
        bx_ic = data["x_ic"][idx_ic]
        bt_ic = data["t_ic"][idx_ic]

        optimizer.zero_grad(set_to_none=True)
        with config.autocast_context():
            l_data = data_loss(model, bx_int, bt_int)
            l_pde = chunked_pde_residual_loss(
                model,
                bx_int,
                chunk_size=config.collocation_chunk_size,
            )
            l_bc = bc_loss(model, bx_bc, bt_bc)
            l_ic = ic_loss(model, bx_ic, bt_ic)
            w = DEFAULT_LOSS_WEIGHTS
            l_total = (
                w["w_data"] * l_data
                + w["w_pde"] * l_pde
                + w["w_bc"] * l_bc
                + w["w_ic"] * l_ic
            )

        if scaler is not None:
            scaler.scale(l_total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            l_total.backward()
            optimizer.step()

        last_losses = {
            "data_loss_norm_mse": float(l_data.detach().cpu().item()),
            "pde_residual_loss_norm_s2": float(l_pde.detach().cpu().item()),
            "bc_loss_norm_mse": float(l_bc.detach().cpu().item()),
            "ic_loss_norm_mse": float(l_ic.detach().cpu().item()),
            "weighted_total_loss": float(l_total.detach().cpu().item()),
        }

    if config.device.type == "cuda":
        torch.cuda.synchronize(config.device)
    wall_s = time.perf_counter() - t_start
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    vram_stats = get_peak_memory_mb(config.device)

    model.eval()
    with torch.inference_mode():
        pred_k = T_REF + DELTA_T * model(data["x_val_grid"])
        err_k = pred_k - data["t_val_grid_k"]
        val_mae_k = float(torch.mean(torch.abs(err_k)).cpu().item())
        val_rmse_k = float(torch.sqrt(torch.mean(err_k**2)).cpu().item())

    return {
        "batch_size_interior": eff_batch,
        "batch_size_bc": n_bc,
        "batch_size_ic": n_ic,
        "epochs": epochs,
        "wall_clock_s": round(wall_s, 4),
        "ms_per_epoch": round((wall_s / max(epochs, 1)) * 1000.0, 2),
        "interior_pts_per_s": round((eff_batch * epochs) / max(wall_s, 1e-9), 1),
        "python_traced_peak_mb": round(traced_peak / (1024**2), 3),
        **vram_stats,
        "separated_final_losses": last_losses,
        "val_grid_reference_mae_k": round(val_mae_k, 4),
        "val_grid_reference_rmse_k": round(val_rmse_k, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AeroTwin PINN training & batch-size benchmarks.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--baseline-epochs", type=int, default=20)
    parser.add_argument("--sweep-epochs", type=int, default=15)
    parser.add_argument("--batch-sizes", default="256,1024,2048,4096")
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()

    config = VramSafeConfig.for_device(args.device, collocation_chunk_size=args.chunk_size)
    hw = get_hardware_profile(config.device)
    data = _load_tensors(config.device)
    timestamp = datetime.now(timezone.utc).isoformat()

    baseline_run = _run_training_run(
        data,
        config,
        batch_size=1024,
        epochs=args.baseline_epochs,
    )
    baseline_payload = {
        "schema_version": "1.0",
        "benchmark_label": "analytical_heat_benchmark_not_cfd",
        "generated_at_utc": timestamp,
        "hardware": hw,
        "amp_enabled": config.use_amp,
        "collocation_chunk_size": config.collocation_chunk_size,
        "baseline_run": baseline_run,
        "note": "Measured on real local hardware against analytical rectangular-domain heat benchmark (not CFD). GPU/VRAM fields are null when running on CPU.",
    }
    BASELINE_OUT.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_OUT.write_text(json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8")

    sizes = [int(part.strip()) for part in args.batch_sizes.split(",") if part.strip()]
    sweep_results = [
        _run_training_run(data, config, batch_size=bs, epochs=args.sweep_epochs)
        for bs in sizes
    ]
    sweep_payload = {
        "schema_version": "1.0",
        "benchmark_label": "analytical_heat_benchmark_not_cfd",
        "generated_at_utc": timestamp,
        "hardware": hw,
        "amp_enabled": config.use_amp,
        "collocation_chunk_size": config.collocation_chunk_size,
        "sweep_epochs": args.sweep_epochs,
        "results": sweep_results,
        "note": "Separated losses and analytical reference MAE/RMSE are logged independently per batch size.",
    }
    BATCH_OUT.write_text(json.dumps(sweep_payload, indent=2) + "\n", encoding="utf-8")

    print(f"Hardware: {hw['selected_device']} | cuda={hw['cuda_available']} | torch={hw['torch_version']}")
    print(f"Baseline: {baseline_run['ms_per_epoch']} ms/epoch | val_MAE={baseline_run['val_grid_reference_mae_k']} K")
    for row in sweep_results:
        print(
            f"  bs={row['batch_size_interior']:4d} | {row['ms_per_epoch']:7.2f} ms/epoch | "
            f"{row['interior_pts_per_s']:9.1f} pts/s | val_MAE={row['val_grid_reference_mae_k']:.4f} K | "
            f"mem={row['python_traced_peak_mb']:.3f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
