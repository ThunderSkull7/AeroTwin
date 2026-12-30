"""Device selection and 6 GB VRAM-safe training utilities for AeroTwin PINNs.

Supports automatic CUDA/CPU selection, optional AMP mixed precision on CUDA,
chunked collocation evaluation to stay within a 6 GB VRAM budget, and safe
memory-peak tracking that degrades cleanly to CPU-only environments.
"""

from __future__ import annotations

import os
import platform
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from pinn.training.losses import calculate_physics_residual

DEFAULT_VRAM_BUDGET_GB = 6.0


def select_device(requested: str = "auto") -> torch.device:
    """Resolve a PyTorch device string ('auto', 'cpu', or 'cuda')."""
    normalized = (requested or "auto").strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested but CUDA is unavailable.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{requested}'. Expected 'auto', 'cpu', or 'cuda'.")


def get_hardware_profile(device: torch.device | None = None) -> dict[str, Any]:
    """Return factual runtime hardware and PyTorch configuration details."""
    resolved = device if device is not None else select_device("auto")
    cuda_available = bool(torch.cuda.is_available())
    cuda_name: str | None = None
    total_vram_gb: float | None = None
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        cuda_name = props.name
        total_vram_gb = round(props.total_memory / (1024**3), 2)

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_name,
        "cuda_total_vram_gb": total_vram_gb,
        "selected_device": str(resolved),
        "vram_budget_gb": DEFAULT_VRAM_BUDGET_GB,
    }


@dataclass(frozen=True)
class VramSafeConfig:
    """Memory-aware training settings targeting <= 6 GB VRAM when using CUDA."""

    device: torch.device
    use_amp: bool = False
    collocation_chunk_size: int = 2048
    max_vram_gb: float = DEFAULT_VRAM_BUDGET_GB

    @classmethod
    def for_device(
        cls,
        requested_device: str = "auto",
        *,
        use_amp: bool | None = None,
        collocation_chunk_size: int = 2048,
        max_vram_gb: float = DEFAULT_VRAM_BUDGET_GB,
    ) -> VramSafeConfig:
        device = select_device(requested_device)
        if collocation_chunk_size <= 0:
            raise ValueError("collocation_chunk_size must be a positive integer.")
        amp_enabled = (device.type == "cuda") if use_amp is None else bool(use_amp and device.type == "cuda")
        return cls(
            device=device,
            use_amp=amp_enabled,
            collocation_chunk_size=collocation_chunk_size,
            max_vram_gb=max_vram_gb,
        )

    def autocast_context(self) -> Any:
        """Return CUDA FP16 autocast context when enabled, else a no-op context."""
        if self.use_amp and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def create_grad_scaler(self) -> torch.amp.GradScaler | None:
        """Return a GradScaler only when CUDA AMP is enabled."""
        if self.use_amp and self.device.type == "cuda":
            return torch.amp.GradScaler("cuda")
        return None


def chunked_pde_residual_loss(
    model: torch.nn.Module,
    coordinates: torch.Tensor,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute mean-squared PDE residual loss using bounded-size chunks.

    Mathematically equivalent to `torch.mean(calculate_physics_residual(...) ** 2)`
    while bounding peak autograd graph memory for large collocation batches.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    total_points = int(coordinates.shape[0])
    if total_points == 0:
        raise ValueError("coordinates cannot be empty.")

    if total_points <= chunk_size:
        residual = calculate_physics_residual(model, coordinates)
        return torch.mean(residual**2)

    weighted_sum = torch.zeros((), dtype=coordinates.dtype, device=coordinates.device)
    for start in range(0, total_points, chunk_size):
        end = min(start + chunk_size, total_points)
        chunk = coordinates[start:end]
        residual = calculate_physics_residual(model, chunk)
        weighted_sum = weighted_sum + torch.sum(residual**2)
    return weighted_sum / float(total_points)


def reset_memory_stats(device: torch.device) -> None:
    """Reset peak VRAM tracking stats when running on CUDA."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device: torch.device) -> dict[str, float | None]:
    """Report peak CUDA VRAM if available (None on CPU to avoid fabricated zeros)."""
    if device.type == "cuda" and torch.cuda.is_available():
        return {
            "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 4),
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024**2), 4),
        }
    return {
        "peak_vram_allocated_mb": None,
        "peak_vram_reserved_mb": None,
    }


def release_device_cache(device: torch.device) -> None:
    """Clear cached CUDA allocator blocks safely (no-op on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
