# PINN Engine (`pinn/`)

**Owner:** Shafi (`shafi`)
**Active Checkpoint:** `pinn/models/aerotwin_physical_benchmark.pth` (`39,717` bytes, `100` epochs, `physical-benchmark-v2`)

## Directory Map

| Path | Purpose |
| :--- | :--- |
| `pinn/model.py` | `AeroTwinModel` (`4 → 64 → 64 → 64 → 1` `Tanh` MLP, `8,705` params) used by serving and benchmarks |
| `pinn/models/aerotwin_physical_benchmark.pth` | Active committed forward checkpoint |
| `pinn/training/losses.py` | Autograd `data_loss`, `pde_residual_loss`, `bc_loss`, `ic_loss`, `weighted_total_loss`, SI constants |
| `pinn/training/device.py` | CPU/CUDA selection, `VramSafeConfig` (6 GB VRAM budget + optional CUDA AMP), `chunked_pde_residual_loss`, CPU-safe memory reporting |
| `pinn/inverse.py` | `InverseAeroTwinPINN` (`k ∈ (5, 40) W/(m·K)` bounded sigmoid, fixed `ρ = 8190`, `c_p = 435`), `train_inverse_pinn()`, `predict_multi_timestep()` |
| `pinn/pinn.py` | Week 1/Week 2 DeepXDE training pipelines plus guarded standalone Week 3 demo (`run_week3_inverse_demo()`) |
| `pinn/benchmarks/benchmark_training.py` | Reproducible training timing baseline & collocation batch-size sweep (`results/benchmarks/`) |
| `pinn/tests/` | Model/derivative/PDE (`test_pinn.py`), loss (`test_losses.py`), inverse (`test_inverse.py`), and Day 25 regression (`test_day25_regression.py`) tests |

## Commands

```powershell
# Run PINN unit & regression tests
python -m pytest pinn/tests/ -v

# Run training baseline & batch-size sweep (CPU-safe; CUDA VRAM logged as null on CPU)
python -m pinn.benchmarks.benchmark_training `
  --device auto --baseline-epochs 20 --sweep-epochs 15 `
  --batch-sizes 256,1024,2048,4096 --chunk-size 2048
```
