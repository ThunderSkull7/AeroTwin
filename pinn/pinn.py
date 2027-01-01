"""
Training Pipelines for AeroTwin (Week 1 Pure PyTorch + Week 2 DeepXDE PINN).

Implements:
- Dataset loading & train/validation splitting.
- Week 1 Baseline Training: Pure PyTorch forward pass, MSE data loss, Adam optimizer.
- Week 2 PINN Training: DeepXDE GeometryXTime collocation sampling (thousands of
  points), PointSetBC data loss, PyTorch autograd 3D heat-equation residual loss,
  configurable weighted Total Loss = data_weight * Data Loss + physics_weight * Physics Loss,
  validation evaluation, and checkpoint persistence.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("DDE_BACKEND", "pytorch")
import deepxde as dde  # noqa: E402
from deepxde import config as dde_config  # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_repo_root_str = str(_REPO_ROOT)
# Remove pinn/ when invoked directly (python pinn/pinn.py) so pinn.py cannot shadow the pinn namespace package.
if not __package__:
    sys.path[:] = [
        entry for entry in sys.path
        if Path(entry).resolve() != _SCRIPT_DIR
    ]
if _repo_root_str not in sys.path:
    sys.path.insert(0, _repo_root_str)

from models.pinn_model import (  # noqa: E402
    AeroTwinPINN,
    BasicHeatNN,
    save_model_checkpoint,
)
from physics.heat_equation import (  # noqa: E402
    PhysicsConfig,
    make_deepxde_pde,
)


@dataclass
class TrainingConfig:
    """Configurable hyperparameters for Week 1 & Week 2 training."""

    # Data & split
    validation_fraction: float = 0.2
    random_seed: int = 42

    # Week 1 (Basic PyTorch)
    week1_epochs: int = 300
    week1_batch_size: int = 128
    week1_lr: float = 1e-3
    week1_hidden_layers: Tuple[int, ...] = (64, 64, 64)

    # Week 2 (DeepXDE + PyTorch PINN)
    week2_iterations: int = 2000
    week2_lr: float = 1e-3
    week2_hidden_layers: Tuple[int, ...] = (64, 64, 64, 64)
    num_collocation_domain: int = 4000
    num_collocation_boundary: int = 500
    num_collocation_initial: int = 500
    display_every: int = 200

    # Configurable weighted loss: Total Loss = data_weight * Data Loss + physics_weight * Physics Loss
    data_loss_weight: float = 1.0
    physics_loss_weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_dataset_splits(
    csv_path: str,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load temperature dataset CSV and split deterministically into train/validation arrays.

    Returns:
        X_train (N_train, 4), T_train (N_train, 1),
        X_val (N_val, 4), T_val (N_val, 1),
        full DataFrame
    """
    df = pd.read_csv(csv_path)
    required_cols = ["x", "y", "z", "t", "temperature"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset '{csv_path}' is missing required columns: {missing}")

    features = df[["x", "y", "z", "t"]].to_numpy(dtype=np.float32)
    targets = df[["temperature"]].to_numpy(dtype=np.float32)

    num_samples = len(df)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_samples)

    val_count = max(1, round(num_samples * validation_fraction))
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]

    return (
        features[train_idx],
        targets[train_idx],
        features[val_idx],
        targets[val_idx],
        df,
    )


def _evaluate_mse_rmse(
    model: nn.Module,
    x_np: np.ndarray,
    t_np: np.ndarray,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate MSE [K^2] and RMSE [K] without gradient tracking."""
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(x_np, dtype=torch.float32, device=device)
        t_tensor = torch.tensor(t_np, dtype=torch.float32, device=device)
        preds = model(x_tensor)
        mse = float(torch.mean((preds - t_tensor) ** 2).item())
        rmse = float(np.sqrt(mse))
    return mse, rmse


def train_week1_baseline(
    data_csv_path: str,
    checkpoint_path: str,
    physics_config: Optional[PhysicsConfig] = None,
    train_config: Optional[TrainingConfig] = None,
) -> Dict[str, Any]:
    """
    Phase 1 (Week 1): Train basic PyTorch neural network on temperature data.
    """
    cfg = physics_config or PhysicsConfig()
    tcfg = train_config or TrainingConfig()
    torch.manual_seed(tcfg.random_seed)
    np.random.seed(tcfg.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, T_train, X_val, T_val, df = load_dataset_splits(
        data_csv_path,
        validation_fraction=tcfg.validation_fraction,
        seed=tcfg.random_seed,
    )

    t_mean = float(np.mean(T_train))
    t_std = max(float(np.std(T_train)), 1.0)

    model = BasicHeatNN(
        bounds=cfg.bounds,
        hidden_layers=list(tcfg.week1_hidden_layers),
        input_dim=4,
        output_offset=t_mean,
        output_scale=t_std,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(T_train, dtype=torch.float32),
        ),
        batch_size=tcfg.week1_batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg.week1_lr)
    criterion = nn.MSELoss()

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_data_loss": [],
        "val_data_loss": [],
        "val_rmse_k": [],
    }

    print(f"[Week 1] Training BasicHeatNN on {len(X_train)} samples (val={len(X_val)}) on {device}...")
    for epoch in range(1, tcfg.week1_epochs + 1):
        model.train()
        batch_losses: List[float] = []
        for batch_x, batch_t in train_loader:
            batch_x = batch_x.to(device)
            batch_t = batch_t.to(device)

            optimizer.zero_grad()
            pred_t = model(batch_x)
            loss = criterion(pred_t, batch_t)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_mse = float(np.mean(batch_losses))
        val_mse, val_rmse = _evaluate_mse_rmse(model, X_val, T_val, device)

        history["epoch"].append(epoch)
        history["train_data_loss"].append(train_mse)
        history["val_data_loss"].append(val_mse)
        history["val_rmse_k"].append(val_rmse)

        if epoch == 1 or epoch % max(1, tcfg.week1_epochs // 5) == 0 or epoch == tcfg.week1_epochs:
            print(
                f"  Epoch {epoch:4d}/{tcfg.week1_epochs} | "
                f"Train MSE: {train_mse:10.4f} K^2 | "
                f"Val MSE: {val_mse:10.4f} K^2 | Val RMSE: {val_rmse:7.3f} K"
            )

    metadata = {
        "phase": "Week 1 - BasicHeatNN (Pure PyTorch)",
        "data_source_column": str(df["data_source"].iloc[0]) if "data_source" in df.columns else "unknown",
        "training_config": tcfg.to_dict(),
        "final_val_rmse_k": history["val_rmse_k"][-1],
    }
    save_model_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        physics_config=cfg,
        model_type="BasicHeatNN",
        training_metadata=metadata,
    )
    print(f"[Week 1] Checkpoint saved to: {checkpoint_path}")

    return {
        "model": model,
        "physics_config": cfg,
        "history": history,
        "checkpoint_path": checkpoint_path,
        "val_inputs": X_val,
        "val_targets": T_val,
    }


class _ValidationTrackerCallback(dde.callbacks.Callback):
    """DeepXDE callback to track held-out validation MSE/RMSE alongside PDE residuals."""

    def __init__(
        self,
        val_inputs: np.ndarray,
        val_targets: np.ndarray,
        display_every: int,
    ) -> None:
        super().__init__()
        self.val_inputs = val_inputs
        self.val_targets = val_targets
        self.display_every = display_every
        self.steps: List[int] = []
        self.val_mse: List[float] = []
        self.val_rmse: List[float] = []

    def _record(self) -> None:
        step = int(self.model.train_state.step)
        net = self.model.net
        device = next(net.parameters()).device
        mse, rmse = _evaluate_mse_rmse(net, self.val_inputs, self.val_targets, device)
        self.steps.append(step)
        self.val_mse.append(mse)
        self.val_rmse.append(rmse)

    def on_train_begin(self) -> None:
        self._record()

    def on_epoch_end(self) -> None:
        step = int(self.model.train_state.step)
        if step > 0 and step % self.display_every == 0:
            self._record()

    def on_train_end(self) -> None:
        step = int(self.model.train_state.step)
        if not self.steps or self.steps[-1] != step:
            self._record()


def train_week2_pinn(
    data_csv_path: str,
    checkpoint_path: str,
    physics_config: Optional[PhysicsConfig] = None,
    train_config: Optional[TrainingConfig] = None,
) -> Dict[str, Any]:
    """
    Phase 2 (Week 2): Train DeepXDE + PyTorch PINN combining:
      1. Data Loss: MSE between predicted T and available temperature samples (PointSetBC).
      2. Physics Loss: Mean squared 3D transient heat equation residual over thousands
         of spatio-temporal collocation points via PyTorch automatic differentiation.

    Total Loss = data_loss_weight * Data Loss + physics_loss_weight * Physics Loss
    """
    cfg = physics_config or PhysicsConfig()
    tcfg = train_config or TrainingConfig()

    dde_config.set_random_seed(tcfg.random_seed)
    torch.manual_seed(tcfg.random_seed)
    np.random.seed(tcfg.random_seed)

    X_train, T_train, X_val, T_val, df = load_dataset_splits(
        data_csv_path,
        validation_fraction=tcfg.validation_fraction,
        seed=tcfg.random_seed,
    )

    bounds = cfg.bounds
    # 1. Construct 3D spatial cuboid + 1D time domain in DeepXDE
    spatial_geom = dde.geometry.Cuboid(bounds.spatial_min, bounds.spatial_max)
    time_domain = dde.geometry.TimeDomain(bounds.t_min, bounds.t_max)
    geomtime = dde.geometry.GeometryXTime(spatial_geom, time_domain)

    # 2. Supervised data constraint via DeepXDE PointSetBC
    data_bc = dde.icbc.PointSetBC(X_train, T_train, component=0)

    # 3. PDE residual callable using PyTorch autograd
    pde_fn = make_deepxde_pde(cfg)

    # 4. Generate thousands of random spatio-temporal collocation points
    pde_data = dde.data.TimePDE(
        geomtime,
        pde_fn,
        [data_bc],
        num_domain=tcfg.num_collocation_domain,
        num_boundary=tcfg.num_collocation_boundary,
        num_initial=tcfg.num_collocation_initial,
        train_distribution="Hammersley",
    )

    t_mean = float(np.mean(T_train))
    t_std = max(float(np.std(T_train)), 1.0)

    net = AeroTwinPINN(
        bounds=bounds,
        hidden_layers=list(tcfg.week2_hidden_layers),
        input_dim=4,
        output_offset=t_mean,
        output_scale=t_std,
    )

    dde_model = dde.Model(pde_data, net)
    # Loss order in DeepXDE TimePDE with 1 PDE and 1 PointSetBC: [pde_loss, data_loss]
    loss_weights = [tcfg.physics_loss_weight, tcfg.data_loss_weight]
    dde_model.compile("adam", lr=tcfg.week2_lr, loss_weights=loss_weights)

    val_callback = _ValidationTrackerCallback(
        val_inputs=X_val,
        val_targets=T_val,
        display_every=tcfg.display_every,
    )

    print(
        f"[Week 2] Training AeroTwinPINN with DeepXDE + PyTorch autograd\n"
        f"         Collocation points -> domain={tcfg.num_collocation_domain}, "
        f"boundary={tcfg.num_collocation_boundary}, initial={tcfg.num_collocation_initial}\n"
        f"         Labeled samples    -> train={len(X_train)}, val={len(X_val)}\n"
        f"         Loss weights       -> data={tcfg.data_loss_weight}, physics={tcfg.physics_loss_weight}"
    )

    losshistory, _ = dde_model.train(
        iterations=tcfg.week2_iterations,
        display_every=tcfg.display_every,
        callbacks=[val_callback],
    )

    # Parse DeepXDE loss history into explicit, unweighted and weighted components
    steps = [int(s) for s in losshistory.steps]
    raw_losses = np.array(losshistory.loss_train, dtype=np.float64)
    w_phys = max(tcfg.physics_loss_weight, 1e-12)
    w_data = max(tcfg.data_loss_weight, 1e-12)

    weighted_physics = raw_losses[:, 0]
    weighted_data = raw_losses[:, 1]
    unweighted_physics = weighted_physics / w_phys
    unweighted_data = weighted_data / w_data
    total_loss = weighted_data + weighted_physics
    pde_residual_rms = np.sqrt(np.maximum(unweighted_physics, 0.0))

    # Evaluate final physics residual directly on fresh random interior collocation points
    device = next(net.parameters()).device
    colloc_np = geomtime.random_points(2000)
    colloc_tensor = torch.tensor(colloc_np, dtype=torch.float32, device=device, requires_grad=True)
    net.eval()
    pred_colloc = net(colloc_tensor)
    final_res_tensor = pde_fn(colloc_tensor, pred_colloc)
    final_res_rms = float(torch.sqrt(torch.mean(final_res_tensor**2)).item())
    final_res_max = float(torch.max(torch.abs(final_res_tensor)).item())

    final_val_mse, final_val_rmse = _evaluate_mse_rmse(net, X_val, T_val, device)

    print(
        f"[Week 2] Final Summary -> Total Loss: {total_loss[-1]:.4f} | "
        f"Data MSE: {unweighted_data[-1]:.4f} K^2 | "
        f"Physics MSE: {unweighted_physics[-1]:.4f} (K/s)^2 | "
        f"Residual RMS (fresh 2000 pts): {final_res_rms:.4f} K/s | "
        f"Val RMSE: {final_val_rmse:.3f} K"
    )

    history = {
        "step": steps,
        "total_loss": total_loss.tolist(),
        "data_loss": unweighted_data.tolist(),
        "physics_loss": unweighted_physics.tolist(),
        "weighted_data_loss": weighted_data.tolist(),
        "weighted_physics_loss": weighted_physics.tolist(),
        "pde_residual_rms": pde_residual_rms.tolist(),
        "val_step": val_callback.steps,
        "val_data_loss": val_callback.val_mse,
        "val_rmse_k": val_callback.val_rmse,
    }

    metadata = {
        "phase": "Week 2 - AeroTwinPINN (PyTorch + DeepXDE)",
        "data_source_column": str(df["data_source"].iloc[0]) if "data_source" in df.columns else "unknown",
        "training_config": tcfg.to_dict(),
        "final_val_mse_k2": final_val_mse,
        "final_val_rmse_k": final_val_rmse,
        "final_pde_residual_rms_k_per_s": final_res_rms,
        "final_pde_residual_max_abs_k_per_s": final_res_max,
    }
    save_model_checkpoint(
        checkpoint_path=checkpoint_path,
        model=net,
        physics_config=cfg,
        model_type="AeroTwinPINN",
        training_metadata=metadata,
    )
    print(f"[Week 2] Checkpoint saved to: {checkpoint_path}")

    return {
        "model": net,
        "physics_config": cfg,
        "history": history,
        "checkpoint_path": checkpoint_path,
        "val_inputs": X_val,
        "val_targets": T_val,
        "final_pde_residual_rms": final_res_rms,
        "final_pde_residual_max": final_res_max,
    }

def run_week3_inverse_demo() -> None:
    """Standalone Week 3 inverse-diffusivity demo with interactive Matplotlib slider."""
    # ================= AEROTWIN - WEEK 3 =================
    # Inverse Problem Solving + Time-Series Playback

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1. Generate Mock Sensor Data
    true_alpha = 0.01

    N = 200
    sensor_x = torch.rand(N, 1)
    sensor_y = torch.rand(N, 1)
    sensor_z = torch.rand(N, 1)
    sensor_t = torch.rand(N, 1) * 10

    def exact_temperature(x, y, z, t, alpha):
        return (torch.exp(-3 * np.pi**2 * alpha * t)
                * torch.sin(np.pi*x)
                * torch.sin(np.pi*y)
                * torch.sin(np.pi*z))

    sensor_T = exact_temperature(
        sensor_x, sensor_y, sensor_z, sensor_t, true_alpha
    )
    sensor_T += 0.005 * torch.randn_like(sensor_T)

    X_sensor = torch.cat(
        [sensor_x, sensor_y, sensor_z, sensor_t / 10], dim=1
    ).to(device)
    sensor_T = sensor_T.to(device)

    # 2. Define PINN Model
    class PINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(4, 64), nn.Tanh(),
                nn.Linear(64, 64), nn.Tanh(),
                nn.Linear(64, 64), nn.Tanh(),
                nn.Linear(64, 1)
            )

        def forward(self, x):
            return self.net(x)

    model = PINN().to(device)

    # 3. Learnable Thermal Diffusivity
    log_alpha = nn.Parameter(torch.tensor(-4.0, device=device))
    optimizer = torch.optim.Adam(
        list(model.parameters()) + [log_alpha], lr=0.001
    )

    # 4. PINN Training - Inverse Discovery
    for epoch in range(1500):

        optimizer.zero_grad()

        # Sensor data loss
        prediction = model(X_sensor)
        data_loss = torch.mean((prediction - sensor_T)**2)

        # Collocation points
        X = torch.rand(500, 4, device=device, requires_grad=True)
        X.data[:, 3] *= 1.0

        T = model(X)

        grad = torch.autograd.grad(
            T, X, torch.ones_like(T), create_graph=True
        )[0]

        T_x, T_y, T_z, T_tau = grad[:, 0:1], grad[:, 1:2], grad[:, 2:3], grad[:, 3:4]

        T_xx = torch.autograd.grad(T_x, X, torch.ones_like(T_x), create_graph=True)[0][:, 0:1]
        T_yy = torch.autograd.grad(T_y, X, torch.ones_like(T_y), create_graph=True)[0][:, 1:2]
        T_zz = torch.autograd.grad(T_z, X, torch.ones_like(T_z), create_graph=True)[0][:, 2:3]

        alpha = torch.exp(log_alpha)

        # Heat equation: T_t = alpha * Laplacian(T)
        physics_loss = torch.mean(
            (T_tau / 10 - alpha * (T_xx + T_yy + T_zz))**2
        )

        loss = data_loss + physics_loss
        loss.backward()
        optimizer.step()

        if epoch % 300 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}, "
                  f"Alpha: {alpha.item():.6f}")

    print("Discovered thermal diffusivity:", alpha.item())

    # 5. Time-Series Temperature Playback
    model.eval()

    grid = 50
    x = np.linspace(0, 1, grid)
    y = np.linspace(0, 1, grid)
    X, Y = np.meshgrid(x, y)

    Z = np.full_like(X, 0.5)

    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.25)

    def get_temperature(time):
        points = np.column_stack([
            X.ravel(), Y.ravel(), Z.ravel(),
            np.full(X.size, time / 10)
        ])
        points = torch.tensor(points, dtype=torch.float32).to(device)

        with torch.no_grad():
            temp = model(points).cpu().numpy().reshape(grid, grid)

        return temp

    initial_time = 0
    heatmap = ax.contourf(
        X, Y, get_temperature(initial_time), 30, cmap="hot"
    )
    ax.set_title("AeroTwin - Temperature Propagation")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    slider_ax = plt.axes((0.2, 0.08, 0.65, 0.04))
    time_slider = Slider(
        slider_ax, "Time (seconds)", 0, 10, valinit=0
    )

    def update(value):
        ax.clear()
        temp = get_temperature(value)
        ax.contourf(X, Y, temp, 30, cmap="hot")
        ax.set_title(f"Temperature at Time = {value:.2f} seconds")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        fig.canvas.draw_idle()

    time_slider.on_changed(update)

    plt.show()


if __name__ == "__main__":
    run_week3_inverse_demo()

# ================= AEROTWIN - WEEK 3 =================
# Inverse Problem Solving and Time-Series Playback

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# 1. Generate Mock Sensor Data
alpha_true = 0.01
N = 300

data = torch.rand(N, 4)
data[:, 3] *= 1.0

def exact_solution(x, alpha):
    return (torch.exp(-3 * np.pi**2 * alpha * 10 * x[:, 3:4])
            * torch.sin(np.pi * x[:, 0:1])
            * torch.sin(np.pi * x[:, 1:2])
            * torch.sin(np.pi * x[:, 2:3]))

sensor_temp = exact_solution(data, alpha_true)
sensor_temp += 0.002 * torch.randn_like(sensor_temp)

data = data.to(device)
sensor_temp = sensor_temp.to(device)

# 2. Define PINN Architecture
class AeroTwinPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)

model = AeroTwinPINN().to(device)

# 3. Learn Unknown Thermal Diffusivity
log_alpha = nn.Parameter(torch.tensor(-4.6, device=device))

optimizer = torch.optim.Adam(
    list(model.parameters()) + [log_alpha], lr=0.001
)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=500, gamma=0.7
)

# 4. Training PINN
for epoch in range(2000):
    optimizer.zero_grad()

    # Sensor Data Loss
    prediction = model(data)
    data_loss = torch.mean((prediction - sensor_temp)**2)

    # Physics Collocation Points
    points = torch.rand(512, 4, device=device, requires_grad=True)
    output = model(points)

    grad = torch.autograd.grad(
        output, points, torch.ones_like(output),
        create_graph=True
    )[0]

    laplacian = 0
    for i in range(3):
        second = torch.autograd.grad(
            grad[:, i:i+1], points,
            torch.ones_like(output), create_graph=True
        )[0][:, i:i+1]
        laplacian = laplacian + second

    alpha = torch.exp(log_alpha)

    physics_loss = torch.mean(
        (grad[:, 3:4] / 10 - alpha * laplacian)**2
    )

    # Initial Condition Loss
    initial = torch.rand(256, 4, device=device)
    initial[:, 3] = 0
    initial_target = exact_solution(initial, alpha_true)

    initial_loss = torch.mean(
        (model(initial) - initial_target)**2
    )

    # Boundary Condition Loss
    boundary = torch.rand(256, 4, device=device)
    axis = torch.randint(0, 3, (256,), device=device)
    boundary[torch.arange(256), axis] = torch.randint(
        0, 2, (256,), device=device
    ).float()

    boundary_loss = torch.mean(model(boundary)**2)

    # Combined PINN Loss
    total_loss = (
        data_loss + physics_loss
        + initial_loss + boundary_loss
    )

    total_loss.backward()
    optimizer.step()
    scheduler.step()

    if epoch % 400 == 0:
        print(f"Epoch: {epoch} | Loss: {total_loss.item():.6f} "
              f"| Alpha: {torch.exp(log_alpha).item():.5f}")

print("Estimated Thermal Diffusivity:",
      torch.exp(log_alpha).item())

# 5. Temperature Prediction
model.eval()

grid = 50
x = np.linspace(0, 1, grid)
y = np.linspace(0, 1, grid)
X, Y = np.meshgrid(x, y)
Z = np.full_like(X, 0.5)

def predict_temperature(time):
    inputs = np.column_stack([
        X.ravel(), Y.ravel(), Z.ravel(),
        np.full(X.size, time / 10)
    ])

    inputs = torch.tensor(
        inputs, dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        result = model(inputs).cpu().numpy()

    return result.reshape(grid, grid)

# 6. Interactive Time-Series Playback
fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.25)

contour = ax.contourf(
    X, Y, predict_temperature(0),
    levels=30, cmap="inferno"
)

ax.set_title("AeroTwin Temperature Distribution")
ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")

slider_ax = plt.axes([0.2, 0.08, 0.65, 0.04])
time_slider = Slider(
    slider_ax, "Time (seconds)", 0, 10, valinit=0
)

def update(value):
    ax.clear()
    ax.contourf(
        X, Y, predict_temperature(value),
        levels=30, cmap="inferno"
    )
    ax.set_title(f"Temperature at {value:.2f} seconds")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    fig.canvas.draw_idle()

time_slider.on_changed(update)

plt.show()