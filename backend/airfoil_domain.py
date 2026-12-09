
import argparse
import random
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.pinn_model import PINN
from src.airfoil_physics_loss import calculate_total_loss
from src.airfoil_geometry import generate_naca0012


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

def set_random_seed(seed):
    """Set random seeds for reproducible training."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. PREPARE COLLOCATION SAMPLING
# ==========================================

def prepare_collocation_points(domain, device):
    """
    Separate fluid points into:
    1. Points near the airfoil
    2. Points throughout the fluid domain
    """

    fluid_array = domain[
        ["x", "y"]
    ].to_numpy(dtype=np.float32)

    fluid_coordinates = torch.tensor(
        fluid_array,
        dtype=torch.float32,
        device=device
    )

    # Generate NACA 0012 geometry
    airfoil_x, upper_y, lower_y = generate_naca0012(500)

    point_x = fluid_array[:, 0]
    point_y = fluid_array[:, 1]

    # Estimate distance from each point to the airfoil surface
    upper_surface = np.interp(
        point_x,
        airfoil_x,
        upper_y
    )

    lower_surface = np.interp(
        point_x,
        airfoil_x,
        lower_y
    )

    surface_distance = np.minimum(
        np.abs(point_y - upper_surface),
        np.abs(point_y - lower_surface)
    )

    # Identify points near the airfoil
    near_mask = (
        (point_x >= 0.0)
        & (point_x <= 1.0)
        & (surface_distance <= 0.15)
    )

    near_indices_array = np.where(near_mask)[0]

    if len(near_indices_array) == 0:
        raise ValueError(
            "No near-airfoil points found. "
            "Check the computational domain."
        )

    near_indices = torch.tensor(
        near_indices_array,
        dtype=torch.long,
        device=device
    )

    print("\nCollocation sampling information")
    print("--------------------------------")
    print("Total fluid points:", len(fluid_coordinates))
    print("Near-airfoil points:", len(near_indices))
    print(
        "Remaining global points:",
        len(fluid_coordinates) - len(near_indices)
    )

    return fluid_coordinates, near_indices


def sample_collocation_points(
    fluid_coordinates,
    near_indices,
    batch_size
):
    """
    Sample approximately 50% near-airfoil points
    and 50% global fluid-domain points.
    """

    near_count = batch_size // 2
    global_count = batch_size - near_count

    # Sample near the airfoil
    near_sample_indices = near_indices[
        torch.randint(
            0,
            len(near_indices),
            (near_count,),
            device=fluid_coordinates.device
        )
    ]

    # Sample across the entire fluid domain
    global_sample_indices = torch.randint(
        0,
        len(fluid_coordinates),
        (global_count,),
        device=fluid_coordinates.device
    )

    # Combine samples
    indices = torch.cat([
        near_sample_indices,
        global_sample_indices
    ])

    # Shuffle samples
    indices = indices[
        torch.randperm(
            len(indices),
            device=fluid_coordinates.device
        )
    ]

    collocation_points = fluid_coordinates[indices]

    return collocation_points


# ==========================================
# 3. MAIN TRAINING FUNCTION
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Train AeroTwin NACA 0012 PINN"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--collocation",
        type=int,
        default=512
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--reynolds",
        type=float,
        default=100.0
    )

    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=10.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.collocation < 2:
        raise ValueError(
            "Epochs must be positive and collocation must be at least 2."
        )

    if args.learning_rate <= 0 or args.reynolds <= 0:
        raise ValueError(
            "Learning rate and Reynolds number must be positive."
        )

    if args.boundary_weight <= 0:
        raise ValueError(
            "Boundary weight must be positive."
        )

    set_random_seed(args.seed)

    # ==========================================
    # 4. SELECT DEVICE
    # ==========================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN AIRFOIL PINN TRAINING")
    print("=" * 45)

    print("Training device:", device)
    print("Epochs:", args.epochs)
    print("Collocation points:", args.collocation)
    print("Learning rate:", args.learning_rate)
    print("Reynolds number:", args.reynolds)
    print("Boundary weight:", args.boundary_weight)

    # ==========================================
    # 5. LOAD DATASETS
    # ==========================================

    domain_path = Path(
        "dataset/processed/airfoil_domain.csv"
    )

    boundary_path = Path(
        "dataset/processed/boundary_conditions.csv"
    )

    if not domain_path.exists():
        raise FileNotFoundError(
            "Airfoil domain dataset not found. "
            "Run python -m src.airfoil_domain first."
        )

    if not boundary_path.exists():
        raise FileNotFoundError(
            "Boundary dataset not found. "
            "Run python -m src.boundary_conditions first."
        )

    domain = pd.read_csv(domain_path)
    boundary_df = pd.read_csv(boundary_path)

    required_domain = {"x", "y"}

    required_boundary = {
        "boundary",
        "x",
        "y",
        "u",
        "v",
        "p"
    }

    if not required_domain.issubset(domain.columns):
        raise ValueError(
            "Domain CSV must contain x and y columns."
        )

    if not required_boundary.issubset(boundary_df.columns):
        raise ValueError(
            "Boundary CSV must contain boundary, x, y, u, v and p."
        )

    if domain.empty or boundary_df.empty:
        raise ValueError(
            "Training datasets cannot be empty."
        )

    print("\nDataset information")
    print("--------------------------------")
    print("Fluid points:", len(domain))
    print("Boundary points:", len(boundary_df))

    # ==========================================
    # 6. PREPARE BOUNDARY DATA
    # ==========================================

    boundary_data = {}

    for name, group in boundary_df.groupby("boundary"):

        values = group[
            ["x", "y", "u", "v", "p"]
        ].to_numpy(dtype=np.float32)

        boundary_data[name] = torch.tensor(
            values,
            dtype=torch.float32,
            device=device
        )

    print(
        "Boundary groups:",
        list(boundary_data.keys())
    )

    # ==========================================
    # 7. PREPARE COLLOCATION POINTS
    # ==========================================

    fluid_coordinates, near_indices = (
        prepare_collocation_points(
            domain,
            device
        )
    )

    # ==========================================
    # 8. CREATE PINN MODEL
    # ==========================================

    model = PINN(
        hidden_width=64,
        hidden_layers=4
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=50,
        min_lr=1e-6
    )

    # ==========================================
    # 9. TRAINING HISTORY
    # ==========================================

    history = {
        "total": [],
        "physics": [],
        "continuity": [],
        "momentum_x": [],
        "momentum_y": [],
        "boundary": [],
        "learning_rate": []
    }

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    # ==========================================
    # 10. TRAINING LOOP
    # ==========================================

    model.train()

    for epoch in range(1, args.epochs + 1):

        optimizer.zero_grad(set_to_none=True)

        # Sample near-airfoil and global points
        collocation_points = sample_collocation_points(
            fluid_coordinates,
            near_indices,
            args.collocation
        )

        # Calculate losses
        losses = calculate_total_loss(
            model=model,
            collocation_points=collocation_points,
            boundary_data=boundary_data,
            reynolds_number=args.reynolds,
            boundary_weight=args.boundary_weight
        )

        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss detected at epoch {epoch}."
            )

        # Backpropagation
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        # Record loss values
        values = {
            "total": total_loss.detach().item(),
            "physics": losses["physics_loss"].detach().item(),
            "continuity": losses["continuity_loss"].detach().item(),
            "momentum_x": losses["momentum_x_loss"].detach().item(),
            "momentum_y": losses["momentum_y_loss"].detach().item(),
            "boundary": losses["boundary_loss"].detach().item()
        }

        for key, value in values.items():
            history[key].append(value)

        # Learning-rate scheduling
        scheduler.step(values["total"])

        current_lr = optimizer.param_groups[0]["lr"]

        history["learning_rate"].append(
            current_lr
        )

        # Save best model
        if values["total"] < best_loss:

            best_loss = values["total"]
            best_epoch = epoch

            best_state = copy.deepcopy({
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            })

        # Display progress
        if (
            epoch == 1
            or epoch % 50 == 0
            or epoch == args.epochs
        ):

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Total: {values['total']:.6f} | "
                f"Physics: {values['physics']:.6f} | "
                f"Continuity: {values['continuity']:.6f} | "
                f"Momentum X: {values['momentum_x']:.6f} | "
                f"Momentum Y: {values['momentum_y']:.6f} | "
                f"Boundary: {values['boundary']:.6f} | "
                f"LR: {current_lr:.7f}"
            )

    # ==========================================
    # 11. SAVE BEST MODEL
    # ==========================================

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid model."
        )

    model_dir = Path("models")
    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model_state_dict": best_state,
        "hidden_width": 64,
        "hidden_layers": 4,
        "reynolds_number": args.reynolds,
        "domain": [-1.0, 2.0, -1.0, 1.0],
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_training_loss": best_loss,
        "sampling_strategy": (
            "50 percent near-airfoil and "
            "50 percent global fluid-domain sampling"
        ),
        "description": (
            "NACA 0012 steady incompressible PINN prototype"
        )
    }

    model_path = model_dir / "airfoil_pinn.pth"

    torch.save(
        checkpoint,
        model_path
    )

    # ==========================================
    # 12. SAVE TRAINING HISTORY
    # ==========================================

    output_dir = Path("outputs")
    graph_dir = output_dir / "graphs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    graph_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history_df = pd.DataFrame(history)

    history_path = (
        output_dir / "airfoil_training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # ==========================================
    # 13. PLOT TRAINING LOSSES
    # ==========================================

    plt.figure(figsize=(12, 7))

    plt.semilogy(
        history["total"],
        label="Total loss"
    )

    plt.semilogy(
        history["physics"],
        label="Physics loss"
    )

    plt.semilogy(
        history["continuity"],
        label="Continuity loss"
    )

    plt.semilogy(
        history["momentum_x"],
        label="X-momentum loss"
    )

    plt.semilogy(
        history["momentum_y"],
        label="Y-momentum loss"
    )

    plt.semilogy(
        history["boundary"],
        label="Boundary loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss (log scale)")

    plt.title(
        "AeroTwin NACA 0012 PINN Training History"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = (
        graph_dir / "airfoil_training_loss.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()
    plt.close()

    # ==========================================
    # 14. FINAL RESULTS
    # ==========================================

    print("\nTRAINING COMPLETED")
    print("=" * 45)

    print("Best epoch:", best_epoch)
    print("Best training loss:", best_loss)
    print("Final training loss:", history["total"][-1])

    print("\nSaved files:")
    print("Model:", model_path)
    print("History:", history_path)
    print("Graph:", graph_path)


if __name__ == "__main__":
    main()
