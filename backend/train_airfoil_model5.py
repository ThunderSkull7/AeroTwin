
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.pinn_model import PINN
from src.airfoil_geometry import generate_naca0012
from src.airfoil_physics_loss import calculate_total_loss


# ==================================================
# 1. REPRODUCIBILITY
# ==================================================

def set_random_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 2. PREPARE THREE SAMPLING REGIONS
# ==================================================

def prepare_sampling_regions(domain, device):

    coordinates = domain[
        ["x", "y"]
    ].to_numpy(dtype=np.float32)

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    x_surface, upper_y, lower_y = generate_naca0012(2000)

    upper = np.interp(x, x_surface, upper_y)
    lower = np.interp(x, x_surface, lower_y)

    distance = np.minimum(
        np.abs(y - upper),
        np.abs(y - lower)
    )

    # Region 1: Near the airfoil surface
    near_mask = (
        (x >= 0.0)
        & (x <= 1.0)
        & (distance <= 0.15)
    )

    # Region 2: Wake behind the airfoil
    wake_mask = (
        (x > 1.0)
        & (x <= 2.0)
        & (np.abs(y) <= 0.35)
    )

    near_indices = np.where(near_mask)[0]
    wake_indices = np.where(wake_mask)[0]

    if len(near_indices) == 0:
        raise ValueError("No near-airfoil points found.")

    if len(wake_indices) == 0:
        raise ValueError("No wake-region points found.")

    fluid_points = torch.tensor(
        coordinates,
        dtype=torch.float32,
        device=device
    )

    near_indices = torch.tensor(
        near_indices,
        dtype=torch.long,
        device=device
    )

    wake_indices = torch.tensor(
        wake_indices,
        dtype=torch.long,
        device=device
    )

    return fluid_points, near_indices, wake_indices


# ==================================================
# 3. THREE-REGION COLLOCATION SAMPLING
# ==================================================

def sample_collocation_points(
    fluid_points,
    near_indices,
    wake_indices,
    batch_size,
    device
):

    near_count = int(batch_size * 0.4)
    wake_count = int(batch_size * 0.3)
    global_count = batch_size - near_count - wake_count

    near_selection = near_indices[
        torch.randint(
            len(near_indices),
            (near_count,),
            device=device
        )
    ]

    wake_selection = wake_indices[
        torch.randint(
            len(wake_indices),
            (wake_count,),
            device=device
        )
    ]

    global_selection = torch.randint(
        len(fluid_points),
        (global_count,),
        device=device
    )

    indices = torch.cat([
        near_selection,
        wake_selection,
        global_selection
    ])

    indices = indices[
        torch.randperm(
            len(indices),
            device=device
        )
    ]

    return fluid_points[indices]


# ==================================================
# 4. PREPARE BOUNDARY DATA
# ==================================================

def prepare_boundary_data(boundary_df, device):

    required = {
        "boundary", "x", "y", "u", "v", "p"
    }

    if not required.issubset(boundary_df.columns):
        raise ValueError(
            "Boundary dataset is missing required columns."
        )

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

    if not any(
        name.lower() == "airfoil"
        for name in boundary_data
    ):
        raise ValueError("Airfoil boundary is missing.")

    return boundary_data


# ==================================================
# 5. EVALUATE FIXED VALIDATION POINTS
# ==================================================

def evaluate_loss(
    model,
    points,
    boundary_data,
    reynolds,
    boundary_weight,
    boundary_weights
):

    model.eval()

    # Physics derivatives require autograd.
    # Do not wrap this calculation in torch.no_grad().

    losses = calculate_total_loss(
        model=model,
        collocation_points=points,
        boundary_data=boundary_data,
        reynolds_number=reynolds,
        boundary_weight=boundary_weight,
        boundary_weights=boundary_weights
    )

    result = {
        name: losses[name].detach().item()
        for name in [
            "total_loss",
            "physics_loss",
            "continuity_loss",
            "momentum_x_loss",
            "momentum_y_loss",
            "boundary_loss"
        ]
    }

    model.train()

    return result


# ==================================================
# 6. MAIN TRAINING FUNCTION
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="AeroTwin Model 5 training"
    )

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--collocation", type=int, default=512)
    parser.add_argument("--validation-points", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--boundary-weight", type=float, default=20.0)
    parser.add_argument("--airfoil-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if min(
        args.epochs,
        args.collocation,
        args.validation_points
    ) < 1:
        raise ValueError("Point counts and epochs must be positive.")

    if min(
        args.learning_rate,
        args.reynolds,
        args.boundary_weight,
        args.airfoil_weight
    ) <= 0:
        raise ValueError("Training parameters must be positive.")

    set_random_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN MODEL 5 TRAINING")
    print("=========================")

    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Collocation points:", args.collocation)
    print("Validation points:", args.validation_points)
    print("Reynolds number:", args.reynolds)

    # ----------------------------------------------
    # Load datasets
    # ----------------------------------------------

    domain_path = Path(
        "dataset/processed/airfoil_domain.csv"
    )

    boundary_path = Path(
        "dataset/processed/boundary_conditions.csv"
    )

    if not domain_path.exists():
        raise FileNotFoundError(domain_path)

    if not boundary_path.exists():
        raise FileNotFoundError(boundary_path)

    domain = pd.read_csv(domain_path)
    boundary_df = pd.read_csv(boundary_path)

    if domain.empty or boundary_df.empty:
        raise ValueError("Training datasets are empty.")

    # ----------------------------------------------
    # Prepare sampling regions
    # ----------------------------------------------

    (
        fluid_points,
        near_indices,
        wake_indices
    ) = prepare_sampling_regions(
        domain,
        device
    )

    print("\nSampling regions")
    print("----------------")
    print("Total fluid points:", len(fluid_points))
    print("Near-airfoil points:", len(near_indices))
    print("Wake-region points:", len(wake_indices))
    print("Sampling proportions: 40% near, 30% wake, 30% global")

    if len(fluid_points) < args.validation_points:
        raise ValueError(
            "Validation points exceed available fluid points."
        )

    # ----------------------------------------------
    # Boundary conditions and weights
    # ----------------------------------------------

    boundary_data = prepare_boundary_data(
        boundary_df,
        device
    )

    boundary_weights = {
        name: (
            args.airfoil_weight
            if name.lower() == "airfoil"
            else 1.0
        )
        for name in boundary_data
    }

    print("Boundary groups:", list(boundary_data.keys()))
    print("Boundary weights:", boundary_weights)

    # ----------------------------------------------
    # Fixed validation set
    # ----------------------------------------------

    validation_indices = torch.randperm(
        len(fluid_points),
        device=device
    )[:args.validation_points]

    validation_points = fluid_points[
        validation_indices
    ].clone()

    # ----------------------------------------------
    # Create a new model
    # ----------------------------------------------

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
        patience=60,
        min_lr=1e-6
    )

    # ----------------------------------------------
    # Training history
    # ----------------------------------------------

    history = {
        "epoch": [],
        "training_total": [],
        "training_physics": [],
        "training_boundary": [],
        "validation_total": [],
        "validation_physics": [],
        "validation_boundary": [],
        "continuity": [],
        "momentum_x": [],
        "momentum_y": [],
        "learning_rate": []
    }

    best_validation_loss = float("inf")
    best_epoch = 0
    best_state = None

    # ----------------------------------------------
    # Training loop
    # ----------------------------------------------

    print("\nStarting Model 5 training...\n")

    for epoch in range(1, args.epochs + 1):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        collocation_points = sample_collocation_points(
            fluid_points=fluid_points,
            near_indices=near_indices,
            wake_indices=wake_indices,
            batch_size=args.collocation,
            device=device
        )

        losses = calculate_total_loss(
            model=model,
            collocation_points=collocation_points,
            boundary_data=boundary_data,
            reynolds_number=args.reynolds,
            boundary_weight=args.boundary_weight,
            boundary_weights=boundary_weights
        )

        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite training loss at epoch {epoch}."
            )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        training_total = total_loss.detach().item()
        training_physics = losses[
            "physics_loss"
        ].detach().item()

        training_boundary = losses[
            "boundary_loss"
        ].detach().item()

        # ------------------------------------------
        # Validation every 10 epochs
        # ------------------------------------------

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == args.epochs
        ):

            validation = evaluate_loss(
                model=model,
                points=validation_points,
                boundary_data=boundary_data,
                reynolds=args.reynolds,
                boundary_weight=args.boundary_weight,
                boundary_weights=boundary_weights
            )

            if not np.isfinite(validation["total_loss"]):
                raise RuntimeError(
                    f"Non-finite validation loss at epoch {epoch}."
                )

            scheduler.step(
                validation["total_loss"]
            )

            if (
                validation["total_loss"]
                < best_validation_loss
            ):

                best_validation_loss = (
                    validation["total_loss"]
                )

                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            history["epoch"].append(epoch)
            history["training_total"].append(training_total)
            history["training_physics"].append(training_physics)
            history["training_boundary"].append(training_boundary)

            history["validation_total"].append(
                validation["total_loss"]
            )

            history["validation_physics"].append(
                validation["physics_loss"]
            )

            history["validation_boundary"].append(
                validation["boundary_loss"]
            )

            history["continuity"].append(
                validation["continuity_loss"]
            )

            history["momentum_x"].append(
                validation["momentum_x_loss"]
            )

            history["momentum_y"].append(
                validation["momentum_y_loss"]
            )

            history["learning_rate"].append(
                optimizer.param_groups[0]["lr"]
            )

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Train: {training_total:.6f} | "
                f"Validation: {validation['total_loss']:.6f} | "
                f"Physics: {validation['physics_loss']:.6f} | "
                f"Continuity: {validation['continuity_loss']:.6f} | "
                f"Momentum X: {validation['momentum_x_loss']:.6f} | "
                f"Momentum Y: {validation['momentum_y_loss']:.6f} | "
                f"Boundary: {validation['boundary_loss']:.6f}"
            )

    if best_state is None:
        raise RuntimeError("No valid Model 5 checkpoint was created.")

    # ==================================================
    # 7. SAVE MODEL 5 SEPARATELY
    # ==================================================

    model_dir = Path("models")
    output_dir = Path("outputs")
    graph_dir = output_dir / "graphs"

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": best_state,
        "hidden_width": 64,
        "hidden_layers": 4,
        "reynolds_number": args.reynolds,
        "domain": [-1.0, 2.0, -1.0, 1.0],
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "boundary_weight": args.boundary_weight,
        "boundary_group_weights": boundary_weights,
        "validation_point_count": args.validation_points,
        "sampling_strategy": "40% near-airfoil, 30% wake, 30% global",
        "seed": args.seed,
        "description": (
            "AeroTwin Model 5: three-region collocation sampling "
            "with weighted boundary loss"
        )
    }

    model_path = (
        model_dir / "airfoil_pinn_model5.pth"
    )

    torch.save(
        checkpoint,
        model_path
    )

    # ==================================================
    # 8. SAVE TRAINING HISTORY
    # ==================================================

    history_path = (
        output_dir / "airfoil_model5_training_history.csv"
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False
    )

    # ==================================================
    # 9. SAVE TRAINING GRAPH
    # ==================================================

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.semilogy(
        history["epoch"],
        history["training_total"],
        label="Training total"
    )

    ax.semilogy(
        history["epoch"],
        history["validation_total"],
        label="Validation total"
    )

    ax.semilogy(
        history["epoch"],
        history["validation_physics"],
        label="Validation physics"
    )

    ax.semilogy(
        history["epoch"],
        history["validation_boundary"],
        label="Validation boundary"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("AeroTwin Model 5 Training")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    graph_path = (
        graph_dir / "airfoil_model5_training_loss.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.close()

    # ==================================================
    # 10. FINAL RESULTS
    # ==================================================

    print("\nMODEL 5 TRAINING COMPLETED")
    print("==========================")

    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_validation_loss)

    print("Saved model:", model_path)
    print("Saved history:", history_path)
    print("Saved graph:", graph_path)

    print("\nModel 4 was not modified.")
    print("Model 3 was not modified.")


if __name__ == "__main__":
    main()
