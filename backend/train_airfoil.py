
import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.pinn_model import PINN
from src.airfoil_physics_loss import calculate_total_loss


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loss(
    model,
    points,
    boundary_data,
    reynolds,
    boundary_weight,
    boundary_weights
):
    # Keep autograd enabled because physics loss requires derivatives.
    model.eval()

    losses = calculate_total_loss(
        model=model,
        collocation_points=points,
        boundary_data=boundary_data,
        reynolds_number=reynolds,
        boundary_weight=boundary_weight,
        boundary_weights=boundary_weights
    )

    result = {
        key: losses[key].detach().item()
        for key in (
            "total_loss",
            "physics_loss",
            "continuity_loss",
            "momentum_x_loss",
            "momentum_y_loss",
            "boundary_loss"
        )
    }

    model.train()
    return result


def main():

    # --------------------------------
    # 1. Training arguments
    # --------------------------------

    parser = argparse.ArgumentParser(
        description="Train AeroTwin with weighted boundary losses"
    )

    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--collocation", type=int, default=512)
    parser.add_argument("--validation-points", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--boundary-weight", type=float, default=10.0)
    parser.add_argument("--airfoil-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if min(args.epochs, args.collocation, args.validation_points) < 1:
        raise ValueError("Epoch and point counts must be positive.")

    if min(
        args.learning_rate,
        args.reynolds,
        args.boundary_weight,
        args.airfoil_weight
    ) <= 0:
        raise ValueError("All weights and physical parameters must be positive.")

    set_random_seed(args.seed)

    # --------------------------------
    # 2. Device configuration
    # --------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAeroTwin Weighted Boundary Training")
    print("-----------------------------------")
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Collocation points:", args.collocation)
    print("Validation points:", args.validation_points)
    print("Learning rate:", args.learning_rate)
    print("Reynolds number:", args.reynolds)
    print("Boundary weight:", args.boundary_weight)
    print("Airfoil relative weight:", args.airfoil_weight)

    # --------------------------------
    # 3. Load datasets
    # --------------------------------

    domain_path = Path(
        "dataset/processed/airfoil_domain.csv"
    )

    boundary_path = Path(
        "dataset/processed/boundary_conditions.csv"
    )

    if not domain_path.exists():
        raise FileNotFoundError(
            "Airfoil domain dataset not found."
        )

    if not boundary_path.exists():
        raise FileNotFoundError(
            "Boundary conditions dataset not found."
        )

    domain = pd.read_csv(domain_path)
    boundary_df = pd.read_csv(boundary_path)

    if domain.empty or boundary_df.empty:
        raise ValueError("Training datasets cannot be empty.")

    if not {"x", "y"}.issubset(domain.columns):
        raise ValueError("Domain CSV must contain x and y columns.")

    required_boundary = {
        "boundary", "x", "y", "u", "v", "p"
    }

    if not required_boundary.issubset(boundary_df.columns):
        raise ValueError(
            "Boundary CSV must contain boundary, x, y, u, v and p."
        )

    print("\nDataset information")
    print("Fluid points:", len(domain))
    print("Boundary points:", len(boundary_df))

    # --------------------------------
    # 4. Prepare boundary data
    # --------------------------------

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

    print("Boundary groups:", list(boundary_data.keys()))

    if not any(name.lower() == "airfoil" for name in boundary_data):
        raise ValueError(
            "Airfoil boundary group was not found in boundary_conditions.csv."
        )

    # --------------------------------
    # 5. Prepare fluid coordinates
    # --------------------------------

    fluid_coordinates = torch.tensor(
        domain[["x", "y"]].to_numpy(dtype=np.float32),
        dtype=torch.float32,
        device=device
    )

    if len(fluid_coordinates) < args.validation_points:
        raise ValueError(
            "Validation point count exceeds available fluid points."
        )

    # Select fixed validation points once.
    validation_indices = torch.randperm(
        len(fluid_coordinates),
        device=device
    )[:args.validation_points]

    validation_points = fluid_coordinates[
        validation_indices
    ].clone()

    # --------------------------------
    # 6. Boundary weights
    # --------------------------------

    boundary_weights = {
        name: (
            args.airfoil_weight
            if name.lower() == "airfoil"
            else 1.0
        )
        for name in boundary_data
    }

    print("Boundary relative weights:", boundary_weights)

    # --------------------------------
    # 7. Create PINN model
    # --------------------------------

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

    # --------------------------------
    # 8. Training history
    # --------------------------------

    history = {
        "epoch": [],
        "training_total": [],
        "training_physics": [],
        "training_boundary": [],
        "validation_total": [],
        "validation_physics": [],
        "validation_boundary": [],
        "validation_continuity": [],
        "validation_momentum_x": [],
        "validation_momentum_y": [],
        "learning_rate": []
    }

    best_validation_loss = float("inf")
    best_epoch = 0
    best_state = None

    # --------------------------------
    # 9. Training loop
    # --------------------------------

    model.train()

    for epoch in range(1, args.epochs + 1):

        optimizer.zero_grad(set_to_none=True)

        # Random collocation sampling
        indices = torch.randint(
            0,
            len(fluid_coordinates),
            (args.collocation,),
            device=device
        )

        collocation_points = fluid_coordinates[indices]

        # Calculate training losses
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
                f"Non-finite loss detected at epoch {epoch}."
            )

        # Backpropagation
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        training_total = total_loss.detach().item()
        training_physics = losses["physics_loss"].detach().item()
        training_boundary = losses["boundary_loss"].detach().item()

        # --------------------------------
        # Fixed validation evaluation
        # --------------------------------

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

            scheduler.step(validation["total_loss"])

            # Select checkpoint using fixed validation loss.
            if validation["total_loss"] < best_validation_loss:

                best_validation_loss = validation["total_loss"]
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            # Save history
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

            history["validation_continuity"].append(
                validation["continuity_loss"]
            )

            history["validation_momentum_x"].append(
                validation["momentum_x_loss"]
            )

            history["validation_momentum_y"].append(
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

    # --------------------------------
    # 10. Save best model
    # --------------------------------

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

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
        "seed": args.seed,
        "description": (
            "NACA 0012 PINN with weighted boundary loss"
        )
    }

    model_path = model_dir / "airfoil_pinn_weighted.pth"

    torch.save(checkpoint, model_path)

    # --------------------------------
    # 11. Save training history
    # --------------------------------

    history_path = (
        output_dir / "airfoil_weighted_training_history.csv"
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False
    )

    # --------------------------------
    # 12. Plot training results
    # --------------------------------

    plt.figure(figsize=(12, 7))

    plt.semilogy(
        history["epoch"],
        history["training_total"],
        label="Training total"
    )

    plt.semilogy(
        history["epoch"],
        history["validation_total"],
        label="Validation total"
    )

    plt.semilogy(
        history["epoch"],
        history["validation_physics"],
        label="Validation physics"
    )

    plt.semilogy(
        history["epoch"],
        history["validation_boundary"],
        label="Validation boundary"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss (log scale)")
    plt.title("AeroTwin Weighted Boundary Training")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = (
        graph_dir / "airfoil_weighted_training_loss.png"
    )

    plt.savefig(graph_path, dpi=300)
    plt.show()
    plt.close()

    # --------------------------------
    # 13. Final results
    # --------------------------------

    print("\nWeighted training completed!")
    print("--------------------------------")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_validation_loss)
    print("Saved model:", model_path)
    print("Saved history:", history_path)
    print("Saved graph:", graph_path)
    print("\nOriginal baseline model was not overwritten.")


if __name__ == "__main__":
    main()
