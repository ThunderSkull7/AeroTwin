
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


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_collocation_points(domain, device, near_distance):
    coordinates = domain[["x", "y"]].to_numpy(dtype=np.float32)

    x_surface, upper_y, lower_y = generate_naca0012(2000)

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    upper_surface = np.interp(x, x_surface, upper_y)
    lower_surface = np.interp(x, x_surface, lower_y)

    distance = np.minimum(
        np.abs(y - upper_surface),
        np.abs(y - lower_surface)
    )

    near_mask = (
        (x >= 0.0)
        & (x <= 1.0)
        & (distance <= near_distance)
    )

    near_indices = np.where(near_mask)[0]

    if len(near_indices) == 0:
        raise ValueError("No near-airfoil points found.")

    fluid_coordinates = torch.tensor(
        coordinates,
        dtype=torch.float32,
        device=device
    )

    near_indices = torch.tensor(
        near_indices,
        dtype=torch.long,
        device=device
    )

    return fluid_coordinates, near_indices


def sample_collocation_points(
    fluid_coordinates,
    near_indices,
    batch_size,
    near_fraction,
    device
):
    near_count = int(batch_size * near_fraction)
    global_count = batch_size - near_count

    near_selection = near_indices[
        torch.randint(
            0,
            len(near_indices),
            (near_count,),
            device=device
        )
    ]

    global_selection = torch.randint(
        0,
        len(fluid_coordinates),
        (global_count,),
        device=device
    )

    indices = torch.cat([
        near_selection,
        global_selection
    ])

    indices = indices[
        torch.randperm(len(indices), device=device)
    ]

    return fluid_coordinates[indices]


def evaluate_loss(
    model,
    points,
    boundary_data,
    reynolds,
    boundary_weight,
    boundary_weights
):
    model.eval()

    # Autograd must remain enabled for physics derivatives.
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

    parser = argparse.ArgumentParser(
        description="AeroTwin Model 4: balanced physics and boundary training"
    )

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--collocation", type=int, default=512)
    parser.add_argument("--validation-points", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--boundary-weight", type=float, default=15.0)
    parser.add_argument("--airfoil-weight", type=float, default=2.0)
    parser.add_argument("--near-fraction", type=float, default=0.5)
    parser.add_argument("--near-distance", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if min(
        args.epochs,
        args.collocation,
        args.validation_points
    ) < 1:
        raise ValueError("Epoch and point counts must be positive.")

    if min(
        args.learning_rate,
        args.reynolds,
        args.boundary_weight,
        args.airfoil_weight,
        args.near_distance
    ) <= 0:
        raise ValueError("Weights and physical parameters must be positive.")

    if not 0.0 <= args.near_fraction <= 1.0:
        raise ValueError("Near fraction must be between 0 and 1.")

    set_random_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAeroTwin Model 4 Training")
    print("=========================")
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Collocation points:", args.collocation)
    print("Validation points:", args.validation_points)
    print("Learning rate:", args.learning_rate)
    print("Reynolds number:", args.reynolds)
    print("Boundary weight:", args.boundary_weight)
    print("Airfoil relative weight:", args.airfoil_weight)
    print("Near-airfoil fraction:", args.near_fraction)
    print("Near-airfoil distance:", args.near_distance)

    # 1. Load datasets
    domain_path = Path("dataset/processed/airfoil_domain.csv")
    boundary_path = Path("dataset/processed/boundary_conditions.csv")

    if not domain_path.exists():
        raise FileNotFoundError(f"Missing dataset: {domain_path}")

    if not boundary_path.exists():
        raise FileNotFoundError(f"Missing dataset: {boundary_path}")

    domain = pd.read_csv(domain_path)
    boundary_df = pd.read_csv(boundary_path)

    if domain.empty or boundary_df.empty:
        raise ValueError("Training datasets cannot be empty.")

    if not {"x", "y"}.issubset(domain.columns):
        raise ValueError("Domain CSV must contain x and y.")

    required_columns = {
        "boundary", "x", "y", "u", "v", "p"
    }

    if not required_columns.issubset(boundary_df.columns):
        raise ValueError("Boundary CSV is missing required columns.")

    # 2. Prepare boundary data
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

    if not any(name.lower() == "airfoil" for name in boundary_data):
        raise ValueError("Airfoil boundary group was not found.")

    # 3. Prepare focused collocation sampling
    fluid_coordinates, near_indices = prepare_collocation_points(
        domain,
        device,
        args.near_distance
    )

    print("\nDataset information")
    print("Fluid points:", len(fluid_coordinates))
    print("Near-airfoil points:", len(near_indices))
    print("Boundary groups:", list(boundary_data.keys()))

    if len(fluid_coordinates) < args.validation_points:
        raise ValueError(
            f"Need at least {args.validation_points} fluid points "
            f"for validation, but found {len(fluid_coordinates)}."
        )

    # 4. Fixed validation points
    validation_indices = torch.randperm(
        len(fluid_coordinates),
        device=device
    )[:args.validation_points]

    validation_points = fluid_coordinates[
        validation_indices
    ].clone()

    # 5. Boundary group weights
    boundary_weights = {
        name: (
            args.airfoil_weight
            if name.lower() == "airfoil"
            else 1.0
        )
        for name in boundary_data
    }

    print("Boundary relative weights:", boundary_weights)

    # 6. Create PINN model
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

    # 7. Training history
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

    # 8. Training loop
    model.train()

    for epoch in range(1, args.epochs + 1):

        optimizer.zero_grad(set_to_none=True)

        collocation_points = sample_collocation_points(
            fluid_coordinates=fluid_coordinates,
            near_indices=near_indices,
            batch_size=args.collocation,
            near_fraction=args.near_fraction,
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
                f"Non-finite loss detected at epoch {epoch}."
            )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        training_total = total_loss.detach().item()
        training_physics = losses["physics_loss"].detach().item()
        training_boundary = losses["boundary_loss"].detach().item()

        # 9. Validation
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

            if validation["total_loss"] < best_validation_loss:

                best_validation_loss = validation["total_loss"]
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

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    # 10. Save Model 4 separately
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
        "near_fraction": args.near_fraction,
        "near_distance": args.near_distance,
        "sampling_strategy": "50% near-airfoil, 50% global",
        "seed": args.seed,
        "description": (
            "AeroTwin Model 4: balanced physics and weighted boundaries "
            "with focused collocation sampling"
        )
    }

    model_path = model_dir / "airfoil_pinn_model4.pth"
    torch.save(checkpoint, model_path)

    # 11. Save training history
    history_path = output_dir / "airfoil_model4_training_history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    # 12. Plot training results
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
    plt.title("AeroTwin Model 4 Training")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = graph_dir / "airfoil_model4_training_loss.png"

    plt.savefig(graph_path, dpi=300)
    plt.close()

    # 13. Final results
    print("\nAeroTwin Model 4 training completed!")
    print("------------------------------------")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_validation_loss)
    print("Saved model:", model_path)
    print("Saved history:", history_path)
    print("Saved graph:", graph_path)
    print("Previous models were not overwritten.")


if __name__ == "__main__":
    main()
