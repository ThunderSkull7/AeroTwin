
import torch
import pandas as pd

from src.pinn_model import PINN
from src.airfoil_physics_loss import calculate_total_loss


def print_losses(losses, indent=0):
    """Print tensors and nested dictionaries safely."""

    for name, value in losses.items():

        prefix = " " * indent

        if isinstance(value, dict):
            print(f"{prefix}{name}:")
            print_losses(value, indent + 4)

        elif torch.is_tensor(value):
            if value.numel() == 1:
                print(f"{prefix}{name}: {value.detach().cpu().item():.6f}")
            else:
                print(
                    f"{prefix}{name}: "
                    f"{value.detach().cpu().mean().item():.6f}"
                )

        else:
            print(f"{prefix}{name}: {value}")


def main():

    print("Starting AeroTwin physics test...")

    device = torch.device("cpu")

    # 1. Load fluid domain
    print("\nLoading airfoil computational domain...")

    domain = pd.read_csv(
        "dataset/processed/airfoil_domain.csv"
    )

    if domain.empty:
        raise ValueError("Airfoil domain dataset is empty.")

    sample = domain.sample(
        n=min(256, len(domain)),
        random_state=42
    )

    collocation_points = torch.tensor(
        sample[["x", "y"]].values,
        dtype=torch.float32,
        device=device
    )

    print("Collocation points:", len(collocation_points))

    # 2. Load boundary conditions
    print("\nLoading boundary conditions...")

    boundary_df = pd.read_csv(
        "dataset/processed/boundary_conditions.csv"
    )

    boundary_data = {}

    for name, group in boundary_df.groupby("boundary"):

        values = group[
            ["x", "y", "u", "v", "p"]
        ].values

        boundary_data[name] = torch.tensor(
            values,
            dtype=torch.float32,
            device=device
        )

        print(f"{name}: {len(group)} points")

    # 3. Create neural network
    print("\nCreating PINN model...")

    model = PINN().to(device)

    model.train()

    # 4. Calculate physics loss
    print("\nCalculating Navier-Stokes physics losses...")

    losses = calculate_total_loss(
        model,
        collocation_points,
        boundary_data,
        reynolds_number=100.0,
        boundary_weight=10.0
    )

    # 5. Display losses
    print("\nAeroTwin Physics Test Results")
    print("--------------------------------")

    print_losses(losses)

    # 6. Test backpropagation
    print("\nTesting gradient calculation...")

    total_loss = losses["total_loss"]

    if not torch.is_tensor(total_loss):
        raise TypeError("total_loss must be a PyTorch tensor.")

    if not total_loss.requires_grad:
        raise RuntimeError(
            "total_loss does not support gradient calculation."
        )

    total_loss.backward()

    # 7. Check model gradients
    gradients_found = any(
        parameter.grad is not None
        for parameter in model.parameters()
    )

    if not gradients_found:
        raise RuntimeError("No model gradients were calculated.")

    print("Gradient calculation: SUCCESS")
    print("Model gradients detected: YES")

    print("\nAirfoil physics test completed successfully!")


if __name__ == "__main__":
    main()
