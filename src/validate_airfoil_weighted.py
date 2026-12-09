
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from src.pinn_model import PINN
from src.airfoil_physics_loss import calculate_navier_stokes


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_path = Path("models/airfoil_pinn_weighted.pth")
    domain_path = Path("dataset/processed/airfoil_domain.csv")
    boundary_path = Path("dataset/processed/boundary_conditions.csv")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not domain_path.exists():
        raise FileNotFoundError(f"Domain file not found: {domain_path}")

    if not boundary_path.exists():
        raise FileNotFoundError(f"Boundary file not found: {boundary_path}")

    print("Device:", device)
    print("Loading weighted model...")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model = PINN(
        hidden_width=checkpoint.get("hidden_width", 64),
        hidden_layers=checkpoint.get("hidden_layers", 4)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    reynolds_number = checkpoint.get("reynolds_number", 100.0)

    print("Model loaded successfully.")
    print("Reynolds number:", reynolds_number)

    # --------------------------------
    # 1. Load datasets
    # --------------------------------

    domain_df = pd.read_csv(domain_path)
    boundary_df = pd.read_csv(boundary_path)

    required_domain = {"x", "y"}
    required_boundary = {"x", "y", "u", "v", "p", "boundary"}

    if not required_domain.issubset(domain_df.columns):
        raise ValueError("Domain CSV must contain x and y columns.")

    if not required_boundary.issubset(boundary_df.columns):
        raise ValueError(
            "Boundary CSV must contain x, y, u, v, p and boundary columns."
        )

    domain_coordinates = domain_df[["x", "y"]].to_numpy(
        dtype=np.float32
    )

    # --------------------------------
    # 2. Calculate physics residuals
    # --------------------------------

    print("\nCalculating physics residuals...")

    batch_size = 512
    residual_results = []

    for start in range(0, len(domain_coordinates), batch_size):
        batch = domain_coordinates[start:start + batch_size]

        coordinates = torch.tensor(
            batch,
            dtype=torch.float32,
            device=device
        )

        continuity, momentum_x, momentum_y = calculate_navier_stokes(
            model,
            coordinates,
            reynolds_number
        )

        batch_results = torch.cat(
            [
                continuity.detach(),
                momentum_x.detach(),
                momentum_y.detach()
            ],
            dim=1
        ).cpu().numpy()

        residual_results.append(batch_results)

        print(
            f"Processed {min(start + batch_size, len(domain_coordinates))}"
            f" / {len(domain_coordinates)} points",
            end="\r"
        )

    residuals = np.vstack(residual_results)

    residual_df = pd.DataFrame(
        residuals,
        columns=[
            "continuity_residual",
            "momentum_x_residual",
            "momentum_y_residual"
        ]
    )

    residual_df.insert(0, "y", domain_coordinates[:, 1])
    residual_df.insert(0, "x", domain_coordinates[:, 0])

    physics_metrics = {
        "continuity_rmse": float(
            np.sqrt(np.mean(residuals[:, 0] ** 2))
        ),
        "momentum_x_rmse": float(
            np.sqrt(np.mean(residuals[:, 1] ** 2))
        ),
        "momentum_y_rmse": float(
            np.sqrt(np.mean(residuals[:, 2] ** 2))
        )
    }

    # --------------------------------
    # 3. Check boundary conditions
    # --------------------------------

    print("\n\nChecking boundary conditions...")

    boundary_metrics = {}

    for boundary_name, group in boundary_df.groupby("boundary"):
        coordinates = torch.tensor(
            group[["x", "y"]].to_numpy(dtype=np.float32),
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            predictions = model(coordinates).cpu().numpy()

        actual = group[["u", "v", "p"]].to_numpy(
            dtype=np.float32
        )

        field_metrics = {}

        for index, field in enumerate(["u", "v", "p"]):
            valid = np.isfinite(actual[:, index])

            if np.any(valid):
                errors = (
                    predictions[valid, index] - actual[valid, index]
                )

                field_metrics[f"{field}_rmse"] = float(
                    np.sqrt(np.mean(errors ** 2))
                )
            else:
                field_metrics[f"{field}_rmse"] = None

        boundary_metrics[str(boundary_name)] = field_metrics

    # --------------------------------
    # 4. Save results
    # --------------------------------

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    residual_path = output_dir / "airfoil_weighted_residuals.csv"
    report_path = output_dir / "airfoil_weighted_validation.json"

    residual_df.to_csv(residual_path, index=False)

    report = {
        "model": str(model_path),
        "reynolds_number": float(reynolds_number),
        "domain_points": int(len(domain_coordinates)),
        "boundary_points": int(len(boundary_df)),
        "physics_metrics": physics_metrics,
        "boundary_metrics": boundary_metrics
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # --------------------------------
    # 5. Display report
    # --------------------------------

    print("\n========== WEIGHTED MODEL VALIDATION ==========")

    print("\nPHYSICS RESIDUAL RMSE")

    for name, value in physics_metrics.items():
        print(f"{name}: {value:.8f}")

    print("\nBOUNDARY CONDITION RMSE")

    for boundary_name, metrics in boundary_metrics.items():
        print(f"\n{boundary_name.upper()}")

        for field, value in metrics.items():
            if value is None:
                print(f"  {field}: No target data")
            else:
                print(f"  {field}: {value:.8f}")

    print("\nValidation completed.")
    print("Report saved:", report_path)
    print("Residuals saved:", residual_path)


if __name__ == "__main__":
    main()
