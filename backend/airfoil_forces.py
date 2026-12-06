
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn_model import PINN
from src.airfoil_geometry import generate_naca0012


# --------------------------------------------------
# 1. MODEL CHECKPOINTS
# --------------------------------------------------

MODEL_PATHS = {
    "Weighted Model": Path("models/airfoil_pinn_weighted.pth"),
    "Model 3": Path("models/airfoil_pinn_model3.pth"),
    "Model 4": Path("models/airfoil_pinn_model4.pth"),
}


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

def load_model(model_path, device):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model = PINN(
        hidden_width=checkpoint.get("hidden_width", 64),
        hidden_layers=checkpoint.get("hidden_layers", 4)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    reynolds = checkpoint.get(
        "reynolds_number", 100.0
    )

    return model, reynolds, checkpoint


# --------------------------------------------------
# 3. CALCULATE AIRFOIL SURFACE FORCES
# --------------------------------------------------

def calculate_surface_forces(model, reynolds, device):

    if reynolds <= 0:
        raise ValueError("Reynolds number must be positive.")

    # Generate NACA 0012 geometry
    n_points = 2000

    x, upper_y, lower_y = generate_naca0012(n_points)

    # Closed clockwise contour:
    # Leading edge -> upper surface -> trailing edge
    # -> lower surface -> leading edge

    surface_x = np.concatenate([
        x,
        x[::-1]
    ])

    surface_y = np.concatenate([
        upper_y,
        lower_y[::-1]
    ])

    surface = np.column_stack([
        surface_x,
        surface_y
    ])

    # Calculate tangent vectors
    tangent = np.gradient(
        surface,
        axis=0
    )

    tangent_length = np.linalg.norm(
        tangent,
        axis=1
    )

    tangent_length = np.maximum(
        tangent_length,
        1e-12
    )

    tangent = tangent / tangent_length[:, None]

    # Outward normals for clockwise contour
    normal = np.column_stack([
        -tangent[:, 1],
        tangent[:, 0]
    ])

    # Convert coordinates to PyTorch
    coordinates = torch.tensor(
        surface,
        dtype=torch.float32,
        device=device,
        requires_grad=True
    )

    # Predict velocity and pressure
    with torch.enable_grad():

        predictions = model(coordinates)

        u = predictions[:, 0]
        v = predictions[:, 1]
        p = predictions[:, 2]

        # Velocity gradients
        grad_u = torch.autograd.grad(
            outputs=u.sum(),
            inputs=coordinates,
            create_graph=False,
            retain_graph=True
        )[0]

        grad_v = torch.autograd.grad(
            outputs=v.sum(),
            inputs=coordinates,
            create_graph=False,
            retain_graph=False
        )[0]

    ux = grad_u[:, 0].detach().cpu().numpy()
    uy = grad_u[:, 1].detach().cpu().numpy()

    vx = grad_v[:, 0].detach().cpu().numpy()
    vy = grad_v[:, 1].detach().cpu().numpy()

    p = p.detach().cpu().numpy()

    # Calculate viscous stresses
    tau_xx = (2.0 / reynolds) * ux
    tau_yy = (2.0 / reynolds) * vy
    tau_xy = (1.0 / reynolds) * (uy + vx)

    # Pressure traction
    pressure_force = (
        -p[:, None] * normal
    )

    # Viscous traction
    viscous_force = np.column_stack([

        tau_xx * normal[:, 0]
        + tau_xy * normal[:, 1],

        tau_xy * normal[:, 0]
        + tau_yy * normal[:, 1]

    ])

    # Surface integration weights
    next_surface = np.roll(
        surface,
        -1,
        axis=0
    )

    segment_length = np.linalg.norm(
        next_surface - surface,
        axis=1
    )

    weights = 0.5 * (
        segment_length
        + np.roll(segment_length, 1)
    )

    # Integrate pressure forces
    pressure_result = np.sum(
        pressure_force * weights[:, None],
        axis=0
    )

    # Integrate viscous forces
    viscous_result = np.sum(
        viscous_force * weights[:, None],
        axis=0
    )

    # Total forces
    total_force = (
        pressure_result + viscous_result
    )

    # Dynamic pressure:
    # rho = 1, U = 1
    dynamic_pressure = 0.5

    pressure_coefficients = (
        pressure_result / dynamic_pressure
    )

    viscous_coefficients = (
        viscous_result / dynamic_pressure
    )

    total_coefficients = (
        total_force / dynamic_pressure
    )

    return {

        "reynolds_number": float(reynolds),

        "pressure_lift_coefficient":
            float(pressure_coefficients[1]),

        "pressure_drag_coefficient":
            float(pressure_coefficients[0]),

        "viscous_lift_coefficient":
            float(viscous_coefficients[1]),

        "viscous_drag_coefficient":
            float(viscous_coefficients[0]),

        "total_lift_coefficient":
            float(total_coefficients[1]),

        "total_drag_coefficient":
            float(total_coefficients[0])

    }


# --------------------------------------------------
# 4. COMPARE ALL MODELS
# --------------------------------------------------

def main():

    print("\nAeroTwin Aerodynamic Force Comparison")
    print("=" * 55)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    all_results = []

    for model_name, model_path in MODEL_PATHS.items():

        print("\n" + "-" * 55)
        print("Evaluating:", model_name)
        print("Checkpoint:", model_path)

        if not model_path.exists():

            print("WARNING: Model checkpoint not found.")
            print("Skipping this model.")
            continue

        model, reynolds, checkpoint = load_model(
            model_path,
            device
        )

        results = calculate_surface_forces(
            model=model,
            reynolds=reynolds,
            device=device
        )

        results["model"] = model_name

        results["checkpoint"] = str(model_path)

        results["best_epoch"] = checkpoint.get(
            "best_epoch"
        )

        results["best_validation_loss"] = checkpoint.get(
            "best_validation_loss"
        )

        all_results.append(results)

        print("\nAerodynamic coefficients:")

        for name, value in results.items():

            if isinstance(value, (int, float)):
                print(f"{name}: {value:.8f}")

        del model

    # --------------------------------------------------
    # 5. CHECK RESULTS
    # --------------------------------------------------

    if not all_results:

        raise RuntimeError(
            "No trained model checkpoints were found."
        )

    results_df = pd.DataFrame(all_results)

    # --------------------------------------------------
    # 6. SAVE RESULTS
    # --------------------------------------------------

    output_dir = Path("outputs")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        output_dir / "model_force_comparison.csv"
    )

    json_path = (
        output_dir / "model_force_comparison.json"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 7. DISPLAY COMPARISON
    # --------------------------------------------------

    print("\n\nFINAL AERODYNAMIC FORCE COMPARISON")
    print("=" * 65)

    comparison_columns = [
        "model",
        "pressure_lift_coefficient",
        "pressure_drag_coefficient",
        "viscous_lift_coefficient",
        "viscous_drag_coefficient",
        "total_lift_coefficient",
        "total_drag_coefficient"
    ]

    print(
        results_df[comparison_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    print("\nCalculation completed.")

    print("CSV saved:", csv_path)
    print("JSON saved:", json_path)

    print(
        "\nNote: These are preliminary PINN-based force "
        "estimates, not validated CFD results."
    )


if __name__ == "__main__":
    main()
