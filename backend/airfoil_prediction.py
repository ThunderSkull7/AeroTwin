
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.path import Path as MplPath

from src.pinn_model import PINN
from src.airfoil_geometry import generate_naca0012


# --------------------------------------------------
# 1. LOAD MODEL
# --------------------------------------------------

def load_model(device):

    model_path = Path("models/airfoil_pinn_model4.pth")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            model_path,
            map_location=device
        )

    model = PINN(
        hidden_width=checkpoint.get("hidden_width", 64),
        hidden_layers=checkpoint.get("hidden_layers", 4)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


# --------------------------------------------------
# 2. CREATE AIRFOIL MASK
# --------------------------------------------------

def create_airfoil_mask(X, Y):

    x_airfoil, upper_y, lower_y = generate_naca0012(2000)

    airfoil_x = np.concatenate([
        x_airfoil,
        x_airfoil[::-1]
    ])

    airfoil_y = np.concatenate([
        upper_y,
        lower_y[::-1]
    ])

    polygon = np.column_stack([
        airfoil_x,
        airfoil_y
    ])

    airfoil_path = MplPath(polygon)

    points = np.column_stack([
        X.ravel(),
        Y.ravel()
    ])

    inside = airfoil_path.contains_points(
        points,
        radius=0
    ).reshape(X.shape)

    # Expanded mask prevents streamlines from
    # visually crossing the airfoil surface.

    expanded = airfoil_path.contains_points(
        points,
        radius=0.025
    ).reshape(X.shape)

    return airfoil_x, airfoil_y, inside, expanded


# --------------------------------------------------
# 3. PLOT AIRFOIL
# --------------------------------------------------

def draw_airfoil(ax, airfoil_x, airfoil_y):

    ax.fill(
        airfoil_x,
        airfoil_y,
        color="black",
        zorder=10
    )

    ax.set_xlim(-1, 2)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.grid(
        alpha=0.15,
        linestyle="--"
    )


# --------------------------------------------------
# 4. MAIN PREDICTION
# --------------------------------------------------

def main():

    print("\nAeroTwin Model 4 Prediction")
    print("--------------------------------")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model, checkpoint = load_model(device)

    print("Model loaded successfully!")
    print(
        "Reynolds number:",
        checkpoint.get("reynolds_number", 100.0)
    )

    # ----------------------------------------------
    # Create computational grid
    # ----------------------------------------------

    grid_size = 300

    x_values = np.linspace(-1, 2, grid_size)
    y_values = np.linspace(-1, 1, grid_size)

    X, Y = np.meshgrid(
        x_values,
        y_values
    )

    coordinates = np.column_stack([
        X.ravel(),
        Y.ravel()
    ])

    coordinates_tensor = torch.tensor(
        coordinates,
        dtype=torch.float32,
        device=device
    )

    # ----------------------------------------------
    # Predict in batches to limit memory usage
    # ----------------------------------------------

    predictions = []

    batch_size = 4096

    with torch.no_grad():

        for start in range(
            0,
            len(coordinates_tensor),
            batch_size
        ):

            batch = coordinates_tensor[
                start:start + batch_size
            ]

            output = model(batch)

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    U = predictions[:, 0].reshape(X.shape)
    V = predictions[:, 1].reshape(X.shape)
    P = predictions[:, 2].reshape(X.shape)

    velocity = np.sqrt(U**2 + V**2)

    # ----------------------------------------------
    # Create airfoil masks
    # ----------------------------------------------

    (
        airfoil_x,
        airfoil_y,
        inside_airfoil,
        streamline_mask
    ) = create_airfoil_mask(X, Y)

    velocity_plot = np.ma.masked_where(
        inside_airfoil,
        velocity
    )

    pressure_plot = np.ma.masked_where(
        inside_airfoil,
        P
    )

    U_stream = np.ma.masked_where(
        streamline_mask,
        U
    )

    V_stream = np.ma.masked_where(
        streamline_mask,
        V
    )

    # ----------------------------------------------
    # Output directories
    # ----------------------------------------------

    graph_dir = Path("outputs/graphs")
    prediction_dir = Path("outputs/predictions")

    graph_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # Save prediction CSV
    # ----------------------------------------------

    prediction_df = pd.DataFrame({

        "x": X.ravel(),
        "y": Y.ravel(),
        "u": U.ravel(),
        "v": V.ravel(),
        "pressure": P.ravel(),
        "velocity_magnitude": velocity.ravel(),
        "inside_airfoil": inside_airfoil.ravel()

    })

    csv_path = (
        prediction_dir / "model4_airfoil_predictions.csv"
    )

    prediction_df.to_csv(
        csv_path,
        index=False
    )

    # ----------------------------------------------
    # 5. VELOCITY MAGNITUDE
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    contour = ax.contourf(
        X,
        Y,
        velocity_plot,
        levels=80,
        cmap="viridis"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Velocity Magnitude"
    )

    draw_airfoil(
        ax,
        airfoil_x,
        airfoil_y
    )

    ax.set_title(
        "AeroTwin Model 4 - Velocity Magnitude",
        fontsize=14
    )

    plt.tight_layout()

    velocity_path = (
        graph_dir / "model4_velocity.png"
    )

    plt.savefig(
        velocity_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # 6. PRESSURE DISTRIBUTION
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    contour = ax.contourf(
        X,
        Y,
        pressure_plot,
        levels=80,
        cmap="coolwarm"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Predicted Pressure"
    )

    draw_airfoil(
        ax,
        airfoil_x,
        airfoil_y
    )

    ax.set_title(
        "AeroTwin Model 4 - Pressure Distribution",
        fontsize=14
    )

    plt.tight_layout()

    pressure_path = (
        graph_dir / "model4_pressure.png"
    )

    plt.savefig(
        pressure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # 7. IMPROVED AIRFLOW STREAMLINES
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    # Place seeds along the inlet.
    # Avoid starting points too close to the walls.

    seed_y = np.linspace(
        -0.92,
        0.92,
        45
    )

    start_points = np.column_stack([
        np.full(len(seed_y), -0.95),
        seed_y
    ])

    # Remove any seeds that happen to fall inside
    # the expanded airfoil region.

    seed_mask = MplPath(
        np.column_stack([
            airfoil_x,
            airfoil_y
        ])
    ).contains_points(
        start_points,
        radius=0.025
    )

    start_points = start_points[~seed_mask]

    ax.streamplot(
        x_values,
        y_values,
        U_stream,
        V_stream,
        start_points=start_points,
        integration_direction="forward",
        color="blue",
        linewidth=0.9,
        arrowsize=1.1,
        minlength=0.05,
        maxlength=4.0
    )

    draw_airfoil(
        ax,
        airfoil_x,
        airfoil_y
    )

    ax.set_title(
        "AeroTwin Model 4 - Airflow Streamlines",
        fontsize=14
    )

    plt.tight_layout()

    streamline_path = (
        graph_dir / "model4_streamlines.png"
    )

    plt.savefig(
        streamline_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # 8. PREDICTION STATISTICS
    # ----------------------------------------------

    fluid_velocity = velocity[~inside_airfoil]
    fluid_pressure = P[~inside_airfoil]

    print("\nPREDICTION RESULTS")
    print("--------------------------------")

    print(
        "Maximum velocity:",
        float(np.max(fluid_velocity))
    )

    print(
        "Mean velocity:",
        float(np.mean(fluid_velocity))
    )

    print(
        "Minimum velocity:",
        float(np.min(fluid_velocity))
    )

    print(
        "Mean pressure:",
        float(np.mean(fluid_pressure))
    )

    print(
        "Fluid grid points:",
        int(np.sum(~inside_airfoil))
    )

    # ----------------------------------------------
    # 9. SAVED FILES
    # ----------------------------------------------

    print("\nPREDICTION COMPLETED")
    print("--------------------------------")

    print("CSV:", csv_path)
    print("Velocity:", velocity_path)
    print("Pressure:", pressure_path)
    print("Streamlines:", streamline_path)

    print(
        "\nNote: These are PINN predictions, "
        "not independently validated CFD results."
    )


if __name__ == "__main__":
    main()
