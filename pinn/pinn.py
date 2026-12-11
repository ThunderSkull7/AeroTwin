
"""AeroTwin physically scaled 3D transient heat PINN benchmark."""

from pathlib import Path

import math
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from pinn.model import AeroTwinModel


# ============================================================
# 1. DEVICE AND TRAINING CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 100
SAMPLE_COUNT = 4000
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# Inconel 718 at approximately 298 K
ALPHA = 3.200e-6

# Physical domain bounds from AeroTwin documentation
X_MIN, X_MAX = -0.067045, 0.001000
Y_MIN, Y_MAX = -0.000997, 0.038000
Z_MIN, Z_MAX = 0.000000, 0.020000

T_MIN, T_MAX = 0.0, 10.0

DX = X_MAX - X_MIN
DY = Y_MAX - Y_MIN
DZ = Z_MAX - Z_MIN
DT = T_MAX - T_MIN

# Temperature normalization
T_REF = 800.0
DELTA_T = 500.0

# Synthetic rectangular-domain benchmark
TEMPERATURE_AMPLITUDE_K = 250.0

CHECKPOINT_DIR = Path("pinn/models")
CHECKPOINT_PATH = CHECKPOINT_DIR / "aerotwin_physical_benchmark.pth"


# ============================================================
# 2. ANALYTICAL HEAT-EQUATION BENCHMARK
# ============================================================

def analytical_temperature(normalized_coordinates):
    """Return normalized analytical temperature for a rectangular domain."""

    x_hat = normalized_coordinates[:, 0:1]
    y_hat = normalized_coordinates[:, 1:2]
    z_hat = normalized_coordinates[:, 2:3]
    t_hat = normalized_coordinates[:, 3:4]

    # Convert normalized coordinates [-1, 1] to [0, 1]
    x_unit = (x_hat + 1.0) / 2.0
    y_unit = (y_hat + 1.0) / 2.0
    z_unit = (z_hat + 1.0) / 2.0

    # Convert normalized time to physical seconds
    physical_time = (t_hat + 1.0) * DT / 2.0

    # Exact decay rate for the rectangular-domain heat equation
    decay_rate = ALPHA * math.pi**2 * (
        (1.0 / DX**2)
        + (1.0 / DY**2)
        + (1.0 / DZ**2)
    )

    decay = torch.exp(-decay_rate * physical_time)

    spatial_field = (
        torch.sin(math.pi * x_unit)
        * torch.sin(math.pi * y_unit)
        * torch.sin(math.pi * z_unit)
    )

    temperature_k = (
        T_REF
        + TEMPERATURE_AMPLITUDE_K * decay * spatial_field
    )

    return (temperature_k - T_REF) / DELTA_T


# ============================================================
# 3. PHYSICS RESIDUAL
# ============================================================

def calculate_physics_residual(model, coordinates):
    """Calculate normalized 3D transient heat-equation residual."""

    coordinates = coordinates.detach().clone().requires_grad_(True)

    temperature_hat = model(coordinates)

    first_derivatives = torch.autograd.grad(
        temperature_hat,
        coordinates,
        grad_outputs=torch.ones_like(temperature_hat),
        create_graph=True,
    )[0]

    temperature_x = first_derivatives[:, 0:1]
    temperature_y = first_derivatives[:, 1:2]
    temperature_z = first_derivatives[:, 2:3]
    temperature_t = first_derivatives[:, 3:4]

    second_x = torch.autograd.grad(
        temperature_x,
        coordinates,
        grad_outputs=torch.ones_like(temperature_x),
        create_graph=True,
    )[0][:, 0:1]

    second_y = torch.autograd.grad(
        temperature_y,
        coordinates,
        grad_outputs=torch.ones_like(temperature_y),
        create_graph=True,
    )[0][:, 1:2]

    second_z = torch.autograd.grad(
        temperature_z,
        coordinates,
        grad_outputs=torch.ones_like(temperature_z),
        create_graph=True,
    )[0][:, 2:3]

    # Chain-rule scaling from normalized to physical coordinates
    scale_x = 2.0 / DX
    scale_y = 2.0 / DY
    scale_z = 2.0 / DZ
    scale_t = 2.0 / DT

    residual = (
        scale_t * temperature_t
        - ALPHA * (
            scale_x**2 * second_x
            + scale_y**2 * second_y
            + scale_z**2 * second_z
        )
    )

    return residual


# ============================================================
# 4. CHECKPOINT SAVING
# ============================================================

def save_checkpoint(model, epoch, final_loss):
    """Save model weights and physical normalization metadata."""

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": "AeroTwinModel",
        "checkpoint_version": 2,

        "input_features": ["x", "y", "z", "t"],
        "input_normalization": "[-1, 1]",

        "coordinate_bounds": {
            "x": [X_MIN, X_MAX],
            "y": [Y_MIN, Y_MAX],
            "z": [Z_MIN, Z_MAX],
            "t": [T_MIN, T_MAX],
        },

        "output_quantity": "normalized_temperature",
        "temperature_reference_k": T_REF,
        "temperature_scale_k": DELTA_T,
        "temperature_range_k": [300.0, 1300.0],

        "thermal_diffusivity_m2_s": ALPHA,
        "material": "Inconel 718 reference at 298 K",

        "benchmark": "analytical_rectangular_domain_heat_equation",
        "temperature_amplitude_k": TEMPERATURE_AMPLITUDE_K,

        "hidden_width": 64,
        "hidden_layers": 3,

        "training_epochs": EPOCHS,
        "completed_epochs": epoch,
        "learning_rate": LEARNING_RATE,
        "final_training_loss": final_loss,
    }

    torch.save(checkpoint, CHECKPOINT_PATH)

    print("\nCheckpoint saved:", CHECKPOINT_PATH)


# ============================================================
# 5. TRAINING
# ============================================================

def main():

    print("AEROTWIN PHYSICAL HEAT PINN")
    print("==========================")
    print("Device:", DEVICE)
    print("Material: Inconel 718")
    print("Thermal diffusivity:", ALPHA)
    print("Temperature reference:", T_REF, "K")
    print("Temperature scale:", DELTA_T, "K")

    # Generate normalized training coordinates
    coordinates = torch.rand(SAMPLE_COUNT, 4) * 2.0 - 1.0

    targets = analytical_temperature(coordinates)

    dataset = TensorDataset(coordinates, targets)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = AeroTwinModel().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    mse = nn.MSELoss()

    final_loss = None

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_data_loss = 0.0
        total_physics_loss = 0.0

        for batch_coordinates, batch_targets in loader:

            batch_coordinates = batch_coordinates.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()

            # Analytical data loss
            predicted = model(batch_coordinates)

            data_loss = mse(predicted, batch_targets)

            # Physics-informed PDE residual
            residual = calculate_physics_residual(
                model,
                batch_coordinates,
            )

            physics_loss = torch.mean(residual**2)

            # Combined objective
            loss = data_loss + 0.1 * physics_loss

            loss.backward()
            optimizer.step()

            total_data_loss += data_loss.item()
            total_physics_loss += physics_loss.item()

        average_data_loss = total_data_loss / len(loader)
        average_physics_loss = total_physics_loss / len(loader)

        final_loss = average_data_loss + 0.1 * average_physics_loss

        if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:

            print(
                f"Epoch {epoch}/{EPOCHS} "
                f"| Data Loss: {average_data_loss:.8f} "
                f"| Physics Loss: {average_physics_loss:.8f}"
            )

    save_checkpoint(model, EPOCHS, final_loss)

    # Test prediction
    model.eval()

    test_coordinates = torch.zeros(
        (1, 4),
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        normalized_prediction = model(test_coordinates).item()

    physical_prediction = T_REF + DELTA_T * normalized_prediction

    print("\nTRAINING COMPLETED")
    print("==================")
    print("Normalized prediction:", normalized_prediction)
    print("Converted benchmark temperature:", physical_prediction, "K")
    print("Checkpoint:", CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
