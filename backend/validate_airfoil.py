
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn_model import PINN
from src.airfoil_physics_loss import calculate_navier_stokes


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODELS = {
    "Model 4": "models/airfoil_pinn_model4.pth",
    "Model 5": "models/airfoil_pinn_model5.pth",
    "Model 6": "models/airfoil_pinn_model6.pth",
    "Model 7": "models/airfoil_pinn_model7.pth",
    "Model 8": "models/airfoil_pinn_model8.pth"
}

DOMAIN_PATH = Path(
    "dataset/processed/airfoil_domain.csv"
)

BOUNDARY_PATH = Path(
    "dataset/processed/boundary_conditions.csv"
)

OUTPUT_DIR = Path("outputs")

BATCH_SIZE = 512


# ==================================================
# 2. RMSE METRIC
# ==================================================

def calculate_rmse(errors):

    errors = np.asarray(errors)

    if errors.size == 0:
        return float("nan")

    return float(
        np.sqrt(np.mean(np.square(errors)))
    )


# ==================================================
# 3. LOAD MODEL
# ==================================================

def load_model(model_path, device):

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

    reynolds = float(
        checkpoint.get("reynolds_number", 100.0)
    )

    return model, checkpoint, reynolds


# ==================================================
# 4. PHYSICS RESIDUAL VALIDATION
# ==================================================

def validate_physics(
    model,
    coordinates,
    reynolds,
    device
):

    all_residuals = []

    for start in range(
        0,
        len(coordinates),
        BATCH_SIZE
    ):

        batch = coordinates[
            start:start + BATCH_SIZE
        ].to(device)

        # Autograd is required for derivatives.
        with torch.enable_grad():

            continuity, momentum_x, momentum_y = (
                calculate_navier_stokes(
                    model,
                    batch,
                    reynolds_number=reynolds
                )
            )

        residuals = np.column_stack([
            batch[:, 0].detach().cpu().numpy(),
            batch[:, 1].detach().cpu().numpy(),
            continuity.detach().cpu().numpy().ravel(),
            momentum_x.detach().cpu().numpy().ravel(),
            momentum_y.detach().cpu().numpy().ravel()
        ])

        all_residuals.append(residuals)

        processed = min(
            start + BATCH_SIZE,
            len(coordinates)
        )

        print(
            f"Physics points: {processed}/{len(coordinates)}",
            end="\r"
        )

    if not all_residuals:
        raise RuntimeError(
            "No physics residuals were calculated."
        )

    residual_array = np.concatenate(
        all_residuals,
        axis=0
    )

    residual_df = pd.DataFrame(
        residual_array,
        columns=[
            "x",
            "y",
            "continuity",
            "momentum_x",
            "momentum_y"
        ]
    )

    metrics = {
        "continuity_rmse": calculate_rmse(
            residual_df["continuity"].to_numpy()
        ),

        "momentum_x_rmse": calculate_rmse(
            residual_df["momentum_x"].to_numpy()
        ),

        "momentum_y_rmse": calculate_rmse(
            residual_df["momentum_y"].to_numpy()
        )
    }

    return metrics, residual_df


# ==================================================
# 5. BOUNDARY VALIDATION
# ==================================================

def validate_boundaries(
    model,
    boundary_df,
    device
):

    results = {}

    for boundary_name, group in boundary_df.groupby("boundary"):

        coordinates = torch.tensor(
            group[["x", "y"]].to_numpy(dtype=np.float32),
            dtype=torch.float32,
            device=device
        )

        actual = group[
            ["u", "v", "p"]
        ].to_numpy(dtype=np.float32)

        with torch.no_grad():

            predicted = model(
                coordinates
            ).cpu().numpy()

        valid = np.isfinite(actual)

        if not valid.any():
            continue

        errors = predicted[valid] - actual[valid]

        metrics = {
            "overall_rmse": calculate_rmse(errors)
        }

        variable_names = [
            "u_rmse",
            "v_rmse",
            "pressure_rmse"
        ]

        for index, variable_name in enumerate(variable_names):

            variable_mask = valid[:, index]

            if variable_mask.any():

                variable_errors = (
                    predicted[variable_mask, index]
                    - actual[variable_mask, index]
                )

                metrics[variable_name] = calculate_rmse(
                    variable_errors
                )

        results[str(boundary_name)] = metrics

    return results


# ==================================================
# 6. PRINT PHYSICS COMPARISON
# ==================================================

def print_physics_comparison(all_results):

    print("\n\nPHYSICS RESIDUAL COMPARISON")
    print("=" * 100)

    rows = []

    for model_name, result in all_results.items():

        row = {
            "model": model_name,
            **result["physics_residuals"]
        }

        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    return comparison_df


# ==================================================
# 7. PRINT BOUNDARY COMPARISON
# ==================================================

def print_boundary_comparison(all_results):

    print("\n\nBOUNDARY RMSE COMPARISON")
    print("=" * 100)

    boundary_names = sorted({
        boundary
        for result in all_results.values()
        for boundary in result["boundary_errors"]
    })

    rows = []

    for boundary in boundary_names:

        row = {
            "boundary": boundary
        }

        for model_name, result in all_results.items():

            metrics = result["boundary_errors"].get(
                boundary,
                {}
            )

            row[model_name] = metrics.get(
                "overall_rmse",
                float("nan")
            )

        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    return comparison_df


# ==================================================
# 8. SAVE INDIVIDUAL RESIDUAL FILES
# ==================================================

def save_residual_files(all_residuals):

    for model_name, residual_df in all_residuals.items():

        model_number = model_name.lower().replace(
            " ",
            ""
        )

        filename = f"{model_number}_residuals.csv"

        output_path = OUTPUT_DIR / filename

        residual_df.to_csv(
            output_path,
            index=False
        )

        print("Saved:", output_path)


# ==================================================
# 9. MAIN VALIDATION
# ==================================================

def main():

    print("\nAEROTWIN MODEL 4, 5, 6, 7 AND 8 VALIDATION")
    print("=" * 65)

    device = torch.device("cpu")

    print("Device:", device)

    # ----------------------------------------------
    # Load datasets
    # ----------------------------------------------

    if not DOMAIN_PATH.exists():
        raise FileNotFoundError(DOMAIN_PATH)

    if not BOUNDARY_PATH.exists():
        raise FileNotFoundError(BOUNDARY_PATH)

    domain = pd.read_csv(DOMAIN_PATH)

    boundary_df = pd.read_csv(BOUNDARY_PATH)

    if domain.empty or boundary_df.empty:
        raise ValueError(
            "Validation datasets are empty."
        )

    required_domain = {
        "x",
        "y"
    }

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
            "Domain CSV must contain x and y."
        )

    if not required_boundary.issubset(boundary_df.columns):
        raise ValueError(
            "Boundary CSV must contain boundary, x, y, u, v and p."
        )

    coordinates = torch.tensor(
        domain[["x", "y"]].to_numpy(dtype=np.float32),
        dtype=torch.float32
    )

    print("\nDataset information")
    print("-------------------")
    print("Fluid domain points:", len(coordinates))
    print("Boundary points:", len(boundary_df))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # Validate models
    # ----------------------------------------------

    all_results = {}
    all_residuals = {}

    for model_name, model_path in MODELS.items():

        print("\n" + "=" * 65)
        print("VALIDATING:", model_name)
        print("=" * 65)

        path = Path(model_path)

        if not path.exists():

            print("Checkpoint not found:", path)
            print("Skipping", model_name)

            continue

        model, checkpoint, reynolds = load_model(
            path,
            device
        )

        print("Model loaded successfully.")
        print("Checkpoint:", path)
        print("Best epoch:", checkpoint.get("best_epoch"))
        print("Reynolds number:", reynolds)

        # ------------------------------------------
        # Physics residual validation
        # ------------------------------------------

        print("\nCalculating physics residuals...")

        physics_metrics, residual_df = validate_physics(
            model=model,
            coordinates=coordinates,
            reynolds=reynolds,
            device=device
        )

        print("\nPhysics residual calculation completed.")

        # ------------------------------------------
        # Boundary validation
        # ------------------------------------------

        print("\nCalculating boundary errors...")

        boundary_metrics = validate_boundaries(
            model=model,
            boundary_df=boundary_df,
            device=device
        )

        # ------------------------------------------
        # Store results
        # ------------------------------------------

        all_results[model_name] = {
            "checkpoint": str(path),

            "best_epoch": checkpoint.get(
                "best_epoch"
            ),

            "training_validation_loss": checkpoint.get(
                "best_validation_loss"
            ),

            "reynolds_number": reynolds,

            "physics_residuals": physics_metrics,

            "boundary_errors": boundary_metrics
        }

        all_residuals[model_name] = residual_df

        # ------------------------------------------
        # Display individual results
        # ------------------------------------------

        print("\nPhysics residuals:")

        for name, value in physics_metrics.items():

            print(
                f"{name}: {value:.8f}"
            )

        print("\nBoundary errors:")

        for boundary, metrics in boundary_metrics.items():

            print("\nBoundary:", boundary)

            for name, value in metrics.items():

                print(
                    f"{name}: {value:.8f}"
                )

        del model

    # ----------------------------------------------
    # Check available models
    # ----------------------------------------------

    if not all_results:

        raise RuntimeError(
            "No model checkpoints were available."
        )

    # ==================================================
    # 10. PHYSICS COMPARISON
    # ==================================================

    physics_comparison = print_physics_comparison(
        all_results
    )

    physics_path = (
        OUTPUT_DIR /
        "model4_5_6_7_8_physics_comparison.csv"
    )

    physics_comparison.to_csv(
        physics_path,
        index=False
    )

    # ==================================================
    # 11. BOUNDARY COMPARISON
    # ==================================================

    boundary_comparison = print_boundary_comparison(
        all_results
    )

    boundary_path = (
        OUTPUT_DIR /
        "model4_5_6_7_8_boundary_comparison.csv"
    )

    boundary_comparison.to_csv(
        boundary_path,
        index=False
    )

    # ==================================================
    # 12. SAVE INDIVIDUAL RESIDUALS
    # ==================================================

    print("\nSaving individual residual files...")

    save_residual_files(
        all_residuals
    )

    # ==================================================
    # 13. SAVE COMPLETE JSON
    # ==================================================

    json_path = (
        OUTPUT_DIR /
        "model4_5_6_7_8_validation.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            allow_nan=True
        )

    # ==================================================
    # 14. FINAL SUMMARY
    # ==================================================

    print("\n\nVALIDATION COMPLETED")
    print("=" * 65)

    print(
        "Models successfully validated:",
        len(all_results)
    )

    print("\nSaved files:")

    print("Physics comparison:", physics_path)

    print("Boundary comparison:", boundary_path)

    print("Complete JSON:", json_path)

    print("\nModels 4, 5, 6, 7 and 8 were not modified.")

    print("\nAeroTwin validation finished successfully.")


if __name__ == "__main__":
    main()
