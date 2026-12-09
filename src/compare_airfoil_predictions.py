
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import griddata

PREDICTION_DIR = Path("outputs/predictions")

FILE_A = PREDICTION_DIR / "airfoil_predictions.csv"
FILE_B = PREDICTION_DIR / "model4_airfoil_predictions.csv"

print("\nAEROTWIN MODEL COMPARISON")
print("=" * 50)

for file in [FILE_A, FILE_B]:
    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")

df_a = pd.read_csv(FILE_A)
df_b = pd.read_csv(FILE_B)

required = ["x", "y", "u", "v", "pressure"]

for file, df in [(FILE_A, df_a), (FILE_B, df_b)]:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"{file.name} is missing columns: {missing}"
        )

print("Model A grid points:", len(df_a))
print("Model B grid points:", len(df_b))

# Remove duplicate coordinates if present.
df_a = df_a.drop_duplicates(subset=["x", "y"])
df_b = df_b.drop_duplicates(subset=["x", "y"])

# Exclude airfoil interior when mask information is available.
if "inside_airfoil" in df_a.columns:
    df_a = df_a[~df_a["inside_airfoil"].astype(bool)]

if "inside_airfoil" in df_b.columns:
    df_b = df_b[~df_b["inside_airfoil"].astype(bool)]

points_a = df_a[["x", "y"]].to_numpy()
points_b = df_b[["x", "y"]].to_numpy()

results = []

for variable in ["u", "v", "pressure"]:

    values_b = griddata(
        points_b,
        df_b[variable].to_numpy(),
        points_a,
        method="linear"
    )

    valid = np.isfinite(values_b)

    if not np.any(valid):
        raise ValueError(
            f"No overlapping valid points for {variable}."
        )

    values_a = df_a[variable].to_numpy()[valid]
    values_b = values_b[valid]

    difference = values_a - values_b

    results.append({
        "variable": variable,
        "model_A_mean": float(np.mean(values_a)),
        "model_B_mean": float(np.mean(values_b)),
        "MAE": float(np.mean(np.abs(difference))),
        "RMSE": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs_difference": float(np.max(np.abs(difference))),
        "compared_points": int(np.sum(valid))
    })

result_df = pd.DataFrame(results)

output_path = PREDICTION_DIR / "model_comparison.csv"
result_df.to_csv(output_path, index=False)

print("\nCOMPARISON RESULTS")
print("=" * 50)
print(result_df.to_string(index=False))

print("\nSaved comparison:", output_path)
print("\nComparison completed.")
print("Note: This measures agreement between predictions,")
print("not accuracy against independent CFD reference data.")
