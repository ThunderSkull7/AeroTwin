from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = ["x", "y", "u", "v", "p", "fx", "fy"]

def exact_solution(x, y, rho=1.0, nu=0.01):
    """Return manufactured 2D flow values and forcing terms as NumPy arrays."""
    pi = np.pi
    sx, cx = np.sin(pi*x), np.cos(pi*x)
    sy, cy = np.sin(pi*y), np.cos(pi*y)

    u = pi * sx * cy
    v = -pi * cx * sy
    p = sx * sy

    ux = pi**2 * cx * cy
    uy = -pi**2 * sx * sy
    vx = pi**2 * sx * sy
    vy = -pi**2 * cx * cy
    px = pi * cx * sy
    py = pi * sx * cy

    lap_u = -2.0 * pi**2 * u
    lap_v = -2.0 * pi**2 * v

    fx = u*ux + v*uy + px/rho - nu*lap_u
    fy = u*vx + v*vy + py/rho - nu*lap_v
    return u, v, p, fx, fy

def generate_manufactured_dataset(output_path, n_samples=6000, seed=42,
                                  rho=1.0, nu=0.01):
    """Create reproducible synthetic data on the square [-1, 1] x [-1, 1]."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n_samples)
    y = rng.uniform(-1.0, 1.0, n_samples)
    u, v, p, fx, fy = exact_solution(x, y, rho=rho, nu=nu)

    df = pd.DataFrame({
        "x": x, "y": y, "u": u, "v": v, "p": p, "fx": fx, "fy": fy
    })
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

def load_and_split(csv_path, test_size=0.2, seed=42):
    df = pd.read_csv(csv_path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df[COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains missing values. Clean it before training.")
    train_df, test_df = train_test_split(
        df[COLUMNS], test_size=test_size, random_state=seed
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
