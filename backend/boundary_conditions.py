
import numpy as np
import pandas as pd
from pathlib import Path

from src.airfoil_geometry import generate_naca0012


def generate_boundary_conditions(
    n_points=200,
    inlet_velocity=1.0
):

    # Generate airfoil geometry
    x, upper_y, lower_y = generate_naca0012(n_points)

    # 1. Inlet boundary
    inlet_x = np.full(n_points, -1.0)
    inlet_y = np.linspace(-1, 1, n_points)

    inlet_u = np.full(n_points, inlet_velocity)
    inlet_v = np.zeros(n_points)
    inlet_p = np.full(n_points, np.nan)

    # 2. Outlet boundary
    outlet_x = np.full(n_points, 2.0)
    outlet_y = np.linspace(-1, 1, n_points)

    outlet_u = np.full(n_points, np.nan)
    outlet_v = np.full(n_points, np.nan)
    outlet_p = np.zeros(n_points)

    # 3. Top boundary
    top_x = np.linspace(-1, 2, n_points)
    top_y = np.full(n_points, 1.0)

    top_u = np.full(n_points, inlet_velocity)
    top_v = np.zeros(n_points)
    top_p = np.full(n_points, np.nan)

    # 4. Bottom boundary
    bottom_x = np.linspace(-1, 2, n_points)
    bottom_y = np.full(n_points, -1.0)

    bottom_u = np.full(n_points, inlet_velocity)
    bottom_v = np.zeros(n_points)
    bottom_p = np.full(n_points, np.nan)

    # 5. Airfoil surface: no-slip condition
    airfoil_x = np.concatenate([x, x])
    airfoil_y = np.concatenate([upper_y, lower_y])

    airfoil_u = np.zeros(len(airfoil_x))
    airfoil_v = np.zeros(len(airfoil_x))
    airfoil_p = np.full(len(airfoil_x), np.nan)

    # Combine all boundaries
    data = []

    def add_boundary(
        bx, by, bu, bv, bp, name
    ):
        for i in range(len(bx)):
            data.append({
                "x": bx[i],
                "y": by[i],
                "u": bu[i],
                "v": bv[i],
                "p": bp[i],
                "boundary": name
            })

    add_boundary(
        inlet_x, inlet_y,
        inlet_u, inlet_v, inlet_p,
        "inlet"
    )

    add_boundary(
        outlet_x, outlet_y,
        outlet_u, outlet_v, outlet_p,
        "outlet"
    )

    add_boundary(
        top_x, top_y,
        top_u, top_v, top_p,
        "top"
    )

    add_boundary(
        bottom_x, bottom_y,
        bottom_u, bottom_v, bottom_p,
        "bottom"
    )

    add_boundary(
        airfoil_x, airfoil_y,
        airfoil_u, airfoil_v, airfoil_p,
        "airfoil"
    )

    df = pd.DataFrame(data)

    # Save boundary dataset
    output_dir = Path("dataset/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "boundary_conditions.csv"

    df.to_csv(output_file, index=False)

    print("Boundary conditions generated successfully!")

    print("\nBoundary point counts:")
    print(df["boundary"].value_counts())

    print("\nSaved file:", output_file)


if __name__ == "__main__":
    generate_boundary_conditions()
