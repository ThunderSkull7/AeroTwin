
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def generate_naca0012(n_points=200):
    """
    Generate NACA 0012 symmetric airfoil coordinates.

    Uses cosine spacing for improved resolution
    near the leading and trailing edges.
    """

    # Cosine-spaced chord coordinates
    beta = np.linspace(0, np.pi, n_points)
    x = (1 - np.cos(beta)) / 2

    # NACA 0012 thickness ratio
    t = 0.12

    # Thickness distribution
    yt = 5 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )

    # Upper and lower surfaces
    upper_y = yt
    lower_y = -yt

    return x, upper_y, lower_y


def plot_airfoil():

    x, upper_y, lower_y = generate_naca0012()

    plt.figure(figsize=(12, 5))

    plt.plot(
        x, upper_y,
        color="blue",
        linewidth=2,
        label="Upper Surface"
    )

    plt.plot(
        x, lower_y,
        color="red",
        linewidth=2,
        label="Lower Surface"
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
        color="black"
    )

    plt.title("NACA 0012 Airfoil Geometry")
    plt.xlabel("Chord Position (x)")
    plt.ylabel("Thickness (y)")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    output_dir = Path("outputs/graphs")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / "naca0012_geometry.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("NACA 0012 geometry generated successfully!")
    print("Leading edge:", x[0], upper_y[0])
    print("Trailing edge:", x[-1], upper_y[-1])


if __name__ == "__main__":
    plot_airfoil()
