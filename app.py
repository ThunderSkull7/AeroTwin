
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AeroTwin - NACA 0012",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ AeroTwin — NACA 0012 Flow Explorer")

st.caption(
    "Physics-Informed Neural Network (PINN) "
    "airfoil prediction and visualization dashboard"
)

# --------------------------------------------------
# LOAD STAGE 6 PREDICTIONS
# --------------------------------------------------

prediction_path = Path(
    "outputs/predictions/airfoil_predictions.csv"
)


@st.cache_data
def load_predictions(path):
    return pd.read_csv(path)


if not prediction_path.exists():

    st.error(
        "Airfoil predictions not found!"
    )

    st.info(
        "First generate predictions using:"
    )

    st.code(
        "python -m src.airfoil_prediction",
        language="powershell"
    )

    st.stop()


df = load_predictions(str(prediction_path))

required_columns = [
    "x",
    "y",
    "u",
    "v",
    "pressure",
    "velocity_magnitude",
    "inside_airfoil"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns in prediction CSV: {missing}")
    st.stop()


# --------------------------------------------------
# PREPARE GRID DATA
# --------------------------------------------------

x_values = np.sort(df["x"].unique())
y_values = np.sort(df["y"].unique())

grid_data = {}

for column in [
    "u",
    "v",
    "pressure",
    "velocity_magnitude",
    "inside_airfoil"
]:

    pivot = df.pivot(
        index="y",
        columns="x",
        values=column
    )

    pivot = pivot.reindex(
        index=y_values,
        columns=x_values
    )

    grid_data[column] = pivot.to_numpy()


X, Y = np.meshgrid(x_values, y_values)

U = grid_data["u"]
V = grid_data["v"]

P = grid_data["pressure"]

speed = grid_data["velocity_magnitude"]

inside = grid_data["inside_airfoil"].astype(bool)

# Mask solid airfoil region

speed_masked = np.ma.masked_where(inside, speed)

pressure_masked = np.ma.masked_where(inside, P)

U_masked = np.ma.masked_where(inside, U)

V_masked = np.ma.masked_where(inside, V)


# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------

st.sidebar.header("Simulation Controls")

st.sidebar.subheader("Airfoil Information")

st.sidebar.write("Airfoil: NACA 0012")

st.sidebar.write("Model: PINN")

st.sidebar.write("Input: X, Y")

st.sidebar.write("Output: U, V, Pressure")

st.sidebar.divider()

st.sidebar.subheader("Visualization Settings")

contour_levels = st.sidebar.slider(
    "Contour resolution",
    min_value=15,
    max_value=60,
    value=35
)

streamline_density = st.sidebar.slider(
    "Streamline density",
    min_value=0.5,
    max_value=3.0,
    value=1.5,
    step=0.1
)

st.sidebar.divider()

st.sidebar.success("Prediction data loaded")

st.sidebar.write(
    f"Grid points: {len(df):,}"
)


# --------------------------------------------------
# PERFORMANCE METRICS
# --------------------------------------------------

fluid_speed = speed[~inside]

fluid_pressure = P[~inside]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Maximum predicted speed",
    f"{np.max(fluid_speed):.4f}"
)

c2.metric(
    "Mean predicted speed",
    f"{np.mean(fluid_speed):.4f}"
)

c3.metric(
    "Mean predicted pressure",
    f"{np.mean(fluid_pressure):.4f}"
)

c4.metric(
    "Fluid grid points",
    f"{len(fluid_speed):,}"
)


# --------------------------------------------------
# VISUALIZATION TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Velocity Magnitude",
    "Pressure Distribution",
    "Airflow Streamlines",
    "Prediction Data"
])


# --------------------------------------------------
# TAB 1: VELOCITY
# --------------------------------------------------

with tab1:

    st.subheader("Predicted Velocity Magnitude")

    fig, ax = plt.subplots(figsize=(12, 6))

    contour = ax.contourf(
        X,
        Y,
        speed_masked,
        levels=contour_levels,
        cmap="viridis"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Velocity Magnitude (model units)"
    )

    ax.contourf(
        X,
        Y,
        inside.astype(float),
        levels=[0.5, 1.5],
        colors=["black"]
    )

    ax.set_title(
        "NACA 0012 - Velocity Magnitude"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.set_aspect("equal")

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Color represents predicted velocity magnitude. "
        "The black region represents the solid airfoil."
    )


# --------------------------------------------------
# TAB 2: PRESSURE
# --------------------------------------------------

with tab2:

    st.subheader("Predicted Pressure Distribution")

    fig, ax = plt.subplots(figsize=(12, 6))

    contour = ax.contourf(
        X,
        Y,
        pressure_masked,
        levels=contour_levels,
        cmap="coolwarm"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Pressure (model units)"
    )

    ax.contourf(
        X,
        Y,
        inside.astype(float),
        levels=[0.5, 1.5],
        colors=["black"]
    )

    ax.set_title(
        "NACA 0012 - Pressure Distribution"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.set_aspect("equal")

    st.pyplot(fig)

    plt.close(fig)


# --------------------------------------------------
# TAB 3: STREAMLINES
# --------------------------------------------------

with tab3:

    st.subheader("Predicted Airflow Streamlines")

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.streamplot(
        x_values,
        y_values,
        U_masked,
        V_masked,
        density=streamline_density,
        color="blue",
        linewidth=1
    )

    ax.contourf(
        X,
        Y,
        inside.astype(float),
        levels=[0.5, 1.5],
        colors=["black"]
    )

    ax.set_title(
        "NACA 0012 - Airflow Streamlines"
    )

    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.set_aspect("equal")

    st.pyplot(fig)

    plt.close(fig)


# --------------------------------------------------
# TAB 4: PREDICTION DATA
# --------------------------------------------------

with tab4:

    st.subheader("Airfoil Prediction Dataset")

    st.write(
        "The following table contains the model's "
        "predicted velocity and pressure values."
    )

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.write(
        f"Total prediction records: {len(df):,}"
    )

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Airfoil Predictions CSV",
        data=csv_data,
        file_name="aerotwin_airfoil_predictions.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("About AeroTwin")

st.write(
    """
    AeroTwin is an educational Physics-Informed Neural Network
    project designed to explore two-dimensional airflow around
    a NACA 0012 airfoil.

    The model predicts:

    - Horizontal velocity (U)
    - Vertical velocity (V)
    - Pressure distribution (P)

    Velocity magnitude and airflow streamlines are calculated
    from the predicted velocity components.
    """
)

st.warning(
    "Scientific limitation: These are predictions from the "
    "current PINN model, not validated CFD results. "
    "The current dashboard displays previously generated "
    "predictions and does not rerun model training."
)
