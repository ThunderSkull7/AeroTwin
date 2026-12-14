#=============================== AEROTWIN PROJECT =============================#
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# 1. Device Configuration

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# 2. Thermal Diffusion and Heat Equation

alpha = 0.01
print("3D Heat Equation:")
print("dT/dt = aplha * (d2T/dx2 + d2T/dy2 + d2T/dz2)")

# 3. Generate synthetic dataset

N = 10000
x = torch.rand(N, 1)  
y = torch.rand(N, 1)
z = torch.rand(N, 1)
t = torch.rand(N, 1) # Time

# Temperature solution used in analysis

T =(torch.exp(-3 * np.pi**2 * alpha * t)*torch.sin(np.pi * x)*torch.sin(np.pi * y)*torch.sin(np.pi * z))

# Combine input coordinates

X = torch.cat((x, y, z, t), dim=1)
print("Input shape:", X.shape)
print("Output shape:", T.shape)

# 4. Create pytorch dataset
dataset = TensorDataset(X, T)

loader = DataLoader(dataset,
                    batch_size = 256,
                    shuffle = True)


# 5. Building a Neural Network
class AeroTwinModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(nn.Linear(4, 64),
                                     nn.Tanh(),
                                     
                                     nn.Linear(64, 64),
                                     nn.Tanh(),
                                     
                                     nn.Linear(64, 64),
                                     nn.Tanh(),
                                     
                                     nn.Linear(64, 1))
    def forward(self, x):
        return self.network(x)

# 6. Initialize model

model = AeroTwinModel().to(device)

# 7. Loss Function

loss_fn = nn.MSELoss()

# 8. Optimizer

optimizer = torch.optim.Adam(model.parameters(),
                             lr=0.001) 

# 9. Training the model

epochs = 300

for epoch in range(epochs):
    model.train()

    total_loss = 0

    for X_batch, T_batch in loader:
        X_batch = X_batch.to(device)
        T_batch = T_batch.to(device)

        # Prediction
        T_pred = model(X_batch)

        # Calculate loss
        loss = loss_fn(T_pred,T_batch)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch % 50 == 0:
        print(f"Epoch: {epoch},"f"Loss: {total_loss / len(loader):.6f}")

# 10. Test the Model

model.eval()

test_input = torch.tensor([[0.5, 0.5, 0.5, 0.5]],
                          dtype = torch.float32).to(device)

with torch.no_grad():

    predicted_temperature = model(test_input)
print("Predicted Temperature:", predicted_temperature.item())

# 11. Model Evaluation 

model.eval()

N_test =2000

x_test = torch.rand(N_test, 1)
y_test = torch.rand(N_test, 1)
z_test = torch.rand(N_test, 1)
t_test = torch.rand(N_test, 1)

X_test = torch.cat(
    (x_test, y_test, z_test, t_test), dim=1
).to(device)

T_actual = (
    torch.exp(-3 * np.pi**2 * alpha * t_test)
    * torch.sin(np.pi * x_test)
    * torch.sin(np.pi * y_test)
    * torch.sin(np.pi * z_test)
).to(device)

with torch.no_grad():
    T_predicted = model(X_test)

# Calculate errors

mse = torch.mean((T_actual - T_predicted)**2)

mae = torch.mean(torch.abs(T_actual - T_predicted))

rmse = torch.sqrt(mse)

print("------------------------------------")
print("MSE:", mse.item())
print("MAE:", mae.item())
print("RMSE:", rmse.item())
print("------------------------------------")
print("------------------------------------")



print("\nModel Performance evaluated under lr changes and hidden units changes")
print("------------------------------------")
print("MSE:", mse.item())
print("MAE:", mae.item())
print("RMSE:", rmse.item())

============================================================

AEROTWIN: TEMPERATURE PREDICTION AND BLADE MESH MAPPING

============================================================

import numpy as np
import torch
import matplotlib.pyplot as plt
import json

from pathlib import Path
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm, colors

============================================================

1. TEMPERATURE MODEL CONFIGURATION

============================================================

model.eval()

TEMPERATURE_UNIT = "dimensionless"

COORDINATE_SYSTEM = "Normalized Cartesian XYZ"

SPATIAL_RANGE = [0.0, 1.0]

TIME_RANGE = [0.0, 1.0]

MODEL_INPUT_ORDER = ["x", "y", "z", "t"]

TEMPERATURE_OUTPUT = "Predicted temperature"

print("\n========== AEROTWIN TEMPERATURE SYSTEM ==========")

print("Coordinate System:", COORDINATE_SYSTEM)
print("Temperature Unit:", TEMPERATURE_UNIT)
print("Spatial Range:", SPATIAL_RANGE)
print("Time Range:", TIME_RANGE)

============================================================

2. TEMPERATURE PREDICTION FUNCTION

============================================================

def predict_temperature(points, selected_time=0.5, batch_size=2048):

"""
Predict temperature at multiple spatial coordinates.

Inputs:
    points: Nx3 normalized spatial coordinates
    selected_time: normalized time between 0 and 1
    batch_size: inference batch size

Output:
    Temperature predictions in input point order.
"""

points = np.asarray(points, dtype=np.float32)

if points.ndim != 2 or points.shape[1] != 3:
    raise ValueError("Points must have shape (N, 3).")

if len(points) == 0:
    raise ValueError("At least one prediction point is required.")

if not np.all(np.isfinite(points)):
    raise ValueError("Coordinates contain invalid values.")

if np.any(points < 0) or np.any(points > 1):
    raise ValueError("Coordinates must be between 0 and 1.")

if not np.isfinite(selected_time) or not 0 <= selected_time <= 1:
    raise ValueError("Time must be between 0 and 1.")

if batch_size <= 0:
    raise ValueError("Batch size must be positive.")

time_column = np.full(
    (len(points), 1),
    selected_time,
    dtype=np.float32
)

model_inputs = np.concatenate(
    [points, time_column],
    axis=1
)

predictions = []

model.eval()

try:

    with torch.no_grad():

        for start in range(0, len(model_inputs), batch_size):

            batch = torch.tensor(
                model_inputs[start:start + batch_size],
                dtype=torch.float32,
                device=device
            )

            output = model(batch)

            predictions.extend(
                output.detach().cpu().numpy().flatten()
            )

    predictions = np.asarray(predictions)

    if not np.all(np.isfinite(predictions)):
        raise RuntimeError("Model produced non-finite predictions.")

    return predictions

except Exception as error:

    raise RuntimeError(
        f"Temperature inference failed: {error}"
    ) from error

============================================================

3. TEMPERATURE OUTPUT INFORMATION

============================================================

def temperature_output_details(predictions, selected_time):

"""
Describe temperature predictions and their expected range.
"""

predictions = np.asarray(predictions)

expected_max = np.exp(
    -3 * np.pi**2 * alpha * selected_time
)

return {

    "status": "success",

    "temperature_unit": TEMPERATURE_UNIT,

    "selected_time": float(selected_time),

    "expected_temperature_range": {

        "minimum": 0.0,

        "maximum": float(expected_max)

    },

    "predicted_temperature": {

        "minimum": float(np.min(predictions)),

        "maximum": float(np.max(predictions)),

        "average": float(np.mean(predictions))

    },

    "number_of_predictions": len(predictions),

    "representation": (
        "Each predicted value represents the model-estimated "
        "temperature field at a specified spatial coordinate "
        "and selected normalized time."
    )

}

============================================================

4. TEMPERATURE PREDICTION AT SELECTED TIME

============================================================

selected_time = 0.5

grid_size = 100

x = np.linspace(0, 1, grid_size)

y = np.linspace(0, 1, grid_size)

X_grid, Y_grid = np.meshgrid(x, y)

Z_grid = np.full_like(X_grid, 0.5)

grid_points = np.column_stack([

X_grid.flatten(),

Y_grid.flatten(),

Z_grid.flatten()

])

predicted_temperature = predict_temperature(
grid_points,
selected_time
)

predicted_temperature = predicted_temperature.reshape(
grid_size,
grid_size
)

============================================================

5. ANALYTICAL TEMPERATURE DISTRIBUTION

============================================================

actual_temperature = (

np.exp(
    -3 * np.pi**2 * alpha * selected_time
)

* np.sin(np.pi * X_grid)

* np.sin(np.pi * Y_grid)

* np.sin(np.pi * Z_grid)

)

============================================================

6. TEMPERATURE VISUALIZATION

============================================================

plt.figure(figsize=(10, 7))

contour = plt.contourf(

X_grid,

Y_grid,

predicted_temperature,

levels=50

)

plt.colorbar(
contour,
label="Temperature (dimensionless)"
)

plt.title(
f"AeroTwin PINN Temperature Prediction (t={selected_time})"
)

plt.xlabel("Normalized X Coordinate")

plt.ylabel("Normalized Y Coordinate")

plt.tight_layout()

plt.show()

============================================================

7. TEMPERATURE COMPARISON

============================================================

error = np.abs(
actual_temperature - predicted_temperature
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

p1 = axes[0].contourf(
X_grid, Y_grid,
actual_temperature,
levels=40
)

axes[0].set_title("Analytical Temperature")

fig.colorbar(p1, ax=axes[0])

p2 = axes[1].contourf(
X_grid, Y_grid,
predicted_temperature,
levels=40
)

axes[1].set_title("PINN Temperature")

fig.colorbar(p2, ax=axes[1])

p3 = axes[2].contourf(
X_grid, Y_grid,
error,
levels=40
)

axes[2].set_title("Absolute Prediction Error")

fig.colorbar(p3, ax=axes[2])

plt.tight_layout()

plt.show()

============================================================

8. TEMPERATURE OUTPUT DETAILS

============================================================

temperature_info = temperature_output_details(

predicted_temperature.flatten(),

selected_time

)

print("\n========== TEMPERATURE OUTPUT DETAILS ==========")

print(
json.dumps(
temperature_info,
indent=4
)
)

============================================================

9. BLADE MESH TEMPERATURE MAPPING

============================================================

def map_temperature_to_mesh(

mesh_vertices,

vertex_ids,

coordinate_bounds,

selected_time=0.5,

mesh_faces=None

):

"""
Map temperature predictions to actual mesh vertices.

mesh_vertices:
    Nx3 physical mesh coordinates.

vertex_ids:
    Unique identifier for each mesh vertex.

coordinate_bounds:
    [(xmin, xmax), (ymin, ymax), (zmin, zmax)]

    These bounds must represent the physical coordinate
    domain corresponding to the model's normalized input.

mesh_faces:
    Optional Mx3 triangle connectivity.

    Each face contains indices into mesh_vertices,
    NOT assumed prediction-array positions.
"""

vertices = np.asarray(
    mesh_vertices,
    dtype=np.float32
)

vertex_ids = np.asarray(vertex_ids)

bounds = np.asarray(
    coordinate_bounds,
    dtype=np.float32
)

# Validate mesh coordinates

if vertices.ndim != 2 or vertices.shape[1] != 3:

    raise ValueError(
        "Mesh vertices must have shape (N, 3)."
    )

if len(vertices) == 0:

    raise ValueError("Mesh contains no vertices.")

if not np.all(np.isfinite(vertices)):

    raise ValueError("Mesh contains invalid coordinates.")

# Validate vertex identifiers

if len(vertex_ids) != len(vertices):

    raise ValueError(
        "Number of vertex IDs must match mesh vertices."
    )

if len(np.unique(vertex_ids)) != len(vertex_ids):

    raise ValueError(
        "Mesh vertex IDs must be unique."
    )

# Validate coordinate bounds

if bounds.shape != (3, 2):

    raise ValueError(
        "Coordinate bounds must have shape (3, 2)."
    )

if not np.all(np.isfinite(bounds)):

    raise ValueError("Coordinate bounds must be finite.")

if np.any(bounds[:, 1] <= bounds[:, 0]):

    raise ValueError("Invalid coordinate bounds.")

# Normalize physical mesh coordinates

normalized_vertices = (

    vertices - bounds[:, 0]

) / (

    bounds[:, 1] - bounds[:, 0]

)

if np.any(normalized_vertices < -1e-6) or np.any(
    normalized_vertices > 1 + 1e-6
):

    raise ValueError(
        "Mesh coordinates fall outside the supplied domain."
    )

normalized_vertices = np.clip(
    normalized_vertices,
    0.0,
    1.0
)

# Predict temperature at each mesh vertex

temperatures = predict_temperature(

    normalized_vertices,

    selected_time

)

# Map using explicit vertex identifiers

vertex_temperature_map = {

    str(vertex_id): float(temperature)

    for vertex_id, temperature in zip(
        vertex_ids,
        temperatures
    )

}

# Construct output records

vertex_results = []

for i, vertex_id in enumerate(vertex_ids):

    vertex_results.append({

        "vertex_id": str(vertex_id),

        "physical_coordinates": vertices[i].tolist(),

        "normalized_coordinates": (
            normalized_vertices[i].tolist()
        ),

        "temperature": float(temperatures[i]),

        "temperature_unit": TEMPERATURE_UNIT,

        "status": "success"

    })

# Validate mesh connectivity

if mesh_faces is not None:

    mesh_faces = np.asarray(mesh_faces)

    if mesh_faces.ndim != 2 or mesh_faces.shape[1] != 3:

        raise ValueError(
            "Mesh faces must contain triangular connectivity."
        )

    if not np.issubdtype(mesh_faces.dtype, np.integer):

        raise ValueError(
            "Mesh face indices must be integers."
        )

    if np.any(mesh_faces < 0) or np.any(
        mesh_faces >= len(vertices)
    ):

        raise ValueError(
            "Mesh connectivity contains invalid vertex indices."
        )

return {

    "status": "success",

    "selected_time": float(selected_time),

    "temperature_unit": TEMPERATURE_UNIT,

    "vertex_temperature_map": vertex_temperature_map,

    "vertex_results": vertex_results,

    "mesh_faces": (
        mesh_faces.tolist()
        if mesh_faces is not None
        else None
    )

}

#============================================================

#10. BLADE MESH TEMPERATURE VISUALIZATION

#============================================================

def visualize_mesh_temperature(mesh_result, mesh_vertices):

vertices = np.asarray(
    mesh_vertices,
    dtype=np.float32
)

vertex_results = mesh_result["vertex_results"]

temperatures = np.array([

    result["temperature"]

    for result in vertex_results

])

faces = mesh_result["mesh_faces"]

fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(
    111,
    projection="3d"
)

norm = colors.Normalize(

    vmin=temperatures.min(),

    vmax=temperatures.max()

)

cmap = cm.get_cmap("jet")

if faces is not None:

    face_colors = cmap(

        norm(
            temperatures[np.asarray(faces)].mean(axis=1)
        )

    )

    mesh_collection = Poly3DCollection(

        vertices[np.asarray(faces)],

        facecolors=face_colors,

        edgecolors="black",

        linewidths=0.15

    )

    ax.add_collection3d(mesh_collection)

    ax.set_xlim(
        vertices[:, 0].min(),
        vertices[:, 0].max()
    )

    ax.set_ylim(
        vertices[:, 1].min(),
        vertices[:, 1].max()
    )

    ax.set_zlim(
        vertices[:, 2].min(),
        vertices[:, 2].max()
    )

else:

    scatter = ax.scatter(

        vertices[:, 0],

        vertices[:, 1],

        vertices[:, 2],

        c=temperatures,

        cmap="jet",

        s=10

    )

scalar_map = cm.ScalarMappable(

    norm=norm,

    cmap=cmap

)

scalar_map.set_array(temperatures)

fig.colorbar(

    scalar_map,

    ax=ax,

    shrink=0.6,

    label="Temperature (dimensionless)"

)

ax.set_title(
    "AeroTwin Blade Mesh Temperature Distribution"
)

ax.set_xlabel("X Coordinate")

ax.set_ylabel("Y Coordinate")

ax.set_zlabel("Z Coordinate")

plt.tight_layout()

plt.show()

#============================================================

#11. SAVE TEMPERATURE RESULTS

#============================================================

def save_mesh_temperature(mesh_result):

output_file = Path(
    "aerotwin_mesh_temperature.json"
)

with open(
    output_file,
    "w"
) as file:

    json.dump(
        mesh_result,
        file,
        indent=4
    )

print(
    "\nMesh temperature results saved:",
    output_file
)

#============================================================

#12. FINAL STATUS

#============================================================

print("\n========== AEROTWIN STATUS ==========")

print("Temperature prediction: READY")

print("Selected-time prediction: READY")

print("Temperature output metadata: READY")

print("Mesh mapping function: READY")

print("Mesh visualization function: READY")

print("Mesh result export: READY")

print("\nActual blade mesh data is required to execute")
print("the blade-specific mapping and visualization.")


# 12. EXTENDED TEMPERATURE VISUALIZATION
# ============================================================

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ------------------------------------------------------------
# 1. MODEL EVALUATION MODE
# ------------------------------------------------------------

model.eval()

# ------------------------------------------------------------
# 2. CREATE HIGH-RESOLUTION GRID
# ------------------------------------------------------------

grid_size = 100

x = np.linspace(0, 1, grid_size)
y = np.linspace(0, 1, grid_size)

X_grid, Y_grid = np.meshgrid(x, y)

# Fixed spatial and temporal coordinates
Z_grid = np.full_like(X_grid, 0.5)
T_grid = np.full_like(X_grid, 0.5)

# ------------------------------------------------------------
# 3. PREPARE INPUT DATA
# ------------------------------------------------------------

inputs = np.stack(
    [
        X_grid.flatten(),
        Y_grid.flatten(),
        Z_grid.flatten(),
        T_grid.flatten()
    ],
    axis=1
)

inputs_tensor = torch.tensor(
    inputs,
    dtype=torch.float32
).to(device)

# ------------------------------------------------------------
# 4. GENERATE MODEL PREDICTIONS
# ------------------------------------------------------------

with torch.no_grad():

    predictions = model(inputs_tensor)

predictions = predictions.detach().cpu().numpy()

predicted_temperature = predictions.reshape(
    grid_size,
    grid_size
)

# ------------------------------------------------------------
# 5. CALCULATE ANALYTICAL SOLUTION
# ------------------------------------------------------------

actual_temperature = (
    np.exp(-3 * np.pi**2 * alpha * 0.5)
    * np.sin(np.pi * X_grid)
    * np.sin(np.pi * Y_grid)
    * np.sin(np.pi * 0.5)
)

# ------------------------------------------------------------
# 6. CALCULATE PREDICTION ERROR
# ------------------------------------------------------------

error = np.abs(
    actual_temperature - predicted_temperature
)

squared_error = (
    actual_temperature - predicted_temperature
) ** 2

# ------------------------------------------------------------
# 7. PREDICTED TEMPERATURE CONTOUR
# ------------------------------------------------------------

plt.figure(figsize=(10, 7))

contour = plt.contourf(
    X_grid,
    Y_grid,
    predicted_temperature,
    levels=50,
    cmap="jet"
)

plt.colorbar(contour, label="Temperature")

plt.title(
    "PINN Predicted 3D Heat Distribution (z=0.5, t=0.5)"
)

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 8. ANALYTICAL TEMPERATURE CONTOUR
# ------------------------------------------------------------

plt.figure(figsize=(10, 7))

contour = plt.contourf(
    X_grid,
    Y_grid,
    actual_temperature,
    levels=50,
    cmap="jet"
)

plt.colorbar(contour, label="Temperature")

plt.title(
    "Analytical Temperature Distribution"
)

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 9. ABSOLUTE ERROR DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(10, 7))

contour = plt.contourf(
    X_grid,
    Y_grid,
    error,
    levels=50,
    cmap="inferno"
)

plt.colorbar(contour, label="Absolute Error")

plt.title(
    "Absolute Error Between PINN and Analytical Solution"
)

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 10. PREDICTED TEMPERATURE 3D SURFACE
# ------------------------------------------------------------

fig = plt.figure(figsize=(11, 8))

ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X_grid,
    Y_grid,
    predicted_temperature,
    cmap="viridis",
    edgecolor="none"
)

fig.colorbar(
    surface,
    ax=ax,
    shrink=0.6,
    label="Temperature"
)

ax.set_title("3D PINN Temperature Surface")

ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.set_zlabel("Temperature")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 11. ANALYTICAL TEMPERATURE 3D SURFACE
# ------------------------------------------------------------

fig = plt.figure(figsize=(11, 8))

ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X_grid,
    Y_grid,
    actual_temperature,
    cmap="plasma",
    edgecolor="none"
)

fig.colorbar(
    surface,
    ax=ax,
    shrink=0.6,
    label="Temperature"
)

ax.set_title("3D Analytical Temperature Surface")

ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.set_zlabel("Temperature")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 12. TEMPERATURE COMPARISON
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

plot1 = axes[0].contourf(
    X_grid,
    Y_grid,
    predicted_temperature,
    levels=40,
    cmap="jet"
)

axes[0].set_title("PINN Prediction")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")

fig.colorbar(plot1, ax=axes[0])

plot2 = axes[1].contourf(
    X_grid,
    Y_grid,
    actual_temperature,
    levels=40,
    cmap="jet"
)

axes[1].set_title("Analytical Solution")
axes[1].set_xlabel("X")
axes[1].set_ylabel("Y")

fig.colorbar(plot2, ax=axes[1])

plt.suptitle(
    "Comparison of PINN and Analytical Temperature"
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 13. ERROR HISTOGRAM
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

plt.hist(
    error.flatten(),
    bins=50,
    edgecolor="black"
)

plt.title("Distribution of Temperature Prediction Errors")

plt.xlabel("Absolute Error")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 14. TEMPERATURE ALONG CENTER LINE
# ------------------------------------------------------------

center_index = grid_size // 2

plt.figure(figsize=(10, 6))

plt.plot(
    x,
    predicted_temperature[center_index, :],
    label="PINN Prediction",
    linewidth=2
)

plt.plot(
    x,
    actual_temperature[center_index, :],
    label="Analytical Solution",
    linestyle="--",
    linewidth=2
)

plt.title("Temperature Variation Along Center Line")

plt.xlabel("X Coordinate")
plt.ylabel("Temperature")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 15. CALCULATE EVALUATION METRICS
# ------------------------------------------------------------

y_true = actual_temperature.flatten()
y_pred = predicted_temperature.flatten()

mse = mean_squared_error(y_true, y_pred)

mae = mean_absolute_error(y_true, y_pred)

rmse = np.sqrt(mse)

max_error = np.max(error)

mean_error = np.mean(error)

# ------------------------------------------------------------
# 16. DISPLAY EVALUATION RESULTS
# ------------------------------------------------------------

print("\n========== TEMPERATURE EVALUATION ==========")

print(f"Mean Squared Error (MSE): {mse:.8f}")

print(f"Mean Absolute Error (MAE): {mae:.8f}")

print(f"Root Mean Squared Error (RMSE): {rmse:.8f}")

print(f"Maximum Absolute Error: {max_error:.8f}")

print(f"Mean Absolute Error: {mean_error:.8f}")

print("\n========== TEMPERATURE STATISTICS ==========")

print(
    f"Maximum Predicted Temperature: "
    f"{np.max(predicted_temperature):.8f}"
)

print(
    f"Minimum Predicted Temperature: "
    f"{np.min(predicted_temperature):.8f}"
)

print(
    f"Average Predicted Temperature: "
    f"{np.mean(predicted_temperature):.8f}"
)

print("\nTemperature Visualization Completed Successfully!")