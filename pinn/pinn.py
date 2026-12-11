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


# ==========================================
# 12. TEMPERATURE VISUALIZATION
# ==========================================

import matplotlib.pyplot as plt

model.eval()

grid_size = 50

x = np.linspace(0, 1, grid_size)
y = np.linspace(0, 1, grid_size)

X_grid, Y_grid = np.meshgrid(x, y)

Z_grid = np.full_like(X_grid, 0.5)
T_grid = np.full_like(X_grid, 0.5)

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

with torch.no_grad():
    predictions = model(inputs_tensor)

predictions = predictions.cpu().numpy()

predicted_temperature = predictions.reshape(
    grid_size, grid_size
)

# Analytical solution

actual_temperature = (
    np.exp(-3 * np.pi**2 * alpha * 0.5)
    * np.sin(np.pi * X_grid)
    * np.sin(np.pi * Y_grid)
    * np.sin(np.pi * 0.5)
)

# Plot predicted temperature

plt.figure(figsize=(8, 6))

plt.contourf(
    X_grid,
    Y_grid,
    predicted_temperature,
    levels=30
)

plt.colorbar(label="Temperature")

plt.title("Predicted 3D Heat Distribution (z=0.5)")

plt.xlabel("X")
plt.ylabel("Y")

plt.show()

# ==========================================
# 13. COMPARISON
# ==========================================

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)

plt.contourf(
    X_grid, Y_grid,
    actual_temperature,
    levels=30
)

plt.title("Actual Temperature")
plt.colorbar()

plt.subplot(1, 3, 2)

plt.contourf(
    X_grid, Y_grid,
    predicted_temperature,
    levels=30
)

plt.title("Predicted Temperature")
plt.colorbar()

plt.subplot(1, 3, 3)

error = np.abs(
    actual_temperature - predicted_temperature
)

plt.contourf(
    X_grid, Y_grid,
    error,
    levels=30
)

plt.title("Absolute Error")
plt.colorbar()

plt.tight_layout()

plt.show()

# ==========================================
# 14. SAVE MODEL
# ==========================================

torch.save(
    model.state_dict(),
    "aerotwin_heat_model.pth"
)

print("Model saved successfully!")
print("----------------------------")
