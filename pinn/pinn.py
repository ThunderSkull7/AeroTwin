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

        self.network = nn.Sequential(nn.Linear(4, 34),
                                     nn.Tanh(),
                                     
                                     nn.Linear(34, 34),
                                     nn.Tanh(),
                                     
                                     nn.Linear(34, 34),
                                     nn.Tanh(),
                                     
                                     nn.Linear(34, 1))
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