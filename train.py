import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.data_preprocessing import generate_manufactured_dataset, load_and_split
from src.pinn_model import PINN
from src.physics_loss import physics_loss
from src.evaluation import evaluate_model, save_metrics

def main():
    parser = argparse.ArgumentParser(description="Train the AeroTwin baseline PINN.")
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--n-data", type=int, default=6000)
    parser.add_argument("--n-collocation", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--physics-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    data_path = Path("dataset/raw/manufactured_flow.csv")
    if not data_path.exists():
        generate_manufactured_dataset(data_path, n_samples=args.n_data, seed=args.seed)

    train_df, test_df = load_and_split(data_path)
    x_train = torch.tensor(train_df[["x", "y"]].to_numpy(), dtype=torch.float32, device=device)
    y_train = torch.tensor(train_df[["u", "v", "p"]].to_numpy(), dtype=torch.float32, device=device)

    model = PINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    data_loss_fn = torch.nn.MSELoss()

    history = {"total": [], "data": [], "physics": []}
    model.train()

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()

        # Supervised loss from the manufactured reference dataset.
        predictions = model(x_train)
        loss_data = data_loss_fn(predictions, y_train)

        # Random collocation points: the PDE is checked at these locations.
        collocation = torch.rand(args.n_collocation, 2, device=device) * 2.0 - 1.0
        collocation.requires_grad_(True)
        loss_physics = physics_loss(model, collocation)

        loss = loss_data + args.physics_weight * loss_physics
        loss.backward()
        optimizer.step()

        history["total"].append(float(loss.detach().cpu()))
        history["data"].append(float(loss_data.detach().cpu()))
        history["physics"].append(float(loss_physics.detach().cpu()))

        if epoch == 1 or epoch % 100 == 0:
            print(
                f"Epoch {epoch:5d}/{args.epochs} | "
                f"total={loss.item():.6f} | "
                f"data={loss_data.item():.6f} | "
                f"physics={loss_physics.item():.6f}"
            )

    Path("models").mkdir(exist_ok=True)
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "hidden_width": 64,
        "hidden_layers": 4,
        "rho": 1.0,
        "nu": 0.01,
        "domain": [-1.0, 1.0],
        "description": "Manufactured-flow PINN baseline; not validated airfoil CFD."
    }
    torch.save(checkpoint, "models/trained_model.pth")

    Path("outputs/graphs").mkdir(parents=True, exist_ok=True)
    Path("outputs/predictions").mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.semilogy(history["total"], label="Total loss")
    plt.semilogy(history["data"], label="Data loss")
    plt.semilogy(history["physics"], label="Physics loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (log scale)")
    plt.title("AeroTwin PINN Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/graphs/training_loss.png", dpi=160)
    plt.close()

    model = model.to(device)
    metrics, pred_df = evaluate_model(model, test_df, device=device)
    pred_df.to_csv("outputs/predictions/test_predictions.csv", index=False)
    save_metrics(metrics, "outputs/metrics.json")

    # Plot actual versus predicted values for the test set.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, target in zip(axes, ["u", "v", "p"]):
        ax.scatter(
            pred_df[f"{target}_actual"],
            pred_df[f"{target}_predicted"],
            s=8, alpha=0.5
        )
        lo = min(pred_df[f"{target}_actual"].min(), pred_df[f"{target}_predicted"].min())
        hi = max(pred_df[f"{target}_actual"].max(), pred_df[f"{target}_predicted"].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_xlabel(f"Actual {target}")
        ax.set_ylabel(f"Predicted {target}")
        ax.set_title(target)
    fig.suptitle("AeroTwin: Reference vs PINN prediction")
    fig.tight_layout()
    fig.savefig("outputs/graphs/prediction_comparison.png", dpi=160)
    plt.close(fig)

    print("\nEvaluation metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")
    print("\nSaved model, metrics, predictions, and graphs.")

if __name__ == "__main__":
    main()
