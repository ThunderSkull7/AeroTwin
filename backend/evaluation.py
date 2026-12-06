from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

TARGETS = ["u", "v", "p"]

def evaluate_model(model, test_df, device="cpu"):
    coords = torch.tensor(
        test_df[["x", "y"]].to_numpy(), dtype=torch.float32, device=device
    )
    model.eval()
    with torch.no_grad():
        predictions = model(coords).cpu().numpy()

    actual = test_df[TARGETS].to_numpy()
    metrics = {}
    for i, name in enumerate(TARGETS):
        metrics[f"{name}_mae"] = float(mean_absolute_error(actual[:, i], predictions[:, i]))
        metrics[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(actual[:, i], predictions[:, i])))

    pred_df = test_df[["x", "y"]].copy()
    for i, name in enumerate(TARGETS):
        pred_df[f"{name}_actual"] = actual[:, i]
        pred_df[f"{name}_predicted"] = predictions[:, i]
    return metrics, pred_df

def save_metrics(metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
