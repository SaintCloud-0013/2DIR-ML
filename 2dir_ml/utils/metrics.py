from pathlib import Path

import numpy as np
import pandas as pd


STRUCTURES = ("helix", "strand", "coil")


def _array(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError(f"{name} must have nonempty shape [N, 3].")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    return values


def regression_metrics(labels, predictions):
    labels = _array(labels, "labels")
    predictions = _array(predictions, "predictions")
    if predictions.shape != labels.shape:
        raise ValueError("Prediction and label shapes must match.")
    residual = predictions - labels
    mse = np.mean(residual ** 2, axis=0)
    mae = np.mean(np.abs(residual), axis=0)
    sst = np.sum((labels - labels.mean(axis=0)) ** 2, axis=0)
    sse = np.sum(residual ** 2, axis=0)
    # R² is undefined for a constant target or fewer than two observations.
    r2 = [float(1 - sse[i] / sst[i]) if len(labels) > 1 and sst[i] > 0 else None
          for i in range(3)]
    return {
        "n_samples": len(labels),
        "mse": float(np.mean(residual ** 2)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2_macro": float(np.mean(r2)) if all(v is not None for v in r2) else None,
        "per_structure": {
            name: {"mse": float(mse[i]), "rmse": float(np.sqrt(mse[i])),
                   "mae": float(mae[i]), "r2": r2[i]}
            for i, name in enumerate(STRUCTURES)
        },
    }


def save_predictions(path, names, predictions, labels=None):
    predictions = _array(predictions, "predictions")
    if len(names) != len(predictions):
        raise ValueError("Sample IDs and predictions must have the same length.")
    data = {"sample_id": list(names)}
    for i, name in enumerate(STRUCTURES):
        data[f"pred_{name}"] = predictions[:, i]
    if labels is not None:
        labels = _array(labels, "labels")
        if labels.shape != predictions.shape:
            raise ValueError("Prediction and label shapes must match.")
        for i, name in enumerate(STRUCTURES):
            data[f"true_{name}"] = labels[:, i]
            data[f"residual_{name}"] = predictions[:, i] - labels[:, i]
        data["sample_mae"] = np.mean(np.abs(predictions - labels), axis=1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)
    return path
