"""Quality metrics of ETA predictions."""
from __future__ import annotations

import numpy as np


def compute_metrics(y_true, y_pred) -> dict:
    """Return MAE, RMSE and within_2_min as plain floats."""

    errors = np.asarray(y_pred) - np.asarray(y_true)
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    within_2_min = np.mean(absolute_errors <= 2)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "within_2_min": float(within_2_min),
    }
