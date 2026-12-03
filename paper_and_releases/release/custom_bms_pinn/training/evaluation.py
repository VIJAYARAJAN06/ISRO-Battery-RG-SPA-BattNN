"""
Evaluation Metrics & Error Statistics
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

from typing import Dict, Any
import numpy as np


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes standard battery voltage regression metrics in millivolts (mV).
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(f"Length mismatch: true ({len(y_true_arr)}) vs pred ({len(y_pred_arr)})")

    residuals = y_pred_arr - y_true_arr
    abs_residuals = np.abs(residuals)

    mae_v = float(np.mean(abs_residuals))
    rmse_v = float(np.sqrt(np.mean(residuals ** 2)))
    max_err_v = float(np.max(abs_residuals))
    bias_v = float(np.mean(residuals))
    p95_v = float(np.percentile(abs_residuals, 95))

    return {
        "mae_mv": mae_v * 1000.0,
        "rmse_mv": rmse_v * 1000.0,
        "max_err_mv": max_err_v * 1000.0,
        "bias_mv": bias_v * 1000.0,
        "p95_mv": p95_v * 1000.0,
        "sample_count": len(y_true_arr)
    }

