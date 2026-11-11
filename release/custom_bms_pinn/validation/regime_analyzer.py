"""
Regime analyzer module for Stage 6 validation.
Segments battery telemetry into operational regimes:
- Discharge (I > threshold)
- Charge (I < -threshold)
- Rest / OCV relaxation (|I| <= threshold)
- Pulse transitions (dI/dt > pulse_threshold)
Evaluates absolute and relative errors across distinct regimes.
"""

from typing import Dict, Any, List
import numpy as np

def segment_operational_regimes(
    current: np.ndarray,
    time_s: np.ndarray,
    current_threshold_a: float = 0.05,
    pulse_derivative_threshold: float = 0.5
) -> Dict[str, np.ndarray]:
    """
    Returns boolean masks for each operational regime.
    Note: ISRO convention positive = discharge, negative = charge.
    """
    current = np.asarray(current, dtype=np.float64)
    time_s = np.asarray(time_s, dtype=np.float64)
    n = len(current)
    
    # Rest
    rest_mask = np.abs(current) <= current_threshold_a
    # Discharge
    discharge_mask = current > current_threshold_a
    # Charge
    charge_mask = current < -current_threshold_a
    
    # Pulse / Dynamic transition: |dI/dt|
    dt = np.diff(time_s)
    dt[dt <= 0] = 1.0  # avoid division by zero
    di_dt = np.abs(np.diff(current) / dt)
    di_dt = np.concatenate([[0.0], di_dt])  # align length
    pulse_mask = di_dt >= pulse_derivative_threshold
    
    return {
        "all": np.ones(n, dtype=bool),
        "discharge": discharge_mask,
        "charge": charge_mask,
        "rest": rest_mask,
        "pulse": pulse_mask
    }


def evaluate_regime_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    current: np.ndarray,
    time_s: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """
    Calculates MAE, RMSE, MaxAE, and sample count for each operational regime.
    Returns metrics in millivolts (mV).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    abs_errors_mv = np.abs(y_true - y_pred) * 1000.0
    sq_errors_mv2 = (abs_errors_mv) ** 2
    
    regimes = segment_operational_regimes(current, time_s)
    results = {}
    
    for regime_name, mask in regimes.items():
        n_pts = int(np.sum(mask))
        if n_pts == 0:
            results[regime_name] = {
                "count": 0,
                "mae_mv": 0.0,
                "rmse_mv": 0.0,
                "max_ae_mv": 0.0
            }
        else:
            reg_abs = abs_errors_mv[mask]
            reg_sq = sq_errors_mv2[mask]
            results[regime_name] = {
                "count": n_pts,
                "mae_mv": float(np.mean(reg_abs)),
                "rmse_mv": float(np.sqrt(np.mean(reg_sq))),
                "max_ae_mv": float(np.max(reg_abs))
            }
            
    return results

