"""
Physical consistency diagnostics for Stage 6 validation.
Detects and tallies:
- Voltage upper bound violations (e.g. > 4.35V or dataset specific)
- Voltage lower bound violations (e.g. < 2.5V or dataset specific)
- Residual saturation occurrences (|Delta V| >= 0.495V near +-0.50V limit)
- Non-physical voltage spikes (|dV/dt| exceeding physical limit)
"""

from typing import Dict, Any
import numpy as np

def compute_physical_diagnostics(
    v_pred: np.ndarray,
    v_phys: np.ndarray,
    v_min: float = 2.5,
    v_max: float = 4.35,
    residual_limit: float = 0.50,
    saturation_margin: float = 0.005,
    time_s: np.ndarray = None,
    max_dydt_v_per_s: float = 2.0
) -> Dict[str, Any]:
    """
    Computes rigorous physical validity diagnostics on model predictions.
    """
    v_pred = np.asarray(v_pred, dtype=np.float64)
    v_phys = np.asarray(v_phys, dtype=np.float64)
    n = len(v_pred)
    
    delta_v = v_pred - v_phys
    sat_threshold = residual_limit - saturation_margin
    
    v_min_violations = int(np.sum(v_pred < v_min))
    v_max_violations = int(np.sum(v_pred > v_max))
    
    pos_saturation = int(np.sum(delta_v >= sat_threshold))
    neg_saturation = int(np.sum(delta_v <= -sat_threshold))
    total_saturation = pos_saturation + neg_saturation
    
    spike_violations = 0
    if time_s is not None and len(time_s) == n:
        dt = np.diff(time_s)
        dt[dt <= 0] = 1.0
        dv_dt = np.abs(np.diff(v_pred) / dt)
        spike_violations = int(np.sum(dv_dt > max_dydt_v_per_s))
        
    return {
        "n_samples": n,
        "v_min_violations": v_min_violations,
        "v_max_violations": v_max_violations,
        "v_min_violation_pct": float(v_min_violations / n * 100.0) if n > 0 else 0.0,
        "v_max_violation_pct": float(v_max_violations / n * 100.0) if n > 0 else 0.0,
        "pos_saturation_count": pos_saturation,
        "neg_saturation_count": neg_saturation,
        "total_saturation_count": total_saturation,
        "saturation_pct": float(total_saturation / n * 100.0) if n > 0 else 0.0,
        "spike_violations": spike_violations,
        "max_delta_v_v": float(np.max(np.abs(delta_v))) if n > 0 else 0.0
    }

