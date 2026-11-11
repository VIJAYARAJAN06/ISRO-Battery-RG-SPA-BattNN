"""
Causal Feature Builder & State Normalizer
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4

Converts raw telemetry and Stage 3 physics engine states into causal, leakage-free
feature tensors for neural network consumption.
Enforces training-set-only fitting of normalization statistics.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import pandas as pd


class FeatureScaler:
    """
    Standard Z-score scaler fitted strictly on training partition data.
    """
    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.feature_names_: List[str] = []
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> 'FeatureScaler':
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        self.mean_ = np.mean(X_arr, axis=0)
        scale = np.std(X_arr, axis=0)
        # Avoid division by zero for constant features
        scale[scale < 1e-8] = 1.0
        self.scale_ = scale
        self.feature_names_ = feature_names if feature_names is not None else [f"feat_{i}" for i in range(X_arr.shape[1])]
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeatureScaler must be fitted before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        orig_shape = X_arr.shape
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        X_norm = (X_arr - self.mean_) / self.scale_
        if len(orig_shape) == 1:
            return X_norm.reshape(-1)
        return X_norm

    def fit_transform(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> np.ndarray:
        return self.fit(X, feature_names).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "scale": self.scale_.tolist() if self.scale_ is not None else None,
            "feature_names": self.feature_names_,
            "is_fitted": self.is_fitted
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FeatureScaler':
        scaler = cls()
        if data.get("is_fitted", False):
            scaler.mean_ = np.array(data["mean"], dtype=np.float64)
            scaler.scale_ = np.array(data["scale"], dtype=np.float64)
            scaler.feature_names_ = data.get("feature_names", [])
            scaler.is_fitted = True
        return scaler


class CausalFeatureBuilder:
    """
    Extracts causal, physically justified feature vectors from physics engine telemetry.

    Canonical Feature Vector (dim=6):
      [0] soc_bounded: State of Charge in [0, 1]
      [1] current_A: Load current in Amperes (+ discharge, - charge)
      [2] v_fast_V: Fast polarization voltage drop in Volts
      [3] v_slow_V: Slow diffusion polarization drop in Volts
      [4] ocv_V: Open Circuit Voltage in Volts
      [5] v_ohmic_V: Ohmic IR drop in Volts

    Target:
      measured_voltage_V: Ground truth terminal voltage
    """
    FEATURE_NAMES = ["soc_bounded", "current_A", "v_fast_V", "v_slow_V", "ocv_V", "v_ohmic_V"]

    @classmethod
    def extract_features_from_df(cls, sim_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        sim_df: DataFrame output by BatteryPhysicsEngine.simulate()
        Returns:
          (features [N, 6], v_2rc [N, 1], v_target [N, 1])
        """
        for feat in cls.FEATURE_NAMES:
            if feat not in sim_df.columns:
                raise ValueError(f"Required feature column '{feat}' missing from simulation DataFrame.")

        features = sim_df[cls.FEATURE_NAMES].to_numpy(dtype=np.float32)
        v_2rc = sim_df["v_terminal_model_V"].to_numpy(dtype=np.float32).reshape(-1, 1)

        v_target = None
        if "v_terminal_measured_V" in sim_df.columns:
            v_target = sim_df["v_terminal_measured_V"].to_numpy(dtype=np.float32).reshape(-1, 1)

        return features, v_2rc, v_target

