"""
========================================================================================
     DETERMINISTIC PREPROCESSOR & TRAINING-ONLY STATISTICAL NORMALIZER
========================================================================================
Performs timestamp re-indexing, unit conversion, and normalizer fitting strictly
on training splits, preventing calibration and test data statistics leakage.
========================================================================================
"""

from typing import Tuple, Optional
import numpy as np
from custom_bms_pinn.data_engine.schemas import CanonicalTelemetry


class NormalizationScaler:
    """
    Standard Z-score scaler fitted strictly on training data partitions.
    """
    def __init__(self):
        self.mean_current: float = 0.0
        self.std_current: float = 1.0
        self.mean_voltage: float = 0.0
        self.std_voltage: float = 1.0
        self.is_fitted: bool = False

    def fit(self, telemetry: CanonicalTelemetry) -> 'NormalizationScaler':
        self.mean_current = float(np.mean(telemetry.current_a))
        self.std_current = float(np.std(telemetry.current_a)) + 1e-8
        self.mean_voltage = float(np.mean(telemetry.measured_voltage_v))
        self.std_voltage = float(np.std(telemetry.measured_voltage_v)) + 1e-8
        self.is_fitted = True
        return self

    def transform(self, telemetry: CanonicalTelemetry) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted on training partition before transform.")
        norm_curr = (telemetry.current_a - self.mean_current) / self.std_current
        norm_volt = (telemetry.measured_voltage_v - self.mean_voltage) / self.std_voltage
        return norm_curr, norm_volt


class TelemetryPreprocessor:
    """
    Stateless data transformations. Keeps raw and processed data strictly separated.
    """
    @staticmethod
    def normalize_timestamps(telemetry: CanonicalTelemetry, start_time: float = 0.0) -> CanonicalTelemetry:
        """
        Shifts time vector so initial timestamp equals start_time.
        """
        shifted_time = (telemetry.time_s - telemetry.time_s[0]) + start_time
        return CanonicalTelemetry(
            time_s=shifted_time,
            current_a=telemetry.current_a.copy(),
            measured_voltage_v=telemetry.measured_voltage_v.copy(),
            temperature_c=telemetry.temperature_c.copy() if telemetry.temperature_c is not None else None,
            cell_id=telemetry.cell_id,
            dataset_id=telemetry.dataset_id,
            provenance=telemetry.provenance,
            metadata=telemetry.metadata.copy()
        )

    @staticmethod
    def estimate_sampling_interval(telemetry: CanonicalTelemetry) -> float:
        if len(telemetry) < 2:
            return 1.0
        return float(np.median(np.diff(telemetry.time_s)))

