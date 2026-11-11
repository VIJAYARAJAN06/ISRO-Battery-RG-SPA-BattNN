"""
========================================================================================
     DATASET QUALITY VALIDATOR & DIAGNOSTIC REPORTING
========================================================================================
Enforces strict physical boundaries, timestamp monotonicity, NaN/Inf checks,
and sampling regularity. Emits structured diagnostic records.
========================================================================================
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np
from custom_bms_pinn.data_engine.schemas import CanonicalTelemetry, BatteryMetadata


class DiagnosticSeverity:
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class DiagnosticIssue:
    check_name: str
    severity: str
    message: str
    sample_index: Optional[int] = None
    observed_value: Optional[Any] = None


@dataclass
class ValidationReport:
    dataset_id: str
    cell_id: str
    total_samples: int
    is_valid: bool
    issues: List[DiagnosticIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == DiagnosticSeverity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == DiagnosticSeverity.WARNING)


class DataQualityValidator:
    """
    Automated scientific data validation for battery time series.
    """
    def __init__(
        self,
        min_voltage: float = 1.5,
        max_voltage: float = 5.0,
        max_abs_current: float = 50.0,
        expected_dt: Optional[float] = 1.0,
        dt_tolerance: float = 0.05
    ):
        self.min_voltage = min_voltage
        self.max_voltage = max_voltage
        self.max_abs_current = max_abs_current
        self.expected_dt = expected_dt
        self.dt_tolerance = dt_tolerance

    def validate(self, telemetry: CanonicalTelemetry, metadata: Optional[BatteryMetadata] = None) -> ValidationReport:
        issues: List[DiagnosticIssue] = []
        N = len(telemetry)

        # 1. Non-empty check
        if N == 0:
            issues.append(DiagnosticIssue(
                check_name="EMPTY_SEQUENCE",
                severity=DiagnosticSeverity.ERROR,
                message="Telemetry series contains 0 samples."
            ))
            return ValidationReport(telemetry.dataset_id, telemetry.cell_id, 0, False, issues)

        # 2. NaN / Infinity checks
        for arr_name, arr in [("time_s", telemetry.time_s), ("current_a", telemetry.current_a), ("measured_voltage_v", telemetry.measured_voltage_v)]:
            nan_count = int(np.sum(np.isnan(arr)))
            inf_count = int(np.sum(np.isinf(arr)))
            if nan_count > 0:
                issues.append(DiagnosticIssue(
                    check_name=f"NAN_DETECTED_{arr_name.upper()}",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"Found {nan_count} NaN values in {arr_name}."
                ))
            if inf_count > 0:
                issues.append(DiagnosticIssue(
                    check_name=f"INF_DETECTED_{arr_name.upper()}",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"Found {inf_count} Infinite values in {arr_name}."
                ))

        # 3. Monotonic Timestamp & Duplicate Detection
        time_diffs = np.diff(telemetry.time_s)
        if len(time_diffs) > 0:
            non_pos = np.where(time_diffs <= 0)[0]
            if len(non_pos) > 0:
                issues.append(DiagnosticIssue(
                    check_name="NON_MONOTONIC_TIMESTAMPS",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"Found {len(non_pos)} non-increasing or duplicate time steps.",
                    sample_index=int(non_pos[0]),
                    observed_value=float(time_diffs[non_pos[0]])
                ))

            # 4. Sampling Interval Regularity
            if self.expected_dt is not None:
                irregular = np.where(np.abs(time_diffs - self.expected_dt) > self.dt_tolerance)[0]
                if len(irregular) > 0:
                    issues.append(DiagnosticIssue(
                        check_name="IRREGULAR_SAMPLING_INTERVAL",
                        severity=DiagnosticSeverity.WARNING,
                        message=f"{len(irregular)} steps deviate from expected dt={self.expected_dt}s by > {self.dt_tolerance}s.",
                        sample_index=int(irregular[0]),
                        observed_value=float(time_diffs[irregular[0]])
                    ))

        # 5. Voltage Plausibility
        v_low = np.where(telemetry.measured_voltage_v < self.min_voltage)[0]
        v_high = np.where(telemetry.measured_voltage_v > self.max_voltage)[0]
        if len(v_low) > 0:
            issues.append(DiagnosticIssue(
                check_name="VOLTAGE_UNDERFLOW",
                severity=DiagnosticSeverity.ERROR,
                message=f"Voltage dropped below physical minimum {self.min_voltage}V ({len(v_low)} instances).",
                sample_index=int(v_low[0]),
                observed_value=float(telemetry.measured_voltage_v[v_low[0]])
            ))
        if len(v_high) > 0:
            issues.append(DiagnosticIssue(
                check_name="VOLTAGE_OVERFLOW",
                severity=DiagnosticSeverity.ERROR,
                message=f"Voltage exceeded physical maximum {self.max_voltage}V ({len(v_high)} instances).",
                sample_index=int(v_high[0]),
                observed_value=float(telemetry.measured_voltage_v[v_high[0]])
            ))

        # 6. Current Magnitude Plausibility
        i_extreme = np.where(np.abs(telemetry.current_a) > self.max_abs_current)[0]
        if len(i_extreme) > 0:
            issues.append(DiagnosticIssue(
                check_name="CURRENT_EXTREME",
                severity=DiagnosticSeverity.WARNING,
                message=f"Current exceeded plausible threshold {self.max_abs_current}A ({len(i_extreme)} instances).",
                sample_index=int(i_extreme[0]),
                observed_value=float(telemetry.current_a[i_extreme[0]])
            ))

        # 7. Constant Signal Degeneracy
        if N > 10:
            if np.std(telemetry.measured_voltage_v) < 1e-6:
                issues.append(DiagnosticIssue(
                    check_name="DEGENERATE_VOLTAGE",
                    severity=DiagnosticSeverity.ERROR,
                    message="Measured voltage signal is completely invariant across entire sequence."
                ))

        is_valid = sum(1 for issue in issues if issue.severity == DiagnosticSeverity.ERROR) == 0
        return ValidationReport(
            dataset_id=telemetry.dataset_id,
            cell_id=telemetry.cell_id,
            total_samples=N,
            is_valid=is_valid,
            issues=issues
        )

