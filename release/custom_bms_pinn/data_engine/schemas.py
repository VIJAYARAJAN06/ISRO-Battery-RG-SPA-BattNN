"""
========================================================================================
     CANONICAL BATTERY TELEMETRY & CONFIGURATION DATA SCHEMAS
========================================================================================
Defines strongly typed data structures for battery telemetry, metadata, validation,
and dataset provenance. Conforms strictly to Stage 1 Data Contracts (DATA-BATT-2026-V1).
========================================================================================
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any, List
import numpy as np


class ProvenanceClassification(str, Enum):
    EMPIRICAL_MEASURED = "EMPIRICAL_MEASURED"
    SYNTHETIC_GENERATED = "SYNTHETIC_GENERATED"
    SIMULATED_NUMERICAL = "SIMULATED_NUMERICAL"
    DERIVED_TRANSFORMED = "DERIVED_TRANSFORMED"
    UNKNOWN = "UNKNOWN"


class SplitType(str, Enum):
    SOURCE_PRETRAIN = "SOURCE_PRETRAIN"
    TARGET_CALIBRATION = "TARGET_CALIBRATION"
    TARGET_TEST = "TARGET_TEST"
    UNASSIGNED = "UNASSIGNED"


@dataclass(frozen=True)
class BatteryMetadata:
    """
    Physical and provenance configuration of a battery cell.
    """
    cell_id: str
    dataset_id: str
    provenance: ProvenanceClassification
    nominal_capacity_coulombs: float
    v0_upper_cutoff: float = 4.20
    veod_lower_cutoff: float = 2.80
    initial_soc: float = 1.0
    chemistry: str = "Li-ion"
    manufacturer: Optional[str] = None
    temperature_nominal_c: float = 25.0
    source_reference: Optional[str] = None
    notes: Optional[str] = None

    @property
    def nominal_capacity_ah(self) -> float:
        return self.nominal_capacity_coulombs / 3600.0


@dataclass(frozen=True)
class CanonicalTelemetry:
    """
    In-memory immutable representation of a parsed battery time-series.
    """
    time_s: np.ndarray             # 1D float64, monotonically increasing (>= 0)
    current_a: np.ndarray          # 1D float64 (+ discharge, - charge)
    measured_voltage_v: np.ndarray # 1D float64
    temperature_c: Optional[np.ndarray] = None
    cell_id: str = "Cell_001"
    dataset_id: str = "Dataset_001"
    provenance: ProvenanceClassification = ProvenanceClassification.UNKNOWN
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.time_s)

    def slice_range(self, start_idx: int, end_idx: int) -> 'CanonicalTelemetry':
        temp = self.temperature_c[start_idx:end_idx] if self.temperature_c is not None else None
        return CanonicalTelemetry(
            time_s=self.time_s[start_idx:end_idx].copy(),
            current_a=self.current_a[start_idx:end_idx].copy(),
            measured_voltage_v=self.measured_voltage_v[start_idx:end_idx].copy(),
            temperature_c=temp.copy() if temp is not None else None,
            cell_id=self.cell_id,
            dataset_id=self.dataset_id,
            provenance=self.provenance,
            metadata=self.metadata.copy()
        )

