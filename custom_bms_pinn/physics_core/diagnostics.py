"""
========================================================================================
     NUMERICAL & PHYSICAL DIAGNOSTIC DEFINITIONS
========================================================================================
Defines strongly typed diagnostics, violation flags, and exceptions for physical
battery modeling. Prohibits silent self-healing that obscures physical model failure.
========================================================================================
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, List, Dict, Any


class DiagnosticFlag(str, Enum):
    NORMAL = "NORMAL"
    SOC_OUT_OF_BOUNDS = "SOC_OUT_OF_BOUNDS"
    SOC_UNDERFLOW = "SOC_UNDERFLOW"
    SOC_OVERFLOW = "SOC_OVERFLOW"
    VOLTAGE_OUT_OF_BOUNDS = "VOLTAGE_OUT_OF_BOUNDS"
    VOLTAGE_UNDERFLOW = "VOLTAGE_UNDERFLOW"
    VOLTAGE_OVERFLOW = "VOLTAGE_OVERFLOW"
    TIMESTEP_INVALID = "TIMESTEP_INVALID"
    PARAMETER_NON_PHYSICAL = "PARAMETER_NON_PHYSICAL"
    NAN_OR_INF_DETECTED = "NAN_OR_INF_DETECTED"
    CURRENT_EXCESSIVE = "CURRENT_EXCESSIVE"
    OCV_EXTRAPOLATION_WARNING = "OCV_EXTRAPOLATION_WARNING"


class BatteryPhysicsError(Exception):
    """Base exception for all unrecoverable physical battery model failures."""
    pass


class InvalidParameterError(BatteryPhysicsError):
    """Raised when battery physical constants violate thermodynamic/circuit constraints."""
    pass


class NumericalInstabilityError(BatteryPhysicsError):
    """Raised when state propagation generates NaNs, Infs, or uncontrolled divergence."""
    pass


class OCVMonotonicityError(BatteryPhysicsError):
    """Raised when OCV lookup table violates strictly non-decreasing monotonic requirements."""
    pass


class StateOutOfBoundsError(BatteryPhysicsError):
    """Raised when physical battery states exceed physical envelopes."""
    pass


@dataclass
class StepDiagnostic:
    step_index: int
    flags: List[DiagnosticFlag]
    message: Optional[str] = None
    observed_state: Optional[Dict[str, float]] = None
