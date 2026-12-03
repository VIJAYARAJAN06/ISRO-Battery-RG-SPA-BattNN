"""
Physics Core Package Initialization
Unified 2-RC RG-SPA-BattNN Architecture - Stage 3

Exports clean physical and numerical interfaces for equivalent circuit modeling,
SOC propagation, OCV interpolation, and full-cell terminal voltage simulation.
"""

from .diagnostics import (
    DiagnosticFlag,
    BatteryPhysicsError,
    InvalidParameterError,
    NumericalInstabilityError,
    OCVMonotonicityError,
    StateOutOfBoundsError
)

from .battery_config import BatteryConfig
from .rc_network import RCBranch, DualRCNetwork
from .soc_estimator import StrictCoulombEstimator
from .ocv_model import OCVModel
from .physics_engine import BatteryPhysicsEngine, PhysicsStepResult

__all__ = [
    "DiagnosticFlag",
    "BatteryPhysicsError",
    "InvalidParameterError",
    "NumericalInstabilityError",
    "OCVMonotonicityError",
    "StateOutOfBoundsError",
    "BatteryConfig",
    "RCBranch",
    "DualRCNetwork",
    "StrictCoulombEstimator",
    "OCVModel",
    "BatteryPhysicsEngine",
    "PhysicsStepResult"
]

