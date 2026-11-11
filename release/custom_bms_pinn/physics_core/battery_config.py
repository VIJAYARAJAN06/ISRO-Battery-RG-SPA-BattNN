"""
========================================================================================
     BATTERY PHYSICAL CONFIGURATION & IMMUTABLE PARAMETER REGISTRY
========================================================================================
Defines strongly validated, immutable battery parameters with explicit unit conversions,
parameter provenance, and physical bounds checking.
========================================================================================
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np
from custom_bms_pinn.physics_core.diagnostics import InvalidParameterError


@dataclass(frozen=True)
class BatteryConfig:
    """
    Immutable physical configuration of a battery cell.
    All physical electrical values are in SI base units (Ohms, Farads, Coulombs, Volts).
    """
    cell_id: str = "GENERIC_CELL"
    nominal_capacity_coulombs: float = 7200.0  # Coulombs (C) = Ah * 3600 (default 2.0 Ah)
    r0_ohmic: float = 0.025                    # Ohms (Ω) > 0
    r1_fast: float = 0.015                     # Ohms (Ω) > 0
    c1_fast: float = 120.0                     # Farads (F) > 0
    r2_slow: float = 0.030                     # Ohms (Ω) > 0
    c2_slow: float = 1500.0                    # Farads (F) > 0
    v0_upper_cutoff: float = 4.20              # Volts (V)
    veod_lower_cutoff: float = 2.80            # Volts (V)
    initial_soc: float = 1.0                   # Ratio in [0.0, 1.0]
    initial_v_fast: float = 0.0                # Volts (V)
    initial_v_slow: float = 0.0                # Volts (V)
    coulombic_efficiency: float = 1.0          # Efficiency <= 1.0
    provenance_note: str = "SYNTHETIC_OR_UNVERIFIED"
    version: str = "1.0.0"

    def __init__(
        self,
        cell_id: str = "GENERIC_CELL",
        nominal_capacity_coulombs: Optional[float] = None,
        nominal_capacity_ah: Optional[float] = None,
        r0_ohmic: float = 0.025,
        r1_fast: float = 0.015,
        c1_fast: float = 120.0,
        r2_slow: float = 0.030,
        c2_slow: float = 1500.0,
        v0_upper_cutoff: float = 4.20,
        veod_lower_cutoff: float = 2.80,
        initial_soc: float = 1.0,
        initial_v_fast: float = 0.0,
        initial_v_slow: float = 0.0,
        coulombic_efficiency: float = 1.0,
        provenance_note: str = "SYNTHETIC_OR_UNVERIFIED",
        version: str = "1.0.0"
    ):
        if nominal_capacity_ah is not None:
            coulombs = float(nominal_capacity_ah * 3600.0)
        elif nominal_capacity_coulombs is not None:
            coulombs = float(nominal_capacity_coulombs)
        else:
            coulombs = 7200.0  # 2.0 Ah default

        object.__setattr__(self, "cell_id", str(cell_id))
        object.__setattr__(self, "nominal_capacity_coulombs", coulombs)
        object.__setattr__(self, "r0_ohmic", float(r0_ohmic))
        object.__setattr__(self, "r1_fast", float(r1_fast))
        object.__setattr__(self, "c1_fast", float(c1_fast))
        object.__setattr__(self, "r2_slow", float(r2_slow))
        object.__setattr__(self, "c2_slow", float(c2_slow))
        object.__setattr__(self, "v0_upper_cutoff", float(v0_upper_cutoff))
        object.__setattr__(self, "veod_lower_cutoff", float(veod_lower_cutoff))
        object.__setattr__(self, "initial_soc", float(initial_soc))
        object.__setattr__(self, "initial_v_fast", float(initial_v_fast))
        object.__setattr__(self, "initial_v_slow", float(initial_v_slow))
        object.__setattr__(self, "coulombic_efficiency", float(coulombic_efficiency))
        object.__setattr__(self, "provenance_note", str(provenance_note))
        object.__setattr__(self, "version", str(version))
        self.__post_init__()

    def validate(self) -> None:
        self.__post_init__()

    def __post_init__(self):
        # Validate Finite Values
        for param_name, val in [
            ("nominal_capacity_coulombs", self.nominal_capacity_coulombs),
            ("r0_ohmic", self.r0_ohmic),
            ("r1_fast", self.r1_fast),
            ("c1_fast", self.c1_fast),
            ("r2_slow", self.r2_slow),
            ("c2_slow", self.c2_slow),
            ("v0_upper_cutoff", self.v0_upper_cutoff),
            ("veod_lower_cutoff", self.veod_lower_cutoff),
            ("initial_soc", self.initial_soc),
            ("initial_v_fast", self.initial_v_fast),
            ("initial_v_slow", self.initial_v_slow)
        ]:
            if not np.isfinite(val):
                raise InvalidParameterError(f"Parameter '{param_name}' must be finite. Received: {val}")

        # Strict Positivity Constraints
        if self.nominal_capacity_coulombs <= 0.0:
            raise InvalidParameterError(f"Capacity must be strictly positive (> 0 C). Received: {self.nominal_capacity_coulombs}")
        if self.r0_ohmic <= 0.0:
            raise InvalidParameterError(f"R0 Ohmic resistance must be positive (> 0 Ω). Received: {self.r0_ohmic}")
        if self.r1_fast <= 0.0:
            raise InvalidParameterError(f"R1 fast resistance must be positive (> 0 Ω). Received: {self.r1_fast}")
        if self.c1_fast <= 0.0:
            raise InvalidParameterError(f"C1 fast capacitance must be positive (> 0 F). Received: {self.c1_fast}")
        if self.r2_slow <= 0.0:
            raise InvalidParameterError(f"R2 slow resistance must be positive (> 0 Ω). Received: {self.r2_slow}")
        if self.c2_slow <= 0.0:
            raise InvalidParameterError(f"C2 slow capacitance must be positive (> 0 F). Received: {self.c2_slow}")

        # Voltage Boundaries
        if self.veod_lower_cutoff >= self.v0_upper_cutoff:
            raise InvalidParameterError(f"Lower cutoff ({self.veod_lower_cutoff}V) must be strictly less than upper cutoff ({self.v0_upper_cutoff}V)")

        # Initial SOC enclosure
        if not (0.0 <= self.initial_soc <= 1.0):
            raise InvalidParameterError(f"Initial SOC must be within [0.0, 1.0]. Received: {self.initial_soc}")

    @property
    def nominal_capacity_ah(self) -> float:
        return self.nominal_capacity_coulombs / 3600.0

    @property
    def tau1_fast(self) -> float:
        """Fast polarization time constant tau1 = R1 * C1 (seconds)"""
        return self.r1_fast * self.c1_fast

    @property
    def tau2_slow(self) -> float:
        """Slow diffusion time constant tau2 = R2 * C2 (seconds)"""
        return self.r2_slow * self.c2_slow

    @classmethod
    def from_ah(
        cls,
        cell_id: str,
        capacity_ah: float,
        r0: float,
        r1: float,
        c1: float,
        r2: float,
        c2: float,
        v0: float = 4.20,
        veod: float = 2.80,
        initial_soc: float = 1.0,
        provenance: str = "SYNTHETIC_OR_UNVERIFIED"
    ) -> 'BatteryConfig':
        """Factory helper converting standard Ampere-hours to Coulombs."""
        return cls(
            cell_id=cell_id,
            nominal_capacity_coulombs=capacity_ah * 3600.0,
            r0_ohmic=r0,
            r1_fast=r1,
            c1_fast=c1,
            r2_slow=r2,
            c2_slow=c2,
            v0_upper_cutoff=v0,
            veod_lower_cutoff=veod,
            initial_soc=initial_soc,
            provenance_note=provenance
        )
