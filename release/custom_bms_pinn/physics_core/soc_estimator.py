"""
========================================================================================
     STRICT COULOMETRIC STATE OF CHARGE (SOC) ESTIMATOR
========================================================================================
Implements exact charge integration:
  q_b[k+1] = q_b[k] - I[k] * dt
  SOC_raw[k+1] = q_b[k+1] / Q_max
Maintains true physical SOC unclipped while providing observable saturation diagnostics.
Canonical Sign Convention: I > 0 (Discharge, decrements SOC), I < 0 (Charge, increments SOC).
========================================================================================
"""

from typing import Tuple, Optional, List
import numpy as np
from custom_bms_pinn.physics_core.diagnostics import InvalidParameterError, NumericalInstabilityError, DiagnosticFlag


class StrictCoulombEstimator:
    """
    Coulomb Counting State of Charge estimator.
    """
    def __init__(
        self,
        q_nominal_coulombs: Optional[float] = None,
        nominal_capacity_ah: Optional[float] = None,
        initial_soc: float = 1.0,
        coulombic_efficiency: float = 1.0
    ):
        if nominal_capacity_ah is not None:
            coulombs = float(nominal_capacity_ah * 3600.0)
        elif q_nominal_coulombs is not None:
            coulombs = float(q_nominal_coulombs)
        else:
            raise InvalidParameterError("Either q_nominal_coulombs or nominal_capacity_ah must be provided.")

        if coulombs <= 0.0:
            raise InvalidParameterError(f"Nominal capacity must be positive. Received: {coulombs}")
        if not (0.0 <= initial_soc <= 1.0):
            raise InvalidParameterError(f"Initial SOC must be within [0.0, 1.0]. Received: {initial_soc}")

        self.q_nominal = coulombs
        self.coulomb_eff = float(coulombic_efficiency)
        self.q_current = float(initial_soc * coulombs)
        self.initial_soc = float(initial_soc)

    def reset(self, initial_soc: Optional[float] = None) -> None:
        init_s = initial_soc if initial_soc is not None else self.initial_soc
        self.q_current = float(init_s * self.q_nominal)

    def get_soc(self) -> Tuple[float, float]:
        return self.soc_physical, self.soc_bounded

    @property
    def soc_physical(self) -> float:
        """Raw, unclipped physical state of charge (can be < 0 or > 1 if overdischarged/overcharged)."""
        return self.q_current / self.q_nominal

    @property
    def soc_bounded(self) -> float:
        """Physical SOC soft-bounded to [0.0, 1.0] for reporting/lookups."""
        return float(np.clip(self.soc_physical, 0.0, 1.0))

    def step(self, i_load: float, dt: float) -> Tuple[float, float, list]:
        """
        Advances stored charge by one step.
        Returns: (soc_physical, soc_bounded, diagnostic_flags)
        """
        if dt <= 0.0:
            raise InvalidParameterError(f"Step dt must be positive. Received: {dt}")
        if not np.isfinite(i_load):
            raise NumericalInstabilityError(f"Non-finite current in SOC step: {i_load}")

        # Sign Convention: Discharge (i > 0) extracts charge; Charge (i < 0) adds charge
        eff = self.coulomb_eff if i_load < 0 else 1.0
        delta_q = i_load * eff * dt
        self.q_current -= delta_q

        flags = []
        raw_soc = self.soc_physical
        if raw_soc < 0.0:
            flags.append(DiagnosticFlag.SOC_UNDERFLOW)
            flags.append(DiagnosticFlag.SOC_OUT_OF_BOUNDS)
        elif raw_soc > 1.0:
            flags.append(DiagnosticFlag.SOC_OVERFLOW)
            flags.append(DiagnosticFlag.SOC_OUT_OF_BOUNDS)

        return raw_soc, self.soc_bounded, flags

        return raw_soc, self.soc_bounded, flag

    def reset(self, initial_soc: float = 1.0):
        self.q_current = float(initial_soc * self.q_nominal)
