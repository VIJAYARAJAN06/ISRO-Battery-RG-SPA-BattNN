"""
========================================================================================
     EXACT ZERO-ORDER-HOLD (ZOH) DISCRETE RC POLARIZATION PROPAGATOR
========================================================================================
Implements analytical discrete-time state propagation for dual RC branches:
  V_RC[k+1] = exp(-dt / tau) * V_RC[k] + R * (1 - exp(-dt / tau)) * I[k]
Guarantees unconditional numerical stability (spectral radius < 1.0) and avoids
forward Euler numerical stiffness artifacts.
========================================================================================
"""

from typing import Tuple
import numpy as np
from custom_bms_pinn.physics_core.diagnostics import InvalidParameterError, NumericalInstabilityError


class RCBranch:
    """
    Single lumped RC polarization branch (R, C).
    """
    def __init__(self, r: float, c: float, name: str = "RC", initial_voltage: float = 0.0):
        if r <= 0.0 or c <= 0.0:
            raise InvalidParameterError(f"{name} branch parameters must be strictly positive. Got R={r}, C={c}")
        self.r = float(r)
        self.c = float(c)
        self.name = name
        self.voltage = float(initial_voltage)

    @property
    def tau(self) -> float:
        """Time constant tau = R * C (seconds)"""
        return self.r * self.c

    def step(self, current: float, dt: float) -> float:
        """Advance internal voltage state by dt and return updated voltage."""
        self.voltage = self.step_zoh(self.voltage, current, dt)
        return self.voltage

    def reset(self, initial_voltage: float = 0.0) -> None:
        self.voltage = float(initial_voltage)

    def step_zoh(self, v_prev: float, i_load: float, dt: float) -> float:
        """
        Calculates exact analytical discrete state step under piecewise-constant current.
        """
        if dt <= 0.0:
            raise InvalidParameterError(f"Time-step dt must be strictly positive (> 0 s). Received: {dt}")
        if not np.isfinite(v_prev) or not np.isfinite(i_load):
            raise NumericalInstabilityError(f"Non-finite input detected in {self.name}: v={v_prev}, i={i_load}")

        # Compute decay factor alpha = exp(-dt / tau)
        # Using -expm1(-dt/tau) for high numerical accuracy when dt << tau
        decay = -dt / self.tau
        if decay > -1e-6:
            # Series expansion for ultra-small dt to prevent catastrophic cancellation
            alpha = 1.0 + decay
            gain = -np.expm1(decay)
        else:
            alpha = np.exp(decay)
            gain = 1.0 - alpha

        v_next = alpha * v_prev + self.r * gain * i_load
        return float(v_next)


class DualRCNetwork:
    """
    Coordinated 2-RC Dual-Polarization Network:
      - Branch 1: Fast charge-transfer double-layer polarization (V_fast, tau1 ~ 0.5s - 5s)
      - Branch 2: Slow solid-state concentration diffusion polarization (V_slow, tau2 ~ 15s - 100s)
    """
    def __init__(
        self,
        r1: float,
        c1: float,
        r2: float,
        c2: float,
        initial_v1: float = 0.0,
        initial_v2: float = 0.0
    ):
        self.fast_branch = RCBranch(r1, c1, name="Fast_RC_Branch", initial_voltage=initial_v1)
        self.slow_branch = RCBranch(r2, c2, name="Slow_RC_Branch", initial_voltage=initial_v2)

    @property
    def tau1(self) -> float:
        return self.fast_branch.tau

    @property
    def tau2(self) -> float:
        return self.slow_branch.tau

    def get_voltages(self) -> Tuple[float, float]:
        return self.fast_branch.voltage, self.slow_branch.voltage

    def reset(self, initial_v1: float = 0.0, initial_v2: float = 0.0) -> None:
        self.fast_branch.reset(initial_v1)
        self.slow_branch.reset(initial_v2)

    def step(self, current: float, dt: float) -> Tuple[float, float, list]:
        v1 = self.fast_branch.step(current, dt)
        v2 = self.slow_branch.step(current, dt)
        return v1, v2, []

    def step_explicit(self, v_fast: float, v_slow: float, i_load: float, dt: float) -> Tuple[float, float]:
        v1_next = self.fast_branch.step_zoh(v_fast, i_load, dt)
        v2_next = self.slow_branch.step_zoh(v_slow, i_load, dt)
        return v1_next, v2_next
