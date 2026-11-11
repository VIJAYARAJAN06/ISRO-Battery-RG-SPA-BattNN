"""
Battery Physics Engine Coordinating Implementation
Unified 2-RC RG-SPA-BattNN Architecture - Stage 3

This module coordinates:
1. Battery configuration and parameters (BatteryConfig)
2. State of Charge propagation (StrictCoulombEstimator)
3. Polarization dynamics (DualRCNetwork with analytical ZOH integration)
4. Open Circuit Voltage mapping (OCVModel)
5. Physical terminal voltage evaluation:
   V_terminal = OCV(SOC) - V_fast - V_slow - I * R0

Provides both single-step execution and batch time-series simulation with
full internal state telemetry and strict physical diagnostics.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Union, Tuple, Any
import numpy as np
import pandas as pd

from .battery_config import BatteryConfig
from .rc_network import DualRCNetwork
from .soc_estimator import StrictCoulombEstimator
from .ocv_model import OCVModel
from .diagnostics import (
    DiagnosticFlag,
    BatteryPhysicsError,
    NumericalInstabilityError,
    InvalidParameterError
)


@dataclass
class PhysicsStepResult:
    """Detailed telemetry record for a single discrete simulation step."""
    time: float
    current_A: float
    dt: float
    soc_physical: float
    soc_bounded: float
    ocv_V: float
    v_fast_V: float
    v_slow_V: float
    v_ohmic_V: float
    v_terminal_model_V: float
    v_terminal_measured_V: Optional[float] = None
    voltage_error_V: Optional[float] = None
    flags: List[DiagnosticFlag] = None

    def __post_init__(self):
        if self.flags is None:
            self.flags = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "current_A": self.current_A,
            "dt": self.dt,
            "soc_physical": self.soc_physical,
            "soc_bounded": self.soc_bounded,
            "ocv_V": self.ocv_V,
            "v_fast_V": self.v_fast_V,
            "v_slow_V": self.v_slow_V,
            "v_ohmic_V": self.v_ohmic_V,
            "v_terminal_model_V": self.v_terminal_model_V,
            "v_terminal_measured_V": self.v_terminal_measured_V,
            "voltage_error_V": self.voltage_error_V,
            "flags": [f.value for f in self.flags]
        }


class BatteryPhysicsEngine:
    """
    High-fidelity discrete-time 2-RC Battery Physics Engine.

    Adheres strictly to Stage 1 Mathematical Contracts:
    - Current sign convention: I > 0 = Discharge, I < 0 = Charge
    - 2-RC Continuous ODE:
        dV_fast/dt = -V_fast/(R1*C1) + I/C1
        dV_slow/dt = -V_slow/(R2*C2) + I/C2
    - Exact Discrete-Time ZOH Solution:
        V_k+1 = V_k * exp(-dt/tau) + I_k * R * (1 - exp(-dt/tau))
    - SOC Propagation:
        SOC_k+1 = SOC_k - (I_k * dt) / (3600 * Q_max_Ah)
    - Terminal Voltage:
        V_term = V_ocv(SOC) - V_fast - V_slow - I * R0
    """

    def __init__(
        self,
        config: BatteryConfig,
        ocv_model: Optional[OCVModel] = None,
        initial_soc: Optional[float] = None,
        initial_v_fast: float = 0.0,
        initial_v_slow: float = 0.0,
        use_bounded_soc_for_ocv: bool = True
    ):
        if not isinstance(config, BatteryConfig):
            raise TypeError(f"config must be BatteryConfig, got {type(config)}")
        config.validate()
        self.config = config

        self.ocv_model = ocv_model if ocv_model is not None else OCVModel.create_synthetic_li_ion()

        init_soc = initial_soc if initial_soc is not None else config.initial_soc
        self.soc_estimator = StrictCoulombEstimator(
            nominal_capacity_ah=config.nominal_capacity_ah,
            initial_soc=init_soc,
            coulombic_efficiency=config.coulombic_efficiency
        )

        self.rc_network = DualRCNetwork(
            r1=config.r1_fast,
            c1=config.c1_fast,
            r2=config.r2_slow,
            c2=config.c2_slow,
            initial_v1=initial_v_fast,
            initial_v2=initial_v_slow
        )

        self.use_bounded_soc_for_ocv = use_bounded_soc_for_ocv
        self.current_time: float = 0.0
        self.step_count: int = 0
        self.history: List[PhysicsStepResult] = []

    def reset(
        self,
        initial_soc: Optional[float] = None,
        initial_v_fast: float = 0.0,
        initial_v_slow: float = 0.0,
        start_time: float = 0.0
    ) -> None:
        """Reset the engine states to configured initial conditions."""
        init_soc = initial_soc if initial_soc is not None else self.config.initial_soc
        self.soc_estimator.reset(initial_soc=init_soc)
        self.rc_network.reset(initial_v1=initial_v_fast, initial_v2=initial_v_slow)
        self.current_time = float(start_time)
        self.step_count = 0
        self.history.clear()

    def get_state(self) -> Dict[str, float]:
        """Return current physical states snapshot."""
        soc_p, soc_b = self.soc_estimator.get_soc()
        v_fast, v_slow = self.rc_network.get_voltages()
        return {
            "time": self.current_time,
            "step_count": self.step_count,
            "soc_physical": soc_p,
            "soc_bounded": soc_b,
            "v_fast": v_fast,
            "v_slow": v_slow,
            "total_polarization": v_fast + v_slow
        }

    def step(
        self,
        i_load: float,
        dt: float,
        measured_voltage: Optional[float] = None
    ) -> PhysicsStepResult:
        """
        Advance physics engine by a discrete time step dt under piecewise-constant current i_load.

        Parameters:
        -----------
        i_load : float
            Load current in Amperes (Positive = Discharge, Negative = Charge).
        dt : float
            Time step duration in seconds (> 0).
        measured_voltage : Optional[float]
            Optional empirical ground-truth voltage for calculating error telemetry.

        Returns:
        --------
        PhysicsStepResult
            Structured record containing intermediate and terminal physical values.
        """
        if not np.isfinite(i_load):
            raise NumericalInstabilityError(f"Current i_load is not finite: {i_load}")
        if not np.isfinite(dt) or dt <= 0.0:
            raise InvalidParameterError(f"dt must be strictly positive and finite, got {dt}")

        step_flags: List[DiagnosticFlag] = []

        # 1. Update State of Charge
        soc_p, soc_b, soc_flags = self.soc_estimator.step(i_load=i_load, dt=dt)
        step_flags.extend(soc_flags)

        # 2. Update Dual-RC Polarization Voltages
        v_fast, v_slow, rc_flags = self.rc_network.step(current=i_load, dt=dt)
        step_flags.extend(rc_flags)

        # 3. Evaluate OCV
        soc_for_ocv = soc_b if self.use_bounded_soc_for_ocv else soc_p
        ocv_val, ocv_flags = self.ocv_model.evaluate_with_diagnostics(soc_for_ocv)
        step_flags.extend(ocv_flags)

        # 4. Evaluate Ohmic drop
        v_ohmic = float(i_load * self.config.r0_ohmic)

        # 5. Evaluate Terminal Voltage
        # V_term = OCV - V_fast - V_slow - I * R0
        v_terminal = float(ocv_val - v_fast - v_slow - v_ohmic)

        if not np.isfinite(v_terminal):
            raise NumericalInstabilityError(f"Computed terminal voltage is non-finite: {v_terminal}")

        if v_terminal < self.config.veod_lower_cutoff:
            step_flags.append(DiagnosticFlag.VOLTAGE_UNDERFLOW)
        elif v_terminal > self.config.v0_upper_cutoff:
            step_flags.append(DiagnosticFlag.VOLTAGE_OVERFLOW)

        # 6. Optional error calculation
        v_error = None
        if measured_voltage is not None and np.isfinite(measured_voltage):
            v_error = float(v_terminal - measured_voltage)

        self.current_time += dt
        self.step_count += 1

        result = PhysicsStepResult(
            time=self.current_time,
            current_A=float(i_load),
            dt=float(dt),
            soc_physical=soc_p,
            soc_bounded=soc_b,
            ocv_V=ocv_val,
            v_fast_V=v_fast,
            v_slow_V=v_slow,
            v_ohmic_V=v_ohmic,
            v_terminal_model_V=v_terminal,
            v_terminal_measured_V=float(measured_voltage) if measured_voltage is not None else None,
            voltage_error_V=v_error,
            flags=step_flags
        )

        self.history.append(result)
        return result

    def simulate(
        self,
        current_series: Union[List[float], np.ndarray, pd.Series],
        time_series: Optional[Union[List[float], np.ndarray, pd.Series]] = None,
        dt_default: float = 1.0,
        measured_voltage_series: Optional[Union[List[float], np.ndarray, pd.Series]] = None,
        reset_before_run: bool = True,
        initial_soc: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Run a full batch time-series simulation.

        Parameters:
        -----------
        current_series : array-like
            Sequence of current values in Amperes.
        time_series : array-like, optional
            Explicit time stamps in seconds. If None, dt_default is assumed uniform.
        dt_default : float
            Default uniform time step if time_series is None.
        measured_voltage_series : array-like, optional
            Ground truth terminal voltage for computing residuals.
        reset_before_run : bool
            Whether to reset states before starting.
        initial_soc : Optional[float]
            Optional starting SOC override.

        Returns:
        --------
        pd.DataFrame
            DataFrame with complete simulation telemetry and diagnostics.
        """
        currents = np.asarray(current_series, dtype=np.float64)
        n_steps = len(currents)
        if n_steps == 0:
            raise ValueError("current_series cannot be empty")

        if np.any(np.isnan(currents)) or np.any(np.isinf(currents)):
            raise NumericalInstabilityError("current_series contains NaN or infinite values")

        if time_series is not None:
            times = np.asarray(time_series, dtype=np.float64)
            if len(times) != n_steps:
                raise ValueError(f"Length mismatch: currents ({n_steps}) vs times ({len(times)})")
            dts = np.diff(times)
            if np.any(dts <= 0.0):
                raise InvalidParameterError("time_series must be strictly monotonically increasing")
            # First step dt: either difference to time[0] or first delta
            dt_first = dts[0] if len(dts) > 0 else dt_default
            dts = np.insert(dts, 0, dt_first)
        else:
            dts = np.full(n_steps, fill_value=dt_default, dtype=np.float64)

        measured_v = None
        if measured_voltage_series is not None:
            measured_v = np.asarray(measured_voltage_series, dtype=np.float64)
            if len(measured_v) != n_steps:
                raise ValueError(f"Length mismatch: currents ({n_steps}) vs measured_v ({len(measured_v)})")

        if reset_before_run:
            start_t = 0.0 if time_series is None else float(times[0])
            self.reset(initial_soc=initial_soc, start_time=start_t)

        results: List[Dict[str, Any]] = []
        for k in range(n_steps):
            m_v = measured_v[k] if measured_v is not None else None
            step_res = self.step(i_load=currents[k], dt=dts[k], measured_voltage=m_v)
            results.append(step_res.to_dict())

        return pd.DataFrame(results)
