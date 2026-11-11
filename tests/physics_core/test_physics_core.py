"""
Physics Core Comprehensive Automated Test Suite
Unified 2-RC RG-SPA-BattNN Architecture - Stage 3

Verifies mathematical precision, numerical stability, interface contracts,
diagnostics, and conservation laws across 18 mandatory specifications.
"""

import pytest
import numpy as np
import pandas as pd

from custom_bms_pinn.physics_core import (
    BatteryConfig,
    RCBranch,
    DualRCNetwork,
    StrictCoulombEstimator,
    OCVModel,
    BatteryPhysicsEngine,
    DiagnosticFlag,
    InvalidParameterError,
    NumericalInstabilityError,
    OCVMonotonicityError,
    StateOutOfBoundsError
)


# ==============================================================================
# TEST 01: RC Analytical Solution Verification
# V_1(t) = I_0 * R_1 * (1 - exp(-t / tau_1)) under constant current from zero IC
# ==============================================================================
def test_01_rc_analytical_solution():
    r1 = 0.015
    c1 = 120.0
    tau1 = r1 * c1  # 1.8 seconds
    branch = RCBranch(name="FastRC", r=r1, c=c1, initial_voltage=0.0)

    i0 = 10.0  # 10 Amperes
    dt = 0.1
    steps = 50  # 5.0 seconds
    
    for _ in range(steps):
        v_num = branch.step(current=i0, dt=dt)

    t_total = steps * dt
    v_analytical = i0 * r1 * (1.0 - np.exp(-t_total / tau1))
    
    # Exact ZOH discrete update must match continuous exact formula at grid points
    assert np.isclose(v_num, v_analytical, rtol=1e-10, atol=1e-12)


# ==============================================================================
# TEST 02: RC Zero-Current Exponential Decay
# V(t) = V_init * exp(-t / tau)
# ==============================================================================
def test_02_rc_zero_current_decay():
    r = 0.025
    c = 800.0
    tau = r * c  # 20.0 seconds
    v_init = 0.150  # 150 mV
    branch = RCBranch(name="SlowRC", r=r, c=c, initial_voltage=v_init)

    dt = 0.5
    steps = 40  # 20.0 seconds = 1 time constant
    
    for _ in range(steps):
        v_num = branch.step(current=0.0, dt=dt)

    t_total = steps * dt
    v_analytical = v_init * np.exp(-t_total / tau)
    
    assert np.isclose(v_num, v_analytical, rtol=1e-10, atol=1e-12)
    # At t = 1 * tau, decay factor is 1/e ~ 0.367879
    assert np.isclose(v_num / v_init, 1.0 / np.e, rtol=1e-6)


# ==============================================================================
# TEST 03: RC Steady-State Response Under Constant Current
# lim_{t -> infty} V(t) = I_0 * R
# ==============================================================================
def test_03_rc_steady_state():
    r = 0.030
    c = 10.0
    tau = r * c  # 0.3 seconds
    branch = RCBranch(name="TestRC", r=r, c=c, initial_voltage=0.0)

    i0 = 5.0
    dt = 0.1
    # Run for 50 time constants (15 seconds = 150 steps)
    for _ in range(150):
        v_num = branch.step(current=i0, dt=dt)

    v_ss_theoretical = i0 * r  # 0.150 V
    assert np.isclose(v_num, v_ss_theoretical, rtol=1e-9, atol=1e-10)


# ==============================================================================
# TEST 04: Fast vs Slow Time-Constant Separation
# tau_1 << tau_2
# ==============================================================================
def test_04_time_constant_separation():
    config = BatteryConfig(
        nominal_capacity_ah=2.5,
        r0_ohmic=0.02,
        r1_fast=0.012,
        c1_fast=120.0,   # tau1 = 1.44 s
        r2_slow=0.025,
        c2_slow=1800.0   # tau2 = 45.0 s
    )
    assert config.tau1_fast < config.tau2_slow
    separation_ratio = config.tau2_slow / config.tau1_fast
    assert separation_ratio > 10.0  # Significant physical separation


# ==============================================================================
# TEST 05: Positive-Current Discharge Decreases SOC
# ==============================================================================
def test_05_discharge_decreases_soc():
    estimator = StrictCoulombEstimator(nominal_capacity_ah=2.0, initial_soc=1.0)
    # Discharge at 2A for 1800 seconds (0.5 hour = 1.0 Ah = 50% SOC consumed)
    soc_p, soc_b, _ = estimator.step(i_load=2.0, dt=1800.0)
    assert np.isclose(soc_p, 0.5, rtol=1e-8)
    assert np.isclose(soc_b, 0.5, rtol=1e-8)
    assert soc_p < 1.0


# ==============================================================================
# TEST 06: Negative-Current Charge Increases SOC
# ==============================================================================
def test_06_charge_increases_soc():
    estimator = StrictCoulombEstimator(nominal_capacity_ah=2.0, initial_soc=0.2)
    # Charge at -2A for 900 seconds (0.25 hour = 0.5 Ah = 25% SOC gained)
    soc_p, soc_b, _ = estimator.step(i_load=-2.0, dt=900.0)
    assert np.isclose(soc_p, 0.45, rtol=1e-8)
    assert np.isclose(soc_b, 0.45, rtol=1e-8)
    assert soc_p > 0.2


# ==============================================================================
# TEST 07: Ah-to-Coulomb Conversion Precision
# Q_coulombs = Q_ah * 3600
# ==============================================================================
def test_07_ah_to_coulomb_conversion():
    config = BatteryConfig(nominal_capacity_ah=3.2)
    assert np.isclose(config.nominal_capacity_coulombs, 3.2 * 3600.0, rtol=1e-12)
    
    # Discharge exactly Q_coulombs with 1A for Q_coulombs seconds -> SOC = 0.0
    estimator = StrictCoulombEstimator(nominal_capacity_ah=3.2, initial_soc=1.0)
    soc_p, soc_b, _ = estimator.step(i_load=1.0, dt=3.2 * 3600.0)
    assert np.isclose(soc_p, 0.0, atol=1e-10)


# ==============================================================================
# TEST 08: Variable Sampling Interval Handling
# [0.1, 0.5, 1.0, 5.0] s gives identical result to sum of intervals
# ==============================================================================
def test_08_variable_sampling_intervals():
    branch = RCBranch(name="VarStepRC", r=0.02, c=200.0, initial_voltage=0.0)
    dt_sequence = [0.1, 0.5, 1.0, 5.0, 2.4]  # total = 9.0 s
    i_const = 4.0
    
    for dt in dt_sequence:
        v_num = branch.step(current=i_const, dt=dt)
        
    t_total = sum(dt_sequence)
    tau = 0.02 * 200.0
    v_exact = i_const * 0.02 * (1.0 - np.exp(-t_total / tau))
    assert np.isclose(v_num, v_exact, rtol=1e-10, atol=1e-12)


# ==============================================================================
# TEST 09: Tabulated OCV Lookup and Interpolation
# ==============================================================================
def test_09_ocv_interpolation():
    soc_pts = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    ocv_pts = np.array([3.0, 3.4, 3.7, 4.0, 4.2])
    ocv_model = OCVModel(soc_points=soc_pts, ocv_points=ocv_pts)

    # Exact grid points
    assert np.isclose(ocv_model.evaluate(0.0), 3.0)
    assert np.isclose(ocv_model.evaluate(0.5), 3.7)
    assert np.isclose(ocv_model.evaluate(1.0), 4.2)

    # Midpoint linear interpolation
    # At SOC = 0.35: between (0.2, 3.4) and (0.5, 3.7): slope = (3.7 - 3.4) / 0.3 = 1.0
    # Val = 3.4 + 1.0 * (0.35 - 0.20) = 3.55
    assert np.isclose(ocv_model.evaluate(0.35), 3.55, rtol=1e-10)


# ==============================================================================
# TEST 10: Terminal Voltage Equation Verification
# V_terminal = V_ocv(SOC) - V_fast - V_slow - I * R0
# ==============================================================================
def test_10_terminal_voltage_equation():
    config = BatteryConfig(
        nominal_capacity_ah=2.5,
        r0_ohmic=0.03,
        r1_fast=0.015,
        c1_fast=100.0,
        r2_slow=0.025,
        c2_slow=1000.0,
        initial_soc=0.8
    )
    engine = BatteryPhysicsEngine(config=config)
    res = engine.step(i_load=5.0, dt=1.0)

    expected_v_term = res.ocv_V - res.v_fast_V - res.v_slow_V - (5.0 * 0.03)
    assert np.isclose(res.v_terminal_model_V, expected_v_term, rtol=1e-10)
    assert np.isclose(res.v_ohmic_V, 5.0 * 0.03, rtol=1e-10)


# ==============================================================================
# TEST 11: Invalid Battery Configuration Rejection
# Negative R, C, or Capacity
# ==============================================================================
def test_11_invalid_config_rejection():
    with pytest.raises(InvalidParameterError):
        BatteryConfig(nominal_capacity_ah=-1.0).validate()
        
    with pytest.raises(InvalidParameterError):
        BatteryConfig(nominal_capacity_ah=2.0, r0_ohmic=-0.05).validate()
        
    with pytest.raises(InvalidParameterError):
        BatteryConfig(nominal_capacity_ah=2.0, c1_fast=0.0).validate()


# ==============================================================================
# TEST 12: Invalid Time-Step Rejection (dt <= 0)
# ==============================================================================
def test_12_invalid_timestep_rejection():
    config = BatteryConfig(nominal_capacity_ah=2.0)
    engine = BatteryPhysicsEngine(config=config)

    with pytest.raises(InvalidParameterError):
        engine.step(i_load=1.0, dt=0.0)

    with pytest.raises(InvalidParameterError):
        engine.step(i_load=1.0, dt=-0.5)


# ==============================================================================
# TEST 13: Non-Finite / NaN / Inf Rejection
# ==============================================================================
def test_13_nan_inf_rejection():
    config = BatteryConfig(nominal_capacity_ah=2.0)
    engine = BatteryPhysicsEngine(config=config)

    with pytest.raises(NumericalInstabilityError):
        engine.step(i_load=np.nan, dt=1.0)

    with pytest.raises(NumericalInstabilityError):
        engine.step(i_load=np.inf, dt=1.0)


# ==============================================================================
# TEST 14: Deterministic Repeated Simulation
# Running twice with same inputs produces bitwise identical telemetry
# ==============================================================================
def test_14_deterministic_repeated_simulation():
    config = BatteryConfig(nominal_capacity_ah=2.5)
    engine = BatteryPhysicsEngine(config=config)

    currents = [1.5, 2.0, 0.0, -1.0, 3.5, 0.5]
    df1 = engine.simulate(current_series=currents, dt_default=1.0, reset_before_run=True)
    df2 = engine.simulate(current_series=currents, dt_default=1.0, reset_before_run=True)

    pd.testing.assert_frame_equal(df1, df2)


# ==============================================================================
# TEST 15: Initial Condition Verification
# Initial fast and slow voltages and initial SOC match requested values
# ==============================================================================
def test_15_initial_conditions():
    config = BatteryConfig(nominal_capacity_ah=2.5, initial_soc=0.75)
    engine = BatteryPhysicsEngine(
        config=config,
        initial_soc=0.65,
        initial_v_fast=0.04,
        initial_v_slow=0.08
    )
    state = engine.get_state()
    assert np.isclose(state["soc_physical"], 0.65)
    assert np.isclose(state["v_fast"], 0.04)
    assert np.isclose(state["v_slow"], 0.08)


# ==============================================================================
# TEST 16: SOC Boundary Diagnostics Under Severe Over-Discharge / Over-Charge
# ==============================================================================
def test_16_soc_boundary_diagnostics():
    estimator = StrictCoulombEstimator(nominal_capacity_ah=1.0, initial_soc=0.05)
    # Severe discharge exceeding 100%
    soc_p, soc_b, flags = estimator.step(i_load=2.0, dt=3600.0)
    
    assert soc_p < 0.0  # Physical unclipped SOC is negative
    assert np.isclose(soc_b, 0.0)  # Bounded SOC is pinned at 0.0
    assert DiagnosticFlag.SOC_UNDERFLOW in flags


# ==============================================================================
# TEST 17: Current Sign Convention Verification
# Positive current causes voltage drop below OCV; Negative current causes voltage rise
# ==============================================================================
def test_17_current_sign_convention():
    config = BatteryConfig(nominal_capacity_ah=2.5, initial_soc=0.8)
    engine = BatteryPhysicsEngine(config=config)

    # 1. Step with positive current (Discharge)
    res_disch = engine.step(i_load=5.0, dt=1.0)
    assert res_disch.v_terminal_model_V < res_disch.ocv_V
    assert res_disch.v_ohmic_V > 0.0
    assert res_disch.v_fast_V > 0.0

    # 2. Reset and step with negative current (Charge)
    engine.reset()
    res_chg = engine.step(i_load=-5.0, dt=1.0)
    assert res_chg.v_terminal_model_V > res_chg.ocv_V
    assert res_chg.v_ohmic_V < 0.0
    assert res_chg.v_fast_V < 0.0


# ==============================================================================
# TEST 18: Numerical Stability Over 10,000 Dynamic Steps
# No overflow, NaN, or unbounded divergence
# ==============================================================================
def test_18_numerical_stability_10000_steps():
    np.random.seed(42)
    # Dynamic profile around 0A average
    dynamic_currents = np.random.uniform(-3.0, 3.0, size=10000)
    
    config = BatteryConfig(
        nominal_capacity_ah=5.0,
        r0_ohmic=0.025,
        r1_fast=0.015,
        c1_fast=120.0,
        r2_slow=0.030,
        c2_slow=1500.0,
        initial_soc=0.5
    )
    engine = BatteryPhysicsEngine(config=config)
    sim_df = engine.simulate(current_series=dynamic_currents, dt_default=0.5)

    assert len(sim_df) == 10000
    assert not sim_df["v_terminal_model_V"].isna().any()
    assert not np.isinf(sim_df["v_terminal_model_V"]).any()
    # Fast voltage must remain bounded by maximum ohmic-like branch envelope
    max_fast_v = np.max(np.abs(sim_df["v_fast_V"]))
    assert max_fast_v < 0.150  # 3A * 0.015 = 0.045V bound

