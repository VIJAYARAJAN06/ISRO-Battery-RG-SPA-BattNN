"""
Tests for independent 2-RC Equivalent Circuit Model (ECM) numerical accuracy and physical bounds.
"""

import numpy as np
import pytest
from src.battery_ecm import TwoRCBatteryECM

def test_ecm_zero_current():
    """When current is zero for all steps, terminal voltage must equal OCV exactly."""
    ecm = TwoRCBatteryECM(R0=0.05, R1=0.02, C1=280.0, R2=0.008, C2=16.0)
    current = np.zeros(20)
    res = ecm.simulate(current, dt=1.0, ocv=4.2)
    
    np.testing.assert_allclose(res["terminal_voltage"], 4.2, atol=1e-12)
    np.testing.assert_allclose(res["V1"], 0.0, atol=1e-12)
    np.testing.assert_allclose(res["V2"], 0.0, atol=1e-12)

def test_ecm_step_response_physical_direction():
    """Positive discharge current must cause voltage to drop below OCV."""
    ecm = TwoRCBatteryECM(R0=0.05, R1=0.02, C1=280.0, R2=0.008, C2=16.0)
    current = np.full(10, 2.0) # 2 A discharge
    res = ecm.simulate(current, dt=1.0, ocv=4.2)
    
    # At step 0, V1=0, V2=0, instant Ohmic drop is I * R0 = 2 * 0.05 = 0.1 V => Vt[0] = 4.10 V
    assert abs(res["terminal_voltage"][0] - 4.10) < 1e-10
    # Over time, capacitors charge up, V1 and V2 increase, so Vt must drop further
    assert res["terminal_voltage"][-1] < res["terminal_voltage"][0]

def test_python_matlab_exported_trace_equivalence():
    """Verify that Python simulation matches exported MATLAB simulation trace to < 1e-6 V."""
    from pathlib import Path
    import pandas as pd
    
    mat_csv = Path("results/metrics/matlab_ecm_trace.csv")
    assert mat_csv.exists(), "MATLAB ECM trace file missing! Run validate_ecm.m first."
    
    mat_df = pd.read_csv(mat_csv)
    current = mat_df["Current_A"].values
    
    ecm = TwoRCBatteryECM(R0=0.05, R1=0.02, C1=280.0, R2=0.008, C2=16.0)
    py_res = ecm.simulate(current, dt=1.0, ocv=4.2, v1_0=0.0, v2_0=0.0)
    
    diff_vt = np.abs(py_res["terminal_voltage"] - mat_df["Vt_V"].values)
    diff_v1 = np.abs(py_res["V1"] - mat_df["V1_V"].values)
    diff_v2 = np.abs(py_res["V2"] - mat_df["V2_V"].values)
    
    assert diff_vt.max() <= 1e-6, f"Max Vt diff {diff_vt.max()} exceeds 1e-6 V threshold"
    assert diff_v1.max() <= 1e-6, f"Max V1 diff {diff_v1.max()} exceeds 1e-6 V threshold"
    assert diff_v2.max() <= 1e-6, f"Max V2 diff {diff_v2.max()} exceeds 1e-6 V threshold"
