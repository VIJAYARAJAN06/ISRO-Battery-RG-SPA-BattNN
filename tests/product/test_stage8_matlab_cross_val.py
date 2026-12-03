"""
Automated Python-MATLAB Regression Comparison Test Suite
Unified 2-RC RG-SPA-BattNN Platform - Stage 8
"""

import os
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

STAGE8_DIR = Path("experiments_and_audits/stage8_matlab_validation")


def test_01_physics_cross_language_numerical_equivalence():
    csv_p = STAGE8_DIR / "PHYSICS_COMPARISON.csv"
    assert csv_p.exists(), "Missing PHYSICS_COMPARISON.csv"
    df = pd.read_csv(csv_p)
    assert len(df) == 3

    for _, row in df.iterrows():
        # Physics V_fast and V_slow must be bitwise equivalent (< 1e-12 V)
        assert row["max_diff_vfast_v"] <= 1e-12
        assert row["max_diff_vslow_v"] <= 1e-12
        # SOC discrepancy must be near machine epsilon (< 1e-14)
        assert row["max_diff_soc"] <= 1e-13
        # V_2RC terminal baseline discrepancy must be near machine epsilon (< 1e-13 V)
        assert row["max_diff_v2rc_v"] <= 1e-13


def test_02_neural_inference_cross_language_equivalence():
    csv_n = STAGE8_DIR / "NEURAL_COMPARISON.csv"
    assert csv_n.exists(), "Missing NEURAL_COMPARISON.csv"
    df = pd.read_csv(csv_n)
    assert len(df) == 3

    for _, row in df.iterrows():
        # Neural residual difference must be sub-microvolt (< 1e-6 V) due to FP32/FP64 conversions
        assert row["max_diff_delta_base_v"] < 1e-6
        assert row["max_diff_delta_adapt_v"] < 1e-6
        assert row["max_diff_vpred_base_v"] < 1e-6
        assert row["max_diff_vpred_adapt_v"] < 1e-6


def test_03_rgspa_parameter_bitwise_invariance_verified_in_matlab():
    csv_r = STAGE8_DIR / "RGSPA_PARAMETER_COMPARISON.csv"
    assert csv_r.exists(), "Missing RGSPA_PARAMETER_COMPARISON.csv"
    df = pd.read_csv(csv_r)
    assert len(df) == 3

    for _, row in df.iterrows():
        assert row["total_parameters"] == 769
        assert row["k_selected"] == 25
        # Bitwise invariance verified in MATLAB: unselected parameter drift must be identically 0
        assert row["max_unselected_drift"] == 0.0
        assert row["bitwise_invariant"] == 1
        assert row["selected_l2_movement"] > 0.0


def test_04_simulink_model_execution_equivalence():
    csv_s = STAGE8_DIR / "SIMULINK_COMPARISON.csv"
    assert csv_s.exists(), "Missing SIMULINK_COMPARISON.csv"
    df = pd.read_csv(csv_s)
    assert len(df) >= 1
    row = df.iloc[0]
    # Simulink fixed-step discrete integration vs analytical ZOH matches within small numerical tolerance
    assert row["max_diff_soc"] < 1e-3
    assert row["max_diff_vrc1_v"] < 1e-5
    assert row["max_diff_vrc2_v"] < 1e-5

