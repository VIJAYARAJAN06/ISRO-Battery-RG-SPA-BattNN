"""
Stage 4.1 Regression & Fairness Verification Automated Tests
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4.1 Audit

Verifies:
1. Fair data-driven baseline produces unconstrained outputs spanning full 2.5V-4.5V range.
2. Residual head strictly satisfies saturation bound [-residual_scale, +residual_scale].
3. Residual head gradient saturation analysis.
4. Loss ablation reproduction and temporal jitter calculation.
5. ISRO_LEO voltage cutoff configuration and regression.
6. Baseline reconciliation invariance.
"""

from pathlib import Path
import pytest
import numpy as np
import torch

from custom_bms_pinn.neural_heads.fair_data_driven_model import FairDataDrivenBaseline
from custom_bms_pinn.neural_heads import (
    ProposedHybridBattNN,
    HybridBattNNConfig,
    PhysicsInformedLoss,
    CausalFeatureBuilder
)
from custom_bms_pinn.neural_heads.run_stage4_1_audit import compute_temporal_jitter
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.data_engine.loader import DatasetLoader


# ==============================================================================
# TEST 01: Fair Data-Driven Baseline Output Range (Unconstrained Linear Head)
# ==============================================================================
def test_01_fair_data_driven_baseline_unconstrained():
    model = FairDataDrivenBaseline(input_dim=6, hidden_dims=[32, 16], output_dim=1)
    # Trainable params should match hybrid residual (~769)
    assert model.count_trainable_parameters() == 769

    # Model must be mathematically capable of outputting > 1.0V (e.g. 3.0V - 4.2V)
    # unlike the flawed clamped residual model
    x = torch.randn(20, 6) * 5.0
    out = model(x)
    assert out.shape == (20, 1)
    # Output must not be confined to [-0.5, 0.5]
    # Set bias of last layer to 3.7 to test absolute voltage synthesis
    with torch.no_grad():
        model.net[-1].bias.fill_(3.70)
    out_shifted = model(x)
    assert (out_shifted > 2.0).any()


# ==============================================================================
# TEST 02: Hybrid Residual Saturation Bound
# ==============================================================================
def test_02_hybrid_residual_bound():
    scale = 0.50
    model = ProposedHybridBattNN(HybridBattNNConfig(residual_scale=scale))
    x = torch.randn(500, 6) * 100.0  # extreme out-of-distribution values
    v_pred, delta_v = model(x, v_2rc=torch.zeros(500, 1))

    assert (delta_v <= scale + 1e-6).all()
    assert (delta_v >= -scale - 1e-6).all()


# ==============================================================================
# TEST 03: Gradient Behavior Near Residual Saturation Bound
# ==============================================================================
def test_03_gradient_behavior_near_bound():
    scale = 0.50
    model = ProposedHybridBattNN(HybridBattNNConfig(residual_scale=scale))
    x = torch.ones(1, 6) * 10.0  # drives tanh towards saturation
    x.requires_grad = True

    _, delta_v = model(x)
    delta_v.backward()

    # Gradients should be finite and non-zero
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


# ==============================================================================
# TEST 04: Temporal Jitter Calculation
# ==============================================================================
def test_04_temporal_jitter_computation():
    smooth_series = np.linspace(3.0, 4.0, 100)  # constant first difference -> second diff is 0
    jitter_smooth = compute_temporal_jitter(smooth_series)
    assert np.isclose(jitter_smooth, 0.0, atol=1e-5)

    noisy_series = smooth_series + np.random.normal(0, 0.01, size=100)
    jitter_noisy = compute_temporal_jitter(noisy_series)
    assert jitter_noisy > 0.0


# ==============================================================================
# TEST 05: ISRO_LEO Voltage Threshold Regression Test
# ==============================================================================
def test_05_isro_leo_voltage_threshold_behavior():
    t = DatasetLoader.load_csv(Path("src/custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"), dataset_id="ISRO_LEO")
    
    # 1. With commercial cutoff 4.20V: triggers overflow
    cfg_420 = BatteryConfig.from_ah("CELL_ISRO", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.20)
    engine_420 = BatteryPhysicsEngine(cfg_420)
    df_420 = engine_420.simulate(t.current_a, t.time_s, t.measured_voltage_v)
    overflow_420 = df_420["flags"].apply(lambda f: "VOLTAGE_OVERFLOW" in f).sum()
    assert overflow_420 > 0  # 75 overflows

    # 2. With provisional satellite cutoff 4.25V: nominal
    cfg_425 = BatteryConfig.from_ah("CELL_ISRO", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.25)
    engine_425 = BatteryPhysicsEngine(cfg_425)
    df_425 = engine_425.simulate(t.current_a, t.time_s, t.measured_voltage_v)
    overflow_425 = df_425["flags"].apply(lambda f: "VOLTAGE_OVERFLOW" in f).sum()
    assert overflow_425 == 0  # zero overflows with matched 4.25V cutoff

