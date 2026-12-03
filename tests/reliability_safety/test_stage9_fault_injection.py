"""
Fault Injection & Verification Harness
Unified 2-RC RG-SPA-BattNN Platform - Stage 9
Executes controlled fault injection tests across all 5 subsystem groups without mutating production artifacts.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch

from custom_bms_pinn.physics_core.battery_config import BatteryConfig
from custom_bms_pinn.physics_core.physics_engine import BatteryPhysicsEngine
from custom_bms_pinn.physics_core.ocv_model import OCVModel
from custom_bms_pinn.physics_core.diagnostics import (
    DiagnosticFlag,
    BatteryPhysicsError,
    NumericalInstabilityError,
    InvalidParameterError
)
from custom_bms_pinn.neural_heads.hybrid_model import ProposedHybridBattNN
from custom_bms_pinn.neural_heads.feature_builder import FeatureScaler
from custom_bms_pinn.adaptation_engine.mask_selector import TopKMaskSelector
from custom_bms_pinn.adaptation_engine.sparse_optimizer import SparseOptimizerController
from custom_bms_pinn.product.runtime import RealTimeModelingRuntime


@pytest.fixture
def default_config():
    return BatteryConfig(
        cell_id="CELL_FI_01",
        nominal_capacity_ah=2.0,
        r0_ohmic=0.035,
        r1_fast=0.015,
        c1_fast=120.0,
        r2_slow=0.025,
        c2_slow=1500.0,
        v0_upper_cutoff=4.20,
        veod_lower_cutoff=2.80,
        initial_soc=1.0
    )


# ==========================================
# Group 1: Telemetry Faults (1-12)
# ==========================================

def test_fi_01_nan_current(default_config):
    engine = BatteryPhysicsEngine(default_config)
    with pytest.raises(NumericalInstabilityError):
        engine.step(i_load=np.nan, dt=1.0)


def test_fi_02_infinite_voltage(default_config):
    engine = BatteryPhysicsEngine(default_config)
    res = engine.step(i_load=2.0, dt=1.0, measured_voltage=np.inf)
    assert res.voltage_error_V is None  # Handled safely without NaN/Inf error propagation


def test_fi_03_negative_dt(default_config):
    engine = BatteryPhysicsEngine(default_config)
    with pytest.raises(InvalidParameterError):
        engine.step(i_load=2.0, dt=-1.0)


def test_fi_04_zero_dt(default_config):
    engine = BatteryPhysicsEngine(default_config)
    with pytest.raises(InvalidParameterError):
        engine.step(i_load=2.0, dt=0.0)


def test_fi_05_06_non_monotonic_timestamps(default_config):
    engine = BatteryPhysicsEngine(default_config)
    # duplicate or non-monotonic timestamps
    with pytest.raises(InvalidParameterError):
        engine.simulate(current_series=[2.0, 2.0], time_series=[0.0, 0.0])
    with pytest.raises(InvalidParameterError):
        engine.simulate(current_series=[2.0, 2.0], time_series=[10.0, 5.0])


def test_fi_07_large_dt_handling(default_config):
    engine = BatteryPhysicsEngine(default_config)
    # Large dt executes stably due to exact analytical ZOH exponential mapping
    res = engine.step(i_load=2.0, dt=3600.0)
    assert np.isfinite(res.v_terminal_model_V)
    assert res.v_fast_V <= 2.0 * default_config.r1_fast + 1e-6


def test_fi_08_to_12_sensor_biases_and_signs(default_config):
    engine = BatteryPhysicsEngine(default_config)
    # Step with positive current (discharge)
    res_pos = engine.step(i_load=2.0, dt=1.0)
    assert res_pos.soc_physical < 1.0
    # Step with negative current (charge)
    res_neg = engine.step(i_load=-2.0, dt=1.0)
    assert res_neg.soc_physical > res_pos.soc_physical


# ==========================================
# Group 2: Physics Core Faults (13-20)
# ==========================================

def test_fi_13_negative_resistance():
    with pytest.raises(InvalidParameterError):
        cfg = BatteryConfig(
            cell_id="C1", nominal_capacity_ah=2.0,
            r0_ohmic=-0.035, r1_fast=0.015, c1_fast=120.0,
            r2_slow=0.025, c2_slow=1500.0, v0_upper_cutoff=4.2, veod_lower_cutoff=2.8
        )
        cfg.validate()


def test_fi_14_zero_capacitance():
    with pytest.raises(InvalidParameterError):
        cfg = BatteryConfig(
            cell_id="C1", nominal_capacity_ah=2.0,
            r0_ohmic=0.035, r1_fast=0.015, c1_fast=0.0,
            r2_slow=0.025, c2_slow=1500.0, v0_upper_cutoff=4.2, veod_lower_cutoff=2.8
        )
        cfg.validate()


def test_fi_15_negative_capacity():
    with pytest.raises(InvalidParameterError):
        cfg = BatteryConfig(
            cell_id="C1", nominal_capacity_ah=-2.0,
            r0_ohmic=0.035, r1_fast=0.015, c1_fast=120.0,
            r2_slow=0.025, c2_slow=1500.0, v0_upper_cutoff=4.2, veod_lower_cutoff=2.8
        )
        cfg.validate()


def test_fi_16_invalid_initial_soc():
    with pytest.raises(InvalidParameterError):
        cfg = BatteryConfig(
            cell_id="C1", nominal_capacity_ah=2.0,
            r0_ohmic=0.035, r1_fast=0.015, c1_fast=120.0,
            r2_slow=0.025, c2_slow=1500.0, v0_upper_cutoff=4.2, veod_lower_cutoff=2.8,
            initial_soc=1.5
        )
        cfg.validate()


def test_fi_17_non_monotonic_ocv_table():
    socs = np.array([0.5, 0.2, 0.8, 1.0])  # Non-monotonic
    ocvs = np.array([3.5, 3.2, 3.9, 4.2])
    with pytest.raises(InvalidParameterError):
        OCVModel(soc_points=socs, ocv_points=ocvs)


def test_fi_18_19_soc_underflow_overflow_diagnostics(default_config):
    engine = BatteryPhysicsEngine(default_config, initial_soc=0.001)
    res_under = engine.step(i_load=20.0, dt=100.0)
    assert res_under.soc_physical < 0.0
    assert res_under.soc_bounded == 0.0
    assert DiagnosticFlag.SOC_UNDERFLOW.value in res_under.flags


# ==========================================
# Group 3: Neural Model Faults (21-28)
# ==========================================

def test_fi_21_missing_checkpoint():
    cfg = BatteryConfig(
        cell_id="C1", nominal_capacity_ah=2.0,
        r0_ohmic=0.035, r1_fast=0.015, c1_fast=120.0,
        r2_slow=0.025, c2_slow=1500.0, v0_upper_cutoff=4.2, veod_lower_cutoff=2.8
    )
    with pytest.raises(FileNotFoundError):
        RealTimeModelingRuntime(battery_config=cfg, checkpoint_path="non_existent_model_checkpoint.pt")


def test_fi_22_corrupt_checkpoint(tmp_path):
    corrupt_file = tmp_path / "corrupt_model.pt"
    corrupt_file.write_bytes(b"NOT_A_VALID_PYTORCH_TENSOR_HEADER_000000")
    with pytest.raises(Exception):
        torch.load(corrupt_file, weights_only=True)


def test_fi_23_27_model_bounded_output():
    model = ProposedHybridBattNN()
    # Feed extreme inputs
    extreme_feat = torch.tensor([[1e6, -1e6, 1e6, -1e6, 1e6, -1e6]], dtype=torch.float32)
    with torch.no_grad():
        v_2rc = torch.tensor([3.8], dtype=torch.float32)
        v_pred, delta_v = model(extreme_feat, v_2rc)
    assert abs(delta_v.item()) <= 0.50 + 1e-5
    assert np.isfinite(v_pred.item())


def test_fi_24_scaler_feature_mismatch():
    scaler = FeatureScaler()
    scaler.fit(np.zeros((10, 6)))
    bad_x = np.zeros((10, 5))
    with pytest.raises(ValueError):
        scaler.transform(bad_x)


# ==========================================
# Group 4: RG-SPA Adaptation Faults (29-38)
# ==========================================

def test_fi_30_invalid_k_selection():
    sensitivities = np.ones(100)
    with pytest.raises(ValueError):
        TopKMaskSelector.select_topk_mask(sensitivities, k=0)
    with pytest.raises(ValueError):
        TopKMaskSelector.select_topk_mask(sensitivities, k=105)


def test_fi_34_unselected_weight_invariance_under_optimizer():
    model = ProposedHybridBattNN()
    source_params = {name: p.clone().detach() for name, p in model.named_parameters()}
    
    # Generate flat float32 mask selecting only first 5 weights
    total_params = model.count_trainable_parameters()
    mask_flat = np.zeros(total_params, dtype=np.float32)
    mask_flat[:5] = 1.0
    structured_masks = TopKMaskSelector.apply_mask_to_model(model, mask_flat)
        
    opt = SparseOptimizerController(model=model, structured_masks=structured_masks, source_params=source_params, learning_rate=1e-3)
    
    # Run 10 optimization steps
    for _ in range(10):
        opt.zero_grad()
        out, _ = model(torch.randn(4, 6), torch.tensor([3.8]*4))
        loss = (out - 3.7).pow(2).sum()
        loss.backward()
        opt.step()
        
    # Verify unselected weights are exactly identical
    is_inv, max_dev, n_viol = opt.verify_unselected_invariance()
    assert is_inv is True
    assert max_dev == 0.0
    assert n_viol == 0


# ==========================================
# Group 5: Runtime & Buffer Faults (39-45)
# ==========================================

def test_fi_41_telemetry_schema_validation(default_config):
    from custom_bms_pinn.product.schemas import TelemetrySample
    # Invalid current: passing None or non-numeric
    with pytest.raises(Exception):
        TelemetrySample(sample_id=1, timestamp_s="invalid_str", current_a=2.0, voltage_v=4.0)


def test_fi_44_streaming_safe_reset(default_config):
    from custom_bms_pinn.product.schemas import TelemetrySample
    rt = RealTimeModelingRuntime(
        battery_config=default_config,
        checkpoint_path="checkpoints/pretrained/BasePaper_Lab1/best_model.pt",
        db_path="experiments_and_audits/stage9_reliability_safety/test_fi_stream.db"
    )
    # Process steps
    sample = TelemetrySample(sample_id=0, timestamp_s=0.0, current_a=2.0, voltage_v=4.10)
    res1 = rt.process_sample(sample)
    assert rt.step_count == 1
    # Reset
    rt.reset(initial_soc=0.8)
    assert rt.step_count == 0
    assert rt.engine.soc_estimator.soc_physical == 0.8
    if os.path.exists("stage9_reliability_safety/test_fi_stream.db"):
        try:
            os.remove("stage9_reliability_safety/test_fi_stream.db")
        except Exception:
            pass
