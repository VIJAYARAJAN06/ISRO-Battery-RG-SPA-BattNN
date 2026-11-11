"""
Automated Unit and Integration Tests for Stage 7 Product Platform
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

import os
from pathlib import Path
import pytest
import numpy as np
import torch
from fastapi.testclient import TestClient

from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.product.schemas import (
    TelemetrySample,
    InferenceResult,
    RuntimeStatus,
    AdaptationMode,
    CalibrationConfig
)
from custom_bms_pinn.product.runtime import RealTimeModelingRuntime
from custom_bms_pinn.product.ingestion import CSVReplaySource, SyntheticTelemetryGenerator
from custom_bms_pinn.product.api import app

CKPT_PATH = "stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt"
CSV_PATH = "custom_bms_pinn/datasets/BasePaper_Lab1.csv"
TEST_DB = "stage7_product/test_telemetry.db"


@pytest.fixture
def runtime_instance():
    if os.path.exists(TEST_DB):
        try:
            os.remove(TEST_DB)
        except Exception:
            pass
    cfg = BatteryConfig.from_ah("CELL_TEST_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20)
    rt = RealTimeModelingRuntime(battery_config=cfg, checkpoint_path=CKPT_PATH, db_path=TEST_DB)
    return rt


def test_01_streaming_physics_initialization(runtime_instance):
    rt = runtime_instance
    assert rt.status == RuntimeStatus.READY
    assert rt.step_count == 0
    state = rt.engine.get_state()
    assert state["soc_physical"] == 1.0
    assert state["v_fast"] == 0.0
    assert state["v_slow"] == 0.0


def test_02_step_vs_batch_simulation_equivalence():
    """Verify that stateful step-by-step streaming matches batch simulation within numerical float precision."""
    cfg = BatteryConfig.from_ah("CELL_EQUIV_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20)
    curr = np.array([2.0, 2.0, 0.0, -1.0, 1.5, 3.0, 0.0])
    time_s = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    # Batch simulation
    engine_batch = BatteryPhysicsEngine(config=cfg)
    sim_batch = engine_batch.simulate(current_series=curr, time_series=time_s)
    v_batch = sim_batch["v_terminal_model_V"].to_numpy()

    # Streaming step-by-step
    engine_stream = BatteryPhysicsEngine(config=cfg)
    v_stream = []
    for i in range(len(time_s)):
        step_res = engine_stream.step(i_load=curr[i], dt=1.0)
        v_stream.append(step_res.v_terminal_model_V)

    assert np.allclose(v_batch, v_stream, atol=1e-5)


def test_03_causal_features_and_inference(runtime_instance):
    rt = runtime_instance
    s = TelemetrySample(timestamp_s=1.0, current_a=2.0, voltage_v=3.85, sample_id=1, dataset_id="TEST")
    res = rt.process_sample(s)

    assert res.sample_id == 1
    assert 2.5 <= res.v_predicted_v <= 4.35
    assert abs(res.neural_delta_v) <= 0.50
    assert res.voltage_error_mv is not None
    assert res.inference_duration_us > 0.0


def test_04_csv_replay_sequential_integrity():
    replay = CSVReplaySource(csv_path=CSV_PATH, dataset_id="BasePaper_Lab1")
    total_samples = len(replay.telemetry.time_s)
    assert total_samples > 0

    count = 0
    last_t = -1.0
    while replay.has_next():
        sample = replay.next_sample()
        if sample is None:
            break
        assert sample.sample_id == count
        assert sample.timestamp_s > last_t
        last_t = sample.timestamp_s
        count += 1
    assert count == total_samples


def test_05_synthetic_telemetry_generator():
    gen = SyntheticTelemetryGenerator(duration_s=50.0, dt_s=1.0)
    samples = []
    while gen.has_next():
        s = gen.next_sample()
        if s is not None:
            samples.append(s)
    assert len(samples) == 50
    assert samples[0].dataset_id == "SYNTHETIC_GENERATED"


def test_06_runtime_pause_resume_reset(runtime_instance):
    rt = runtime_instance
    s = TelemetrySample(timestamp_s=1.0, current_a=2.0, voltage_v=3.85, sample_id=1)

    rt.status = RuntimeStatus.PAUSED
    with pytest.raises(RuntimeError):
        rt.process_sample(s)

    rt.status = RuntimeStatus.RUNNING
    res = rt.process_sample(s)
    assert res.sample_id == 1

    rt.reset(initial_soc=0.90)
    assert rt.step_count == 0
    assert rt.engine.get_state()["soc_physical"] == 0.90


def test_07_controlled_rgspa_online_adaptation(runtime_instance):
    rt = runtime_instance
    rt.start_calibration_collection(CalibrationConfig(k_selected=25, max_calibration_samples=10))
    assert rt.adaptation_mode == AdaptationMode.COLLECTION

    for i in range(10):
        s = TelemetrySample(timestamp_s=float(i + 1), current_a=2.0, voltage_v=3.80 - float(i)*0.01, sample_id=i+1)
        rt.process_sample(s)

    assert len(rt.calibration_buffer) == 10
    adapt_res = rt.run_candidate_adaptation()
    assert os.path.exists(rt.candidate_checkpoint_path)
    assert rt.candidate_model is not None


def test_08_candidate_validation_and_promotion(runtime_instance):
    rt = runtime_instance
    rt.start_calibration_collection(CalibrationConfig(k_selected=25, max_calibration_samples=5))
    for i in range(5):
        s = TelemetrySample(timestamp_s=float(i + 1), current_a=1.5, voltage_v=3.90 - float(i)*0.01, sample_id=i+1)
        rt.process_sample(s)

    rt.run_candidate_adaptation()
    val_samples = [
        TelemetrySample(timestamp_s=float(i + 10), current_a=1.5, voltage_v=3.85, sample_id=i+10)
        for i in range(5)
    ]
    val_metrics = rt.validate_candidate(val_samples)
    assert "candidate_mae_mv" in val_metrics

    promoted = rt.promote_candidate(max_permitted_mae_mv=250.0)
    assert promoted is True
    assert rt.adaptation_mode == AdaptationMode.PROMOTED


def test_09_checkpoint_rollback(runtime_instance):
    rt = runtime_instance
    orig_hash = rt.active_checkpoint_hash
    rt.rollback_to_checkpoint(CKPT_PATH)
    assert rt.active_checkpoint_hash == orig_hash


def test_10_fastapi_endpoints():
    """
    Test FastAPI endpoints directly via Python function calls
    (avoiding socket binding and anyio/httpx async event loop deadlocks in sandboxed environment).
    """
    from custom_bms_pinn.product.api import (
        get_health,
        get_status,
        submit_sample,
        get_latest_telemetry,
        get_dashboard
    )
    
    r_health = get_health()
    assert r_health["status"] == "UP"
    assert r_health["product"] == "RG-SPA-BattNN-Platform"

    r_status = get_status()
    assert "status" in r_status
    assert "session_id" in r_status

    sample = TelemetrySample(
        timestamp_s=1.0,
        current_a=2.0,
        voltage_v=3.85,
        sample_id=1,
        dataset_id="TEST_API",
        cell_id="CELL_01"
    )
    r_step = submit_sample(sample)
    assert r_step.sample_id == 1
    assert 2.5 <= r_step.v_predicted_v <= 4.35
    assert abs(r_step.neural_delta_v) <= 0.50

    latest = get_latest_telemetry(limit=5)
    assert isinstance(latest, list)
    assert len(latest) > 0

    r_dash = get_dashboard()
    assert r_dash.status_code == 200
    assert "RG-SPA BattNN Real-Time Battery Modeling Platform" in r_dash.body.decode()

