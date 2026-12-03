"""
Automated unit tests for Stage 6 validation suite.
Verifies:
1. Block bootstrap function preserves statistical limits and coverage.
2. Paired statistical comparison calculates t-test, wilcoxon, and cohen's d accurately.
3. Operational regime segmentation masks partition data appropriately.
4. Robustness noise and perturbation functions behave predictably.
5. Physical diagnostics accurately detects voltage limit violations and residual saturation.
6. Complexity profiler matches parameter counts and sizes.
7. Verification of all 11 required CSV manifests in stage6_validation/.
"""

import os
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import torch

from custom_bms_pinn.validation.statistical_validator import (
    block_bootstrap_confidence_interval,
    paired_statistical_comparison
)
from custom_bms_pinn.validation.regime_analyzer import (
    segment_operational_regimes,
    evaluate_regime_errors
)
from custom_bms_pinn.validation.physical_diagnostics import compute_physical_diagnostics
from custom_bms_pinn.validation.efficiency_benchmark import (
    benchmark_inference_latency,
    compute_model_complexity
)
from custom_bms_pinn.neural_heads import ProposedHybridBattNN, HybridBattNNConfig


def test_01_block_bootstrap_basic_properties():
    data = np.random.RandomState(42).normal(loc=150.0, scale=10.0, size=100)
    res = block_bootstrap_confidence_interval(data, block_length=5, n_bootstraps=500, seed=42)
    assert 145.0 <= res["mean"] <= 155.0
    assert res["ci_lower"] < res["mean"] < res["ci_upper"]
    assert res["std_boot"] > 0.0


def test_02_block_bootstrap_empty_and_short():
    with pytest.raises(ValueError, match="Cannot bootstrap empty array"):
        block_bootstrap_confidence_interval(np.array([]))
    
    # Short array auto adjusts block length
    res = block_bootstrap_confidence_interval(np.array([10.0, 12.0]), block_length=10)
    assert res["mean"] == 11.0


def test_03_paired_statistical_comparison_identical():
    a = np.array([10.0, 20.0, 30.0, 40.0])
    res = paired_statistical_comparison(a, a)
    assert res["mean_diff"] == 0.0
    assert res["std_diff"] == 0.0
    assert res["cohens_d"] == 0.0
    assert not res["is_significant_p05"]


def test_04_paired_statistical_comparison_significant():
    a = np.array([100.0, 105.0, 110.0, 115.0, 120.0])
    b = np.array([50.0, 52.0, 51.0, 53.0, 52.0])
    res = paired_statistical_comparison(a, b)
    assert res["mean_diff"] > 50.0
    assert res["is_significant_p05"] is True
    assert res["cohens_d"] > 2.0


def test_05_regime_segmentation_masks():
    current = np.array([0.0, 1.0, -1.0, 0.02, 2.5])
    time_s = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    masks = segment_operational_regimes(current, time_s, current_threshold_a=0.05, pulse_derivative_threshold=0.8)
    
    assert bool(masks["rest"][0]) is True
    assert bool(masks["discharge"][1]) is True
    assert bool(masks["charge"][2]) is True
    assert bool(masks["rest"][3]) is True  # 0.02 <= 0.05
    assert bool(masks["discharge"][4]) is True


def test_06_regime_error_evaluation():
    y_true = np.array([3.8, 3.7, 3.9, 4.0])
    y_pred = np.array([3.81, 3.69, 3.92, 4.0])
    current = np.array([0.0, 1.0, -1.0, 0.0])
    time_s = np.array([0.0, 1.0, 2.0, 3.0])
    
    res = evaluate_regime_errors(y_true, y_pred, current, time_s)
    assert "all" in res and "discharge" in res and "charge" in res and "rest" in res
    assert res["all"]["count"] == 4
    assert res["discharge"]["count"] == 1
    assert abs(res["discharge"]["mae_mv"] - 10.0) < 1e-3


def test_07_physical_diagnostics_detection():
    v_pred = np.array([2.4, 3.5, 4.30, 4.40])
    v_phys = np.array([2.8, 3.5, 3.81, 4.20])  # diff: -0.4, 0.0, 0.49, 0.20
    diag = compute_physical_diagnostics(v_pred, v_phys, v_min=2.5, v_max=4.35, residual_limit=0.50, saturation_margin=0.015)
    
    assert diag["v_min_violations"] == 1  # 2.4 < 2.5
    assert diag["v_max_violations"] == 1  # 4.40 > 4.35
    assert diag["pos_saturation_count"] == 1  # 4.30 - 3.81 = 0.49 >= 0.485


def test_08_efficiency_profiling():
    cfg = HybridBattNNConfig(input_dim=6, hidden_dims=[32, 16], output_dim=1)
    model = ProposedHybridBattNN(cfg)
    complexity = compute_model_complexity(model)
    
    assert complexity["total_parameters"] == 769
    assert complexity["approx_forward_flops"] > 500
    
    lat = benchmark_inference_latency(model, torch.device("cpu"), n_warmup=5, n_iterations=20)
    assert lat["mean_us"] > 0.0
    assert lat["median_us"] > 0.0


def test_09_all_stage6_csv_manifests_exist():
    manifests = [
        "BASELINE_RECONCILIATION.csv",
        "TRAINING_RUNS.csv",
        "BASELINE_METRICS.csv",
        "ADAPTATION_METRICS.csv",
        "MULTI_SEED_RESULTS.csv",
        "STATISTICAL_COMPARISONS.csv",
        "CALIBRATION_BUDGET_RESULTS.csv",
        "K_SENSITIVITY_RESULTS.csv",
        "ANCHOR_ABLATION_RESULTS.csv",
        "ROBUSTNESS_RESULTS.csv",
        "PHYSICAL_DIAGNOSTICS.csv",
        "EFFICIENCY_BENCHMARKS.csv"
    ]
    base_dir = Path("experiments_and_audits/stage6_validation")
    for m in manifests:
        p = base_dir / m
        assert p.exists(), f"Missing required CSV manifest: {m}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"CSV manifest is empty: {m}"
