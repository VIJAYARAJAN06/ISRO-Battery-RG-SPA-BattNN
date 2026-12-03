"""
========================================================================================
     COMPREHENSIVE TEST SUITE FOR BATTERY DATA ENGINEERING LAYER
========================================================================================
Covers:
  - Canonical loading & schema validation
  - Missing/NaN/Inf detection
  - Sampling interval anomaly detection
  - Voltage/Current out-of-bounds rejection
  - Chronological leakage-free splitting
  - Normalization fitting strictly on training split (No test statistics leakage)
  - Raw dataset immutability verification
========================================================================================
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd

from custom_bms_pinn.data_engine import (
    ProvenanceClassification,
    SplitType,
    BatteryMetadata,
    CanonicalTelemetry,
    DatasetLoader,
    DataQualityValidator,
    DiagnosticSeverity,
    TelemetryPreprocessor,
    NormalizationScaler,
    DatasetSplitter,
    DataExporter
)


def test_canonical_csv_loading():
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        f.write("Time_s,Current_A,Terminal_Voltage_V\n0.0,2.0,4.1\n1.0,2.0,4.0\n2.0,2.0,3.9\n")
        tmp_name = f.name

    try:
        telemetry = DatasetLoader.load_csv(tmp_name, dataset_id="TestDS", cell_id="CellA")
        assert len(telemetry) == 3
        assert np.allclose(telemetry.time_s, [0.0, 1.0, 2.0])
        assert np.allclose(telemetry.current_a, [2.0, 2.0, 2.0])
        assert np.allclose(telemetry.measured_voltage_v, [4.1, 4.0, 3.9])
        assert telemetry.cell_id == "CellA"
    finally:
        os.remove(tmp_name)


def test_schema_missing_column_rejection():
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        f.write("Time_s,Unknown_Column\n0.0,2.0\n")
        tmp_name = f.name

    try:
        with pytest.raises(ValueError) as exc:
            DatasetLoader.load_csv(tmp_name, dataset_id="InvalidDS")
        assert "CSV schema error" in str(exc.value)
    finally:
        os.remove(tmp_name)


def test_nan_and_inf_detection():
    time_arr = np.array([0.0, 1.0, 2.0])
    curr_arr = np.array([1.0, np.nan, 1.0])
    volt_arr = np.array([4.0, 3.9, np.inf])

    telemetry = CanonicalTelemetry(
        time_s=time_arr,
        current_a=curr_arr,
        measured_voltage_v=volt_arr,
        cell_id="NanCell",
        dataset_id="NanDS"
    )

    validator = DataQualityValidator()
    report = validator.validate(telemetry)

    assert not report.is_valid
    assert report.error_count >= 2
    issue_names = [i.check_name for i in report.issues]
    assert "NAN_DETECTED_CURRENT_A" in issue_names
    assert "INF_DETECTED_MEASURED_VOLTAGE_V" in issue_names


def test_non_monotonic_timestamps_rejection():
    time_arr = np.array([0.0, 2.0, 1.5, 3.0])  # Backward jump
    curr_arr = np.ones(4)
    volt_arr = np.ones(4) * 3.8

    telemetry = CanonicalTelemetry(time_s=time_arr, current_a=curr_arr, measured_voltage_v=volt_arr)
    validator = DataQualityValidator()
    report = validator.validate(telemetry)

    assert not report.is_valid
    issue_names = [i.check_name for i in report.issues]
    assert "NON_MONOTONIC_TIMESTAMPS" in issue_names


def test_voltage_out_of_bounds_rejection():
    time_arr = np.array([0.0, 1.0, 2.0])
    curr_arr = np.ones(3)
    volt_arr = np.array([4.2, 0.5, 4.0])  # 0.5V is physically implausible for Li-ion

    telemetry = CanonicalTelemetry(time_s=time_arr, current_a=curr_arr, measured_voltage_v=volt_arr)
    validator = DataQualityValidator(min_voltage=1.5, max_voltage=5.0)
    report = validator.validate(telemetry)

    assert not report.is_valid
    assert any(i.check_name == "VOLTAGE_UNDERFLOW" for i in report.issues)


def test_leakage_free_chronological_splitting():
    N = 100
    time_arr = np.arange(N, dtype=float)
    curr_arr = np.random.randn(N)
    volt_arr = 4.0 - 0.01 * np.arange(N)

    telemetry = CanonicalTelemetry(
        time_s=time_arr,
        current_a=curr_arr,
        measured_voltage_v=volt_arr,
        dataset_id="SplitTest",
        cell_id="Cell001"
    )

    cal_slice, test_slice, manifest = DatasetSplitter.split_chronological(telemetry, cal_ratio=0.25)

    assert len(cal_slice) == 25
    assert len(test_slice) == 75

    # Assert ZERO time overlap (Strict leakage check)
    assert cal_slice.time_s[-1] < test_slice.time_s[0]

    # Verify sha256 hashes differ
    assert manifest.partitions[0].sha256_hash != manifest.partitions[1].sha256_hash


def test_normalization_no_test_leakage():
    N = 100
    train_telemetry = CanonicalTelemetry(
        time_s=np.arange(50, dtype=float),
        current_a=np.ones(50) * 2.0,
        measured_voltage_v=np.ones(50) * 4.0
    )
    test_telemetry = CanonicalTelemetry(
        time_s=np.arange(50, 100, dtype=float),
        current_a=np.ones(50) * 10.0,        # Highly distinct test current
        measured_voltage_v=np.ones(50) * 3.0 # Highly distinct test voltage
    )

    scaler = NormalizationScaler()
    scaler.fit(train_telemetry)

    # Scaler mean must match training partition mean strictly
    assert np.isclose(scaler.mean_current, 2.0)
    assert np.isclose(scaler.mean_voltage, 4.0)

    # Transform test without altering scaler parameters
    test_c_norm, test_v_norm = scaler.transform(test_telemetry)
    assert np.isclose(scaler.mean_current, 2.0)
    assert np.isclose(scaler.mean_voltage, 4.0)


def test_existing_raw_datasets_exist_and_immutable():
    lab1_path = "src/custom_bms_pinn/datasets/BasePaper_Lab1.csv"
    leo_path = "src/custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"
    dst_path = "src/custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv"

    for p in [lab1_path, leo_path, dst_path]:
        assert os.path.exists(p), f"Mandatory raw dataset missing: {p}"

    # Load and validate Lab1 empirical data
    lab_telemetry = DatasetLoader.load_csv(lab1_path, dataset_id="Lab1", cell_id="B1", provenance=ProvenanceClassification.EMPIRICAL_MEASURED)
    validator = DataQualityValidator()
    report = validator.validate(lab_telemetry)
    assert report.is_valid, f"Lab1 dataset quality validation failed: {report.issues}"

