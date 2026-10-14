"""
Unit tests for battery dataset validation and physical integrity.
"""

from pathlib import Path
import pytest
import numpy as np
from src.data_loader import BatteryDataValidator

def test_lab_npy_data_validity():
    sample_file = Path("references/BattNN/data/LabData/B1-cycle1-len189.npy")
    assert sample_file.exists(), "Sample LabData file not found!"

    curr, volt = BatteryDataValidator.load_lab_npy(str(sample_file))
    assert len(curr) == 189
    assert len(volt) == 189
    assert curr.min() >= 1.9
    assert curr.max() <= 8.5
    assert volt.min() >= 2.9
    assert volt.max() <= 4.25

def test_nasa_mat_data_validity():
    nasa_file = Path("references/BattNN/data/NASA11/Dis_RW3.mat")
    assert nasa_file.exists(), "NASA dataset file not found!"

    cycles = BatteryDataValidator.load_nasa_mat(str(nasa_file))
    assert len(cycles) == 100
    for idx, (curr, volt) in enumerate(cycles[:10]):
        assert len(curr) > 0
        assert volt.min() >= 3.0
        assert volt.max() <= 4.25

def test_physical_bounds_violation_triggers_error():
    # Synthetic negative voltage (impossible)
    bad_volt = np.array([1.2, 0.5, -0.1])
    curr = np.array([2.0, 2.0, 2.0])
    with pytest.raises(AssertionError):
        BatteryDataValidator.validate_array(curr, bad_volt, name="BadTest")
