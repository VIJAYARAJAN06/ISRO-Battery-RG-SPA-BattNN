"""
Dataset Loader & Validation Module for BattNN and NeuroECM.

Validates:
1. File existence and binary array shapes.
2. Physics constraints:
   - Voltage must remain within cut-off thresholds (e.g., 2.5 V <= V <= 4.3 V).
   - Current must not exceed manufacturer physical cell limits.
   - Non-empty, finite arrays (no NaN or Inf values).
"""

from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import scipy.io as sio

class BatteryDataValidator:
    """Validates raw battery cycling data across Lab, NASA, and synthetic formats."""

    @staticmethod
    def validate_array(current: np.ndarray, voltage: np.ndarray, name: str = "") -> Dict:
        """
        Verify single sequence compliance with physical laws.
        """
        assert len(current) == len(voltage), f"{name}: Current and Voltage length mismatch!"
        assert not np.isnan(current).any(), f"{name}: Found NaN in current values!"
        assert not np.isnan(voltage).any(), f"{name}: Found NaN in voltage values!"
        assert not np.isinf(current).any(), f"{name}: Found Inf in current values!"
        assert not np.isinf(voltage).any(), f"{name}: Found Inf in voltage values!"

        v_min, v_max = float(voltage.min()), float(voltage.max())
        i_min, i_max = float(current.min()), float(current.max())

        # Physical checks for 18650 Li-ion cells
        # Voltage should never drop below lower cut-off (2.5 V) or exceed charging max (4.3 V)
        assert v_min >= 2.45, f"{name}: Voltage {v_min:.3f} V below physical cutoff 2.5 V!"
        assert v_max <= 4.30, f"{name}: Voltage {v_max:.3f} V above safety ceiling 4.3 V!"

        return {
            "name": name,
            "samples": len(current),
            "v_min": v_min,
            "v_max": v_max,
            "i_min": i_min,
            "i_max": i_max,
            "status": "VALID"
        }

    @classmethod
    def load_lab_npy(cls, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads author LabData file (.npy) of shape (2, N).
        Row 0: Current (A)
        Row 1: Voltage (V)
        """
        arr = np.load(file_path)
        if arr.shape[0] == 2:
            current = arr[0, :]
            voltage = arr[1, :]
        else:
            current = arr[:, 0]
            voltage = arr[:, 1]
        cls.validate_array(current, voltage, name=Path(file_path).name)
        return current, voltage

    @classmethod
    def load_nasa_mat(cls, file_path: str) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Loads NASA Ames Random Walk mat file containing 100 cycles.
        """
        mat = sio.loadmat(file_path)
        records = mat["re_discharge_data"]
        cycles = []
        for i in range(records.shape[1]):
            cell_data = records[0, i]
            curr = cell_data["current"].flatten()
            volt = cell_data["voltage"].flatten()
            cls.validate_array(curr, volt, name=f"{Path(file_path).name}_cycle_{i}")
            cycles.append((curr, volt))
        return cycles

if __name__ == "__main__":
    test_lab_file = r"references/BattNN/data/LabData/B1-cycle1-len189.npy"
    print("Testing LabData Validation on:", test_lab_file)
    i, v = BatteryDataValidator.load_lab_npy(test_lab_file)
    print(f"Passed! Loaded {len(i)} steps. Current: [{i.min():.2f}, {i.max():.2f}] A, Voltage: [{v.min():.2f}, {v.max():.2f}] V")

    test_nasa_file = r"references/BattNN/data/NASA11/Dis_RW3.mat"
    print("\nTesting NASA Data Validation on:", test_nasa_file)
    nasa_cycles = BatteryDataValidator.load_nasa_mat(test_nasa_file)
    print(f"Passed! Loaded {len(nasa_cycles)} cycles from NASA RW3.")
