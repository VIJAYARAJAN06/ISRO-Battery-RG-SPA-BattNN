"""
Script to inspect and print .npy battery cycle files in human-readable tabular format.
Usage:
    python inspect_npy.py
"""

import sys
from pathlib import Path
import numpy as np

def inspect_battery_npy(file_path: str, max_rows: int = 15):
    path = Path(file_path)
    if not path.exists():
        print(f"[Error] File not found: {file_path}")
        return

    # Load binary .npy array
    data = np.load(path)
    print("=" * 65)
    print(f"BATTERY CYCLE DATA INSPECTION: {path.name}")
    print("=" * 65)
    print(f"File Path    : {path.resolve()}")
    print(f"Array Shape  : {data.shape}")
    print(f"Data Type    : {data.dtype}")

    # Determine rows/columns
    # BattNN LabData files have shape (2, N):
    # Row 0 = Current (A), Row 1 = Voltage (V)
    if data.shape[0] == 2:
        current = data[0, :]
        voltage = data[1, :]
    elif data.shape[1] == 2:
        current = data[:, 0]
        voltage = data[:, 1]
    else:
        print(f"[Warning] Unexpected shape: {data.shape}")
        return

    n_samples = len(current)
    print(f"Total Points : {n_samples} time steps")
    print(f"Current range: {current.min():.4f} A to {current.max():.4f} A")
    print(f"Voltage range: {voltage.min():.4f} V to {voltage.max():.4f} V")
    print("-" * 65)
    print(f"{'Index':<8} | {'Current I (A)':<18} | {'Voltage V (V)':<18}")
    print("-" * 65)

    limit = min(max_rows, n_samples)
    for i in range(limit):
        print(f"{i:<8} | {current[i]:<18.4f} | {voltage[i]:<18.4f}")

    if n_samples > limit:
        print(f"... ({n_samples - limit} more points hidden) ...")
        print("-" * 65)
        print("Last 3 sample points:")
        for i in range(n_samples - 3, n_samples):
            print(f"{i:<8} | {current[i]:<18.4f} | {voltage[i]:<18.4f}")
    print("=" * 65)

if __name__ == "__main__":
    target = r"references/BattNN/data/LabData/B1-cycle1-len189.npy"
    if len(sys.argv) > 1:
        target = sys.argv[1]
    inspect_battery_npy(target)
