"""
Telemetry Ingestion & Replay Sources
Unified 2-RC RG-SPA-BattNN Platform - Stage 7
"""

import time
import os
from typing import Generator, Optional, Dict, Any, List
import numpy as np
import pandas as pd

from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.product.schemas import TelemetrySample


class CSVReplaySource:
    """
    Sequentially streams validated battery telemetry from a CSV file.
    Preserves original timestamps for physics computations while supporting
    real-time or accelerated playback pacing.
    """
    def __init__(
        self,
        csv_path: str,
        dataset_id: str = "CSV_REPLAY",
        playback_delay_s: float = 0.0
    ):
        self.csv_path = csv_path
        self.dataset_id = dataset_id
        self.playback_delay_s = playback_delay_s
        self.telemetry = DatasetLoader.load_csv(csv_path, dataset_id=dataset_id)
        self.current_idx = 0
        self.is_paused = False
        self.cell_id = "CELL_REPLAY"

    def reset(self):
        self.current_idx = 0
        self.is_paused = False

    def has_next(self) -> bool:
        return self.current_idx < len(self.telemetry.time_s)

    def next_sample(self) -> Optional[TelemetrySample]:
        if not self.has_next() or self.is_paused:
            return None

        idx = self.current_idx
        sample = TelemetrySample(
            timestamp_s=float(self.telemetry.time_s[idx]),
            current_a=float(self.telemetry.current_a[idx]),
            voltage_v=float(self.telemetry.measured_voltage_v[idx]) if self.telemetry.measured_voltage_v is not None else None,
            sample_id=idx,
            dataset_id=self.dataset_id,
            cell_id=self.cell_id
        )
        self.current_idx += 1

        if self.playback_delay_s > 0:
            time.sleep(self.playback_delay_s)

        return sample


class SyntheticTelemetryGenerator:
    """
    Generates deterministic synthetic battery load profiles for testing.
    Outputs are explicitly flagged with SYNTHETIC_GENERATED provenance.
    """
    def __init__(
        self,
        duration_s: float = 300.0,
        dt_s: float = 1.0,
        base_current_a: float = 2.0,
        pulse_magnitude_a: float = 4.0,
        dataset_id: str = "SYNTHETIC_GENERATED"
    ):
        self.duration_s = duration_s
        self.dt_s = dt_s
        self.base_current_a = base_current_a
        self.pulse_magnitude_a = pulse_magnitude_a
        self.dataset_id = dataset_id
        self.current_idx = 0
        self.max_samples = int(duration_s / dt_s)

    def reset(self):
        self.current_idx = 0

    def has_next(self) -> bool:
        return self.current_idx < self.max_samples

    def next_sample(self) -> Optional[TelemetrySample]:
        if not self.has_next():
            return None

        t = float(self.current_idx * self.dt_s)

        # Configurable multi-regime current load pattern:
        # 0 - 60s: constant discharge
        # 60 - 120s: dynamic pulse load
        # 120 - 180s: rest period (0A)
        # 180 - 240s: dynamic charge (-1.5A)
        # 240+ s: variable discharge
        if t < 60.0:
            curr = self.base_current_a
        elif t < 120.0:
            curr = self.base_current_a + (self.pulse_magnitude_a if (int(t) % 10 < 5) else 0.0)
        elif t < 180.0:
            curr = 0.0
        elif t < 240.0:
            curr = -1.5
        else:
            curr = 1.0 + 0.5 * np.sin(t / 10.0)

        sample = TelemetrySample(
            timestamp_s=t,
            current_a=float(curr),
            voltage_v=None,  # Live synthetic simulation does not provide target ground truth
            sample_id=self.current_idx,
            dataset_id=self.dataset_id,
            cell_id="SYNTHETIC_CELL_01"
        )
        self.current_idx += 1
        return sample

