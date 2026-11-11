"""
========================================================================================
     LEAKAGE-RESISTANT DATASET PARTITIONER & SPLIT MANIFEST
========================================================================================
Implements strictly isolated splits for cross-domain RG-SPA evaluation:
  - Source Pretraining Split (e.g. NASA RW or synthetic baseline)
  - Target Calibration Split (e.g. Cycle 1 of target cell)
  - Target Test Split (e.g. Cycles 2..20 of target cell)
Prevents sample overlapping and generates a cryptographically hashed split manifest.
========================================================================================
"""

import hashlib
from dataclasses import dataclass
from typing import Tuple, List, Dict, Any
import numpy as np
from custom_bms_pinn.data_engine.schemas import CanonicalTelemetry, SplitType


@dataclass(frozen=True)
class PartitionRecord:
    dataset_id: str
    cell_id: str
    split_type: SplitType
    start_index: int
    end_index: int
    sample_count: int
    sha256_hash: str


@dataclass
class SplitManifest:
    strategy: str
    random_seed: int
    partitions: List[PartitionRecord]


class DatasetSplitter:
    """
    Guarantees strict separation of calibration and test partitions (Resolves RSK-01).
    """
    @staticmethod
    def _compute_array_hash(arr: np.ndarray) -> str:
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    @classmethod
    def split_chronological(
        cls,
        telemetry: CanonicalTelemetry,
        cal_ratio: float = 0.20,
        seed: int = 42
    ) -> Tuple[CanonicalTelemetry, CanonicalTelemetry, SplitManifest]:
        """
        Splits a single continuous trajectory chronologically into Calibration and Test partitions.
        Calibration takes the first cal_ratio of steps; Test takes the remainder.
        """
        if not (0.0 < cal_ratio < 1.0):
            raise ValueError(f"Calibration ratio must be strictly between 0 and 1. Found: {cal_ratio}")

        N = len(telemetry)
        split_idx = int(N * cal_ratio)

        cal_slice = telemetry.slice_range(0, split_idx)
        test_slice = telemetry.slice_range(split_idx, N)

        cal_hash = cls._compute_array_hash(cal_slice.measured_voltage_v)
        test_hash = cls._compute_array_hash(test_slice.measured_voltage_v)

        manifest = SplitManifest(
            strategy="CHRONOLOGICAL_HEAD_SPLIT",
            random_seed=seed,
            partitions=[
                PartitionRecord(
                    dataset_id=telemetry.dataset_id,
                    cell_id=telemetry.cell_id,
                    split_type=SplitType.TARGET_CALIBRATION,
                    start_index=0,
                    end_index=split_idx,
                    sample_count=split_idx,
                    sha256_hash=cal_hash
                ),
                PartitionRecord(
                    dataset_id=telemetry.dataset_id,
                    cell_id=telemetry.cell_id,
                    split_type=SplitType.TARGET_TEST,
                    start_index=split_idx,
                    end_index=N,
                    sample_count=N - split_idx,
                    sha256_hash=test_hash
                )
            ]
        )
        return cal_slice, test_slice, manifest

