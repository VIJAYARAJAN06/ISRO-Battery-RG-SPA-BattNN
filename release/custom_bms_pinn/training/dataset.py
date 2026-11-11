"""
Battery Time-Series PyTorch Dataset
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

from typing import Optional, Tuple
import torch
from torch.utils.data import Dataset
import numpy as np


class BatteryTrajectoryDataset(Dataset):
    """
    PyTorch Dataset wrapping precomputed causal features, physics baseline voltages, and targets.
    """
    def __init__(
        self,
        features: np.ndarray,
        v_2rc: np.ndarray,
        v_target: np.ndarray
    ):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.v_2rc = torch.tensor(v_2rc, dtype=torch.float32)
        self.v_target = torch.tensor(v_target, dtype=torch.float32)

        if len(self.features) != len(self.v_2rc) or len(self.features) != len(self.v_target):
            raise ValueError(f"Mismatched dataset lengths: feats={len(self.features)}, v2rc={len(self.v_2rc)}, target={len(self.v_target)}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.features[idx], self.v_2rc[idx], self.v_target[idx]

