"""
Model Checkpointing Utilities
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from custom_bms_pinn.neural_heads.feature_builder import FeatureScaler


def save_checkpoint(
    filepath: Path,
    model: nn.Module,
    config: Any,
    scaler: FeatureScaler,
    optimizer: Optional[torch.optim.Optimizer] = None,
    history: Optional[Dict[str, Any]] = None,
    epoch: int = 0
) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "model_state_dict": model.state_dict(),
        "config": config.to_dict() if hasattr(config, "to_dict") else config,
        "scaler": scaler.to_dict(),
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "history": history
    }
    torch.save(state, filepath)


def load_checkpoint(filepath: Path) -> Dict[str, Any]:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {filepath}")
    return torch.load(filepath, map_location="cpu", weights_only=False)

