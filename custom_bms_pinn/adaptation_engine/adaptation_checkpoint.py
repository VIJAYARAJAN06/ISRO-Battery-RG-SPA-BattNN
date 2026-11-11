"""
Adaptation Checkpoint & Provenance Manager
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Preserves immutable source checkpoint identity and persists complete adaptation metadata:
- Source checkpoint path and sha256 hash.
- Adapted model weights.
- K selected and binary selection mask.
- Sensitivity scores.
- Calibration split hashes.
- Exact reset operation.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


class AdaptationCheckpointManager:
    @staticmethod
    def compute_file_hash(filepath: Path) -> str:
        with open(filepath, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    @staticmethod
    def save_adapted_checkpoint(
        filepath: Path,
        model: nn.Module,
        source_checkpoint_path: Path,
        source_hash: str,
        mask_flat: list,
        selected_names: list,
        sensitivities_flat: list,
        config_dict: Dict[str, Any],
        adaptation_history: Optional[Dict[str, Any]] = None
    ) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "source_checkpoint_path": str(source_checkpoint_path),
            "source_checkpoint_sha256": source_hash,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "mask_flat": mask_flat,
            "selected_param_names": selected_names,
            "sensitivities_flat": sensitivities_flat,
            "config": config_dict,
            "history": adaptation_history
        }
        torch.save(payload, filepath)

    @staticmethod
    def load_adapted_checkpoint(filepath: Path) -> Dict[str, Any]:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Adapted checkpoint not found at: {filepath}")
        return torch.load(filepath, map_location="cpu", weights_only=False)

    @staticmethod
    def reset_model_to_source(model: nn.Module, source_state_dict: Dict[str, torch.Tensor]) -> None:
        """Restores model weights bitwise to original source state."""
        model.load_state_dict(source_state_dict)

