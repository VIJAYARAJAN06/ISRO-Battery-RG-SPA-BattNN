"""
RG-SPA Configuration Specification
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class RGSPAConfig:
    """Configuration for Residual-Guided Sparse Adaptation."""
    model_name: str = "Proposed_2RC_PI_BattNN"
    total_trainable_params: int = 769
    k_selected: int = 25
    anchor_lambda: float = 1.0  # normalized penalty: (lambda_a / K) * sum(theta_j - theta_0_j)^2
    huber_beta: float = 0.02    # 20 mV linear threshold for calibration loss
    learning_rate: float = 0.001
    weight_decay: float = 0.0   # Weight decay must be 0 in sparse optimizer to preserve unselected weights!
    epochs: int = 60
    batch_size: int = 16
    device: str = "cpu"
    seed: int = 42

    @property
    def sparsity_ratio(self) -> float:
        """Percentage of parameters selected: (K / P) * 100"""
        return (self.k_selected / self.total_trainable_params) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "total_trainable_params": self.total_trainable_params,
            "k_selected": self.k_selected,
            "sparsity_ratio_pct": self.sparsity_ratio,
            "anchor_lambda": self.anchor_lambda,
            "huber_beta": self.huber_beta,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "device": self.device,
            "seed": self.seed
        }

