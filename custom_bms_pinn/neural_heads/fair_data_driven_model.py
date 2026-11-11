"""
Fair Independent Data-Driven Neural Baseline
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4.1 Audit

Implements an unconstrained, fair data-driven baseline:
  V_pred = W_out * h + b_out
Where:
- Receives identical 6-dimensional causal physical features.
- Has an unconstrained linear output layer capable of predicting full terminal
  voltage (2.5V - 4.5V) without artificial [-0.5, +0.5] residual clamping.
- Parameter count matched with the hybrid residual network (~769 parameters).
- Trained with identical optimizer, partitions, loss function, and epochs.
"""

from typing import List, Optional
import torch
import torch.nn as nn


class FairDataDrivenBaseline(nn.Module):
    """
    Independent Data-Driven Baseline without physics branch.
    Predicts absolute terminal voltage directly from causal features.
    """
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: Optional[List[int]] = None,
        output_dim: int = 1,
        dropout: float = 0.0
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [32, 16]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.Tanh())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        # Unconstrained linear head for full terminal voltage prediction
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, features: torch.Tensor, v_2rc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        features: [B, input_dim] or [B, T, input_dim]
        returns: [B, 1] or [B, T, 1] predicted absolute terminal voltage.
        """
        return self.net(features)

