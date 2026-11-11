"""
Proposed 2-RC Physics-Informed BattNN (Track B)
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4

Implements the Stage 1 Hybrid Architecture:
  V_pred = V_2RC + Delta_V_theta(X)

Where:
- V_2RC is the deterministic 2-RC physics terminal voltage evaluated via
  exact ZOH integration and tabulated OCV.
- Delta_V_theta is a specialized, regularized neural residual head predicting
  the systematic electrochemical and OCV mismatch.
- Scaled activation (tanh * residual_scale) guarantees that neural corrections
  remain strictly bounded and cannot overpower physical laws.
"""

from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn as nn
from .model_config import HybridBattNNConfig


class ResidualHeadMLP(nn.Module):
    """
    Feedforward multi-layer perceptron for predicting voltage residuals Delta_V.
    """
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: Optional[List[int]] = None,
        output_dim: int = 1,
        residual_scale: float = 0.50,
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

        layers.append(nn.Linear(prev_dim, output_dim))
        # Final tanh to bound the residual correction
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self.residual_scale = float(residual_scale)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        features: [B, input_dim] or [B, T, input_dim]
        returns: [B, 1] or [B, T, 1] bounded in [-residual_scale, +residual_scale]
        """
        raw_tanh = self.net(features)
        return raw_tanh * self.residual_scale


class ProposedHybridBattNN(nn.Module):
    """
    Unified 2-RC Physics-Informed Battery Neural Network (Proposed Track B).
    Evaluates:
      V_pred = V_2RC + Delta_V_theta(features)
    """
    def __init__(self, config: Optional[HybridBattNNConfig] = None):
        super().__init__()
        self.config = config if config is not None else HybridBattNNConfig()

        self.residual_head = ResidualHeadMLP(
            input_dim=self.config.input_dim,
            hidden_dims=self.config.hidden_dims,
            output_dim=self.config.output_dim,
            residual_scale=self.config.residual_scale,
            dropout=self.config.dropout
        )
        self.use_physics_branch = self.config.use_physics_branch

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        features: torch.Tensor,
        v_2rc: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        features: [B, input_dim] or [B, T, input_dim]
        v_2rc: Optional [B, 1] or [B, T, 1] physics baseline terminal voltage.
        Returns:
          (v_pred, delta_v)
        """
        delta_v = self.residual_head(features)

        if self.use_physics_branch and v_2rc is not None:
            if v_2rc.dim() == 1 and delta_v.dim() == 2:
                v_2rc = v_2rc.unsqueeze(-1)
            v_pred = v_2rc + delta_v
        else:
            v_pred = delta_v

        return v_pred, delta_v

