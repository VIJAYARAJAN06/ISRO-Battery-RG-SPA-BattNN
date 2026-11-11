"""
Physics-Informed Loss Functions
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4

Implements the multi-objective loss:
  L_total = lambda_v * L_voltage + lambda_r * L_residual + lambda_t * L_temporal + lambda_p * L_physical

Components:
1. L_voltage: Huber loss / smooth L1 between predicted terminal voltage and ground truth.
2. L_residual: L2 ridge penalty on neural residual ||Delta_V||^2 preventing physical model usurpation.
3. L_temporal: Temporal variation penalty ||Delta_V[k] - Delta_V[k-1]||^2 ensuring smooth corrections.
4. L_physical: Boundary penalty penalizing predictions outside [VEOD, V0].
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn


class PhysicsInformedLoss(nn.Module):
    def __init__(
        self,
        lambda_voltage: float = 1.0,
        lambda_residual: float = 0.05,
        lambda_temporal: float = 0.01,
        lambda_physical: float = 0.05,
        v_upper_bound: float = 4.25,
        v_lower_bound: float = 2.80,
        huber_beta: float = 0.02  # 20 mV linear threshold for robustness against measurement spikes
    ):
        super().__init__()
        self.lambda_v = float(lambda_voltage)
        self.lambda_r = float(lambda_residual)
        self.lambda_t = float(lambda_temporal)
        self.lambda_p = float(lambda_physical)
        self.v_upper = float(v_upper_bound)
        self.v_lower = float(v_lower_bound)

        self.voltage_loss_fn = nn.SmoothL1Loss(beta=huber_beta)

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
        delta_v: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Calculates weighted composite loss and component dictionary.
        v_pred: [N, 1] predicted terminal voltage
        v_target: [N, 1] measured terminal voltage
        delta_v: [N, 1] neural residual correction
        """
        # 1. Voltage loss (Robust Smooth L1 / Huber)
        l_voltage = self.voltage_loss_fn(v_pred, v_target)

        # 2. Residual magnitude regularizer (prevents unnecessary neural intervention)
        l_residual = torch.mean(delta_v ** 2)

        # 3. Temporal smoothness penalty (penalizes high-frequency numerical jitter)
        if v_pred.size(0) > 1:
            diff = delta_v[1:] - delta_v[:-1]
            l_temporal = torch.mean(diff ** 2)
        else:
            l_temporal = torch.tensor(0.0, device=v_pred.device)

        # 4. Physical boundary adherence (penalizes voltage excursion outside operating limits)
        upper_violation = torch.relu(v_pred - self.v_upper)
        lower_violation = torch.relu(self.v_lower - v_pred)
        l_physical = torch.mean(upper_violation ** 2 + lower_violation ** 2)

        total_loss = (
            self.lambda_v * l_voltage +
            self.lambda_r * l_residual +
            self.lambda_t * l_temporal +
            self.lambda_p * l_physical
        )

        metrics = {
            "loss_total": float(total_loss.item()),
            "loss_voltage": float(l_voltage.item()),
            "loss_residual": float(l_residual.item()),
            "loss_temporal": float(l_temporal.item()),
            "loss_physical": float(l_physical.item())
        }

        return total_loss, metrics

