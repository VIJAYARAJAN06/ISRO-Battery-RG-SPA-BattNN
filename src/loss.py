"""
Custom Loss Functions for Physics-Informed Neural Network Battery Modeling.

Implements:
1. Weighted Smooth MAE (Huber-style loss with linearly descending temporal weights)
   as defined in Paper B (Wang et al., Eq. 19-20) and Paper A (Sahu et al., Eq. 12-13).
2. Physical Boundary Loss (penalizes terminal voltages predicting outside [VEOD, V0])
   as defined in Paper B (Eq. 22) and Paper A (Eq. 14).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedSmoothMAELoss(nn.Module):
    """
    Weighted Smooth MAE Loss.
    
    L_wMAE = (1/n) * sum(w_i * l_i)
    where l_i is Huber / Smooth L1 loss with threshold beta (default 0.1):
        l_i = 0.5 * (v - v_hat)^2 / beta   if |v - v_hat| < beta
        l_i = |v - v_hat| - 0.5 * beta      otherwise
    
    Weights w decrease linearly from 1.0 down to 0.2:
        w = linspace(n/5, 1, n) / (n/5)
    Early errors are weighted higher to prevent cumulative recurrence drift.
    """
    def __init__(self, beta: float = 0.1):
        super(WeightedSmoothMAELoss, self).__init__()
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        :param pred: Predicted terminal voltage tensor of shape (batch_size, seq_len)
        :param target: Ground truth terminal voltage tensor of shape (batch_size, seq_len)
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        seq_len = pred.shape[1]
        
        # Construct descending weight vector w
        # Paper B (Eq. 20): interval [1, n/5] arranged in descending order, normalized by n/5
        w = torch.linspace(seq_len / 5.0, 1.0, steps=seq_len, device=pred.device, dtype=pred.dtype)
        w = w / (seq_len / 5.0)  # shape (seq_len,)
        w = w.view(1, seq_len)   # broadcast across batch
        
        # Smooth L1 / Huber elementwise loss
        diff = torch.abs(pred - target)
        huber = torch.where(
            diff < self.beta,
            0.5 * (diff ** 2) / self.beta,
            diff - 0.5 * self.beta
        )
        
        weighted_loss = w * huber
        return torch.mean(weighted_loss)


class BatteryBoundaryLoss(nn.Module):
    """
    Physical Boundary Loss enforcing V_EOD <= V <= V0.
    
    L_boundary = (1 / 2n) * sum( ReLU(v_hat - V0) + ReLU(VEOD - v_hat) )
    Penalizes voltage predictions outside the physical operational envelope.
    """
    def __init__(self, V0: float = 4.2, VEOD: float = 3.2):
        super(BatteryBoundaryLoss, self).__init__()
        self.V0 = float(V0)
        self.VEOD = float(VEOD)

    def forward(self, pred: torch.Tensor) -> torch.Tensor:
        upper_violation = F.relu(pred - self.V0)
        lower_violation = F.relu(self.VEOD - pred)
        return torch.mean(upper_violation) + torch.mean(lower_violation)


class TotalPINNLoss(nn.Module):
    """Combines Weighted Smooth MAE with Physical Boundary Loss."""
    def __init__(self, beta: float = 0.1, V0: float = 4.2, VEOD: float = 3.2, lambda_b: float = 1.0):
        super(TotalPINNLoss, self).__init__()
        self.wmae = WeightedSmoothMAELoss(beta=beta)
        self.boundary = BatteryBoundaryLoss(V0=V0, VEOD=VEOD)
        self.lambda_b = lambda_b

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l_wmae = self.wmae(pred, target)
        l_boundary = self.boundary(pred)
        total = l_wmae + self.lambda_b * l_boundary
        return total, l_wmae, l_boundary
