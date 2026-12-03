"""
Anchor Regularizer
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Implements the normalized anchor penalty against immutable source weights:
  L_anchor = (lambda_a / K) * sum_{j in M} (theta_j - theta_0_j)^2
Where:
- theta_0 contains the frozen source checkpoint weights.
- M is the Top-k selected parameter mask.
- Prevents catastrophic forgetting of physical prior.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn


class AnchorRegularizer(nn.Module):
    def __init__(self, anchor_lambda: float = 1.0):
        super().__init__()
        self.anchor_lambda = float(anchor_lambda)

    def compute_anchor_loss(
        self,
        current_params: Dict[str, torch.Tensor],
        source_params: Dict[str, torch.Tensor],
        structured_masks: Dict[str, torch.Tensor],
        k_selected: int
    ) -> torch.Tensor:
        """
        Calculates the normalized squared anchor deviation loss.
        """
        if self.anchor_lambda <= 0.0 or k_selected <= 0:
            return torch.tensor(0.0, device=list(current_params.values())[0].device)

        sq_diff_sum = torch.tensor(0.0, device=list(current_params.values())[0].device)

        for name, p_curr in current_params.items():
            if name in source_params and name in structured_masks:
                p_src = source_params[name]
                mask = structured_masks[name]
                # Multiply diff by mask so only selected active parameters are penalized
                diff = (p_curr - p_src) * mask
                sq_diff_sum = sq_diff_sum + torch.sum(diff ** 2)

        anchor_loss = (self.anchor_lambda / float(k_selected)) * sq_diff_sum
        return anchor_loss

