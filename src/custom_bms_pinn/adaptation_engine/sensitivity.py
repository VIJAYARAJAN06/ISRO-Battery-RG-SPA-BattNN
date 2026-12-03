"""
Residual-Guided Sensitivity Estimator
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Implements true per-sample absolute gradient accumulation:
  s_j = (1 / N_c) * sum_{i=1}^{N_c} | d(ell_i) / d(theta_j) |
Where:
- ell_i = Huber(V_pred,i - V_meas,i, beta)
- Evaluated on calibration data D_cal without batch-gradient cancellation.
- Excludes frozen parameters, buffers, and non-trainable physical parameters.
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn


class SensitivityEstimator:
    """
    Computes exact parameter-level first-order gradient sensitivity scores.
    """
    @staticmethod
    def compute_sensitivities(
        model: nn.Module,
        features: torch.Tensor,
        v_2rc: torch.Tensor,
        v_target: torch.Tensor,
        huber_beta: float = 0.02
    ) -> Tuple[np.ndarray, List[str], List[Tuple[str, int]]]:
        """
        Calculates absolute per-sample gradient sensitivity for every trainable parameter.

        Returns:
          (sensitivity_scores [P], parameter_names [P], param_coordinate_map)
        """
        model.eval()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Model has no trainable parameters with requires_grad=True.")

        total_scalars = sum(p.numel() for p in trainable_params)
        accumulated_sens = np.zeros(total_scalars, dtype=np.float64)

        # Build parameter mapping
        param_names = []
        param_coords = []
        for name, p in model.named_parameters():
            if p.requires_grad:
                for idx in range(p.numel()):
                    param_names.append(f"{name}[{idx}]")
                    param_coords.append((name, idx))

        N_samples = len(features)
        if N_samples == 0:
            raise ValueError("Calibration feature tensor cannot be empty.")

        loss_fn = nn.SmoothL1Loss(beta=huber_beta, reduction="none")

        # Compute per-sample gradients to prevent gradient cancellation
        for i in range(N_samples):
            feat_i = features[i:i+1]
            v2rc_i = v_2rc[i:i+1] if v_2rc is not None else None
            v_targ_i = v_target[i:i+1]

            model.zero_grad()
            v_pred_i, _ = model(feat_i, v2rc_i)
            loss_i = loss_fn(v_pred_i, v_targ_i).sum()
            loss_i.backward()

            sample_grads = []
            for p in trainable_params:
                if p.grad is not None:
                    sample_grads.append(p.grad.detach().cpu().numpy().reshape(-1))
                else:
                    sample_grads.append(np.zeros(p.numel(), dtype=np.float64))

            sample_grads_flat = np.concatenate(sample_grads)
            accumulated_sens += np.abs(sample_grads_flat)

        model.zero_grad()
        mean_sensitivities = accumulated_sens / float(N_samples)

        if not np.all(np.isfinite(mean_sensitivities)):
            raise FloatingPointError("Non-finite values detected in computed sensitivities.")

        return mean_sensitivities, param_names, param_coords

