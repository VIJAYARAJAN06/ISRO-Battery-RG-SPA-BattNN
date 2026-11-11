"""
Sparse Optimizer Controller
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Ensures unselected parameters remain bitwise unchanged:
1. Applies in-place gradient masking (grad *= mask).
2. Uses weight_decay = 0.0 to prevent unselected parameter drift.
3. Post-step parameter snapping (theta_unselected = theta_0_unselected)
   to eliminate any numerical leakage from optimizer internal states.
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn


class SparseOptimizerController:
    """
    Manages optimizer step execution with strict sparse parameter isolation.
    """
    def __init__(
        self,
        model: nn.Module,
        structured_masks: Dict[str, torch.Tensor],
        source_params: Dict[str, torch.Tensor],
        learning_rate: float = 0.001
    ):
        self.model = model
        self.structured_masks = structured_masks
        # Snapshot of source parameters (detached copies on CPU)
        self.source_params = {k: v.clone().detach() for k, v in source_params.items()}

        # Create fresh optimizer with zero weight decay
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(trainable_params, lr=learning_rate, weight_decay=0.0)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def step(self) -> None:
        """
        Executes sparse update:
        1. Mask gradients so unselected parameters receive exactly 0.0 gradient.
        2. Optimizer step.
        3. Hard clamp: restore unselected parameters to their exact original source values.
        """
        # Step 1: In-place gradient masking
        for name, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None:
                if name in self.structured_masks:
                    p.grad.data.mul_(self.structured_masks[name])

        # Step 2: Optimizer step
        self.optimizer.step()

        # Step 3: Hard restoration of unselected parameters (guarantees bitwise invariance)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if p.requires_grad and name in self.structured_masks:
                    mask = self.structured_masks[name]
                    src = self.source_params[name].to(p.device)
                    # p = mask * p + (1 - mask) * src
                    p.data.copy_(mask * p.data + (1.0 - mask) * src)

    def verify_unselected_invariance(self) -> Tuple[bool, float, int]:
        """
        Verifies that unselected parameters have zero deviation from source.
        Returns:
          (is_invariant, max_deviation, violated_parameter_count)
        """
        max_dev = 0.0
        n_violated = 0
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if p.requires_grad and name in self.structured_masks:
                    mask = self.structured_masks[name]
                    src = self.source_params[name].to(p.device)
                    unselected_diff = (p.data - src) * (1.0 - mask)
                    dev = float(torch.max(torch.abs(unselected_diff)).item())
                    if dev > 0.0:
                        n_violated += int(torch.sum(torch.abs(unselected_diff) > 0.0).item())
                    if dev > max_dev:
                        max_dev = dev

        return (max_dev == 0.0, max_dev, n_violated)
