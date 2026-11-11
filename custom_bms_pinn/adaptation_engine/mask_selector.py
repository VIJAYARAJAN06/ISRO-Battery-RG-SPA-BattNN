"""
Deterministic Top-k Mask Selector
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Ranks parameters by sensitivity score and generates a deterministic binary mask:
  M in {0, 1}^P with sum(M) == K
Enforces deterministic tie-breaking by original parameter flat index.
"""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn


class TopKMaskSelector:
    """
    Constructs deterministic parameter-level binary selection masks.
    """
    @staticmethod
    def select_topk_mask(
        sensitivities: np.ndarray,
        k: int,
        param_names: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, List[int], List[str]]:
        """
        Selects the Top-k parameter indices with deterministic tie-breaking.

        Parameters:
        -----------
        sensitivities : np.ndarray
            1D array of non-negative sensitivity scores [P].
        k : int
            Number of parameters to select (1 <= k <= P).
        param_names : Optional[List[str]]
            Names corresponding to each parameter index.

        Returns:
        --------
        (mask [P], selected_indices [k], selected_param_names [k])
        """
        P = len(sensitivities)
        if not (1 <= k <= P):
            raise ValueError(f"Invalid k={k}. Must satisfy 1 <= k <= P ({P}).")

        # Deterministic sorting: sort primarily by -sensitivity, secondarily by index (ascending)
        # Using lexsort with (index, -sensitivity)
        indices = np.arange(P)
        sort_keys = np.lexsort((indices, -sensitivities))
        selected_indices = sort_keys[:k].tolist()
        selected_indices.sort()  # Keep indices sorted for clean indexing

        mask = np.zeros(P, dtype=np.float32)
        mask[selected_indices] = 1.0

        if int(np.sum(mask)) != k:
            raise RuntimeError(f"Mask cardinality check failed: sum(mask)={int(np.sum(mask))} vs expected K={k}")

        selected_names = [param_names[idx] for idx in selected_indices] if param_names is not None else [f"param_{idx}" for idx in selected_indices]

        return mask, selected_indices, selected_names

    @staticmethod
    def apply_mask_to_model(model: nn.Module, mask_flat: np.ndarray) -> Dict[str, torch.Tensor]:
        """
        Converts a flat 1D binary mask into a parameter-structured dictionary of tensor masks.
        """
        offset = 0
        structured_masks = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                numel = p.numel()
                sub_mask = mask_flat[offset : offset + numel].reshape(p.shape)
                structured_masks[name] = torch.tensor(sub_mask, dtype=torch.float32, device=p.device)
                offset += numel

        if offset != len(mask_flat):
            raise ValueError(f"Offset mismatch: traversed {offset} parameters vs mask length {len(mask_flat)}")

        return structured_masks

