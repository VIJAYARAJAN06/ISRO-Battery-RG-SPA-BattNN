"""
RG-SPA Adaptation Runner
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Coordinates end-to-end calibration:
1. Calculates first-order sensitivities on calibration split D_cal.
2. Extracts Top-k sparse mask.
3. Initializes SparseOptimizerController and AnchorRegularizer.
4. Executes sparse adaptation loop with normalized anchor loss.
5. Verifies invariance of unselected weights.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .adaptation_config import RGSPAConfig
from .sensitivity import SensitivityEstimator
from .mask_selector import TopKMaskSelector
from .anchor_regularizer import AnchorRegularizer
from .sparse_optimizer import SparseOptimizerController
from .adaptation_checkpoint import AdaptationCheckpointManager
from custom_bms_pinn.training.evaluation import compute_regression_metrics
from custom_bms_pinn.training.reproducibility import set_seed


class RGSPAAdaptationRunner:
    def __init__(self, config: RGSPAConfig):
        self.config = config
        set_seed(self.config.seed)
        self.anchor_regularizer = AnchorRegularizer(anchor_lambda=config.anchor_lambda)

    def run_adaptation(
        self,
        model: nn.Module,
        cal_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        source_checkpoint_path: Optional[Path] = None,
        method: str = "RG-SPA"  # "RG-SPA", "DENSE", "RANDOM-K", "TOPK-NO-ANCHOR"
    ) -> Dict[str, Any]:
        """
        Runs parameter adaptation on model using calibration loader.
        """
        # Save snapshot of source parameters
        source_state_dict = {k: v.clone().detach() for k, v in model.state_dict().items()}
        source_params = {k: v.clone().detach() for k, v in model.named_parameters() if v.requires_grad}

        # 1. Compute sensitivities or random mask
        total_scalars = sum(p.numel() for p in source_params.values())

        # Collect calibration batches for sensitivity calculation
        all_feats, all_v2rc, all_targets = [], [], []
        for f, v2, t in cal_loader:
            all_feats.append(f)
            all_v2rc.append(v2)
            all_targets.append(t)
        cal_features = torch.cat(all_feats, dim=0)
        cal_v2rc = torch.cat(all_v2rc, dim=0)
        cal_targets = torch.cat(all_targets, dim=0)

        sensitivities, param_names, param_coords = SensitivityEstimator.compute_sensitivities(
            model=model,
            features=cal_features,
            v_2rc=cal_v2rc,
            v_target=cal_targets,
            huber_beta=self.config.huber_beta
        )

        # 2. Select Mask
        k = min(self.config.k_selected, total_scalars)
        if method == "DENSE":
            mask_flat = np.ones(total_scalars, dtype=np.float32)
            selected_indices = list(range(total_scalars))
            selected_names = param_names
        elif method == "RANDOM-K":
            rng = np.random.RandomState(self.config.seed)
            selected_indices = rng.choice(total_scalars, size=k, replace=False).tolist()
            selected_indices.sort()
            mask_flat = np.zeros(total_scalars, dtype=np.float32)
            mask_flat[selected_indices] = 1.0
            selected_names = [param_names[i] for i in selected_indices]
        else:  # "RG-SPA" or "TOPK-NO-ANCHOR"
            mask_flat, selected_indices, selected_names = TopKMaskSelector.select_topk_mask(
                sensitivities=sensitivities,
                k=k,
                param_names=param_names
            )

        structured_masks = TopKMaskSelector.apply_mask_to_model(model, mask_flat)

        # 3. Setup Sparse Optimizer
        sparse_opt = SparseOptimizerController(
            model=model,
            structured_masks=structured_masks,
            source_params=source_params,
            learning_rate=self.config.learning_rate
        )

        use_anchor = (method == "RG-SPA" or (method in ["DENSE", "RANDOM-K"] and self.config.anchor_lambda > 0.0))
        if method == "TOPK-NO-ANCHOR":
            use_anchor = False

        loss_fn_cal = nn.SmoothL1Loss(beta=self.config.huber_beta)

        # 4. Adaptation Loop
        history = {"cal_loss": [], "anchor_loss": [], "total_loss": []}
        model.train()
        for epoch in range(1, self.config.epochs + 1):
            ep_cal_loss = 0.0
            ep_anc_loss = 0.0
            n_batches = 0

            for feats_b, v2rc_b, targ_b in cal_loader:
                sparse_opt.zero_grad()
                v_pred_b, _ = model(feats_b, v2rc_b)
                l_cal = loss_fn_cal(v_pred_b, targ_b)

                current_params = {k: v for k, v in model.named_parameters() if v.requires_grad}
                if use_anchor:
                    l_anc = self.anchor_regularizer.compute_anchor_loss(
                        current_params=current_params,
                        source_params=source_params,
                        structured_masks=structured_masks,
                        k_selected=k
                    )
                else:
                    l_anc = torch.tensor(0.0, device=feats_b.device)

                l_total = l_cal + l_anc
                l_total.backward()
                sparse_opt.step()

                ep_cal_loss += float(l_cal.item())
                ep_anc_loss += float(l_anc.item())
                n_batches += 1

            history["cal_loss"].append(ep_cal_loss / max(1, n_batches))
            history["anchor_loss"].append(ep_anc_loss / max(1, n_batches))
            history["total_loss"].append((ep_cal_loss + ep_anc_loss) / max(1, n_batches))

        # 5. Invariance & Movement Verification
        is_invariant, max_dev, n_viols = sparse_opt.verify_unselected_invariance()
        if not is_invariant and method != "DENSE":
            raise RuntimeError(f"Unselected parameter invariance breached! Max deviation: {max_dev}, violations: {n_viols}")

        # Compute parameter movement on selected parameters
        with torch.no_grad():
            param_l2_movement = 0.0
            for name, p in model.named_parameters():
                if p.requires_grad and name in structured_masks:
                    m = structured_masks[name]
                    src = source_params[name].to(p.device)
                    diff = (p.data - src) * m
                    param_l2_movement += float(torch.sum(diff ** 2).item())
            param_l2_movement = np.sqrt(param_l2_movement)

        # 6. Evaluation
        model.eval()
        test_metrics = None
        if test_loader is not None:
            all_preds, all_targs = [], []
            with torch.no_grad():
                for feats_b, v2rc_b, targ_b in test_loader:
                    vp, _ = model(feats_b, v2rc_b)
                    all_preds.append(vp.cpu().numpy())
                    all_targs.append(targ_b.cpu().numpy())
            y_pred = np.vstack(all_preds).reshape(-1)
            y_true = np.vstack(all_targs).reshape(-1)
            test_metrics = compute_regression_metrics(y_true, y_pred)

        return {
            "method": method,
            "k_selected": k,
            "total_params": total_scalars,
            "sparsity_ratio_pct": (k / float(total_scalars)) * 100.0,
            "unselected_invariant": is_invariant,
            "param_l2_movement": param_l2_movement,
            "test_metrics": test_metrics,
            "history": history,
            "sensitivities": sensitivities,
            "selected_names": selected_names,
            "mask_flat": mask_flat.tolist()
        }

