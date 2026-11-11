"""
Trainer for Proposed 2-RC Physics-Informed BattNN
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from custom_bms_pinn.neural_heads import ProposedHybridBattNN, HybridBattNNConfig, PhysicsInformedLoss, FeatureScaler
from .dataset import BatteryTrajectoryDataset
from .evaluation import compute_regression_metrics
from .checkpoint import save_checkpoint
from .reproducibility import set_seed


class HybridModelTrainer:
    """
    Executes leakage-free training of the Proposed 2-RC Physics-Informed BattNN.
    """
    def __init__(
        self,
        config: HybridBattNNConfig,
        loss_fn: Optional[PhysicsInformedLoss] = None
    ):
        self.config = config
        set_seed(self.config.seed)

        self.model = ProposedHybridBattNN(config)
        self.loss_fn = loss_fn if loss_fn is not None else PhysicsInformedLoss(
            lambda_voltage=config.lambda_voltage,
            lambda_residual=config.lambda_residual,
            lambda_temporal=config.lambda_temporal,
            lambda_physical=config.lambda_physical
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-5
        )

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for feats, v_2rc, v_target in dataloader:
            self.optimizer.zero_grad()
            v_pred, delta_v = self.model(feats, v_2rc)
            loss, _ = self.loss_fn(v_pred, v_target, delta_v)

            if torch.isnan(loss) or torch.isinf(loss):
                raise FloatingPointError("NaN/Inf detected in loss computation during training.")

            loss.backward()

            # Gradient clipping for training stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        return {"train_loss": total_loss / max(1, n_batches)}

    def evaluate(self, dataloader: DataLoader) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for feats, v_2rc, v_target in dataloader:
                v_pred, _ = self.model(feats, v_2rc)
                all_preds.append(v_pred.cpu().numpy())
                all_targets.append(v_target.cpu().numpy())

        y_pred = np.vstack(all_preds).reshape(-1)
        y_true = np.vstack(all_targets).reshape(-1)
        metrics = compute_regression_metrics(y_true, y_pred)
        return metrics, y_true, y_pred

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 150,
        checkpoint_dir: Optional[Path] = None,
        scaler: Optional[FeatureScaler] = None
    ) -> Dict[str, List[float]]:
        history = {
            "train_loss": [],
            "val_mae_mv": [],
            "val_rmse_mv": []
        }
        best_val_mae = float("inf")

        for ep in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            history["train_loss"].append(train_metrics["train_loss"])

            if val_loader is not None:
                val_metrics, _, _ = self.evaluate(val_loader)
                val_mae = val_metrics["mae_mv"]
                val_rmse = val_metrics["rmse_mv"]
                history["val_mae_mv"].append(val_mae)
                history["val_rmse_mv"].append(val_rmse)
                self.scheduler.step(val_mae)

                if val_mae < best_val_mae and checkpoint_dir is not None and scaler is not None:
                    best_val_mae = val_mae
                    save_checkpoint(
                        filepath=checkpoint_dir / "best_model.pt",
                        model=self.model,
                        config=self.config,
                        scaler=scaler,
                        optimizer=self.optimizer,
                        history=history,
                        epoch=ep
                    )
            else:
                self.scheduler.step(train_metrics["train_loss"])

        return history

