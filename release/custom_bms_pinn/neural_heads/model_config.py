"""
Model Configuration Dataclasses
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class BattNNBaseConfig:
    """Configuration for Track A: Base-Paper BattNN reproduction (175 params)."""
    cell_id: str = "CELL_BASEPAPER_01"
    v0: float = 4.20
    veod: float = 2.80
    rp: float = 10000.0
    rs: float = 0.0538926
    csp: float = 14.8223
    cs: float = 234.387
    lr: float = 0.005
    weight_decay: float = 1e-5
    batch_size: int = 1
    seq_len: int = 100
    epoch: int = 200
    device: str = "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "v0": self.v0,
            "veod": self.veod,
            "rp": self.rp,
            "rs": self.rs,
            "csp": self.csp,
            "cs": self.cs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "epoch": self.epoch,
            "device": self.device,
            "seed": self.seed
        }


@dataclass
class HybridBattNNConfig:
    """Configuration for Track B: Proposed 2-RC Physics-Informed BattNN (V_pred = V_2RC + Delta_V)."""
    model_name: str = "Proposed_2RC_PI_BattNN"
    input_dim: int = 6  # [soc, current_A, v_fast, v_slow, ocv, v_ohmic]
    hidden_dims: List[int] = field(default_factory=lambda: [32, 16])
    output_dim: int = 1
    activation: str = "tanh"  # smooth gradients for physics correction
    residual_scale: float = 0.50  # maximum correction bound +/- 0.5V via scaled tanh
    dropout: float = 0.0
    use_physics_branch: bool = True
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    lambda_voltage: float = 1.0
    lambda_residual: float = 0.05
    lambda_temporal: float = 0.01
    lambda_physical: float = 0.05
    device: str = "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "output_dim": self.output_dim,
            "activation": self.activation,
            "residual_scale": self.residual_scale,
            "dropout": self.dropout,
            "use_physics_branch": self.use_physics_branch,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "lambda_voltage": self.lambda_voltage,
            "lambda_residual": self.lambda_residual,
            "lambda_temporal": self.lambda_temporal,
            "lambda_physical": self.lambda_physical,
            "device": self.device,
            "seed": self.seed
        }

