"""
Base-Paper BattNN Exact Reproduction (Track A)
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4

Reproduces the exact 175-parameter multi-MLP physics-guided architecture from:
'Physics-informed neural networks for battery state estimation and prognosis'
Sub-networks:
1. self.SOC: [qb] -> [SOC] (Linear(1,4) + Linear(4,1) + Sigmoid = 13 parameters)
2. self.f:   [qb, SOC] -> [Vb] (Linear(2,8) + ReLU + Linear(8,8) + ReLU + Linear(8,1) + Sigmoid = 105 parameters)
3. self.g:   [SOC] -> [1/Rsp] (Linear(1,8) + ReLU + Linear(8,4) + ReLU + Linear(4,1) + ReLU = 57 parameters)
Total trainable parameters = 13 + 105 + 57 = 175 parameters.
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
from .model_config import BattNNBaseConfig


class BasePaperBattNN(nn.Module):
    """
    Exact architectural reproduction of the original BattNN paper.
    Contains exactly 175 trainable parameters across three decoupled MLPs.
    """
    def __init__(self, config: Optional[BattNNBaseConfig] = None):
        super().__init__()
        self.config = config if config is not None else BattNNBaseConfig()

        # Circuit constants (non-trainable)
        self.register_buffer("V0", torch.tensor(self.config.v0, dtype=torch.float32))
        self.register_buffer("VEOD", torch.tensor(self.config.veod, dtype=torch.float32))
        self.register_buffer("Rp", torch.tensor(self.config.rp, dtype=torch.float32))
        self.register_buffer("Rs", torch.tensor(self.config.rs, dtype=torch.float32))
        self.register_buffer("Csp", torch.tensor(self.config.csp, dtype=torch.float32))
        self.register_buffer("Cs", torch.tensor(self.config.cs, dtype=torch.float32))

        # MLP 1: [qb] -> [SOC] (1*4 + 4 + 4*1 + 1 = 13 params)
        self.SOC = nn.Sequential(
            nn.Linear(1, 4),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )

        # MLP 2: [qb, SOC] -> [Vb / V0] (2*8 + 8 + 8*8 + 8 + 8*1 + 1 = 105 params)
        self.f = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        # MLP 3: [SOC] -> [1 / Rsp] (1*8 + 8 + 8*4 + 4 + 4*1 + 1 = 57 params)
        self.g = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.ReLU()
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_step(self, x_prev: torch.Tensor, u_current: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Advance circuit state by one step and return next state and predicted terminal voltage.
        x_prev: [B, 3] = [qb, qcp, qcs]
        u_current: [B, 1] = current in Amperes
        """
        qb = x_prev[:, 0:1]
        qcp = x_prev[:, 1:2]
        qcs = x_prev[:, 2:3]

        Vsp = qcp / self.Csp
        Vs = qcs / self.Cs

        soc_val = self.SOC(qb)
        rsp_inv = self.g(soc_val)

        f_in = torch.cat([qb, soc_val], dim=1)
        Vb = self.f(f_in) * self.V0

        Vp = Vb - Vsp - Vs
        ip = Vp / self.Rp
        ib = u_current + ip
        isp = ib - Vsp * rsp_inv
        i_s = ib - Vs / self.Rs

        # Discrete Euler update as defined in the original BattNN paper
        dqb = -ib
        dqcp = isp
        dqcs = i_s

        x_next = torch.cat([qb + dqb, qcp + dqcp, qcs + dqcs], dim=1)
        v_terminal = Vb - Vsp - Vs

        return x_next, v_terminal

    def forward(self, current_seq: torch.Tensor, init_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Simulate sequence of currents.
        current_seq: [B, T, 1] or [B, T]
        Returns: [B, T, 1] predicted terminal voltage
        """
        if current_seq.dim() == 2:
            current_seq = current_seq.unsqueeze(-1)
        B, T, _ = current_seq.shape

        if init_x is None:
            # Default initial condition: qb=1.0, qcp=0.0, qcs=0.0
            x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=current_seq.device).repeat(B, 1)
        else:
            x = init_x

        preds = []
        for t in range(T):
            u_t = current_seq[:, t, :]
            x, v_t = self.forward_step(x, u_t)
            preds.append(v_t.unsqueeze(1))

        return torch.cat(preds, dim=1)

