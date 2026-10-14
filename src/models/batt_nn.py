"""
Inherently Interpretable Physics-Informed Neural Network (BattNN) for Battery Modeling.

Reference:
    "Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis"
    F. Wang et al., IEEE TNNLS, 2025.

Architecture:
    Hidden state x = [qb, qsp, qs] representing:
        qb : Bulk charge storage [Coulombs / A*s]
        qsp: Surface overpotential charge [Coulombs / A*s]
        qs : Diffusion overpotential charge [Coulombs / A*s]

    Sub-networks (3 compact MLPs totaling exactly 175 learnable parameters):
        1. f1: qb -> SOC in [0, 1]              (13 parameters)
        2. f2: [qb, SOC] -> Vb / V0             (105 parameters)
        3. f3: SOC -> 1 / Rsp                   (57 parameters)

    Forward step is strictly governed by Kirchhoff's Voltage & Current Laws (KVL/KCL):
        V_t = Vb - Vsp - Vs
        dqb/dt = -Ib
        dqsp/dt = Isp
        dqs/dt = Is
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional

class BattNN(nn.Module):
    def __init__(
        self,
        V0: float = 4.2,
        VEOD: float = 3.2,
        Rp: float = 6000.0,
        Rs: float = 1.0,
        Csp: float = 40.0,
        Cs: float = 800.0,
        x0: Tuple[float, float, float] = (8000.0, 0.0, 0.0),
        device: str = "cpu"
    ):
        super(BattNN, self).__init__()
        self.device = torch.device(device)
        self.V0 = float(V0)
        self.VEOD = float(VEOD)
        
        # Physical equivalent circuit parameters as registered buffers (fixed physical constants)
        self.register_buffer("Rp", torch.tensor(Rp, dtype=torch.float32, device=self.device))
        self.register_buffer("Rs", torch.tensor(Rs, dtype=torch.float32, device=self.device))
        self.register_buffer("Csp", torch.tensor(Csp, dtype=torch.float32, device=self.device))
        self.register_buffer("Cs", torch.tensor(Cs, dtype=torch.float32, device=self.device))
        self.register_buffer("x0_template", torch.tensor(list(x0), dtype=torch.float32, device=self.device))
        
        # Sub-Network 1: f1 (qb -> SOC) [13 parameters]
        self.f1_soc = nn.Sequential(
            nn.Linear(1, 4),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )
        
        # Sub-Network 2: f2 ([qb, SOC] -> normalized Vb) [105 parameters]
        self.f2_ocv = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
        # Sub-Network 3: f3 (SOC -> 1 / Rsp conductance) [57 parameters]
        self.f3_inv_rsp = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.ReLU()
        )
        
        self.to(self.device)

    def count_parameters(self) -> int:
        """Returns total number of trainable weights and biases (should be 175)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def compute_dx(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """
        Computes physical state derivatives dx/dt from current state x and input current u.
        :param x: Shape (batch_size, 3) where columns are [qb, qsp, qs]
        :param u: Shape (batch_size, 1) current I(t) in Amperes
        :return: dx shape (batch_size, 3)
        """
        qb = x[:, 0:1]   # (B, 1)
        qsp = x[:, 1:2]  # (B, 1)
        qs = x[:, 2:3]   # (B, 1)
        
        # Branch overpotentials from physical capacitances
        Vsp = qsp / self.Csp
        Vs = qs / self.Cs
        
        # Sub-network evaluations
        soc = self.f1_soc(qb)
        inv_rsp = self.f3_inv_rsp(soc)
        
        f2_input = torch.cat([qb, soc], dim=1)
        Vb = self.f2_ocv(f2_input) * self.V0
        
        # Kirchhoff's Current & Voltage Laws
        Vp = Vb - Vsp - Vs
        ip = Vp / self.Rp
        ib = u + ip
        isp = ib - Vsp * inv_rsp
        i_s = ib - Vs / self.Rs
        
        # Derivatives: dqb = -ib, dqsp = isp, dqs = is
        dx = torch.cat([-ib, isp, i_s], dim=1)
        return dx

    def forward_step(self, x: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One discrete Euler recurrence step: x_{k+1} = x_k + dt * dx/dt.
        Here dt = 1.0 s by default as per paper.
        :return: (next_x, terminal_voltage)
        """
        dx = self.compute_dx(x, u)
        next_x = x + dx
        
        # Compute terminal voltage at state next_x
        qb = next_x[:, 0:1]
        Vsp = next_x[:, 1:2] / self.Csp
        Vs = next_x[:, 2:3] / self.Cs
        soc = self.f1_soc(qb)
        Vb = self.f2_ocv(torch.cat([qb, soc], dim=1)) * self.V0
        
        Vt = Vb - Vsp - Vs
        return next_x, Vt

    def forward(self, current_seq: torch.Tensor, init_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward propagation across full time sequence.
        :param current_seq: Tensor of shape (batch_size, seq_len)
        :param init_state: Optional initial state tensor of shape (batch_size, 3)
        :return: (pred_voltages, states_trajectory)
                 pred_voltages shape: (batch_size, seq_len)
                 states_trajectory shape: (batch_size, seq_len + 1, 3)
        """
        batch_size, seq_len = current_seq.shape
        if init_state is None:
            x = self.x0_template.repeat(batch_size, 1)
        else:
            x = init_state
            
        pred_voltages = []
        states = [x]
        
        for k in range(seq_len):
            u_k = current_seq[:, k:k+1]
            x, vt = self.forward_step(x, u_k)
            pred_voltages.append(vt)
            states.append(x)
            
        V_pred = torch.cat(pred_voltages, dim=1)       # (B, seq_len)
        states_all = torch.stack(states, dim=1)        # (B, seq_len + 1, 3)
        return V_pred, states_all
