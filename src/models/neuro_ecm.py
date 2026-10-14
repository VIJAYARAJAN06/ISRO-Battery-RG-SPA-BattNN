"""
NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-ion Battery.

Reference:
    Souris Sahu, Sirjan Acharya, Rashi Dutt, and Amit Acharyya (IIT Hyderabad)
    2025 23rd IEEE Interregional NEWCAS Conference, pp. 626-630.

Architecture:
    Stage 1: LSTM for SOC estimation:
        xi(t) = g1(I, t)
        Input size = 2 ([Current, Time]), hidden size = 128, num layers = 4.
        Output: scalar SOC in [0, 1].
        Trained with Adam (lr=0.00015) using MSE loss for 100 epochs.

    Stage 2: MLP sub-networks for ECM parameter estimation:
        g2(I, xi(t)) -> Vb(t) (Open-Circuit Voltage)
            Linear(2 -> 8) + ReLU
            Linear(8 -> 8) + ReLU
            Linear(8 -> 1) + Sigmoid (scaled to V0)
            
        g3(xi(t)) -> 1 / R1 (Reciprocal resistance / conductance)
            Linear(1 -> 8) + ReLU
            Linear(8 -> 4) + ReLU
            Linear(4 -> 1) + ReLU

    Circuit Physics (2-RC Model):
        Vt(t) = Vb(t) - I(t)*R0 - V1(t) - V2(t)
        Fixed parameters (empirical parameter sweep from paper):
            R0 = 0.05 Ohm
            R2 = 0.008 Ohm
            C1 = 280 F
            C2 = 16 F
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional

class NeuroECM_LSTM_SOC(nn.Module):
    """
    Stage 1: 4-layer LSTM network for estimating State of Charge (SOC).
    Input features: [Current I, Time t]
    Output: scalar SOC xi(t)
    """
    def __init__(self, input_size: int = 2, hidden_size: int = 128, num_layers: int = 4):
        super(NeuroECM_LSTM_SOC, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Tensor of shape (batch_size, seq_len, 2)
        :return: SOC tensor of shape (batch_size, seq_len)
        """
        out, _ = self.lstm(x)             # (batch_size, seq_len, 128)
        soc = self.fc(out)                # (batch_size, seq_len, 1)
        soc = self.sigmoid(soc).squeeze(-1) # (batch_size, seq_len) in [0, 1]
        return soc


class NeuroECM_MLP_Physics(nn.Module):
    """
    Stage 2: Physics-constrained MLP networks predicting Vb (OCV) and 1/R1 (conductance),
    integrated into the 2-RC discrete state update.
    """
    def __init__(
        self,
        V0: float = 4.2,
        R0: float = 0.05,
        R2: float = 0.008,
        C1: float = 280.0,
        C2: float = 16.0,
        dt: float = 1.0,
        device: str = "cpu"
    ):
        super(NeuroECM_MLP_Physics, self).__init__()
        self.device = torch.device(device)
        self.V0 = float(V0)
        self.dt = float(dt)
        
        # Register fixed physical parameters as buffers
        self.register_buffer("R0", torch.tensor(R0, dtype=torch.float32, device=self.device))
        self.register_buffer("R2", torch.tensor(R2, dtype=torch.float32, device=self.device))
        self.register_buffer("C1", torch.tensor(C1, dtype=torch.float32, device=self.device))
        self.register_buffer("C2", torch.tensor(C2, dtype=torch.float32, device=self.device))
        
        # g2: [Current I, SOC xi] -> Vb
        self.g2_ocv = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
        # g3: [SOC xi] -> 1 / R1
        self.g3_inv_r1 = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.ReLU()
        )
        
        self.to(self.device)

    def forward(self, current_seq: torch.Tensor, soc_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes terminal voltage following Paper A (Fig. 2 & Section II-B).
        State vector theta^k = [I^k, I1^k, I2^k]
        At step k:
            Vb^k = g2(I^k, xi^k) * V0
            inv_R1^k = g3(xi^k)
            V1^k = I1^k * R1 = I1^k / inv_R1^k
            V2^k = I2^k * R2
            Vt^k = Vb^k - I^k * R0 - V1^k - V2^k
            
            Next capacitor currents:
            I1^{k+1} = I^k - (I1^k * dt) / (R1 * C1) = I^k - I1^k * (inv_R1^k / C1) * dt
            I2^{k+1} = I^k - (I2^k * dt) / (R2 * C2)
        """
        batch_size, seq_len = current_seq.shape
        
        # State: capacitor currents I1, I2 initialized to 0
        I1 = torch.zeros(batch_size, 1, device=self.device)
        I2 = torch.zeros(batch_size, 1, device=self.device)
        
        pred_vt = []
        v1_list = []
        v2_list = []
        
        # Exact discrete state matrices (Zero-Order Hold / Exponential update)
        # Prevents numerical divergence when dt > R*C:
        # a = exp(-dt / tau), b = (1 - a)
        tau2 = self.R2 * self.C2
        a2 = torch.exp(-self.dt / tau2)
        
        for k in range(seq_len):
            ik = current_seq[:, k:k+1]       # (B, 1)
            sock = soc_seq[:, k:k+1]         # (B, 1)
            
            # Predict OCV Vb and dynamic resistance R1 = 1 / inv_r1
            g2_in = torch.cat([ik, sock], dim=1)
            Vb = self.g2_ocv(g2_in) * self.V0  # (B, 1)
            inv_r1 = self.g3_inv_r1(sock)     # (B, 1)
            inv_r1_clamped = torch.clamp(inv_r1, min=1e-3, max=1e2)
            r1 = 1.0 / inv_r1_clamped
            
            # Exact exponential transition factor for dynamic RC1
            tau1 = r1 * self.C1
            a1 = torch.exp(-self.dt / tau1)
            
            # Voltage drops across branches (Fig. 1 & 2):
            V1 = I1 * r1
            V2 = I2 * self.R2
            
            # Terminal voltage
            vt_k = Vb - ik * self.R0 - V1 - V2
            pred_vt.append(vt_k)
            v1_list.append(V1)
            v2_list.append(V2)
            
            # Exact stable recurrence: I_k+1 = a * I_k + (1 - a) * ik
            I1 = a1 * I1 + (1.0 - a1) * ik
            I2 = a2 * I2 + (1.0 - a2) * ik
            
        pred_vt_tensor = torch.cat(pred_vt, dim=1) # (B, seq_len)
        return pred_vt_tensor, torch.cat(v1_list, dim=1), torch.cat(v2_list, dim=1)


class NeuroECM(nn.Module):
    """
    Complete Two-Stage Fusion Model:
    Combines LSTM SOC Estimator with Physics-constrained MLPs.
    """
    def __init__(self, V0: float = 4.2, device: str = "cpu"):
        super(NeuroECM, self).__init__()
        self.device = torch.device(device)
        self.stage1_lstm = NeuroECM_LSTM_SOC()
        self.stage2_mlp = NeuroECM_MLP_Physics(V0=V0, device=device)
        self.to(self.device)

    def forward(self, current_seq: torch.Tensor, time_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        :param current_seq: Shape (batch_size, seq_len)
        :param time_seq: Shape (batch_size, seq_len)
        :return: (pred_voltage, pred_soc)
        """
        lstm_in = torch.stack([current_seq, time_seq], dim=-1) # (B, seq_len, 2)
        soc = self.stage1_lstm(lstm_in)                         # (B, seq_len)
        vt, _, _ = self.stage2_mlp(current_seq, soc)            # (B, seq_len)
        return vt, soc
