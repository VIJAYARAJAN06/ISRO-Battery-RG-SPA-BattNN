"""
CUSTOM PHYSICS-INFORMED NEURAL NETWORK & MACHINE LEARNING ARCHITECTURES
=============================================================================
Built from scratch:
1. AdaptivePINN_BMS:
   Multi-head physics-informed recurrent battery network with:
   - Dynamic current direction embedding: d = tanh(u)
   - Strict monotonic SOC estimator (Head 1)
   - Phase-transition Open Circuit Voltage (OCV) network (Head 2)
   - Electrochemical Polarization Conductance network (Head 3)
   - Degradation State-of-Health (SOH) Head (Head 4)
   - Direct recursive discrete-time state-space ODE integration
2. CustomGRU_Model:
   Gated Recurrent Unit benchmark for sequence-to-sequence voltage modeling.
3. CustomMLP_Regressor:
   Fully connected feedforward regression baseline.
=============================================================================
"""

import torch
import torch.nn as nn
import numpy as np


class AdaptivePINN_BMS(nn.Module):
    """
    Custom Adaptive Physics-Informed Neural Network for Battery Management Systems.
    """
    def __init__(self, config):
        super(AdaptivePINN_BMS, self).__init__()
        self.device = getattr(config, 'device', 'cpu')
        
        # ECM Circuit Physics Parameters
        self.V0 = torch.tensor(getattr(config, 'V0', 4.2), device=self.device, dtype=torch.float32)
        self.VEOD = torch.tensor(getattr(config, 'VEOD', 3.0), device=self.device, dtype=torch.float32)
        self.Rp = torch.tensor(getattr(config, 'Rp', 6000.0), device=self.device, dtype=torch.float32)
        self.Rs_fresh = torch.tensor(getattr(config, 'Rs', 0.8), device=self.device, dtype=torch.float32)
        self.Csp = torch.tensor(getattr(config, 'Csp', 30.0), device=self.device, dtype=torch.float32)
        self.Cs = torch.tensor(getattr(config, 'Cs', 600.0), device=self.device, dtype=torch.float32)
        self.x0 = torch.tensor(getattr(config, 'x0', [8000.0, 0.0, 0.0]), device=self.device, dtype=torch.float32)
        self.dt = float(getattr(config, 'dt', 1.0))

        # Head 1: Bulk Charge -> Monotonic State of Charge (SOC) [1 -> 6 -> 1]
        self.net_soc = nn.Sequential(
            nn.Linear(1, 6),
            nn.Tanh(),
            nn.Linear(6, 1),
            nn.Sigmoid()
        )

        # Head 2: (Charge, SOC, Current Direction) -> Open Circuit Voltage (Vb) [3 -> 12 -> 12 -> 1]
        self.net_ocv = nn.Sequential(
            nn.Linear(3, 12),
            nn.ReLU(),
            nn.Linear(12, 12),
            nn.ReLU(),
            nn.Linear(12, 1),
            nn.Sigmoid()
        )

        # Head 3: SOC -> Polarization Conductance (1/Rsp) [1 -> 8 -> 1]
        self.net_diff = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Softplus()  # Strictly positive conductance
        )

        # Head 4: Aging Indicator (eta) -> SOH Capacity Factor & Resistance Scale
        self.net_aging = nn.Sequential(
            nn.Linear(1, 6),
            nn.Tanh(),
            nn.Linear(6, 2)
        )

        # Optimizer & Scheduler
        self.lr = getattr(config, 'lr', 0.015)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=1e-4)

    def get_aging_factors(self, eta):
        raw = self.net_aging(eta)
        alpha_cap = torch.sigmoid(raw[:, 0:1])          # Capacity retention SOH ∈ (0, 1]
        alpha_res = 1.0 + torch.relu(raw[:, 1:2])       # Resistance growth factor ≥ 1.0
        return alpha_cap, alpha_res

    def ecm_step(self, x, u, Rs_aged):
        """
        Calculates state derivatives and terminal voltage based on ECM ODE.
        """
        qb = x[:, 0:1]
        qsp = x[:, 1:2]
        qs = x[:, 2:3]

        Vs = qs / self.Cs
        Vsp = qsp / self.Csp

        # SOC prediction
        soc = self.net_soc(qb)

        # Current direction embedding: d = tanh(u)
        curr_dir = torch.tanh(u.view(-1, 1))

        # Open circuit voltage
        ocv_in = torch.cat([qb, soc, curr_dir], dim=1)
        Vb = self.net_ocv(ocv_in) * self.V0

        # Polarization conductance
        inv_rsp = self.net_diff(soc)

        # Circuit currents
        Vp = Vb - Vsp - Vs
        ip = Vp / self.Rp
        ib = u.view(-1, 1) + ip
        isp = ib - Vsp * inv_rsp
        i_s = ib - Vs / Rs_aged

        # State updates: Euler integration
        dx = torch.cat([-ib, isp, i_s], dim=1)
        x_next = x + dx * self.dt

        # Terminal voltage
        V_term = Vb - Vsp - Vs
        return V_term, x_next, soc

    def simulate(self, current_sequence, eta=None):
        """
        Pure numerical simulation over a time-series current sequence.
        Returns full telemetry arrays without generating any images.
        """
        batch_size = current_sequence.shape[0]
        steps = current_sequence.shape[1]

        if eta is None:
            eta = torch.zeros((batch_size, 1), device=self.device, dtype=torch.float32)

        alpha_cap, alpha_res = self.get_aging_factors(eta)
        Rs_aged = self.Rs_fresh * alpha_res

        # Initial state scaled by capacity factor
        x0_batch = self.x0.repeat(batch_size, 1)
        qb_init = x0_batch[:, 0:1] * alpha_cap
        x = torch.cat([qb_init, x0_batch[:, 1:]], dim=1)

        v_telemetry = []
        soc_telemetry = []
        state_telemetry = [x]

        for t in range(steps):
            u = current_sequence[:, t]
            v_t, x, soc_t = self.ecm_step(x, u, Rs_aged)
            v_telemetry.append(v_t)
            soc_telemetry.append(soc_t)
            state_telemetry.append(x)

        v_pred = torch.cat(v_telemetry, dim=1)
        soc_pred = torch.cat(soc_telemetry, dim=1)
        states = torch.stack(state_telemetry, dim=1)

        return {
            "voltage": v_pred,
            "soc": soc_pred,
            "states": states,
            "soh": alpha_cap,
            "rs_multiplier": alpha_res
        }


class CustomGRU_Model(nn.Module):
    """
    Gated Recurrent Unit (GRU) ML Sequence Model.
    """
    def __init__(self, input_dim=1, hidden_dim=24, num_layers=2):
        super(CustomGRU_Model, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(-1)
        out, _ = self.gru(x)
        out = self.fc(out)
        return out.squeeze(-1)


class CustomMLP_Regressor(nn.Module):
    """
    Dense Multi-Layer Perceptron (MLP) Baseline.
    """
    def __init__(self, seq_len=60, hidden_dim=64):
        super(CustomMLP_Regressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, seq_len)
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        return self.net(x)
