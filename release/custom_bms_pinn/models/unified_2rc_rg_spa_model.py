"""
====================================================================================================================
           UNIFIED ADVANCED BATTERY MODEL: 2-RC DUAL-POLARIZATION PINN + RG-SPA SPARSE ADAPTATION
====================================================================================================================
Rigorous Electrochemical Physics & Sparse Parameter Sensitivity Engine:
1. 2-RC Battery Equivalent Circuit State-Space:
   - State: x(t) = [q_bulk(t), V_fast(t), V_slow(t)]^T
   - V_fast: Fast charge-transfer double-layer polarization (R1, C1, tau1 ~ 1.5s)
   - V_slow: Solid-state concentration diffusion polarization (R2, C2, tau2 ~ 35s)
   - Dynamic internal resistance R0
   - Strict Monotonic Coulomb Counting: SOC(t) = qb(t) / Q_max
   - V_terminal(t) = V_ocv(SOC, I) - V_fast(t) - V_slow(t) - I(t) * R0

2. Neural OCV & Conductance Heads (P = 175 Parameters):
   - MLP_soc: [1 -> 4 -> 1] (13 params)
   - MLP_ocv: [2 -> 8 -> 8 -> 1] (105 params)
   - MLP_cond: [1 -> 8 -> 4 -> 1] (57 params)

3. RG-SPA (Residual-Guided Sparse Parameter Adaptation Engine):
   - Evaluates point-wise terminal voltage residuals: r(i, t) = V_meas(i, t) - V_pred(i, t; theta_s)
   - Computes first-order absolute parameter sensitivities: s_j = (1 / N) * sum |dL / d theta_j|
   - Generates Top-k Sparse Mask: M_j = 1 for top k sensitive parameters (k <= 18 to 35, <= 20%), 0 otherwise
   - Constrained Anchor Optimization: min L_target + lambda_anchor * ||M * (theta - theta_s)||^2
====================================================================================================================
"""

import torch
import torch.nn as nn
import numpy as np


class Battery2RC_PINN(nn.Module):
    """
    Dual-Polarization (2-RC) Physics-Informed Battery Model with Modular Neural Parameterization.
    """
    def __init__(self, V0=4.20, Q_nominal_C=8000.0, dt=1.0):
        super(Battery2RC_PINN, self).__init__()
        self.dt = float(dt)
        self.V0 = float(V0)
        self.Q_max = float(Q_nominal_C)

        # Physical 2-RC Circuit Parameters
        self.R0 = nn.Parameter(torch.tensor(0.025, dtype=torch.float32))
        self.R1 = float(0.012)
        self.C1 = float(120.0)
        self.R2 = float(0.028)
        self.C2 = float(1200.0)

        # Head 1: Monotonic State of Charge (SOC) Head [1 -> 4 -> 1] (13 params)
        self.mlp_soc = nn.Sequential(
            nn.Linear(1, 4),
            nn.Tanh(),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )

        # Head 2: Non-Linear Open Circuit Potential (OCV) [2 -> 8 -> 8 -> 1] (105 params)
        self.mlp_ocv = nn.Sequential(
            nn.Linear(2, 8),
            nn.Tanh(),
            nn.Linear(8, 8),
            nn.Tanh(),
            nn.Linear(8, 1)
        )

        # Head 3: Dynamic Polarization Conductance [1 -> 8 -> 4 -> 1] (57 params)
        self.mlp_cond = nn.Sequential(
            nn.Linear(1, 8),
            nn.Tanh(),
            nn.Linear(8, 4),
            nn.Tanh(),
            nn.Linear(4, 1),
            nn.Softplus()
        )

        self._init_physical_weights()

    def _init_physical_weights(self):
        """Enforces physical positive bounds on initial forward mapping."""
        for name, p in self.named_parameters():
            if 'mlp_ocv.4.bias' in name:
                nn.init.constant_(p, 3.8 / self.V0)
            elif p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, current_sequence, q0=None):
        """
        Integrates continuous 2-RC state equations across discrete sequence time steps.
        Input: current_sequence [1, seq_len]
        """
        N = current_sequence.shape[1]
        device = current_sequence.device

        if q0 is None:
            q0 = self.Q_max

        qb = torch.tensor(float(q0), device=device)
        v1 = torch.tensor(0.0, device=device)
        v2 = torch.tensor(0.0, device=device)

        alpha1 = float(np.exp(-self.dt / (self.R1 * self.C1)))
        alpha2 = float(np.exp(-self.dt / (self.R2 * self.C2)))

        v_pred = []
        soc_pred = []
        v1_pred = []
        v2_pred = []

        for t in range(N):
            u_t = current_sequence[0, t].unsqueeze(0)  # [1]

            # Fast and Slow RC Polarization Updates
            v1 = alpha1 * v1 + (1.0 - alpha1) * (u_t * self.R1)
            v2 = alpha2 * v2 + (1.0 - alpha2) * (u_t * self.R2)

            # Monotonic Coulomb Tracking
            qb = qb - u_t * self.dt
            soc_raw = torch.clamp(qb / self.Q_max, 0.0, 1.0)
            soc_neural = self.mlp_soc(soc_raw.view(1, 1)).view(1)

            # Dynamic Conductance
            cond = self.mlp_cond(soc_neural.view(1, 1)).view(1)
            pol_adj = (v1 + v2) * (1.0 + 0.05 * cond)

            # Open Circuit Voltage
            ocv_in = torch.cat([soc_neural, torch.tanh(u_t / 2.0)]).view(1, 2)
            v_ocv = (self.mlp_ocv(ocv_in).view(1) * self.V0)

            # Terminal Voltage: V = V_ocv - V_pol - I * R0
            v_term = v_ocv - pol_adj - (u_t * torch.abs(self.R0))

            v_pred.append(v_term.squeeze())
            soc_pred.append(soc_neural.squeeze())
            v1_pred.append(v1.squeeze())
            v2_pred.append(v2.squeeze())

        return {
            "v_pred": torch.stack(v_pred).view(1, N),
            "soc": torch.stack(soc_pred).view(1, N),
            "v1": torch.stack(v1_pred).view(1, N),
            "v2": torch.stack(v2_pred).view(1, N)
        }


class RG_SPA_Engine:
    """
    Residual-Guided Sparse Parameter Adaptation (RG-SPA) Controller.
    Computes first-order parameter sensitivities and updates only top-k parameters under an L2 anchor.
    """
    def __init__(self, model: Battery2RC_PINN, k_sparse=25, lambda_anchor=0.002):
        self.model = model
        self.k_sparse = k_sparse
        self.lambda_anchor = lambda_anchor
        self.source_weights = {}
        self.active_mask = {}

    def snapshot_source_weights(self):
        """Freezes source pre-trained weights as the physical anchor."""
        for name, param in self.model.named_parameters():
            self.source_weights[name] = param.detach().clone()

    def compute_sensitivities_and_mask(self, I_cal, V_cal, q0=None):
        """
        Evaluates terminal voltage prediction residuals on calibration split
        and accumulates first-order parameter sensitivities: s_j = (1 / N) * sum |dL / d theta_j|.
        """
        self.model.zero_grad()
        out = self.model(I_cal, q0=q0)
        loss = torch.nn.functional.mse_loss(out["v_pred"], V_cal)
        loss.backward()

        sensitivity_list = []
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_abs = torch.abs(param.grad)
                flat_grad = grad_abs.view(-1)
                for idx, g_val in enumerate(flat_grad):
                    sensitivity_list.append((float(g_val.item()), name, idx))

        sensitivity_list.sort(key=lambda x: x[0], reverse=True)
        top_k_indices = set((item[1], item[2]) for item in sensitivity_list[:self.k_sparse])

        self.active_mask = {}
        for name, param in self.model.named_parameters():
            mask_tensor = torch.zeros_like(param)
            flat_mask = mask_tensor.view(-1)
            for idx in range(flat_mask.numel()):
                if (name, idx) in top_k_indices:
                    flat_mask[idx] = 1.0
            self.active_mask[name] = mask_tensor

        active_count = sum(m.sum().item() for m in self.active_mask.values())
        total_count = sum(m.numel() for m in self.active_mask.values())
        print(f"  [RG-SPA MASK] Active Parameters: {int(active_count)} / {total_count} ({active_count / total_count * 100:.1f}%)")
        return self.active_mask

    def adapt_sparse_parameters(self, I_cal, V_cal, q0=None, epochs=80, lr=0.008):
        """
        Optimizes only active parameters while applying L2 anchor penalty to source manifold.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        for ep in range(epochs):
            optimizer.zero_grad()
            out = self.model(I_cal, q0=q0)
            loss_pred = torch.nn.functional.mse_loss(out["v_pred"], V_cal)

            anchor_loss = 0.0
            for name, param in self.model.named_parameters():
                if name in self.source_weights:
                    diff = param - self.source_weights[name]
                    anchor_loss += torch.sum((diff * self.active_mask[name]) ** 2)

            total_loss = loss_pred + self.lambda_anchor * anchor_loss
            total_loss.backward()

            for name, param in self.model.named_parameters():
                if param.grad is not None and name in self.active_mask:
                    param.grad.data.mul_(self.active_mask[name])

            optimizer.step()
