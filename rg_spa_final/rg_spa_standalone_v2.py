import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class StandaloneBattNN175(nn.Module):
    """Exact 175-parameter BattNN matching references/BattNN/BattNN.py bit-for-bit."""

    def __init__(self, seq_len=60):
        super().__init__()
        self.seq_len = seq_len
        self.V0 = torch.tensor(4.20, dtype=torch.float32)
        self.VEOD = torch.tensor(2.80, dtype=torch.float32)
        self.Rp = torch.tensor(10000.0, dtype=torch.float32)
        self.Rs = torch.tensor(0.0538926, dtype=torch.float32)
        self.Csp = torch.tensor(14.8223, dtype=torch.float32)
        self.Cs = torch.tensor(234.387, dtype=torch.float32)
        self.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        self.SOC = nn.Sequential(nn.Linear(1, 4), nn.Linear(4, 1), nn.Sigmoid())
        self.f = nn.Sequential(
            nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )
        self.g = nn.Sequential(
            nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1), nn.ReLU()
        )

    def dx(self, x, u):
        qb = x[:, 0:1]
        vsp = x[:, 1:2] / self.Csp
        vs = x[:, 2:3] / self.Cs
        soc = self.SOC(qb)
        rsp = self.g(soc)
        vb = self.f(torch.cat([qb, soc], dim=1)) * self.V0
        vp = vb - vsp - vs
        ip = vp / self.Rp
        ib = u.view(-1, 1) + ip
        isp = ib - vsp * rsp
        is_ = ib - vs / self.Rs
        return torch.cat([-ib, isp, is_], dim=1)

    def update_state(self, x, u):
        return x + self.dx(x, u)

    def output(self, x):
        qb = x[:, 0:1]
        vsp = x[:, 1:2] / self.Csp
        vs = x[:, 2:3] / self.Cs
        soc = self.SOC(qb)
        vb = self.f(torch.cat([qb, soc], dim=1)) * self.V0
        return vb - vsp - vs

    def predict(self, I_seq):
        x = self.init_x
        preds = []
        for t in range(I_seq.shape[1]):
            x = self.update_state(x, I_seq[:, t])
            preds.append(self.output(x))
        return torch.cat(preds, dim=1), x

    def boundary_loss(self, vp):
        return torch.mean(torch.relu(vp - self.V0)) + torch.mean(torch.relu(self.VEOD - vp))
