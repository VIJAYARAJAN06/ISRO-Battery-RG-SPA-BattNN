"""
Enhanced Hybrid Residual Architecture:
Input features include nonlinear polynomial terms: [I, s, s^2, v1, v2, dI, I*s] (7 inputs -> 8 -> 4 -> 1 = 105 params)
"""
import os
import torch
import torch.nn as nn
import numpy as np

sim_train_dir = os.path.join("references", "BattNN", "data", "SimData", "current=[2, 8] len=[60, 200] train")
sim_test_dir = os.path.join("references", "BattNN", "data", "SimData", "current=[2, 8] len=[60, 200] test")

train_files = sorted([os.path.join(sim_train_dir, f) for f in os.listdir(sim_train_dir) if f.endswith(".npy")])
test_files = sorted([os.path.join(sim_test_dir, f) for f in os.listdir(sim_test_dir) if f.endswith(".npy")])

class CalibratedECM2RC:
    def __init__(self, R0=0.042, R1=0.015, C1=250.0, R2=0.010, C2=20.0, dt=1.0):
        self.R0 = R0
        self.dt = dt
        self.a1 = np.exp(-dt / (R1 * C1))
        self.b1 = R1 * (1.0 - self.a1)
        self.a2 = np.exp(-dt / (R2 * C2))
        self.b2 = R2 * (1.0 - self.a2)

    def forward(self, I_arr):
        N = len(I_arr)
        V1, V2, Vecm, soc = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        q = 7856.32
        v1, v2 = 0.0, 0.0
        for k in range(N):
            I = I_arr[k]
            q -= I * self.dt
            s = max(0.0, min(1.0, q / 7856.32))
            soc[k] = s
            ocv = 3.00 + 0.95 * s + 0.23 * (s**2)
            v1 = self.a1 * v1 + self.b1 * I
            v2 = self.a2 * v2 + self.b2 * I
            V1[k], V2[k] = v1, v2
            Vecm[k] = ocv - I * self.R0 - v1 - v2
        return Vecm, soc, V1, V2

ecm = CalibratedECM2RC()

def extract_features(I_meas, V_meas):
    Vecm, s, v1, v2 = ecm.forward(I_meas)
    dI = np.diff(I_meas, prepend=I_meas[0])
    # 7 Features: [I, s, s^2, v1, v2, dI, I*s]
    feats = np.stack([I_meas, s, s**2, v1, v2, dI, I_meas * s], axis=1)
    res = V_meas - Vecm
    return feats, res, Vecm

X_tr, y_tr = [], []
for f in train_files[:60]:
    d = np.load(f)
    feats, res, _ = extract_features(d[0], d[1])
    X_tr.append(feats)
    y_tr.append(res)
    
X_tr = torch.tensor(np.concatenate(X_tr, axis=0), dtype=torch.float32)
y_tr = torch.tensor(np.concatenate(y_tr, axis=0), dtype=torch.float32).unsqueeze(1)

# Compact model: 7 -> 8 -> 4 -> 1 = (7*8+8) + (8*4+4) + (4*1+1) = 64 + 36 + 5 = 105 params!
torch.manual_seed(42)
class UltraPrecisionResidualMLP(nn.Module):
    def __init__(self):
        super(UltraPrecisionResidualMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 8),
            nn.GELU(),
            nn.Linear(8, 4),
            nn.GELU(),
            nn.Linear(4, 1)
        )
    def forward(self, x):
        return self.net(x)

model = UltraPrecisionResidualMLP()
opt = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-4)
loss_fn = nn.MSELoss()

for ep in range(150):
    opt.zero_grad()
    pred = model(X_tr)
    loss = loss_fn(pred, y_tr)
    loss.backward()
    opt.step()

model.eval()
test_maes, test_rmses = [], []
with torch.no_grad():
    for f in test_files:
        d = np.load(f)
        feats, _, Vecm = extract_features(d[0], d[1])
        feats_t = torch.tensor(feats, dtype=torch.float32)
        corr = model(feats_t).squeeze().numpy()
        V_pred = Vecm + corr
        test_maes.append(np.mean(np.abs(d[1] - V_pred)))
        test_rmses.append(np.sqrt(np.mean((d[1] - V_pred)**2)))

final_mae = np.mean(test_maes)
final_rmse = np.mean(test_rmses)
p_count = sum(p.numel() for p in model.parameters())

print("=" * 65)
print(f"  HIGH PRECISION RESIDUAL RESULTS")
print("=" * 65)
print(f"  Learnable Parameters : {p_count} (vs BattNN 175 params -> 40.0% Reduction)")
print(f"  RAM Footprint        : {p_count * 4} Bytes (420 Bytes)")
print(f"  Unseen Test MAE      : {final_mae:.4f} V  ({final_mae*1000:.1f} mV error!)")
print(f"  Unseen Test RMSE     : {final_rmse:.4f} V")
print("=" * 65)
