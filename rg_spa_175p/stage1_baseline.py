import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN

SEED = 42
SEQ_LEN = 60
torch.manual_seed(SEED)
np.random.seed(SEED)


class OfficialConfig:
    def __init__(self, batch_size=30, seq_len=60, epoch=200, lr=0.02):
        self.device = "cpu"
        self.V0 = 4.20
        self.VEOD = 2.80
        self.Rp = 10000.0
        self.Rs = 0.0538926
        self.Csp = 14.8223
        self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.epoch = epoch
        self.lr = lr
        self.weight_decay = 0.0005
        self.save_model = None


# 1. Build SPLIT_MANIFEST.csv (Source-train, Target-cal, Target-test)
manifest_rows = []
raw_rw3 = loadmat(BATTNN_DIR / "data/NASA11/Dis_RW3.mat")["re_discharge_data"]
nasa_train_I, nasa_train_V = [], []
nasa_test_I, nasa_test_V = [], []
for idx in range(min(100, raw_rw3.shape[1])):
    c = raw_rw3[0, idx][0][0, :SEQ_LEN].astype(np.float64)
    v = raw_rw3[0, idx][1][0, :SEQ_LEN].astype(np.float64)
    if len(c) < SEQ_LEN:
        continue
    if len(nasa_train_I) < 30:
        nasa_train_I.append(c); nasa_train_V.append(v)
        manifest_rows.append({"domain": "NASA11", "cell": "Dis_RW3", "cycle_id": f"RW3_c{idx}", "split": "source_train"})
    else:
        nasa_test_I.append(c); nasa_test_V.append(v)
        manifest_rows.append({"domain": "NASA11", "cell": "Dis_RW3", "cycle_id": f"RW3_c{idx}", "split": "source_test"})

for p in sorted((BATTNN_DIR / "data/LabData").glob("*.npy")):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if not m:
        continue
    cell, cyc = m.group(1), int(m.group(2))
    if cell in {"B1", "B2", "B3"} and 1 <= cyc <= 5:
        split = "target_cal"
    elif cell in {"B1", "B2", "B3", "B4", "B5", "B6"} and 6 <= cyc <= 20:
        split = "target_test"
    else:
        continue
    manifest_rows.append({"domain": "LabData", "cell": cell, "cycle_id": f"{cell}_c{cyc}", "split": split})

man_df = pd.DataFrame(manifest_rows)
# Code-level disjointness assertion
s_tr = set(man_df[man_df["split"] == "source_train"]["cycle_id"])
t_cal = set(man_df[man_df["split"] == "target_cal"]["cycle_id"])
t_te = set(man_df[man_df["split"] == "target_test"]["cycle_id"])
assert s_tr.isdisjoint(t_cal) and s_tr.isdisjoint(t_te) and t_cal.isdisjoint(t_te), "Split leakage detected!"
man_df.to_csv(OUT_DIR / "SPLIT_MANIFEST.csv", index=False)

# 2. Verify exact 175-parameter BattNN
cfg = OfficialConfig(batch_size=len(nasa_train_I), seq_len=SEQ_LEN, epoch=200, lr=0.02)
model = BattNN(cfg)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_params == 175, f"Expected 175 params, got {n_params}"

# 3. Train on Source-train (30 NASA RW3 cycles)
I_tr = torch.tensor(np.stack(nasa_train_I), dtype=torch.float32)
V_tr = torch.tensor(np.stack(nasa_train_V), dtype=torch.float32)
model.get_data(I_tr, V_tr)
model.train()

# 4. Evaluate on Source-test (remaining RW3 cycles)
I_te = torch.tensor(np.stack(nasa_test_I), dtype=torch.float32)
V_te = np.stack(nasa_test_V)
with torch.no_grad():
    model.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(len(I_te), 1)
    vp, _ = model.predict(I_te)
err_mv = (vp.numpy() - V_te) * 1000.0
mae_mv = float(np.mean(np.abs(err_mv)))
rmse_mv = float(np.sqrt(np.mean(err_mv ** 2)))
max_err_mv = float(np.max(np.abs(err_mv)))

# 5. Save frozen source checkpoint theta_s* and run metadata
torch.save({"model_state_dict": model.state_dict(), "n_params": n_params, "seed": SEED}, OUT_DIR / "theta_s_star_175p.pt")
git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
pd.DataFrame([{
    "stage": "Stage 1 - Baseline 175p BattNN",
    "git_commit": git_hash,
    "timestamp": datetime.now().isoformat(),
    "seed": SEED,
    "n_params": n_params,
    "source_train_cycles": len(nasa_train_I),
    "source_test_cycles": len(nasa_test_I),
    "source_test_mae_mv": mae_mv,
    "source_test_rmse_mv": rmse_mv,
    "source_test_max_err_mv": max_err_mv,
    "paper_table3_mae_mv": 40.0,
}]).to_csv(OUT_DIR / "stage1_baseline_results.csv", index=False)

print(f"\n=== STAGE 1 GATE ===")
print(f"Params: {n_params} | Source-test MAE: {mae_mv:.2f} mV | RMSE: {rmse_mv:.2f} mV | Max: {max_err_mv:.2f} mV (Paper Table III: ~40 mV)")
print(f"SPLIT_MANIFEST.csv rows: {len(man_df)} (source_train={len(s_tr)}, target_cal={len(t_cal)}, target_test={len(t_te)})")
