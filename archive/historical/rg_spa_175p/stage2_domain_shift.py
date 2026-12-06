import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN

SEQ_LEN = 60


class OfficialConfig:
    def __init__(self, batch_size=1, seq_len=60):
        self.device = "cpu"
        self.V0 = 4.20; self.VEOD = 2.80
        self.Rp = 10000.0; self.Rs = 0.0538926; self.Csp = 14.8223; self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = batch_size; self.seq_len = seq_len
        self.epoch = 1; self.lr = 0.02; self.weight_decay = 0.0005; self.save_model = None


ckpt = torch.load(OUT_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
cfg = OfficialConfig()
model = BattNN(cfg)
model.load_state_dict(ckpt["model_state_dict"])

man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
s1 = pd.read_csv(OUT_DIR / "stage1_baseline_results.csv").iloc[0]
source_mae_mv = float(s1["source_test_mae_mv"])

# Load LabData cycles by (cell, cycle_id)
lab_files = {}
for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if m:
        lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

rows = []
for split in ["target_cal", "target_test"]:
    sub = man[man["split"] == split]
    for _, r in sub.iterrows():
        arr = np.load(lab_files[r["cycle_id"]])
        I = np.abs(arr[0][:SEQ_LEN].astype(np.float32))
        V = arr[1][:SEQ_LEN].astype(np.float64)
        with torch.no_grad():
            model.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(1, 1)
            vp, _ = model.predict(torch.tensor(I).unsqueeze(0))
        err_mv = (vp.numpy().reshape(-1) - V) * 1000.0
        rows.append({
            "split": split, "cell": r["cell"], "cycle_id": r["cycle_id"],
            "mae_mv": float(np.mean(np.abs(err_mv))),
            "rmse_mv": float(np.sqrt(np.mean(err_mv ** 2))),
            "max_err_mv": float(np.max(np.abs(err_mv))),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "stage2_domain_shift_per_cycle.csv", index=False)

summary = df.groupby(["split", "cell"]).agg(
    n_cycles=("cycle_id", "count"),
    mae_mv=("mae_mv", "mean"),
    rmse_mv=("rmse_mv", "mean"),
    max_err_mv=("max_err_mv", "max"),
).reset_index()
summary.to_csv(OUT_DIR / "stage2_domain_shift_summary.csv", index=False)

te_maes = df[df["split"] == "target_test"]["mae_mv"].values
u_stat, p_h1 = mannwhitneyu(te_maes, np.full(len(te_maes), source_mae_mv), alternative="greater")
print("=== STAGE 2 GATE: ZERO-SHOT DOMAIN SHIFT (theta_s*) ===")
print(f"Source-test MAE (NASA RW3): {source_mae_mv:.2f} mV")
print(f"Target-cal  MAE (LabData):  {df[df['split']=='target_cal']['mae_mv'].mean():.2f} mV")
print(f"Target-test MAE (LabData):  {te_maes.mean():.2f} mV (Domain gap: +{te_maes.mean() - source_mae_mv:.2f} mV, H1 p={p_h1:.2e})")
print("\nPer-cell summary:")
print(summary.to_string(index=False))
