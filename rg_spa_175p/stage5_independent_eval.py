import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN

SEQ_LEN = 60


class OfficialConfig:
    def __init__(self):
        self.device = "cpu"
        self.V0 = 4.20; self.VEOD = 2.80
        self.Rp = 10000.0; self.Rs = 0.0538926; self.Csp = 14.8223; self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = 1; self.seq_len = SEQ_LEN
        self.epoch = 1; self.lr = 0.02; self.weight_decay = 0.0005; self.save_model = None


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = BattNN(OfficialConfig())
    m.load_state_dict(ckpt["model_state_dict"])
    return m


def eval_cycles(model, I_list, V_list):
    maes, rmses, maxs, viols = [], [], [], 0
    with torch.no_grad():
        for I_arr, V_arr in zip(I_list, V_list):
            model.init_x = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32).repeat(1, 1)
            vp, _ = model.predict(torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0))
            vp_np = vp.numpy().reshape(-1)
            err_mv = (vp_np - V_arr) * 1000.0
            maes.append(float(np.mean(np.abs(err_mv))))
            rmses.append(float(np.sqrt(np.mean(err_mv ** 2))))
            maxs.append(float(np.max(np.abs(err_mv))))
            viols += int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))
    return float(np.mean(maes)), float(np.mean(rmses)), float(np.max(maxs)), viols


m_zero = load_model(OUT_DIR / "theta_s_star_175p.pt")
m_rgspa = load_model(OUT_DIR / "theta_t_star_175p.pt")

# 1. target_test (LabData B1-B5, c6-20)
man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
te_rows = man[man["split"] == "target_test"]
lab_files = {}
for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if m:
        lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

I_te = [np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN].astype(np.float32)) for _, r in te_rows.iterrows()]
V_te = [np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN].astype(np.float64) for _, r in te_rows.iterrows()]

# 2. New unseen dataset (NASA11 Dis_RW4, RW5, RW6)
I_unseen, V_unseen = [], []
for rw in ["Dis_RW4.mat", "Dis_RW5.mat", "Dis_RW6.mat"]:
    raw = loadmat(BATTNN_DIR / "data/NASA11" / rw)["re_discharge_data"]
    for idx in range(min(100, raw.shape[1])):
        c = raw[0, idx][0][0, :SEQ_LEN].astype(np.float32)
        v = raw[0, idx][1][0, :SEQ_LEN].astype(np.float64)
        if len(c) == SEQ_LEN:
            I_unseen.append(c); V_unseen.append(v)

rows = []
for ds_name, I_l, V_l in [
    ("target_test (LabData B1-B5 c6-20)", I_te, V_te),
    ("held_out_same_domain (NASA11 RW4-RW6)", I_unseen, V_unseen),
]:
    for m_name, mod in [("Zero-shot (theta_s*)", m_zero), ("RG-SPA (theta_t*, k=35)", m_rgspa)]:
        mae, rmse, mx, v_cnt = eval_cycles(mod, I_l, V_l)
        rows.append({"dataset": ds_name, "model": m_name, "n_cycles": len(I_l), "mae_mv": mae, "rmse_mv": rmse, "max_err_mv": mx, "boundary_violations": v_cnt})

df_out = pd.DataFrame(rows)
df_out.to_csv(OUT_DIR / "stage5_independent_eval.csv", index=False)
print("=== STAGE 5 GATE: SINGLE-PASS INDEPENDENT EVALUATION ===")
print(df_out.to_string(index=False))
