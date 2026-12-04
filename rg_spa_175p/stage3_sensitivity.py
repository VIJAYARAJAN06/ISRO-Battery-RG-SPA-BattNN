import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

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


ckpt = torch.load(OUT_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
cfg = OfficialConfig()
model = BattNN(cfg)
model.load_state_dict(ckpt["model_state_dict"])

man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
cal_rows = man[man["split"] == "target_cal"]

lab_files = {}
for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if m:
        lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
total_p = sum(p.numel() for _, p in trainable)
assert total_p == 175

accum_sens = np.zeros(total_p, dtype=np.float64)
for _, r in cal_rows.iterrows():
    arr = np.load(lab_files[r["cycle_id"]])
    I_seq = torch.tensor(np.abs(arr[0][:SEQ_LEN]), dtype=torch.float32).unsqueeze(0)
    V_seq = torch.tensor(arr[1][:SEQ_LEN], dtype=torch.float32).unsqueeze(0)
    model.zero_grad()
    model.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(1, 1)
    vp, _ = model.predict(I_seq)
    loss_i = torch.nn.functional.smooth_l1_loss(vp, V_seq, beta=0.02) + model.boundary_loss(vp)
    loss_i.backward()
    grads = np.concatenate([p.grad.detach().numpy().reshape(-1) for _, p in trainable])
    accum_sens += np.abs(grads)

mean_sens = accum_sens / len(cal_rows)

records = []
idx = 0
for name, p in trainable:
    subnet = "MLP_SOC" if name.startswith("SOC.") else ("MLP_f" if name.startswith("f.") else "MLP_g")
    for j in range(p.numel()):
        records.append({"param_idx": idx, "name": f"{name}[{j}]", "subnet": subnet, "sensitivity": float(mean_sens[idx])})
        idx += 1

df_rank = pd.DataFrame(records).sort_values("sensitivity", ascending=False).reset_index(drop=True)
df_rank["rank"] = np.arange(1, len(df_rank) + 1)
df_rank.to_csv(OUT_DIR / "stage3_sensitivity_ranking.csv", index=False)

print("=== STAGE 3 GATE: SENSITIVITY RANKING & SUBNETWORK BREAKDOWN ===")
for k in [18, 25, 35]:
    top = df_rank.head(k)["subnet"].value_counts().to_dict()
    print(f"Top k={k} ({k/175*100:.1f}%): {top}")
print("\nTop 10 most sensitive parameters:")
print(df_rank.head(10)[["rank", "name", "subnet", "sensitivity"]].to_string(index=False))
