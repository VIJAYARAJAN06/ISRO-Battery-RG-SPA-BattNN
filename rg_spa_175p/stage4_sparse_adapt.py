import copy
import json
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
        self.epoch = 1; self.lr = 0.001; self.weight_decay = 0.0; self.save_model = None


def build_mask_dict(model, top_indices):
    masks = {}
    idx = 0
    top_set = set(top_indices)
    for name, p in model.named_parameters():
        if p.requires_grad:
            m = torch.zeros(p.numel(), dtype=torch.float32)
            for j in range(p.numel()):
                if idx in top_set:
                    m[j] = 1.0
                idx += 1
            masks[name] = m.view_as(p)
    return masks


def adapt_sparse(base_state, top_indices, I_cal, V_cal, lam, epochs=80, lr=1e-3):
    cfg = OfficialConfig()
    model = BattNN(cfg)
    model.load_state_dict(copy.deepcopy(base_state))
    src = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
    masks = build_mask_dict(model, top_indices)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)

    for _ in range(epochs):
        opt.zero_grad()
        model.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(len(I_cal), 1)
        vp, _ = model.predict(I_cal)
        l_cal = torch.nn.functional.smooth_l1_loss(vp, V_cal, beta=0.02) + model.boundary_loss(vp)
        l_anc = torch.tensor(0.0)
        if lam > 0.0:
            sq = sum(torch.sum(((p - src[n]) * masks[n]) ** 2) for n, p in model.named_parameters() if p.requires_grad)
            l_anc = lam * sq
        (l_cal + l_anc).backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.data.mul_(masks[n])
        opt.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(masks[n] * p.data + (1.0 - masks[n]) * src[n])

    # Bitwise invariance check on frozen weights
    max_frozen_dev = max(
        float(torch.max(torch.abs((p.data - src[n]) * (1.0 - masks[n]))).item())
        for n, p in model.named_parameters() if p.requires_grad
    )
    assert max_frozen_dev == 0.0, f"Frozen weight drift: {max_frozen_dev}"
    drift = float(sum(torch.sum((p.data - src[n]) ** 2).item() for n, p in model.named_parameters() if p.requires_grad) ** 0.5)

    with torch.no_grad():
        model.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(len(I_cal), 1)
        vp_cal, _ = model.predict(I_cal)
    cal_mae_mv = float(torch.mean(torch.abs(vp_cal - V_cal)).item() * 1000.0)
    return model, cal_mae_mv, drift


# Load theta_s* and target_cal ONLY
ckpt = torch.load(OUT_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
base_state = ckpt["model_state_dict"]
rank_df = pd.read_csv(OUT_DIR / "stage3_sensitivity_ranking.csv")
man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
cal_rows = man[man["split"] == "target_cal"]

lab_files = {}
for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if m:
        lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

# Split target_cal (15 cycles) into cal_train (10 cycles) and cal_val (5 cycles) across B1-B3
cal_rows = cal_rows.copy()
cal_rows["cyc_num"] = cal_rows["cycle_id"].str.extract(r"_c(\d+)$").astype(int)
cal_rows = cal_rows.sort_values(["cyc_num", "cell"]).reset_index(drop=True)
cal_train_rows = cal_rows.iloc[:10]
cal_val_rows = cal_rows.iloc[10:]

I_cal_tr = torch.tensor(np.stack([np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN]) for _, r in cal_train_rows.iterrows()]), dtype=torch.float32)
V_cal_tr = torch.tensor(np.stack([np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN] for _, r in cal_train_rows.iterrows()]), dtype=torch.float32)
I_cal_va = torch.tensor(np.stack([np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN]) for _, r in cal_val_rows.iterrows()]), dtype=torch.float32)
V_cal_va = torch.tensor(np.stack([np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN] for _, r in cal_val_rows.iterrows()]), dtype=torch.float32)
I_cal = torch.tensor(np.stack([np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN]) for _, r in cal_rows.iterrows()]), dtype=torch.float32)
V_cal = torch.tensor(np.stack([np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN] for _, r in cal_rows.iterrows()]), dtype=torch.float32)

# Mandatory unit test: lambda=0 vs lambda=10
_, _, d0 = adapt_sparse(base_state, rank_df.head(25)["param_idx"].tolist(), I_cal_tr, V_cal_tr, lam=0.0, epochs=20)
_, _, d10 = adapt_sparse(base_state, rank_df.head(25)["param_idx"].tolist(), I_cal_tr, V_cal_tr, lam=10.0, epochs=20)
assert d0 > d10, f"Anchor unit test failed: d0={d0} <= d10={d10}"
print(f"UNIT TEST PASS: bitwise frozen=0.0, drift(lam=0)={d0:.4f} > drift(lam=10)={d10:.4f}")

# Sweep k in [18, 25, 35] and lambda in [0.0, 0.01, 0.1, 1.0, 10.0] using cal_train -> cal_val
sweep_rows = []
best_val_mae = float("inf")
best_cfg = None
for k in [18, 25, 35]:
    top_idx = rank_df.head(k)["param_idx"].tolist()
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
        m, cal_tr_mae, drift = adapt_sparse(base_state, top_idx, I_cal_tr, V_cal_tr, lam=lam, epochs=80)
        with torch.no_grad():
            m.init_x = torch.tensor(OfficialConfig().x0, dtype=torch.float32).repeat(len(I_cal_va), 1)
            vp_va, _ = m.predict(I_cal_va)
        cal_va_mae = float(torch.mean(torch.abs(vp_va - V_cal_va)).item() * 1000.0)
        sweep_rows.append({
            "k": k, "pur_pct": k / 175 * 100.0, "lambda": lam,
            "cal_train_mae_mv": cal_tr_mae, "cal_val_mae_mv": cal_va_mae, "l2_drift": drift,
        })
        if cal_va_mae < best_val_mae:
            best_val_mae = cal_va_mae
            best_cfg = {"k": k, "lambda": lam, "cal_train_mae_mv": cal_tr_mae, "cal_val_mae_mv": cal_va_mae, "l2_drift": drift}

# Refit on full target_cal (15 cycles) with the selected (k, lambda)
best_model, full_cal_mae, full_drift = adapt_sparse(
    base_state, rank_df.head(best_cfg["k"])["param_idx"].tolist(), I_cal, V_cal, lam=best_cfg["lambda"], epochs=80
)
best_cfg["cal_mae_mv"] = full_cal_mae
best_cfg["l2_drift"] = full_drift

sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(OUT_DIR / "stage4_cal_sweep.csv", index=False)
(OUT_DIR / "stage4_selected_config.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
torch.save({"model_state_dict": best_model.state_dict(), **best_cfg}, OUT_DIR / "theta_t_star_175p.pt")
print("\n=== STAGE 4 GATE (CAL_TRAIN=10, CAL_VAL=5, SELECTED BY CAL_VAL_MAE) ===")
print(f"Selected config: k={best_cfg['k']}, lambda={best_cfg['lambda']}, cal_val_MAE={best_cfg['cal_val_mae_mv']:.2f} mV, full_cal_MAE={best_cfg['cal_mae_mv']:.2f} mV, drift={best_cfg['l2_drift']:.4f}")
print(sweep_df.to_string(index=False))
