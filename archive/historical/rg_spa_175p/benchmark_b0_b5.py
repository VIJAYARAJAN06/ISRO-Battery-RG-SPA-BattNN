import copy
import re
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN
from RNN import LSTM

SEEDS = [42, 123, 456, 789, 2024]
SEQ_LEN = 60
SEL_CFG = json.loads((OUT_DIR / "stage4_selected_config.json").read_text(encoding="utf-8"))
K_BUDGET = int(SEL_CFG["k"])
SEL_LAM = float(SEL_CFG["lambda"])
B3_NAME = f"B3 Random-K ({K_BUDGET}p)"
B4_NAME = f"B4 Sens-only ({K_BUDGET}p)"
B5_NAME = f"B5 RG-SPA ({K_BUDGET}p, lam={SEL_LAM})"


class OfficialConfig:
    def __init__(self, batch_size=1, lr=0.001, epoch=60):
        self.device = "cpu"
        self.V0 = 4.20; self.VEOD = 2.80
        self.Rp = 10000.0; self.Rs = 0.0538926; self.Csp = 14.8223; self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = batch_size; self.seq_len = SEQ_LEN
        self.epoch = epoch; self.lr = lr; self.weight_decay = 0.0; self.save_model = None


def build_mask(model, indices):
    masks, idx, s = {}, 0, set(indices)
    for n, p in model.named_parameters():
        if p.requires_grad:
            m = torch.zeros(p.numel(), dtype=torch.float32)
            for j in range(p.numel()):
                if idx in s:
                    m[j] = 1.0
                idx += 1
            masks[n] = m.view_as(p)
    return masks


def adapt_with_mask(base_state, indices, I_cal, V_cal, lam=1.0, epochs=60, lr=1e-3):
    cfg = OfficialConfig()
    m = BattNN(cfg)
    m.load_state_dict(copy.deepcopy(base_state))
    src = {n: p.clone().detach() for n, p in m.named_parameters() if p.requires_grad}
    masks = build_mask(m, indices)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        m.init_x = torch.tensor(cfg.x0, dtype=torch.float32).repeat(len(I_cal), 1)
        vp, _ = m.predict(I_cal)
        l_cal = torch.nn.functional.smooth_l1_loss(vp, V_cal, beta=0.02) + m.boundary_loss(vp)
        l_anc = lam * sum(torch.sum(((p - src[n]) * masks[n]) ** 2) for n, p in m.named_parameters() if p.requires_grad) if lam > 0 else 0.0
        (l_cal + l_anc).backward()
        for n, p in m.named_parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.data.mul_(masks[n])
        opt.step()
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.requires_grad:
                    p.data.copy_(masks[n] * p.data + (1.0 - masks[n]) * src[n])
    return m


def eval_battnn_per_cell(model, cell_dict):
    res = {}
    with torch.no_grad():
        for cell, (I_l, V_l) in cell_dict.items():
            maes, rmses, viols = [], [], 0
            for I_a, V_a in zip(I_l, V_l):
                model.init_x = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32).repeat(1, 1)
                vp, _ = model.predict(torch.tensor(I_a, dtype=torch.float32).unsqueeze(0))
                vp_np = vp.numpy().reshape(-1)
                err = (vp_np - V_a) * 1000.0
                maes.append(float(np.mean(np.abs(err))))
                rmses.append(float(np.sqrt(np.mean(err ** 2))))
                viols += int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))
            res[cell] = (float(np.mean(maes)), float(np.mean(rmses)), viols)
    return res


def sim_2rc(params, I_l):
    soc0, r0, r1, c1, r2, c2, o0, o1, o2 = params
    out = []
    for I in I_l:
        v1, v2, soc = 0.0, 0.0, soc0
        vp = np.zeros(len(I))
        for k in range(len(I)):
            a1, a2 = np.exp(-1.0 / (r1 * c1)), np.exp(-1.0 / (r2 * c2))
            v1 = a1 * v1 + r1 * (1.0 - a1) * I[k]
            v2 = a2 * v2 + r2 * (1.0 - a2) * I[k]
            soc = np.clip(soc - I[k] / 7200.0, 0.0, 1.0)
            vp[k] = (o0 + o1 * soc + o2 * soc ** 2) - v1 - v2 - I[k] * r0
        out.append(vp)
    return np.concatenate(out)


ckpt = torch.load(OUT_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
base_state = ckpt["model_state_dict"]
rank_df = pd.read_csv(OUT_DIR / "stage3_sensitivity_ranking.csv")
man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")

lab_files = {}
for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
    m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
    if m:
        lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

cal_rows = man[man["split"] == "target_cal"]
I_cal_np = [np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN].astype(np.float32)) for _, r in cal_rows.iterrows()]
V_cal_np = [np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN].astype(np.float64) for _, r in cal_rows.iterrows()]
I_cal_t = torch.tensor(np.stack(I_cal_np), dtype=torch.float32)
V_cal_t = torch.tensor(np.stack(V_cal_np), dtype=torch.float32)

te_by_cell = {}
for cell, grp in man[man["split"] == "target_test"].groupby("cell"):
    te_by_cell[cell] = (
        [np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN].astype(np.float32)) for _, r in grp.iterrows()],
        [np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN].astype(np.float64) for _, r in grp.iterrows()],
    )

# Parameter index groups
all_idx = list(range(175))
last_layer_idx = [i for i, n in enumerate(rank_df.sort_values("param_idx")["name"]) if "f.4." in n or "g.4." in n][:9]
topk_idx = rank_df.head(K_BUDGET)["param_idx"].tolist()

# Fitted Physics (deterministic)
x0 = np.array([0.95, 0.035, 0.015, 120.0, 0.025, 1500.0, 3.0, 1.2, 0.0])
lb = np.array([0.50, 0.001, 0.001, 10.0,  0.001, 50.0,   2.5, 0.2, -1.0])
ub = np.array([1.00, 0.200, 0.200, 1000.0,0.200, 5000.0, 3.6, 2.5,  1.0])
phys_res = least_squares(lambda p: sim_2rc(p, I_cal_np) - np.concatenate(V_cal_np), x0, bounds=(lb, ub), max_nfev=200)

bench_rows = []
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    rand_idx = np.random.choice(175, size=K_BUDGET, replace=False).tolist()

    models = {
        "B0 Zero-shot": adapt_with_mask(base_state, [], I_cal_t, V_cal_t, lam=0.0, epochs=0),
        "B1 Full FT (175p)": adapt_with_mask(base_state, all_idx, I_cal_t, V_cal_t, lam=0.0, epochs=60),
        "B2 Last-layer (9p)": adapt_with_mask(base_state, last_layer_idx, I_cal_t, V_cal_t, lam=0.0, epochs=60),
        B3_NAME: adapt_with_mask(base_state, rand_idx, I_cal_t, V_cal_t, lam=0.0, epochs=60),
        B4_NAME: adapt_with_mask(base_state, topk_idx, I_cal_t, V_cal_t, lam=0.0, epochs=60),
        B5_NAME: adapt_with_mask(base_state, topk_idx, I_cal_t, V_cal_t, lam=SEL_LAM, epochs=60),
    }
    for m_name, mod in models.items():
        for cell, (mae, rmse, viol) in eval_battnn_per_cell(mod, te_by_cell).items():
            bench_rows.append({"seed": seed, "cell": cell, "model": m_name, "mae_mv": mae, "rmse_mv": rmse, "violations": viol})

    # Fitted Physics
    for cell, (I_l, V_l) in te_by_cell.items():
        vp = sim_2rc(phys_res.x, I_l)
        err = (vp - np.concatenate(V_l)) * 1000.0
        bench_rows.append({"seed": seed, "cell": cell, "model": "Fitted Physics (9p)", "mae_mv": float(np.mean(np.abs(err))), "rmse_mv": float(np.sqrt(np.mean(err ** 2))), "violations": int(np.sum((vp < 2.80) | (vp > 4.20)))})

    # Plain LSTM
    lstm = LSTM(OfficialConfig(batch_size=len(I_cal_t), lr=0.01, epoch=50))
    lstm.get_data(I_cal_t, V_cal_t)
    lstm.train()
    with torch.no_grad():
        for cell, (I_l, V_l) in te_by_cell.items():
            vp_l, _ = lstm.predict(torch.tensor(np.stack(I_l), dtype=torch.float32))
            vp_np = vp_l.numpy().reshape(-1)
            err = (vp_np - np.concatenate(V_l)) * 1000.0
            bench_rows.append({"seed": seed, "cell": cell, "model": "Plain LSTM", "mae_mv": float(np.mean(np.abs(err))), "rmse_mv": float(np.sqrt(np.mean(err ** 2))), "violations": int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))})

df_b = pd.DataFrame(bench_rows)
df_b.to_csv(OUT_DIR / "benchmark_per_cell_seed.csv", index=False)

summary = df_b.groupby("model").agg(
    mae_mean=("mae_mv", "mean"), mae_std=("mae_mv", "std"),
    rmse_mean=("rmse_mv", "mean"), violations_total=("violations", "sum"),
).reset_index().sort_values("mae_mean")
summary.to_csv(OUT_DIR / "benchmark_summary.csv", index=False)

# Paired Wilcoxon + Holm + Block-bootstrap on (cell, seed)
piv = df_b.pivot(index=["cell", "seed"], columns="model", values="mae_mv")
rng = np.random.default_rng(42)
stat_rows = []
for comp in ["B0 Zero-shot", B3_NAME, "B1 Full FT (175p)", B4_NAME, "Fitted Physics (9p)"]:
    diff = (piv[comp] - piv[B5_NAME]).values
    w, p = wilcoxon(piv[comp].values, piv[B5_NAME].values)
    cells = piv.index.get_level_values(0).unique().tolist()
    boots = [np.mean(np.concatenate([(piv.loc[c, comp] - piv.loc[c, B5_NAME]).values for c in rng.choice(cells, len(cells), replace=True)])) for _ in range(2000)]
    stat_rows.append({"comparison": f"B5 vs {comp}", "n": len(diff), "mean_diff_mv": float(np.mean(diff)), "ci95_low_mv": float(np.percentile(boots, 2.5)), "ci95_high_mv": float(np.percentile(boots, 97.5)), "p_raw": float(p)})

st_df = pd.DataFrame(stat_rows)
order = np.argsort(st_df["p_raw"].values)
holm = np.zeros(len(st_df)); rmax = 0.0
for rk, idx in enumerate(order):
    rmax = max(rmax, st_df.loc[idx, "p_raw"] * (len(st_df) - rk))
    holm[idx] = min(rmax, 1.0)
st_df["p_holm"] = holm
st_df.to_csv(OUT_DIR / "benchmark_statistics.csv", index=False)

print("=== BENCHMARKING GATE (5 SEEDS, TARGET_TEST) ===")
print(summary.to_string(index=False))
print("\n=== PAIRED STATISTICS (CELL, SEED UNITS, n=25) ===")
print(st_df.to_string(index=False))
