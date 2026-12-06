import copy
import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
V1_DIR = ROOT / "rg_spa_175p"
V2_DIR = Path(__file__).resolve().parent
V2_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN


class OfficialConfig:
    def __init__(self, seq_len=60):
        self.device = "cpu"
        self.V0 = 4.20
        self.VEOD = 2.80
        self.Rp = 10000.0
        self.Rs = 0.0538926
        self.Csp = 14.8223
        self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = 1
        self.seq_len = seq_len
        self.epoch = 1
        self.lr = 0.001
        self.weight_decay = 0.0
        self.save_model = None


def load_lab_cycles():
    lab_files = {}
    for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
        m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
        if m:
            lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p
    return lab_files


def build_manifest_v2(lab_files):
    rows = []
    # NASA11 Dis_RW3: 30 train, 70 test
    raw3 = loadmat(BATTNN_DIR / "data/NASA11/Dis_RW3.mat")["re_discharge_data"]
    for idx in range(raw3.shape[1]):
        c = raw3[0, idx][0].reshape(-1)
        rows.append({
            "dataset": "NASA11", "cell": "Dis_RW3", "cycle_id": f"RW3_c{idx+1}",
            "cycle_num": idx + 1, "split": "source_train" if idx < 30 else "source_test",
            "n_samples": len(c), "file": "Dis_RW3.mat",
        })
    # LabData B1-B3 c1-3 -> cal_train (9), c4-5 -> cal_val (6); B1-B5 c6-20 -> target_test (75)
    for cell in ["B1", "B2", "B3", "B4", "B5"]:
        for cyc in range(1, 21):
            cid = f"{cell}_c{cyc}"
            if cid not in lab_files:
                continue
            arr = np.load(lab_files[cid])
            if cell in ["B1", "B2", "B3"] and cyc <= 3:
                sp = "cal_train"
            elif cell in ["B1", "B2", "B3"] and cyc <= 5:
                sp = "cal_val"
            elif cyc >= 6:
                sp = "target_test"
            else:
                continue
            rows.append({
                "dataset": "LabData", "cell": cell, "cycle_id": cid,
                "cycle_num": cyc, "split": sp,
                "n_samples": arr.shape[1], "file": lab_files[cid].name,
            })
    df = pd.DataFrame(rows)
    assert len(df["cycle_id"].unique()) == len(df), "Leakage: duplicate cycle_id!"
    df.to_csv(V2_DIR / "SPLIT_MANIFEST_V2.csv", index=False)
    return df


def eval_full_cycles(model, I_list, V_list):
    maes, rmses, maxs, mses_signed, viols, total_pts = [], [], [], [], 0, 0
    with torch.no_grad():
        for I_arr, V_arr in zip(I_list, V_list):
            model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            vp, _ = model.predict(torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0))
            vp_np = vp.numpy().reshape(-1)
            err_mv = (vp_np - V_arr) * 1000.0
            maes.append(float(np.mean(np.abs(err_mv))))
            rmses.append(float(np.sqrt(np.mean(err_mv ** 2))))
            maxs.append(float(np.max(np.abs(err_mv))))
            mses_signed.append(float(np.mean(err_mv)))
            viols += int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))
            total_pts += len(vp_np)
    return {
        "mae_mv": float(np.mean(maes)),
        "rmse_mv": float(np.mean(rmses)),
        "max_err_mv": float(np.max(maxs)),
        "mean_signed_mv": float(np.mean(mses_signed)),
        "violations": viols,
        "total_samples": total_pts,
    }


def build_mask_dict(model, indices):
    masks, idx, idx_set = {}, 0, set(indices)
    for n, p in model.named_parameters():
        if p.requires_grad:
            m = torch.zeros(p.numel(), dtype=torch.float32)
            for j in range(p.numel()):
                if idx in idx_set:
                    m[j] = 1.0
                idx += 1
            masks[n] = m.view_as(p)
    return masks


def adapt_full_cycles(base_state, indices, I_list, V_list, lam=0.0, epochs=60, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    m = BattNN(OfficialConfig())
    m.load_state_dict(copy.deepcopy(base_state))
    if epochs == 0 or len(indices) == 0:
        return m, 0.0
    src = {n: p.clone().detach() for n, p in m.named_parameters() if p.requires_grad}
    masks = build_mask_dict(m, indices)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        l_cal = torch.tensor(0.0)
        for I_arr, V_arr in zip(I_list, V_list):
            m.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            vp, _ = m.predict(torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0))
            vt = torch.tensor(V_arr, dtype=torch.float32).unsqueeze(0)
            l_cal = l_cal + (torch.nn.functional.smooth_l1_loss(vp, vt, beta=0.02) + m.boundary_loss(vp)) / len(I_list)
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
    drift = float(sum(torch.sum((p.data - src[n]) ** 2).item() for n, p in m.named_parameters() if p.requires_grad) ** 0.5)
    return m, drift


def main():
    lab_files = load_lab_cycles()
    man = build_manifest_v2(lab_files)
    print("Manifest V2 splits:\n", man["split"].value_counts().to_string())

    def get_lab_xy(split_name):
        sub = man[man["split"] == split_name]
        I_l = [np.abs(np.load(lab_files[r["cycle_id"]])[0].astype(np.float32)) for _, r in sub.iterrows()]
        V_l = [np.load(lab_files[r["cycle_id"]])[1].astype(np.float64) for _, r in sub.iterrows()]
        return I_l, V_l

    I_tr, V_tr = get_lab_xy("cal_train")
    I_va, V_va = get_lab_xy("cal_val")
    I_te, V_te = get_lab_xy("target_test")

    ckpt = torch.load(V1_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
    base_state = ckpt["model_state_dict"]

    # Stage 3: Sensitivity on cal_train (9 cycles) ONLY
    m_sens = BattNN(OfficialConfig())
    m_sens.load_state_dict(copy.deepcopy(base_state))
    sens_acc = {n: torch.zeros_like(p) for n, p in m_sens.named_parameters() if p.requires_grad}
    for I_arr, V_arr in zip(I_tr, V_tr):
        m_sens.zero_grad()
        m_sens.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        vp, _ = m_sens.predict(torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0))
        vt = torch.tensor(V_arr, dtype=torch.float32).unsqueeze(0)
        (torch.nn.functional.smooth_l1_loss(vp, vt, beta=0.02) + m_sens.boundary_loss(vp)).backward()
        for n, p in m_sens.named_parameters():
            if p.requires_grad and p.grad is not None:
                sens_acc[n] += p.grad.detach().abs() / len(I_tr)

    rank_rows, idx = [], 0
    for n, p in m_sens.named_parameters():
        if p.requires_grad:
            s_flat = sens_acc[n].reshape(-1).numpy()
            subnet = "MLP_SOC" if n.startswith("SOC.") else ("MLP_f" if n.startswith("f.") else "MLP_g")
            for j, val in enumerate(s_flat):
                rank_rows.append({"param_idx": idx, "name": f"{n}[{j}]", "subnet": subnet, "sensitivity": float(val)})
                idx += 1
    rank_df = pd.DataFrame(rank_rows).sort_values(["sensitivity", "param_idx"], ascending=[False, True]).reset_index(drop=True)
    rank_df["rank"] = np.arange(1, len(rank_df) + 1)
    rank_df.to_csv(V2_DIR / "stage3_sensitivity_v2.csv", index=False)

    # Stage 4: Sweep k in [18, 25, 35], lambda in [0, 0.01, 0.1, 1, 10] on cal_train -> cal_val
    sweep_rows, best_val, best_cfg = [], float("inf"), None
    for k in [18, 25, 35]:
        top_idx = rank_df.head(k)["param_idx"].tolist()
        for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
            m_adapt, drift = adapt_full_cycles(base_state, top_idx, I_tr, V_tr, lam=lam, epochs=60)
            tr_m = eval_full_cycles(m_adapt, I_tr, V_tr)
            va_m = eval_full_cycles(m_adapt, I_va, V_va)
            sweep_rows.append({
                "k": k, "pur_pct": k / 175 * 100.0, "lambda": lam,
                "cal_train_mae_mv": tr_m["mae_mv"], "cal_val_mae_mv": va_m["mae_mv"], "l2_drift": drift,
            })
            if va_m["mae_mv"] < best_val:
                best_val = va_m["mae_mv"]
                best_cfg = {"k": k, "lambda": lam, "cal_val_mae_mv": va_m["mae_mv"], "l2_drift": drift}

    pd.DataFrame(sweep_rows).to_csv(V2_DIR / "stage4_cal_sweep_v2.csv", index=False)
    (V2_DIR / "selected_config_v2.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    # Refit on cal_train + cal_val (15 cycles) with selected (k, lam)
    top_best = rank_df.head(best_cfg["k"])["param_idx"].tolist()
    m_final, _ = adapt_full_cycles(base_state, top_best, I_tr + I_va, V_tr + V_va, lam=best_cfg["lambda"], epochs=60)
    torch.save({"model_state_dict": m_final.state_dict(), **best_cfg}, V2_DIR / "theta_t_star_v2.pt")
    print(f"Selected V2 config: k={best_cfg['k']}, lambda={best_cfg['lambda']}, cal_val_MAE={best_cfg['cal_val_mae_mv']:.2f} mV")

    # Stage 5: Full-cycle B0-B5 Benchmark (3 seeds for speed & reproducibility)
    all_idx = list(range(175))
    last_idx = [r["param_idx"] for _, r in rank_df.iterrows() if r["name"].startswith("f.4.")]
    bm_rows = []
    for seed in [42, 123, 456]:
        np.random.seed(seed)
        rand_idx = np.random.choice(175, size=best_cfg["k"], replace=False).tolist()
        for m_name, idxs, lam, ep in [
            ("B0 Zero-shot", [], 0.0, 0),
            ("B1 Full FT (175p)", all_idx, 0.0, 60),
            ("B2 Last-layer (9p)", last_idx, 0.0, 60),
            (f"B3 Random-K ({best_cfg['k']}p)", rand_idx, 0.0, 60),
            (f"B4 Sens-only ({best_cfg['k']}p)", top_best, 0.0, 60),
            (f"B5 RG-SPA ({best_cfg['k']}p, lam={best_cfg['lambda']})", top_best, best_cfg["lambda"], 60),
        ]:
            t0 = time.time()
            mod, _ = adapt_full_cycles(base_state, idxs, I_tr + I_va, V_tr + V_va, lam=lam, epochs=ep, seed=seed)
            res = eval_full_cycles(mod, I_te, V_te)
            bm_rows.append({"seed": seed, "model": m_name, "adapt_s": time.time() - t0, **res})

    bm_df = pd.DataFrame(bm_rows)
    bm_df.to_csv(V2_DIR / "benchmark_v2_full_cycle.csv", index=False)
    summary = bm_df.groupby("model").agg(
        mae_mean=("mae_mv", "mean"), mae_std=("mae_mv", "std"),
        rmse_mean=("rmse_mv", "mean"), max_err=("max_err_mv", "max"),
        violations=("violations", "sum"),
    ).reset_index().sort_values("mae_mean")
    summary.to_csv(V2_DIR / "benchmark_v2_summary.csv", index=False)
    print("\n=== V2 FULL-CYCLE BENCHMARK (75 COMPLETE CYCLES, 3 SEEDS) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
