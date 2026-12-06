import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "references" / "BattNN"))
from BattNN import BattNN


class OfficialConfig:
    device = "cpu"
    V0 = 4.20; VEOD = 2.80
    Rp = 10000.0; Rs = 0.0538926; Csp = 14.8223; Cs = 234.387
    x0 = [1.0, 0.0, 0.0]
    batch_size = 1; seq_len = 60
    epoch = 1; lr = 0.001; weight_decay = 0.0; save_model = None


def eval_cycles(model, I_list, V_list):
    maes, rmses, viols = [], [], 0
    with torch.no_grad():
        for I_arr, V_arr in zip(I_list, V_list):
            model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            vp, _ = model.predict(torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0))
            vp_np = vp.numpy().reshape(-1)
            err_mv = (vp_np - V_arr) * 1000.0
            maes.append(float(np.mean(np.abs(err_mv))))
            rmses.append(float(np.sqrt(np.mean(err_mv ** 2))))
            viols += int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))
    return float(np.mean(maes)), float(np.mean(rmses)), viols


def main():
    m_src = BattNN(OfficialConfig())
    m_src.load_state_dict(torch.load(ROOT / "rg_spa_175p" / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)["model_state_dict"])
    m_adp = BattNN(OfficialConfig())
    m_adp.load_state_dict(torch.load(ROOT / "rg_spa_v2" / "theta_t_star_v2.pt", map_location="cpu", weights_only=True)["model_state_dict"])

    lab_files = {}
    for p in (ROOT / "references/BattNN/data/LabData").glob("*.npy"):
        m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
        if m:
            lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p

    man = pd.read_csv(ROOT / "rg_spa_v2" / "SPLIT_MANIFEST_V2.csv")
    te = man[man["split"] == "target_test"]
    grp_a = te[te["cell"].isin(["B1", "B2", "B3"])]
    grp_b = te[te["cell"].isin(["B4", "B5"])]

    def load_xy(df_sub):
        return (
            [np.abs(np.load(lab_files[r["cycle_id"]])[0].astype(np.float32)) for _, r in df_sub.iterrows()],
            [np.load(lab_files[r["cycle_id"]])[1].astype(np.float64) for _, r in df_sub.iterrows()],
        )

    Ia, Va = load_xy(grp_a)
    Ib, Vb = load_xy(grp_b)

    I_nasa, V_nasa = [], []
    for rw in ["Dis_RW4.mat", "Dis_RW5.mat", "Dis_RW6.mat"]:
        raw = loadmat(ROOT / "references/BattNN/data/NASA11" / rw)["re_discharge_data"]
        for idx in range(raw.shape[1]):
            I_nasa.append(raw[0, idx][0].reshape(-1).astype(np.float32))
            V_nasa.append(raw[0, idx][1].reshape(-1).astype(np.float64))

    rows = []
    for gname, Il, Vl in [
        ("Group A: LabData B1-B3 c6-20 (cal-seen cells)", Ia, Va),
        ("Group B: LabData B4-B5 c6-20 (unseen cells)", Ib, Vb),
        ("Source Retention: NASA11 RW4-RW6 (same-domain)", I_nasa, V_nasa),
    ]:
        for mname, mod in [("B0 Zero-shot (theta_s*)", m_src), ("B5 RG-SPA V2 (k=35, lam=0)", m_adp)]:
            mae, rmse, viol = eval_cycles(mod, Il, Vl)
            rows.append({"group": gname, "model": mname, "n_cycles": len(Il), "mae_mv": mae, "rmse_mv": rmse, "violations": viol})

    out_df = pd.DataFrame(rows)
    out_path = ROOT / "RG_SPA_BattNN_Final" / "results" / "group_ab_and_retention.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
