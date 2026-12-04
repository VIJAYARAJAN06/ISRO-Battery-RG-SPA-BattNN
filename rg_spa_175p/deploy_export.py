import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
        self.V0 = 4.20
        self.VEOD = 2.80
        self.Rp = 10000.0
        self.Rs = 0.0538926
        self.Csp = 14.8223
        self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = 1
        self.seq_len = SEQ_LEN
        self.epoch = 1
        self.lr = 0.02
        self.weight_decay = 0.0005
        self.save_model = None


class DeployableBattNN(nn.Module):
    def __init__(self, base_model: BattNN, v_min: float = 2.80, v_max: float = 4.20):
        super().__init__()
        self.base_model = base_model
        self.v_min = v_min
        self.v_max = v_max

    def forward(self, I_seq: torch.Tensor) -> torch.Tensor:
        self.base_model.init_x = torch.tensor(
            [[1.0, 0.0, 0.0]], dtype=I_seq.dtype, device=I_seq.device
        ).repeat(I_seq.shape[0], 1)
        vp, _ = self.base_model.predict(I_seq)
        return torch.clamp(vp, min=self.v_min, max=self.v_max)


def main():
    ckpt = torch.load(OUT_DIR / "theta_t_star_175p.pt", map_location="cpu", weights_only=True)
    base = BattNN(OfficialConfig())
    base.load_state_dict(ckpt["model_state_dict"])

    deploy_mod = DeployableBattNN(base, v_min=2.80, v_max=4.20)

    example_in = torch.ones((1, SEQ_LEN), dtype=torch.float32)
    traced = torch.jit.trace(deploy_mod, example_in)
    ts_path = OUT_DIR / "rg_spa_175p_deploy.ts"
    traced.save(str(ts_path))

    loaded_ts = torch.jit.load(str(ts_path), map_location="cpu")

    # Load target_test
    man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
    te_rows = man[man["split"] == "target_test"]
    lab_files = {}
    for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
        m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
        if m:
            lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p
    I_te = [np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN].astype(np.float32)) for _, r in te_rows.iterrows()]
    V_te = [np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN].astype(np.float64) for _, r in te_rows.iterrows()]

    # Load new_unseen (NASA11 RW4-RW6)
    I_unseen, V_unseen = [], []
    for rw in ["Dis_RW4.mat", "Dis_RW5.mat", "Dis_RW6.mat"]:
        raw = loadmat(BATTNN_DIR / "data/NASA11" / rw)["re_discharge_data"]
        for idx in range(min(100, raw.shape[1])):
            c = raw[0, idx][0][0, :SEQ_LEN].astype(np.float32)
            v = raw[0, idx][1][0, :SEQ_LEN].astype(np.float64)
            if len(c) == SEQ_LEN:
                I_unseen.append(c)
                V_unseen.append(v)

    rows = []
    for ds_name, I_l, V_l in [
        ("target_test (LabData B1-B5 c6-20)", I_te, V_te),
        ("held_out_same_domain (NASA11 RW4-RW6)", I_unseen, V_unseen),
    ]:
        maes, rmses, maxs, max_diffs, viols = [], [], [], [], 0
        with torch.no_grad():
            for I_arr, V_arr in zip(I_l, V_l):
                inp = torch.tensor(I_arr, dtype=torch.float32).unsqueeze(0)
                vp_eager = deploy_mod(inp).numpy().reshape(-1)
                vp_ts = loaded_ts(inp).numpy().reshape(-1)
                max_diffs.append(float(np.max(np.abs(vp_eager - vp_ts))))
                err_mv = (vp_ts - V_arr) * 1000.0
                maes.append(float(np.mean(np.abs(err_mv))))
                rmses.append(float(np.sqrt(np.mean(err_mv ** 2))))
                maxs.append(float(np.max(np.abs(err_mv))))
                viols += int(np.sum((vp_ts < 2.80) | (vp_ts > 4.20)))
        rows.append({
            "dataset": ds_name,
            "n_cycles": len(I_l),
            "ts_mae_mv": float(np.mean(maes)),
            "ts_rmse_mv": float(np.mean(rmses)),
            "ts_max_mv": float(np.max(maxs)),
            "max_parity_diff_v": float(np.max(max_diffs)),
            "parity_pass_1e5": bool(np.max(max_diffs) < 1e-5),
            "violations": viols,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "deploy_parity_and_eval.csv", index=False)
    print(f"Saved TorchScript: {ts_path} ({ts_path.stat().st_size} bytes)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
