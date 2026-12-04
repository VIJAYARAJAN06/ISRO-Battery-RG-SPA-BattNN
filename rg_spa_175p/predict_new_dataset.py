import argparse
import copy
import json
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


def load_csv_windows(csv_path: Path, seq_len: int):
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    i_col = cols.get("current_a") or cols.get("current") or cols.get("i")
    v_col = cols.get("voltage_v") or cols.get("voltage") or cols.get("v")
    if i_col is None or v_col is None:
        raise ValueError(f"CSV must contain current and voltage columns; found {list(df.columns)}")
    I_raw = np.abs(df[i_col].to_numpy(dtype=np.float32))
    V_raw = df[v_col].to_numpy(dtype=np.float32)
    n_win = len(I_raw) // seq_len
    if n_win == 0:
        raise ValueError(f"CSV length {len(I_raw)} is shorter than seq_len={seq_len}")
    I_win = I_raw[: n_win * seq_len].reshape(n_win, seq_len)
    V_win = V_raw[: n_win * seq_len].reshape(n_win, seq_len)
    return torch.tensor(I_win, dtype=torch.float32), torch.tensor(V_win, dtype=torch.float32)


def run_sparse_adapt(model, I_cal, V_cal, k: int, lam: float, epochs: int = 80, lr: float = 1e-3):
    src = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
    sens = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

    # Stage 3: first-order sensitivity on calibration slice
    for i in range(len(I_cal)):
        model.zero_grad()
        model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        vp, _ = model.predict(I_cal[i : i + 1])
        loss = torch.nn.functional.smooth_l1_loss(vp, V_cal[i : i + 1], beta=0.02) + model.boundary_loss(vp)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                sens[n] += p.grad.detach().abs() / len(I_cal)

    flat_sens = torch.cat([sens[n].reshape(-1) for n in sens])
    top_idx = set(torch.topk(flat_sens, k=min(k, flat_sens.numel())).indices.tolist())
    masks = {}
    offset = 0
    for n, p in model.named_parameters():
        if p.requires_grad:
            m = torch.zeros(p.numel(), dtype=torch.float32)
            for j in range(p.numel()):
                if (offset + j) in top_idx:
                    m[j] = 1.0
            offset += p.numel()
            masks[n] = m.view_as(p)

    # Stage 4: anchor-regularized sparse adaptation
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(len(I_cal), 1)
        vp, _ = model.predict(I_cal)
        l_cal = torch.nn.functional.smooth_l1_loss(vp, V_cal, beta=0.02) + model.boundary_loss(vp)
        l_anc = lam * sum(torch.sum(((p - src[n]) * masks[n]) ** 2) for n, p in model.named_parameters() if p.requires_grad) if lam > 0 else 0.0
        (l_cal + l_anc).backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.data.mul_(masks[n])
        opt.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(masks[n] * p.data + (1.0 - masks[n]) * src[n])
    return model


def main():
    ap = argparse.ArgumentParser(description="Generic RG-SPA-BattNN 175p predictor for new datasets.")
    ap.add_argument("csv_path", type=Path, help="Path to CSV with current and voltage columns.")
    ap.add_argument("--adapt", action="store_true", help="Run Stage 3-4 sparse adaptation on calibration slice.")
    ap.add_argument("--cal-fraction", type=float, default=0.2, help="Fraction of windows used for calibration if --adapt.")
    ap.add_argument("--seq-len", type=int, default=60, help="Sequence window length (default: 60).")
    ap.add_argument("--out-csv", type=Path, default=None, help="Output predictions CSV path.")
    args = ap.parse_args()

    cfg_path = OUT_DIR / "stage4_selected_config.json"
    sel_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"k": 35, "lambda": 0.0}
    ckpt = torch.load(OUT_DIR / "theta_t_star_175p.pt", map_location="cpu", weights_only=True)

    model = BattNN(OfficialConfig(seq_len=args.seq_len))
    model.load_state_dict(copy.deepcopy(ckpt["model_state_dict"]))

    I_win, V_win = load_csv_windows(args.csv_path, args.seq_len)
    if args.adapt:
        n_cal = max(1, int(len(I_win) * args.cal_fraction))
        model = run_sparse_adapt(model, I_win[:n_cal], V_win[:n_cal], k=int(sel_cfg["k"]), lam=float(sel_cfg["lambda"]))
        I_eval, V_eval = I_win[n_cal:], V_win[n_cal:]
    else:
        I_eval, V_eval = I_win, V_win

    with torch.no_grad():
        model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(len(I_eval), 1)
        vp, _ = model.predict(I_eval)

    vp_np = vp.numpy().reshape(-1)
    vt_np = V_eval.numpy().reshape(-1)
    err_mv = (vp_np - vt_np) * 1000.0
    mae_mv = float(np.mean(np.abs(err_mv)))
    rmse_mv = float(np.sqrt(np.mean(err_mv ** 2)))
    viols = int(np.sum((vp_np < 2.80) | (vp_np > 4.20)))

    out_csv = args.out_csv or args.csv_path.with_name(f"{args.csv_path.stem}_rgspa_predictions.csv")
    pd.DataFrame({
        "current_a": I_eval.numpy().reshape(-1),
        "voltage_true_v": vt_np,
        "voltage_pred_v": vp_np,
        "error_mv": err_mv,
    }).to_csv(out_csv, index=False)

    print(f"Evaluated {len(I_eval)} windows ({len(vp_np)} samples) | adapt={args.adapt}")
    print(f"MAE={mae_mv:.2f} mV | RMSE={rmse_mv:.2f} mV | Boundary Violations={viols}")
    print(f"Saved predictions to: {out_csv}")


if __name__ == "__main__":
    main()
