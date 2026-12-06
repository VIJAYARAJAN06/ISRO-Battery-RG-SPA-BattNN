import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class StandaloneBattNN175(nn.Module):
    """Exact 175-parameter BattNN (MLP_SOC 13p + MLP_f 105p + MLP_g 57p)."""

    def __init__(self, seq_len=60):
        super().__init__()
        self.seq_len = seq_len
        self.V0 = torch.tensor(4.20, dtype=torch.float32)
        self.VEOD = torch.tensor(2.80, dtype=torch.float32)
        self.Rp = torch.tensor(10000.0, dtype=torch.float32)
        self.Rs = torch.tensor(0.0538926, dtype=torch.float32)
        self.Csp = torch.tensor(14.8223, dtype=torch.float32)
        self.Cs = torch.tensor(234.387, dtype=torch.float32)
        self.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        self.SOC = nn.Sequential(nn.Linear(1, 4), nn.Linear(4, 1), nn.Sigmoid())
        self.f = nn.Sequential(
            nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )
        self.g = nn.Sequential(
            nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1), nn.ReLU()
        )

    def forward_step(self, x, u):
        qb, qcp, qcs = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        soc = self.SOC(qb)
        g_sp = self.g(soc)
        vb = self.f(torch.cat([qb, soc], dim=1)) * self.V0
        vsp = qcp / self.Csp
        vs = qcs / self.Cs
        vp = vb - vsp - vs
        ip = vp / self.Rp
        ib = u + ip
        isp = ib - vsp * g_sp
        is_ = ib - vs / self.Rs
        dx = torch.cat([-ib, isp, is_], dim=1)
        return x + dx * 1.0, vp

    def predict(self, I_seq):
        x = self.init_x
        preds = []
        for t in range(I_seq.shape[1]):
            x, vp = self.forward_step(x, I_seq[:, t : t + 1])
            preds.append(vp)
        return torch.cat(preds, dim=1), x

    def boundary_loss(self, vp):
        return torch.mean(torch.relu(vp - self.V0) + torch.relu(self.VEOD - vp))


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
        raise ValueError(f"CSV length {len(I_raw)} < seq_len={seq_len}")
    return (
        torch.tensor(I_raw[: n_win * seq_len].reshape(n_win, seq_len), dtype=torch.float32),
        torch.tensor(V_raw[: n_win * seq_len].reshape(n_win, seq_len), dtype=torch.float32),
    )


def adapt_sparse(model, I_cal, V_cal, k=35, lam=0.0, epochs=80, lr=1e-3):
    src = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
    sens = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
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
    masks, offset = {}, 0
    for n, p in model.named_parameters():
        if p.requires_grad:
            m = torch.zeros(p.numel(), dtype=torch.float32)
            for j in range(p.numel()):
                if (offset + j) in top_idx:
                    m[j] = 1.0
            offset += p.numel()
            masks[n] = m.view_as(p)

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
    ap = argparse.ArgumentParser(description="100% Standalone 175p RG-SPA-BattNN ML Model")
    ap.add_argument("csv_path", type=Path, help="Input CSV with current and voltage columns.")
    ap.add_argument("--weights", type=Path, default=Path(__file__).with_name("theta_t_star_175p.pt"))
    ap.add_argument("--adapt", action="store_true", help="Enable Stage 3-4 sparse adaptation.")
    ap.add_argument("--cal-fraction", type=float, default=0.2)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = StandaloneBattNN175(seq_len=args.seq_len)
    model.load_state_dict(copy.deepcopy(ckpt["model_state_dict"]))

    I_win, V_win = load_csv_windows(args.csv_path, args.seq_len)
    if args.adapt:
        n_cal = max(1, int(len(I_win) * args.cal_fraction))
        model = adapt_sparse(model, I_win[:n_cal], V_win[:n_cal], k=int(ckpt.get("k", 35)), lam=float(ckpt.get("lambda", 0.0)))
        I_eval, V_eval = I_win[n_cal:], V_win[n_cal:]
    else:
        I_eval, V_eval = I_win, V_win

    with torch.no_grad():
        model.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(len(I_eval), 1)
        vp, _ = model.predict(I_eval)
        vp = torch.clamp(vp, min=2.80, max=4.20)

    vp_np, vt_np = vp.numpy().reshape(-1), V_eval.numpy().reshape(-1)
    err_mv = (vp_np - vt_np) * 1000.0
    out_csv = args.out_csv or args.csv_path.with_name(f"{args.csv_path.stem}_standalone_predictions.csv")
    pd.DataFrame({"current_a": I_eval.numpy().reshape(-1), "voltage_true_v": vt_np, "voltage_pred_v": vp_np, "error_mv": err_mv}).to_csv(out_csv, index=False)
    print(f"Standalone RG-SPA-BattNN (175p) | adapt={args.adapt} | MAE={np.mean(np.abs(err_mv)):.2f} mV | RMSE={np.sqrt(np.mean(err_mv**2)):.2f} mV | Violations={int(np.sum((vp_np<2.80)|(vp_np>4.20)))}")


if __name__ == "__main__":
    main()
