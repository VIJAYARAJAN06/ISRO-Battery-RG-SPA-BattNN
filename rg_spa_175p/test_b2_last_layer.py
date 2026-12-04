import copy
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
        self.epoch = 60; self.lr = 0.001; self.weight_decay = 0.0; self.save_model = None


def main():
    ckpt = torch.load(OUT_DIR / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
    base_state = ckpt["model_state_dict"]
    man = pd.read_csv(OUT_DIR / "SPLIT_MANIFEST.csv")
    cal_rows = man[man["split"] == "target_cal"]
    lab_files = {}
    for p in (BATTNN_DIR / "data/LabData").glob("*.npy"):
        m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", p.name)
        if m:
            lab_files[f"{m.group(1)}_c{int(m.group(2))}"] = p
    I_cal = torch.tensor(np.stack([np.abs(np.load(lab_files[r["cycle_id"]])[0][:SEQ_LEN]) for _, r in cal_rows.iterrows()]), dtype=torch.float32)
    V_cal = torch.tensor(np.stack([np.load(lab_files[r["cycle_id"]])[1][:SEQ_LEN] for _, r in cal_rows.iterrows()]), dtype=torch.float32)

    m = BattNN(OfficialConfig())
    m.load_state_dict(copy.deepcopy(base_state))
    src = {n: p.clone().detach() for n, p in m.named_parameters() if p.requires_grad}

    # Build 9-param last-layer mask (f.4.weight + f.4.bias)
    masks = {n: torch.ones_like(p) if n.startswith("f.4.") else torch.zeros_like(p) for n, p in m.named_parameters() if p.requires_grad}
    n_active = sum(int(v.sum().item()) for v in masks.values())
    assert n_active == 9, f"Expected 9 last-layer params, got {n_active}"

    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    nonzero_grad_count = 0
    for ep in range(60):
        opt.zero_grad()
        m.init_x = torch.tensor(OfficialConfig().x0, dtype=torch.float32).repeat(len(I_cal), 1)
        vp, _ = m.predict(I_cal)
        loss = torch.nn.functional.smooth_l1_loss(vp, V_cal, beta=0.02) + m.boundary_loss(vp)
        loss.backward()
        if ep == 0:
            for n, p in m.named_parameters():
                if n.startswith("f.4.") and p.grad is not None:
                    nonzero_grad_count += int((p.grad.abs() > 0).sum().item())
        for n, p in m.named_parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.data.mul_(masks[n])
        opt.step()

    delta_l2 = float(sum(torch.sum((p.data - src[n]) ** 2).item() for n, p in m.named_parameters() if n.startswith("f.4.")) ** 0.5)
    delta_max = float(max(torch.max(torch.abs(p.data - src[n])).item() for n, p in m.named_parameters() if n.startswith("f.4.")))
    assert nonzero_grad_count > 0, f"Expected >0 non-zero grads, got {nonzero_grad_count}"
    assert delta_max > 0.0, "Last-layer parameters did not change!"
    print(f"B2 UNIT TEST PASS: active_params={n_active}, nonzero_grads_ep0={nonzero_grad_count}/9, delta_max={delta_max:.6f}, delta_l2={delta_l2:.6f}")


if __name__ == "__main__":
    main()
