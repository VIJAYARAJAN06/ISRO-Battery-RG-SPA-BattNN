import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
BATTNN_DIR = ROOT / "references" / "BattNN"
sys.path.insert(0, str(BATTNN_DIR))
from BattNN import BattNN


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
        self.batch_size = 2
        self.seq_len = 60
        self.epoch = 1
        self.lr = 0.02
        self.weight_decay = 0.0005
        self.save_model = None


def main():
    m = BattNN(OfficialConfig())
    p_soc = sum(p.numel() for p in m.SOC.parameters())
    p_f = sum(p.numel() for p in m.f.parameters())
    p_g = sum(p.numel() for p in m.g.parameters())
    p_tot = sum(p.numel() for p in m.parameters())

    assert p_soc == 13, f"Expected MLP_SOC=13, got {p_soc}"
    assert p_f == 105, f"Expected MLP_f=105, got {p_f}"
    assert p_g == 57, f"Expected MLP_g=57, got {p_g}"
    assert p_tot == 175, f"Expected total=175, got {p_tot}"

    I_dummy = torch.ones((2, 60), dtype=torch.float32) * 2.0
    V_dummy = torch.ones((2, 60), dtype=torch.float32) * 3.8
    m.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(2, 1)
    vp, _ = m.predict(I_dummy)
    assert vp.shape == (2, 60), f"Unexpected output shape: {vp.shape}"

    l_pred = m.loss(vp, V_dummy)
    l_bound = torch.mean(torch.relu(vp - m.V0) + torch.relu(m.VEOD - vp))
    loss = l_pred + l_bound
    loss.backward()

    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert grad_ok, "Non-finite or missing gradients!"

    print(f"PHASE 04 VERIFICATION PASS: MLP_SOC={p_soc}, MLP_f={p_f}, MLP_g={p_g}, Total={p_tot}")
    print(f"Forward shape: {tuple(vp.shape)} | Loss: {loss.item():.6f} | Finite gradients: {grad_ok}")


if __name__ == "__main__":
    main()
