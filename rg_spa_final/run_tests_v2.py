import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "references" / "BattNN"))
sys.path.insert(0, str(V2_DIR))
from BattNN import BattNN
from rg_spa_standalone_v2 import StandaloneBattNN175


class OfficialConfig:
    def __init__(self):
        self.device = "cpu"
        self.V0 = 4.20; self.VEOD = 2.80
        self.Rp = 10000.0; self.Rs = 0.0538926; self.Csp = 14.8223; self.Cs = 234.387
        self.x0 = [1.0, 0.0, 0.0]
        self.batch_size = 1; self.seq_len = 150
        self.epoch = 1; self.lr = 0.001; self.weight_decay = 0.0; self.save_model = None


def main():
    ckpt = torch.load(ROOT / "rg_spa_175p" / "theta_s_star_175p.pt", map_location="cpu", weights_only=True)
    ref = BattNN(OfficialConfig())
    ref.load_state_dict(ckpt["model_state_dict"])
    sa = StandaloneBattNN175(seq_len=150)
    sa.load_state_dict(ckpt["model_state_dict"])

    # 1. Parameter counts
    assert sum(p.numel() for p in sa.SOC.parameters()) == 13
    assert sum(p.numel() for p in sa.f.parameters()) == 105
    assert sum(p.numel() for p in sa.g.parameters()) == 57
    assert sum(p.numel() for p in sa.parameters()) == 175
    print("[PASS] Architecture: 13 + 105 + 57 = 175 parameters")

    # 2. Numerical parity across 3 full-length profiles
    max_diff = 0.0
    with torch.no_grad():
        for i_val in [1.5, 4.0, 7.5]:
            I_seq = torch.full((1, 150), i_val, dtype=torch.float32)
            ref.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            sa.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            vp_ref, _ = ref.predict(I_seq)
            vp_sa, _ = sa.predict(I_seq)
            diff = float(torch.max(torch.abs(vp_ref - vp_sa)).item())
            max_diff = max(max_diff, diff)
    assert max_diff < 1e-6, f"Parity failed: max_diff={max_diff}"
    print(f"[PASS] Reference vs Standalone V2 Parity: max_diff={max_diff:.3e} V (< 1e-6 V)")

    # 3. Split manifest disjointness (if generated)
    man_path = V2_DIR / "SPLIT_MANIFEST_V2.csv"
    if man_path.exists():
        man = pd.read_csv(man_path)
        assert len(man["cycle_id"].unique()) == len(man)
        print(f"[PASS] SPLIT_MANIFEST_V2.csv disjointness: {len(man)} unique cycles")


if __name__ == "__main__":
    main()
