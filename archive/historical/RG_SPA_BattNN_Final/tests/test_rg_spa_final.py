import sys
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "references" / "BattNN"))
sys.path.insert(0, str(ROOT / "rg_spa_v2"))
from BattNN import BattNN
from rg_spa_standalone_v2 import StandaloneBattNN175


class OfficialConfig:
    device = "cpu"
    V0 = 4.20; VEOD = 2.80
    Rp = 10000.0; Rs = 0.0538926; Csp = 14.8223; Cs = 234.387
    x0 = [1.0, 0.0, 0.0]
    batch_size = 1; seq_len = 120
    epoch = 1; lr = 0.001; weight_decay = 0.0; save_model = None


def test_architecture_175_params():
    m = StandaloneBattNN175(seq_len=120)
    assert sum(p.numel() for p in m.SOC.parameters()) == 13
    assert sum(p.numel() for p in m.f.parameters()) == 105
    assert sum(p.numel() for p in m.g.parameters()) == 57
    assert sum(p.numel() for p in m.parameters()) == 175


def test_reference_vs_standalone_parity():
    ckpt = torch.load(ROOT / "rg_spa_v2" / "theta_t_star_v2.pt", map_location="cpu", weights_only=True)
    ref = BattNN(OfficialConfig())
    ref.load_state_dict(ckpt["model_state_dict"])
    sa = StandaloneBattNN175(seq_len=120)
    sa.load_state_dict(ckpt["model_state_dict"])
    with torch.no_grad():
        for i_val in [1.0, 4.0, 7.5]:
            I_seq = torch.full((1, 120), i_val, dtype=torch.float32)
            ref.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            sa.init_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            vp_ref, _ = ref.predict(I_seq)
            vp_sa, _ = sa.predict(I_seq)
            assert float(torch.max(torch.abs(vp_ref - vp_sa)).item()) < 1e-6


def test_manifest_v2_disjointness():
    man = pd.read_csv(ROOT / "rg_spa_v2" / "SPLIT_MANIFEST_V2.csv")
    assert len(man["cycle_id"].unique()) == len(man)
    assert set(man[man["split"] == "cal_train"]["cell"].unique()) == {"B1", "B2", "B3"}
    assert set(man[man["split"] == "cal_val"]["cell"].unique()) == {"B1", "B2", "B3"}
    assert set(man[man["split"] == "target_test"]["cell"].unique()) == {"B1", "B2", "B3", "B4", "B5"}
