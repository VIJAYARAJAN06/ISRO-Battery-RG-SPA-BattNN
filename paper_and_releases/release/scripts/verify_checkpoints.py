"""
Verify Loading and Forward Inference of Released Pretrained Checkpoints
Unified 2-RC RG-SPA-BattNN Platform - Release v1.0.0-rc1
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from custom_bms_pinn.neural_heads.hybrid_model import ProposedHybridBattNN

def verify_models():
    print("=" * 60)
    print("Unified 2-RC RG-SPA-BattNN - Checkpoint Loading Verification")
    print("=" * 60)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checkpoint_paths = [
        os.path.join(base_dir, "checkpoints", "pretrained", "BasePaper_Lab1", "best_model.pt"),
        os.path.join(base_dir, "checkpoints", "pretrained", "ISRO_LEO_Satellite_Orbit", "best_model.pt"),
        os.path.join(base_dir, "checkpoints", "pretrained", "Aerospace_DST_Dynamic_Stress", "best_model.pt"),
        os.path.join(base_dir, "checkpoints", "adapted", "BasePaper_Lab1", "rg_spa_k25.pt"),
        os.path.join(base_dir, "checkpoints", "adapted", "ISRO_LEO_Satellite_Orbit", "rg_spa_k25.pt"),
        os.path.join(base_dir, "checkpoints", "adapted", "Aerospace_DST_Dynamic_Stress", "rg_spa_k25.pt")
    ]

    for p in checkpoint_paths:
        if not os.path.exists(p):
            print(f"  [FAIL] Missing checkpoint file: {p}")
            continue

        try:
            ckpt = torch.load(p, weights_only=True)
            model = ProposedHybridBattNN()
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            # Dummy forward inference
            dummy_feat = torch.randn(1, 6)
            dummy_v2rc = torch.tensor([3.8])
            with torch.no_grad():
                v_pred, delta_v = model(dummy_feat, dummy_v2rc)

            print(f"  [PASS] {os.path.basename(os.path.dirname(p)):<30}: Params={model.count_trainable_parameters()}, V_pred={v_pred.item():.4f} V, Delta_V={delta_v.item():.4f} V")
        except Exception as e:
            print(f"  [FAIL] Error loading {p}: {e}")

    print("=" * 60)
    print("CHECKPOINT VERIFICATION COMPLETED.")

if __name__ == "__main__":
    verify_models()
