"""
Stage 8 Reference Export Pipeline
Unified 2-RC RG-SPA-BattNN Platform - Stage 8

Exports exact inputs, configurations, OCV lookups, PyTorch weights, and reference
predictions for independent cross-validation in MATLAB and Simulink.
"""

import os
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.neural_heads import ProposedHybridBattNN, HybridBattNNConfig, FeatureScaler, CausalFeatureBuilder

EXPORT_DIR = Path("stage8_matlab_validation/reference_export")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_CONFIGS = {
    "BasePaper_Lab1": {
        "csv_path": Path("custom_bms_pinn/datasets/BasePaper_Lab1.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_BASEPAPER_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt"),
        "stage5_ckpt": Path("stage5_rg_spa/checkpoints/BasePaper_Lab1/rg_spa_k25.pt"),
        "provenance": "LAB_EMPIRICAL_BENCHMARK"
    },
    "ISRO_LEO_Satellite_Orbit": {
        "csv_path": Path("custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_ISRO_LEO_01", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.25),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt"),
        "stage5_ckpt": Path("stage5_rg_spa/checkpoints/ISRO_LEO_Satellite_Orbit/rg_spa_k25.pt"),
        "provenance": "AEROSPACE_LEO_SYNTHETIC"
    },
    "Aerospace_DST_Dynamic_Stress": {
        "csv_path": Path("custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_AERO_DST_01", 2.5, 0.030, 0.018, 100.0, 0.032, 1200.0, initial_soc=0.90, v0=4.25),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt"),
        "stage5_ckpt": Path("stage5_rg_spa/checkpoints/Aerospace_DST_Dynamic_Stress/rg_spa_k25.pt"),
        "provenance": "AEROSPACE_DST_SYNTHETIC"
    }
}


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_reference_export():
    print("=" * 70)
    print("RUNNING STAGE 8 PYTHON REFERENCE EXPORT PIPELINE")
    print("=" * 70)

    # 1. Export Battery Configs
    cfg_records = []
    for d_name, d_info in DATASET_CONFIGS.items():
        c = d_info["cell_cfg"]
        cfg_records.append({
            "dataset_id": d_name,
            "cell_id": c.cell_id,
            "nominal_capacity_ah": c.nominal_capacity_ah,
            "nominal_capacity_coulombs": c.nominal_capacity_coulombs,
            "r0_ohmic": c.r0_ohmic,
            "r1_fast": c.r1_fast,
            "c1_fast": c.c1_fast,
            "r2_slow": c.r2_slow,
            "c2_slow": c.c2_slow,
            "v0_upper_cutoff": c.v0_upper_cutoff,
            "veod_lower_cutoff": c.veod_lower_cutoff,
            "initial_soc": c.initial_soc,
            "provenance": d_info["provenance"]
        })
    df_cfg = pd.DataFrame(cfg_records)
    df_cfg.to_csv(EXPORT_DIR / "BATTERY_CONFIG.csv", index=False)
    print(" Saved BATTERY_CONFIG.csv")

    # 2. Export OCV Lookup Table (Canonical)
    ref_engine = BatteryPhysicsEngine(config=DATASET_CONFIGS["BasePaper_Lab1"]["cell_cfg"])
    df_ocv = pd.DataFrame({
        "soc": ref_engine.ocv_model.soc_pts,
        "ocv_v": ref_engine.ocv_model.ocv_pts
    })
    df_ocv.to_csv(EXPORT_DIR / "OCV_LOOKUP.csv", index=False)
    print(" Saved OCV_LOOKUP.csv")

    # 3. Process each dataset: inputs, physics references, neural features, predictions, and model weights
    all_physics_inputs = []
    all_python_physics_refs = []
    all_neural_feature_refs = []
    all_python_neural_refs = []

    for d_name, d_info in DATASET_CONFIGS.items():
        print(f"\nProcessing {d_name}...")
        telemetry = DatasetLoader.load_csv(d_info["csv_path"], dataset_id=d_name)

        # Physics Simulation
        engine = BatteryPhysicsEngine(config=d_info["cell_cfg"])
        sim_df = engine.simulate(
            current_series=telemetry.current_a,
            time_series=telemetry.time_s,
            measured_voltage_series=telemetry.measured_voltage_v
        )

        n_samples = len(telemetry.time_s)
        for i in range(n_samples):
            all_physics_inputs.append({
                "dataset_id": d_name,
                "sample_id": i,
                "timestamp_s": float(telemetry.time_s[i]),
                "current_a": float(telemetry.current_a[i]),
                "measured_voltage_v": float(telemetry.measured_voltage_v[i]) if telemetry.measured_voltage_v is not None else float("nan")
            })

            all_python_physics_refs.append({
                "dataset_id": d_name,
                "sample_id": i,
                "timestamp_s": float(sim_df["time"].iloc[i]),
                "soc_physical": float(sim_df["soc_physical"].iloc[i]),
                "soc_bounded": float(sim_df["soc_bounded"].iloc[i]),
                "v_fast_v": float(sim_df["v_fast_V"].iloc[i]),
                "v_slow_v": float(sim_df["v_slow_V"].iloc[i]),
                "ocv_v": float(sim_df["ocv_V"].iloc[i]),
                "v_ohmic_v": float(sim_df["v_ohmic_V"].iloc[i]),
                "v_terminal_model_v": float(sim_df["v_terminal_model_V"].iloc[i])
            })

        # Feature Extraction
        feats_raw, v_2rc, v_target = CausalFeatureBuilder.extract_features_from_df(sim_df)

        # Load Stage 4 Checkpoint & Scaler
        s4_ckpt = torch.load(d_info["stage4_ckpt"], map_location="cpu", weights_only=False)
        scaler = FeatureScaler.from_dict(s4_ckpt["scaler"])
        feats_norm = scaler.transform(feats_raw)

        for i in range(n_samples):
            all_neural_feature_refs.append({
                "dataset_id": d_name,
                "sample_id": i,
                "feat0_soc": float(feats_norm[i, 0]),
                "feat1_current": float(feats_norm[i, 1]),
                "feat2_vfast": float(feats_norm[i, 2]),
                "feat3_vslow": float(feats_norm[i, 3]),
                "feat4_ocv": float(feats_norm[i, 4]),
                "feat5_vohmic": float(feats_norm[i, 5]),
                "v_2rc_v": float(v_2rc[i, 0])
            })

        # Neural Inference - Stage 4 Pretrained Base
        m_base = ProposedHybridBattNN(HybridBattNNConfig(**s4_ckpt["config"]))
        m_base.load_state_dict(s4_ckpt["model_state_dict"])
        m_base.eval()

        # Neural Inference - Stage 5 RG-SPA Adapted
        s5_ckpt = torch.load(d_info["stage5_ckpt"], map_location="cpu", weights_only=False)
        m_adapted = ProposedHybridBattNN(HybridBattNNConfig(**s4_ckpt["config"]))
        m_adapted.load_state_dict(s5_ckpt["model_state_dict"])
        m_adapted.eval()

        with torch.no_grad():
            x_t = torch.tensor(feats_norm, dtype=torch.float32)
            v2rc_t = torch.tensor(v_2rc, dtype=torch.float32)
            v_pred_base, delta_base = m_base(x_t, v2rc_t)
            v_pred_adapt, delta_adapt = m_adapted(x_t, v2rc_t)

        v_pred_base_np = v_pred_base.numpy().reshape(-1)
        delta_base_np = delta_base.numpy().reshape(-1)
        v_pred_adapt_np = v_pred_adapt.numpy().reshape(-1)
        delta_adapt_np = delta_adapt.numpy().reshape(-1)

        for i in range(n_samples):
            all_python_neural_refs.append({
                "dataset_id": d_name,
                "sample_id": i,
                "delta_v_base_v": float(delta_base_np[i]),
                "v_pred_base_v": float(v_pred_base_np[i]),
                "delta_v_adapted_v": float(delta_adapt_np[i]),
                "v_pred_adapted_v": float(v_pred_adapt_np[i])
            })

        # Export Weights for MATLAB (Layer 0: 6->32, Layer 2: 32->16, Layer 4: 16->1)
        matlab_weights_dir = EXPORT_DIR / "weights" / d_name
        matlab_weights_dir.mkdir(parents=True, exist_ok=True)

        def export_model_weights(model, prefix):
            state = model.state_dict()
            np.savetxt(matlab_weights_dir / f"{prefix}_w1.csv", state["residual_head.net.0.weight"].numpy(), delimiter=",")
            np.savetxt(matlab_weights_dir / f"{prefix}_b1.csv", state["residual_head.net.0.bias"].numpy(), delimiter=",")
            np.savetxt(matlab_weights_dir / f"{prefix}_w2.csv", state["residual_head.net.2.weight"].numpy(), delimiter=",")
            np.savetxt(matlab_weights_dir / f"{prefix}_b2.csv", state["residual_head.net.2.bias"].numpy(), delimiter=",")
            np.savetxt(matlab_weights_dir / f"{prefix}_w3.csv", state["residual_head.net.4.weight"].numpy(), delimiter=",")
            np.savetxt(matlab_weights_dir / f"{prefix}_b3.csv", state["residual_head.net.4.bias"].numpy(), delimiter=",")

        export_model_weights(m_base, "base")
        export_model_weights(m_adapted, "adapted")

        # Export Scaler parameters
        np.savetxt(matlab_weights_dir / "scaler_mean.csv", scaler.mean_, delimiter=",")
        np.savetxt(matlab_weights_dir / "scaler_std.csv", scaler.scale_, delimiter=",")

        # Export RG-SPA mask
        mask_flat = np.array(s5_ckpt["mask_flat"], dtype=int)
        np.savetxt(matlab_weights_dir / "rgspa_mask.csv", mask_flat, delimiter=",", fmt="%d")

    pd.DataFrame(all_physics_inputs).to_csv(EXPORT_DIR / "PHYSICS_INPUTS.csv", index=False)
    print(" Saved PHYSICS_INPUTS.csv")

    pd.DataFrame(all_python_physics_refs).to_csv(EXPORT_DIR / "PYTHON_PHYSICS_REFERENCE.csv", index=False)
    print(" Saved PYTHON_PHYSICS_REFERENCE.csv")

    pd.DataFrame(all_neural_feature_refs).to_csv(EXPORT_DIR / "NEURAL_FEATURE_REFERENCE.csv", index=False)
    print(" Saved NEURAL_FEATURE_REFERENCE.csv")

    pd.DataFrame(all_python_neural_refs).to_csv(EXPORT_DIR / "PYTHON_NEURAL_REFERENCE.csv", index=False)
    print(" Saved PYTHON_NEURAL_REFERENCE.csv")

    # 4. Export RG-SPA Parameter Mask Summary
    mask_records = []
    for d_name, d_info in DATASET_CONFIGS.items():
        s5_ckpt = torch.load(d_info["stage5_ckpt"], map_location="cpu", weights_only=False)
        mask = np.array(s5_ckpt["mask_flat"], dtype=int)
        mask_records.append({
            "dataset_id": d_name,
            "total_parameters": len(mask),
            "k_selected": int(np.sum(mask)),
            "sparsity_ratio_pct": float(np.sum(mask) / len(mask) * 100.0),
            "source_checkpoint_sha256": s5_ckpt.get("source_checkpoint_sha256", "UNKNOWN")
        })
    pd.DataFrame(mask_records).to_csv(EXPORT_DIR / "RGSPA_PARAMETER_MASK.csv", index=False)
    print(" Saved RGSPA_PARAMETER_MASK.csv")

    # 5. Metadata JSON
    metadata = {
        "pipeline": "Stage 8 Python Reference Export Pipeline",
        "timestamp": "2026-11-07",
        "datasets": list(DATASET_CONFIGS.keys()),
        "model_architecture": {
            "type": "ProposedHybridBattNN (Track B)",
            "input_dim": 6,
            "hidden_dims": [32, 16],
            "output_dim": 1,
            "residual_bound": 0.50,
            "total_parameters": 769,
            "k_sparse": 25
        },
        "physics_discretization": "Exact Zero-Order Hold (ZOH) Dual-RC",
        "provenance": {
            d: {
                "csv_sha256": compute_sha256(cfg["csv_path"]),
                "s4_ckpt_sha256": compute_sha256(cfg["stage4_ckpt"]),
                "s5_ckpt_sha256": compute_sha256(cfg["stage5_ckpt"])
            }
            for d, cfg in DATASET_CONFIGS.items()
        }
    }
    with open(EXPORT_DIR / "MODEL_METADATA.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(" Saved MODEL_METADATA.json")
    print("\nREFERENCE EXPORT PIPELINE COMPLETE!")


if __name__ == "__main__":
    run_reference_export()
