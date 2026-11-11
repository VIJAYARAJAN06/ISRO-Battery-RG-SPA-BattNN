"""
Stage 4 Master Experiment & Benchmark Runner
Unified 2-RC RG-SPA-BattNN Architecture - Stage 4

Executes:
1. Leakage-controlled data preparation (70% Train, 15% Cal, 15% Test)
2. Scaler fitting strictly on Train partition
3. Physics Engine Baseline evaluation
4. Track A: Base-Paper BattNN reproduction evaluation (175 params)
5. Track B: Proposed 2-RC Physics-Informed BattNN pretraining and evaluation
6. Pure Data-Driven MLP baseline evaluation (without physics branch)
7. Physics-Informed Loss component ablations
8. Generation of machine-readable metrics CSV files
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.data_engine.splitter import DatasetSplitter
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.neural_heads import (
    ProposedHybridBattNN,
    HybridBattNNConfig,
    BasePaperBattNN,
    BattNNBaseConfig,
    CausalFeatureBuilder,
    FeatureScaler,
    PhysicsInformedLoss
)
from custom_bms_pinn.training import (
    BatteryTrajectoryDataset,
    HybridModelTrainer,
    compute_regression_metrics,
    set_seed
)


def run_stage4_experiments():
    set_seed(42)
    output_dir = Path("stage4_battnn_development")
    checkpoint_dir = Path("stage4_battnn_development/checkpoints")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    dataset_configs = {
        "BasePaper_Lab1": {
            "path": Path("custom_bms_pinn/datasets/BasePaper_Lab1.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_BASEPAPER_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20),
            "provenance": "LAB_EMPIRICAL_BENCHMARK"
        },
        "ISRO_LEO_Satellite_Orbit": {
            "path": Path("custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_ISRO_LEO_01", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.25),
            "provenance": "AEROSPACE_LEO_SYNTHETIC"
        },
        "Aerospace_DST_Dynamic_Stress": {
            "path": Path("custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_AERO_DST_01", 2.5, 0.030, 0.018, 100.0, 0.032, 1200.0, initial_soc=0.90, v0=4.25),
            "provenance": "AEROSPACE_DST_SYNTHETIC"
        }
    }

    all_results = []
    ablation_results = []

    print("================================================================================")
    print("STAGE 4: BATTNN DEVELOPMENT, TRAINING & ABLATION BENCHMARKS")
    print("================================================================================")

    for d_name, d_info in dataset_configs.items():
        print(f"\n>>> Processing Dataset: {d_name} ({d_info['provenance']})")
        telemetry = DatasetLoader.load_csv(d_info["path"], dataset_id=d_name)

        # 1. Simulate complete trajectory through Stage 3 Physics Engine
        engine = BatteryPhysicsEngine(config=d_info["cell_cfg"])
        sim_df = engine.simulate(
            current_series=telemetry.current_a,
            time_series=telemetry.time_s,
            measured_voltage_series=telemetry.measured_voltage_v
        )

        # Extract features, physics voltage, and target
        features_raw, v_2rc, v_target = CausalFeatureBuilder.extract_features_from_df(sim_df)

        # 2. Chronological Split: 70% Train, 15% Validation/Calibration, 15% Test
        N = len(features_raw)
        idx_train = int(N * 0.70)
        idx_val = int(N * 0.85)

        X_train_raw, X_val_raw, X_test_raw = features_raw[:idx_train], features_raw[idx_train:idx_val], features_raw[idx_val:]
        v2rc_train, v2rc_val, v2rc_test = v_2rc[:idx_train], v_2rc[idx_train:idx_val], v_2rc[idx_val:]
        y_train, y_val, y_test = v_target[:idx_train], v_target[idx_train:idx_val], v_target[idx_val:]

        # 3. Fit scaler strictly on training partition
        scaler = FeatureScaler()
        scaler.fit(X_train_raw, feature_names=CausalFeatureBuilder.FEATURE_NAMES)

        X_train = scaler.transform(X_train_raw)
        X_val = scaler.transform(X_val_raw)
        X_test = scaler.transform(X_test_raw)

        train_ds = BatteryTrajectoryDataset(X_train, v2rc_train, y_train)
        val_ds = BatteryTrajectoryDataset(X_val, v2rc_val, y_val)
        test_ds = BatteryTrajectoryDataset(X_test, v2rc_test, y_test)

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        # ----------------------------------------------------------------------
        # Model 1: Uncalibrated Pure 2-RC Physics Engine (Stage 3 Baseline)
        # ----------------------------------------------------------------------
        m_physics = compute_regression_metrics(y_test, v2rc_test)
        all_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "model_type": "Stage 3 Pure 2-RC Physics",
            "trainable_params": 0,
            "partition": "Test (Held-out 15%)",
            "samples": len(y_test),
            **m_physics
        })
        print(f"  [1] Stage 3 Physics Baseline  -> Test MAE: {m_physics['mae_mv']:.2f} mV, RMSE: {m_physics['rmse_mv']:.2f} mV")

        # ----------------------------------------------------------------------
        # Model 2: Track A: Base-Paper BattNN (175 params reproduction)
        # ----------------------------------------------------------------------
        base_cfg = BattNNBaseConfig(v0=d_info["cell_cfg"].v0_upper_cutoff, veod=d_info["cell_cfg"].veod_lower_cutoff)
        base_model = BasePaperBattNN(config=base_cfg)
        param_count_track_a = base_model.count_trainable_parameters()

        # Train Track A on training trajectory
        opt_a = torch.optim.Adam(base_model.parameters(), lr=0.005, weight_decay=1e-5)
        loss_fn_a = torch.nn.SmoothL1Loss()
        
        curr_train_t = torch.tensor(telemetry.current_a[:idx_train], dtype=torch.float32).unsqueeze(0)
        y_train_t = torch.tensor(y_train, dtype=torch.float32).view(1, -1, 1)
        
        curr_test_t = torch.tensor(telemetry.current_a[idx_val:], dtype=torch.float32).unsqueeze(0)
        y_test_t = torch.tensor(y_test, dtype=torch.float32).view(1, -1, 1)

        base_model.train()
        for ep in range(120):
            opt_a.zero_grad()
            pred_a = base_model(curr_train_t)
            l_a = loss_fn_a(pred_a, y_train_t)
            l_a.backward()
            opt_a.step()

        base_model.eval()
        with torch.no_grad():
            pred_a_test = base_model(curr_test_t).squeeze(0).cpu().numpy().reshape(-1)

        m_track_a = compute_regression_metrics(y_test, pred_a_test)
        all_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "model_type": "Track A: Base-Paper BattNN",
            "trainable_params": param_count_track_a,
            "partition": "Test (Held-out 15%)",
            "samples": len(y_test),
            **m_track_a
        })
        print(f"  [2] Track A (Base BattNN 175p) -> Test MAE: {m_track_a['mae_mv']:.2f} mV, RMSE: {m_track_a['rmse_mv']:.2f} mV (Params: {param_count_track_a})")

        # ----------------------------------------------------------------------
        # Model 3: Track B: Proposed 2-RC Physics-Informed BattNN (Proposed Hybrid)
        # ----------------------------------------------------------------------
        hybrid_cfg = HybridBattNNConfig(input_dim=6, hidden_dims=[32, 16], residual_scale=0.50, seed=42)
        trainer = HybridModelTrainer(config=hybrid_cfg)
        param_count_track_b = trainer.model.count_trainable_parameters()

        ckpt_sub = checkpoint_dir / d_name
        trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=150,
            checkpoint_dir=ckpt_sub,
            scaler=scaler
        )

        m_track_b, _, _ = trainer.evaluate(test_loader)
        all_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "model_type": "Track B: Proposed 2-RC PI-BattNN",
            "trainable_params": param_count_track_b,
            "partition": "Test (Held-out 15%)",
            "samples": len(y_test),
            **m_track_b
        })
        print(f"  [3] Track B (Proposed PI-BattNN) -> Test MAE: {m_track_b['mae_mv']:.2f} mV, RMSE: {m_track_b['rmse_mv']:.2f} mV (Params: {param_count_track_b})")

        # ----------------------------------------------------------------------
        # Model 4: Pure Data-Driven Neural Baseline (Without Physics Branch V_2RC)
        # ----------------------------------------------------------------------
        dd_cfg = HybridBattNNConfig(input_dim=6, hidden_dims=[32, 16], use_physics_branch=False, seed=42)
        trainer_dd = HybridModelTrainer(config=dd_cfg)
        trainer_dd.fit(train_loader=train_loader, val_loader=val_loader, epochs=150)
        m_dd, _, _ = trainer_dd.evaluate(test_loader)
        all_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "model_type": "Data-Driven Only (No Physics)",
            "trainable_params": trainer_dd.model.count_trainable_parameters(),
            "partition": "Test (Held-out 15%)",
            "samples": len(y_test),
            **m_dd
        })
        print(f"  [4] Data-Driven Baseline       -> Test MAE: {m_dd['mae_mv']:.2f} mV, RMSE: {m_dd['rmse_mv']:.2f} mV")

        # ----------------------------------------------------------------------
        # Ablations (Tested on ISRO_LEO and BasePaper)
        # ----------------------------------------------------------------------
        # Ablation 1: Voltage loss only (No physical / residual regularization: lambda_r=0, lambda_t=0, lambda_p=0)
        loss_abl_v = PhysicsInformedLoss(lambda_voltage=1.0, lambda_residual=0.0, lambda_temporal=0.0, lambda_physical=0.0)
        tr_abl1 = HybridModelTrainer(config=hybrid_cfg, loss_fn=loss_abl_v)
        tr_abl1.fit(train_loader, val_loader, epochs=120)
        m_abl1, _, _ = tr_abl1.evaluate(test_loader)
        ablation_results.append({
            "dataset": d_name,
            "ablation_condition": "Ablation 1: Voltage Loss Only (lambda_r=0, lambda_t=0, lambda_p=0)",
            "test_mae_mv": m_abl1["mae_mv"],
            "test_rmse_mv": m_abl1["rmse_mv"]
        })

        # Ablation 2: Full Physics-Informed Loss (Default)
        ablation_results.append({
            "dataset": d_name,
            "ablation_condition": "Full PI Loss (lambda_v=1.0, lambda_r=0.05, lambda_t=0.01, lambda_p=0.05)",
            "test_mae_mv": m_track_b["mae_mv"],
            "test_rmse_mv": m_track_b["rmse_mv"]
        })

    # Save comprehensive machine-readable outputs
    res_df = pd.DataFrame(all_results)
    res_csv = output_dir / "MODEL_COMPARISON_RESULTS.csv"
    res_df.to_csv(res_csv, index=False)
    print(f"\n[OK] Model benchmark comparison saved to: {res_csv}")

    abl_df = pd.DataFrame(ablation_results)
    abl_csv = output_dir / "LOSS_ABLATION_RESULTS.csv"
    abl_df.to_csv(abl_csv, index=False)
    print(f"[OK] Loss ablation results saved to: {abl_csv}")


if __name__ == "__main__":
    run_stage4_experiments()

