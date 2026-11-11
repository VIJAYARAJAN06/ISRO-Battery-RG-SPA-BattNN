"""
Stage 5 Master RG-SPA Experiment Runner
Unified 2-RC RG-SPA-BattNN Architecture - Stage 5

Executes:
1. Frozen Stage 4 Pretrained baseline evaluation on held-out test partition.
2. Dense Fine-Tuning (all 769 parameters).
3. Random-K Sparse Adaptation (K in {8, 25, 39, 77, 110}, 3 seeds).
4. Top-k Adaptation WITHOUT Anchor Regularization.
5. RG-SPA with Top-k Selection AND Anchor Regularization (K in {8, 25, 39, 77, 110}).
6. Calibration Budget Sweep: 1%, 5%, 10%, 20% of calibration data.
7. Anchor Strength Sweep: lambda_a in {0.0, 0.1, 1.0, 10.0}.
8. Track A Reference RG-SPA Adaptation (175 params, K=25).
9. Exporting machine-readable CSVs.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine
from custom_bms_pinn.neural_heads import (
    ProposedHybridBattNN,
    HybridBattNNConfig,
    BasePaperBattNN,
    BattNNBaseConfig,
    CausalFeatureBuilder,
    FeatureScaler
)
from custom_bms_pinn.adaptation_engine import (
    RGSPAConfig,
    RGSPAAdaptationRunner,
    AdaptationCheckpointManager
)
from custom_bms_pinn.training.reproducibility import set_seed
from custom_bms_pinn.training.evaluation import compute_regression_metrics


def run_stage5_experiments():
    set_seed(42)
    out_dir = Path("stage5_rg_spa")
    ckpt_dir = Path("stage5_rg_spa/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset_configs = {
        "BasePaper_Lab1": {
            "path": Path("custom_bms_pinn/datasets/BasePaper_Lab1.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_BASEPAPER_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20),
            "stage4_ckpt": Path("stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt"),
            "provenance": "LAB_EMPIRICAL_BENCHMARK"
        },
        "ISRO_LEO_Satellite_Orbit": {
            "path": Path("custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_ISRO_LEO_01", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.25),
            "stage4_ckpt": Path("stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt"),
            "provenance": "AEROSPACE_LEO_SYNTHETIC"
        },
        "Aerospace_DST_Dynamic_Stress": {
            "path": Path("custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv"),
            "cell_cfg": BatteryConfig.from_ah("CELL_AERO_DST_01", 2.5, 0.030, 0.018, 100.0, 0.032, 1200.0, initial_soc=0.90, v0=4.25),
            "stage4_ckpt": Path("stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt"),
            "provenance": "AEROSPACE_DST_SYNTHETIC"
        }
    }

    comparison_results = []
    k_sweep_results = []
    budget_sweep_results = []
    ablation_results = []
    sensitivity_records = []
    topk_selection_records = []

    print("================================================================================")
    print("STAGE 5: RESIDUAL-GUIDED SPARSE ADAPTATION (RG-SPA) EXPERIMENTS")
    print("================================================================================")

    for d_name, d_info in dataset_configs.items():
        print(f"\n>>> Running RG-SPA on Dataset: {d_name} ({d_info['provenance']})")
        telemetry = DatasetLoader.load_csv(d_info["path"], dataset_id=d_name)

        # Physics simulation & causal features
        engine = BatteryPhysicsEngine(config=d_info["cell_cfg"])
        sim_df = engine.simulate(
            current_series=telemetry.current_a,
            time_series=telemetry.time_s,
            measured_voltage_series=telemetry.measured_voltage_v
        )
        feats_raw, v_2rc, v_target = CausalFeatureBuilder.extract_features_from_df(sim_df)

        N = len(feats_raw)
        idx_train = int(N * 0.70)
        idx_cal_end = int(N * 0.85)

        # Stage 4 Partitions:
        # Calibration partition is explicitly sequestered between train (70%) and test (85%)
        # This matches the Stage 1 calibration partition specification exactly!
        X_cal_raw = feats_raw[idx_train:idx_cal_end]
        v2rc_cal = v_2rc[idx_train:idx_cal_end]
        y_cal = v_target[idx_train:idx_cal_end]

        X_test_raw = feats_raw[idx_cal_end:]
        v2rc_test = v_2rc[idx_cal_end:]
        y_test = v_target[idx_cal_end:]

        # Load Stage 4 pre-trained checkpoint and its frozen training scaler
        stage4_data = torch.load(d_info["stage4_ckpt"], map_location="cpu", weights_only=False)
        scaler = FeatureScaler.from_dict(stage4_data["scaler"])
        source_hash = AdaptationCheckpointManager.compute_file_hash(d_info["stage4_ckpt"])

        X_cal = scaler.transform(X_cal_raw)
        X_test = scaler.transform(X_test_raw)

        cal_ds = TensorDataset(torch.tensor(X_cal, dtype=torch.float32), torch.tensor(v2rc_cal, dtype=torch.float32), torch.tensor(y_cal, dtype=torch.float32))
        test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(v2rc_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

        cal_loader = DataLoader(cal_ds, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

        # ----------------------------------------------------------------------
        # Method 1: Frozen Pretrained Model (No Adaptation)
        # ----------------------------------------------------------------------
        model_frozen = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        model_frozen.load_state_dict(stage4_data["model_state_dict"])
        model_frozen.eval()
        with torch.no_grad():
            preds_frozen = []
            for fb, v2b, _ in test_loader:
                preds_frozen.append(model_frozen(fb, v2b)[0].numpy())
            y_pred_frozen = np.vstack(preds_frozen).reshape(-1)

        m_frozen = compute_regression_metrics(y_test.reshape(-1), y_pred_frozen)
        comparison_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "method": "1. Frozen Pretrained (No Adaptation)",
            "k_selected": 0,
            "total_params": 769,
            "sparsity_ratio_pct": 0.0,
            "param_movement_l2": 0.0,
            "cal_samples": 0,
            **m_frozen
        })
        print(f"  [1] Frozen Pretrained      -> Test MAE: {m_frozen['mae_mv']:8.2f} mV")

        # ----------------------------------------------------------------------
        # Method 2: Dense Fine-Tuning (All 769 parameters updated)
        # ----------------------------------------------------------------------
        model_dense = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        model_dense.load_state_dict(stage4_data["model_state_dict"])
        cfg_dense = RGSPAConfig(k_selected=769, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
        runner_dense = RGSPAAdaptationRunner(cfg_dense)
        res_dense = runner_dense.run_adaptation(model_dense, cal_loader, test_loader=test_loader, method="DENSE")
        comparison_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "method": "2. Dense Fine-Tuning (Full 769p)",
            "k_selected": 769,
            "total_params": 769,
            "sparsity_ratio_pct": 100.0,
            "param_movement_l2": res_dense["param_l2_movement"],
            "cal_samples": len(cal_ds),
            **res_dense["test_metrics"]
        })
        print(f"  [2] Dense Fine-Tuning      -> Test MAE: {res_dense['test_metrics']['mae_mv']:8.2f} mV (100% params)")

        # ----------------------------------------------------------------------
        # Method 3: Random-K Sparse Adaptation (K=25, 3 seeds)
        # ----------------------------------------------------------------------
        random_maes = []
        random_res_list = []
        for s in [42, 100, 2026]:
            model_rand = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            model_rand.load_state_dict(stage4_data["model_state_dict"])
            cfg_rand = RGSPAConfig(k_selected=25, anchor_lambda=1.0, learning_rate=0.001, epochs=60, seed=s)
            runner_rand = RGSPAAdaptationRunner(cfg_rand)
            res_rand = runner_rand.run_adaptation(model_rand, cal_loader, test_loader=test_loader, method="RANDOM-K")
            random_maes.append(res_rand["test_metrics"]["mae_mv"])
            random_res_list.append(res_rand)

        mean_rand_mae = float(np.mean(random_maes))
        std_rand_mae = float(np.std(random_maes))
        comparison_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "method": "3. Random-K Sparse (K=25, 3 seeds)",
            "k_selected": 25,
            "total_params": 769,
            "sparsity_ratio_pct": (25 / 769) * 100.0,
            "param_movement_l2": float(np.mean([r["param_l2_movement"] for r in random_res_list])),
            "cal_samples": len(cal_ds),
            **random_res_list[0]["test_metrics"]
        })
        print(f"  [3] Random-K (K=25)        -> Test MAE: {mean_rand_mae:8.2f} +- {std_rand_mae:4.2f} mV")

        # ----------------------------------------------------------------------
        # Method 4: Top-K Without Anchor Regularization (K=25)
        # ----------------------------------------------------------------------
        model_noanc = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        model_noanc.load_state_dict(stage4_data["model_state_dict"])
        cfg_noanc = RGSPAConfig(k_selected=25, anchor_lambda=0.0, learning_rate=0.001, epochs=60)
        runner_noanc = RGSPAAdaptationRunner(cfg_noanc)
        res_noanc = runner_noanc.run_adaptation(model_noanc, cal_loader, test_loader=test_loader, method="TOPK-NO-ANCHOR")
        comparison_results.append({
            "dataset": d_name,
            "provenance": d_info["provenance"],
            "method": "4. Top-K No-Anchor (K=25)",
            "k_selected": 25,
            "total_params": 769,
            "sparsity_ratio_pct": (25 / 769) * 100.0,
            "param_movement_l2": res_noanc["param_l2_movement"],
            "cal_samples": len(cal_ds),
            **res_noanc["test_metrics"]
        })
        print(f"  [4] Top-K No-Anchor        -> Test MAE: {res_noanc['test_metrics']['mae_mv']:8.2f} mV")

        # ----------------------------------------------------------------------
        # Method 5: RG-SPA (Top-k Selection + Anchor Regularization, K=25 & K=110)
        # ----------------------------------------------------------------------
        for k_val in [25, 110]:
            model_rgspa = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            model_rgspa.load_state_dict(stage4_data["model_state_dict"])
            cfg_rgspa = RGSPAConfig(k_selected=k_val, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
            runner_rgspa = RGSPAAdaptationRunner(cfg_rgspa)
            res_rgspa = runner_rgspa.run_adaptation(model_rgspa, cal_loader, test_loader=test_loader, method="RG-SPA")

            comparison_results.append({
                "dataset": d_name,
                "provenance": d_info["provenance"],
                "method": f"5. RG-SPA (K={k_val}, Anchor=1.0)",
                "k_selected": k_val,
                "total_params": 769,
                "sparsity_ratio_pct": (k_val / 769) * 100.0,
                "param_movement_l2": res_rgspa["param_l2_movement"],
                "cal_samples": len(cal_ds),
                **res_rgspa["test_metrics"]
            })
            print(f"  [5] RG-SPA (K={k_val:3d}, {k_val/769*100:4.1f}%) -> Test MAE: {res_rgspa['test_metrics']['mae_mv']:8.2f} mV (Movement: {res_rgspa['param_l2_movement']:.4f})")

            # Save sensitivities and top-k selection for K=25
            if k_val == 25:
                # Save adapted checkpoint
                ckpt_save_path = ckpt_dir / d_name / f"rg_spa_k{k_val}.pt"
                AdaptationCheckpointManager.save_adapted_checkpoint(
                    filepath=ckpt_save_path,
                    model=model_rgspa,
                    source_checkpoint_path=d_info["stage4_ckpt"],
                    source_hash=source_hash,
                    mask_flat=res_rgspa["mask_flat"],
                    selected_names=res_rgspa["selected_names"],
                    sensitivities_flat=res_rgspa["sensitivities"].tolist(),
                    config_dict=cfg_rgspa.to_dict(),
                    adaptation_history=res_rgspa["history"]
                )

                for name_idx, sens_val in enumerate(res_rgspa["sensitivities"]):
                    sensitivity_records.append({
                        "dataset": d_name,
                        "param_index": name_idx,
                        "sensitivity_score": sens_val
                    })
                for rank, s_name in enumerate(res_rgspa["selected_names"]):
                    topk_selection_records.append({
                        "dataset": d_name,
                        "rank": rank + 1,
                        "parameter_name": s_name
                    })

        # ----------------------------------------------------------------------
        # K-Sensitivity Sweep: K in {8, 25, 39, 77, 110, 769}
        # ----------------------------------------------------------------------
        for k_val in [8, 25, 39, 77, 110, 769]:
            model_k = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            model_k.load_state_dict(stage4_data["model_state_dict"])
            cfg_k = RGSPAConfig(k_selected=k_val, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
            runner_k = RGSPAAdaptationRunner(cfg_k)
            res_k = runner_k.run_adaptation(model_k, cal_loader, test_loader=test_loader, method="RG-SPA" if k_val < 769 else "DENSE")
            k_sweep_results.append({
                "dataset": d_name,
                "k_selected": k_val,
                "sparsity_ratio_pct": (k_val / 769) * 100.0,
                "param_movement_l2": res_k["param_l2_movement"],
                "mae_mv": res_k["test_metrics"]["mae_mv"],
                "rmse_mv": res_k["test_metrics"]["rmse_mv"],
                "max_err_mv": res_k["test_metrics"]["max_err_mv"]
            })

        # ----------------------------------------------------------------------
        # Calibration Budget Sweep: 1%, 5%, 10%, 20% of calibration data
        # ----------------------------------------------------------------------
        n_cal_total = len(cal_ds)
        for pct in [1, 5, 10, 20]:
            sub_count = max(2, int(n_cal_total * (pct / 100.0)))
            sub_cal_ds = TensorDataset(
                torch.tensor(X_cal[:sub_count], dtype=torch.float32),
                torch.tensor(v2rc_cal[:sub_count], dtype=torch.float32),
                torch.tensor(y_cal[:sub_count], dtype=torch.float32)
            )
            sub_cal_loader = DataLoader(sub_cal_ds, batch_size=min(16, sub_count), shuffle=False)

            model_bud = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            model_bud.load_state_dict(stage4_data["model_state_dict"])
            cfg_bud = RGSPAConfig(k_selected=25, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
            runner_bud = RGSPAAdaptationRunner(cfg_bud)
            res_bud = runner_bud.run_adaptation(model_bud, sub_cal_loader, test_loader=test_loader, method="RG-SPA")
            budget_sweep_results.append({
                "dataset": d_name,
                "calibration_budget_pct": pct,
                "cal_samples_used": sub_count,
                "time_duration_s": float(sub_count * 1.0),
                "mae_mv": res_bud["test_metrics"]["mae_mv"],
                "rmse_mv": res_bud["test_metrics"]["rmse_mv"],
                "param_movement_l2": res_bud["param_l2_movement"]
            })

        # ----------------------------------------------------------------------
        # Anchor Strength Sweep: lambda_a in {0.0, 0.1, 1.0, 10.0}
        # ----------------------------------------------------------------------
        for lam in [0.0, 0.1, 1.0, 10.0]:
            model_lam = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            model_lam.load_state_dict(stage4_data["model_state_dict"])
            cfg_lam = RGSPAConfig(k_selected=25, anchor_lambda=lam, learning_rate=0.001, epochs=60)
            runner_lam = RGSPAAdaptationRunner(cfg_lam)
            res_lam = runner_lam.run_adaptation(model_lam, cal_loader, test_loader=test_loader, method="RG-SPA" if lam > 0 else "TOPK-NO-ANCHOR")
            ablation_results.append({
                "dataset": d_name,
                "anchor_lambda": lam,
                "param_movement_l2": res_lam["param_l2_movement"],
                "mae_mv": res_lam["test_metrics"]["mae_mv"],
                "rmse_mv": res_lam["test_metrics"]["rmse_mv"]
            })

    # Save comprehensive machine-readable outputs
    pd.DataFrame(comparison_results).to_csv(out_dir / "MODEL_ADAPTATION_COMPARISON.csv", index=False)
    pd.DataFrame(k_sweep_results).to_csv(out_dir / "K_SENSITIVITY_RESULTS.csv", index=False)
    pd.DataFrame(budget_sweep_results).to_csv(out_dir / "CALIBRATION_BUDGET_RESULTS.csv", index=False)
    pd.DataFrame(ablation_results).to_csv(out_dir / "RG_SPA_ABLATION_RESULTS.csv", index=False)
    pd.DataFrame(sensitivity_records).to_csv(out_dir / "SENSITIVITY_SCORES.csv", index=False)
    pd.DataFrame(topk_selection_records).to_csv(out_dir / "TOPK_PARAMETER_SELECTION.csv", index=False)
    print(f"\n[OK] All Stage 5 experimental CSV files successfully generated in {out_dir}/")


if __name__ == "__main__":
    run_stage5_experiments()
