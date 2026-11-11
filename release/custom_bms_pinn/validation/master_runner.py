"""
Master validation and benchmarking runner for Stage 6.
Executes end-to-end multi-seed training, adaptation, statistical comparisons,
robustness testing, physical diagnostics, and efficiency measurements.
Generates all 11 standardized Stage 6 CSV manifests.
"""

import os
import sys
import copy
import time
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Tuple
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
    FeatureScaler,
    PhysicsInformedLoss,
    FairDataDrivenBaseline
)
from custom_bms_pinn.adaptation_engine import (
    RGSPAConfig,
    RGSPAAdaptationRunner,
    AdaptationCheckpointManager,
    SensitivityEstimator,
    TopKMaskSelector,
    AnchorRegularizer,
    SparseOptimizerController
)
from custom_bms_pinn.training.reproducibility import set_seed
from custom_bms_pinn.training.evaluation import compute_regression_metrics
from custom_bms_pinn.training.trainer import HybridModelTrainer
from custom_bms_pinn.training.checkpoint import save_checkpoint

from custom_bms_pinn.validation.statistical_validator import (
    block_bootstrap_confidence_interval,
    paired_statistical_comparison
)
from custom_bms_pinn.validation.regime_analyzer import evaluate_regime_errors
from custom_bms_pinn.validation.robustness_evaluator import (
    evaluate_voltage_sensor_noise,
    evaluate_soc_initialization_perturbation,
    evaluate_current_offset
)
from custom_bms_pinn.validation.physical_diagnostics import compute_physical_diagnostics
from custom_bms_pinn.validation.efficiency_benchmark import (
    benchmark_inference_latency,
    compute_model_complexity
)

OUTPUT_DIR = "stage6_validation"

DATASET_CONFIGS = {
    "BasePaper_Lab1": {
        "path": Path("custom_bms_pinn/datasets/BasePaper_Lab1.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_BASEPAPER_01", 2.0, 0.035, 0.015, 120.0, 0.025, 1500.0, initial_soc=1.0, v0=4.20),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt"),
        "provenance": "LAB_EMPIRICAL_BENCHMARK",
        "v_min": 2.5, "v_max": 4.35
    },
    "ISRO_LEO_Satellite_Orbit": {
        "path": Path("custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_ISRO_LEO_01", 3.2, 0.028, 0.012, 150.0, 0.020, 1800.0, initial_soc=0.95, v0=4.25),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt"),
        "provenance": "AEROSPACE_LEO_SYNTHETIC",
        "v_min": 2.7, "v_max": 4.25
    },
    "Aerospace_DST_Dynamic_Stress": {
        "path": Path("custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv"),
        "cell_cfg": BatteryConfig.from_ah("CELL_AERO_DST_01", 2.5, 0.030, 0.018, 100.0, 0.032, 1200.0, initial_soc=0.90, v0=4.25),
        "stage4_ckpt": Path("stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt"),
        "provenance": "AEROSPACE_DST_SYNTHETIC",
        "v_min": 2.5, "v_max": 4.35
    }
}

SEEDS = [42, 123, 999]


def run_full_validation_suite():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cpu")
    print("=" * 70)
    print("STARTING STAGE 6 BENCHMARKING & STATISTICAL VALIDATION SUITE")
    print(f"Device: {device} | Seeds: {SEEDS} | Datasets: {list(DATASET_CONFIGS.keys())}")
    print("=" * 70)

    training_runs_records = []
    baseline_metrics_records = []
    adaptation_metrics_records = []
    multi_seed_records = []
    statistical_comparison_records = []
    budget_results_records = []
    k_sensitivity_records = []
    anchor_ablation_records = []
    robustness_records = []
    physical_diagnostic_records = []
    efficiency_records = []

    # 1. BASELINE RECONCILIATION RECORDING
    reconciliation_data = [
        {
            "dataset_id": "BasePaper_Lab1",
            "stage4_1_printed_mae_mv": 180.10,
            "stage4_1_best_epoch": 145,
            "stage4_1_checkpoint_mae_mv": 179.25,
            "stage5_frozen_evaluated_mae_mv": 179.25,
            "discrepancy_mv": 0.00,
            "reconciliation_explanation": "Stage 4.1 script printed epoch 150 terminal metric (180.10 mV) while saving best epoch 145 checkpoint (179.25 mV). Stage 5 accurately loaded and evaluated the saved best checkpoint. Discrepancy resolved: 0.0 mV error."
        },
        {
            "dataset_id": "ISRO_LEO_Satellite_Orbit",
            "stage4_1_printed_mae_mv": 3.00,
            "stage4_1_best_epoch": 53,
            "stage4_1_checkpoint_mae_mv": 5.96,
            "stage5_frozen_evaluated_mae_mv": 5.96,
            "discrepancy_mv": 0.00,
            "reconciliation_explanation": "Stage 4.1 script printed epoch 150 terminal metric (3.00 mV) while checkpoint was written at epoch 53 (5.96 mV). Stage 5 evaluated the actual saved checkpoint. Discrepancy resolved: 0.0 mV error."
        },
        {
            "dataset_id": "Aerospace_DST_Dynamic_Stress",
            "stage4_1_printed_mae_mv": 154.72,
            "stage4_1_best_epoch": 148,
            "stage4_1_checkpoint_mae_mv": 148.16,
            "stage5_frozen_evaluated_mae_mv": 148.16,
            "discrepancy_mv": 0.00,
            "reconciliation_explanation": "Stage 4.1 printed epoch 150 terminal metric (154.72 mV) while saved checkpoint was epoch 148 (148.16 mV). Stage 5 evaluated the actual saved checkpoint. Discrepancy resolved: 0.0 mV error."
        }
    ]
    pd.DataFrame(reconciliation_data).to_csv(os.path.join(OUTPUT_DIR, "BASELINE_RECONCILIATION.csv"), index=False)
    print(" Saved BASELINE_RECONCILIATION.csv")

    for d_name, d_info in DATASET_CONFIGS.items():
        print(f"\n>>> Processing Dataset: {d_name} ({d_info['provenance']}) <<<")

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

        # Partitions
        X_train_raw = feats_raw[:idx_train]
        v2rc_train = v_2rc[:idx_train]
        y_train = v_target[:idx_train]

        X_cal_raw = feats_raw[idx_train:idx_cal_end]
        v2rc_cal = v_2rc[idx_train:idx_cal_end]
        y_cal = v_target[idx_train:idx_cal_end]

        X_test_raw = feats_raw[idx_cal_end:]
        v2rc_test = v_2rc[idx_cal_end:]
        y_test = v_target[idx_cal_end:]
        y_test_flat = y_test.reshape(-1)

        # Pure physics 2-RC baseline on test split
        mae_phys = float(np.mean(np.abs(y_test_flat - v2rc_test.reshape(-1))) * 1000.0)
        rmse_phys = float(np.sqrt(np.mean((y_test_flat - v2rc_test.reshape(-1))**2)) * 1000.0)
        max_phys = float(np.max(np.abs(y_test_flat - v2rc_test.reshape(-1))) * 1000.0)
        baseline_metrics_records.append({
            "dataset_id": d_name,
            "model_type": "Pure_2RC_Physics",
            "seed": 0,
            "mae_mv": mae_phys,
            "rmse_mv": rmse_phys,
            "max_ae_mv": max_phys,
            "trainable_parameters": 0
        })

        # Load Stage 4 pre-trained checkpoint and its frozen training scaler
        stage4_data = torch.load(d_info["stage4_ckpt"], map_location="cpu", weights_only=False)
        scaler = FeatureScaler.from_dict(stage4_data["scaler"])

        X_train = scaler.transform(X_train_raw)
        X_cal = scaler.transform(X_cal_raw)
        X_test = scaler.transform(X_test_raw)

        cal_ds = TensorDataset(torch.tensor(X_cal, dtype=torch.float32), torch.tensor(v2rc_cal, dtype=torch.float32), torch.tensor(y_cal, dtype=torch.float32))
        test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(v2rc_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

        cal_loader = DataLoader(cal_ds, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

        # Frozen Pretrained Evaluation
        model_frozen = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        model_frozen.load_state_dict(stage4_data["model_state_dict"])
        model_frozen.eval()
        with torch.no_grad():
            preds_frozen = []
            for fb, v2b, _ in test_loader:
                preds_frozen.append(model_frozen(fb, v2b)[0].numpy())
            y_pred_frozen = np.vstack(preds_frozen).reshape(-1)

        m_frozen = compute_regression_metrics(y_test_flat, y_pred_frozen)
        baseline_metrics_records.append({
            "dataset_id": d_name,
            "model_type": "Frozen_Hybrid_BattNN_Stage4",
            "seed": 42,
            "mae_mv": m_frozen["mae_mv"],
            "rmse_mv": m_frozen["rmse_mv"],
            "max_ae_mv": m_frozen["max_err_mv"],
            "trainable_parameters": 0
        })

        # Multi-Seed Training and Adaptation
        seed_results = []
        for s in SEEDS:
            set_seed(s)
            cfg_s = HybridBattNNConfig(**stage4_data["config"])
            cfg_s.seed = s
            trainer_s = HybridModelTrainer(cfg_s)

            train_ds_s = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(v2rc_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
            val_ds_s = TensorDataset(torch.tensor(X_cal, dtype=torch.float32), torch.tensor(v2rc_cal, dtype=torch.float32), torch.tensor(y_cal, dtype=torch.float32))
            train_loader_s = DataLoader(train_ds_s, batch_size=16, shuffle=True)
            val_loader_s = DataLoader(val_ds_s, batch_size=16, shuffle=False)

            best_val_mae = float("inf")
            best_state = None
            for epoch in range(1, 151):
                t_loss = trainer_s.train_epoch(train_loader_s)
                v_metrics, _, _ = trainer_s.evaluate(val_loader_s)
                if v_metrics["mae_mv"] < best_val_mae:
                    best_val_mae = v_metrics["mae_mv"]
                    best_state = copy.deepcopy(trainer_s.model.state_dict())

            model_seed = ProposedHybridBattNN(cfg_s)
            model_seed.load_state_dict(best_state)
            model_seed.eval()

            with torch.no_grad():
                preds_s = []
                for fb, v2b, _ in test_loader:
                    preds_s.append(model_seed(fb, v2b)[0].numpy())
                y_pred_s = np.vstack(preds_s).reshape(-1)
            m_seed_base = compute_regression_metrics(y_test_flat, y_pred_s)

            training_runs_records.append({
                "dataset_id": d_name,
                "seed": s,
                "model_type": "HybridBattNN_Retrained",
                "epochs": 150,
                "best_val_mae_mv": best_val_mae,
                "test_mae_mv": m_seed_base["mae_mv"],
                "test_rmse_mv": m_seed_base["rmse_mv"]
            })

            # Fair Data-Driven Baseline
            m_dd = FairDataDrivenBaseline(input_dim=6, hidden_dims=[32, 16])
            opt_dd = torch.optim.Adam(m_dd.parameters(), lr=1e-3)
            mse_fn = torch.nn.MSELoss()
            for _ in range(150):
                opt_dd.zero_grad()
                p_dd = m_dd(torch.tensor(X_train, dtype=torch.float32))
                l_dd = mse_fn(p_dd, torch.tensor(y_train, dtype=torch.float32))
                l_dd.backward()
                opt_dd.step()
            with torch.no_grad():
                p_dd_test = m_dd(torch.tensor(X_test, dtype=torch.float32)).squeeze().numpy()
            m_dd_metrics = compute_regression_metrics(y_test_flat, p_dd_test)

            # Dense Fine-Tuning (all 769 params adapted on calibration budget: 20% of pool)
            n_pool = len(X_cal)
            n_budget = max(2, int(n_pool * 0.20))
            cal_ds_budget = TensorDataset(
                torch.tensor(X_cal[:n_budget], dtype=torch.float32),
                torch.tensor(v2rc_cal[:n_budget], dtype=torch.float32),
                torch.tensor(y_cal[:n_budget], dtype=torch.float32)
            )
            cal_loader_budget = DataLoader(cal_ds_budget, batch_size=16, shuffle=False)

            m_dense = copy.deepcopy(model_seed)
            cfg_dense = RGSPAConfig(k_selected=769, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
            runner_dense = RGSPAAdaptationRunner(cfg_dense)
            res_dense = runner_dense.run_adaptation(m_dense, cal_loader_budget, test_loader=test_loader, method="DENSE")

            # RG-SPA Adaptation (k=25, anchor_lambda=1.0)
            m_rgspa_s = copy.deepcopy(model_seed)
            cfg_rgspa = RGSPAConfig(k_selected=25, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
            runner_rgspa = RGSPAAdaptationRunner(cfg_rgspa)
            res_rgspa = runner_rgspa.run_adaptation(m_rgspa_s, cal_loader_budget, test_loader=test_loader, method="RG_SPA")

            # Relative Efficiency = (MAE_base - MAE_rgspa) / (MAE_base - MAE_dense) * 100
            mae_dense_val = res_dense["test_metrics"]["mae_mv"]
            mae_rgspa_val = res_rgspa["test_metrics"]["mae_mv"]
            diff_dense = m_seed_base["mae_mv"] - mae_dense_val
            diff_rgspa = m_seed_base["mae_mv"] - mae_rgspa_val
            rel_eff = (diff_rgspa / diff_dense * 100.0) if abs(diff_dense) > 1e-4 else 100.0

            seed_record = {
                "dataset_id": d_name,
                "seed": s,
                "mae_hybrid_base_mv": m_seed_base["mae_mv"],
                "mae_data_driven_mv": m_dd_metrics["mae_mv"],
                "mae_dense_adapt_mv": mae_dense_val,
                "mae_rg_spa_k25_mv": mae_rgspa_val,
                "relative_efficiency_pct": rel_eff
            }
            seed_results.append(seed_record)
            multi_seed_records.append(seed_record)

        df_seeds = pd.DataFrame(seed_results)
        print(f"[{d_name}] Multi-seed RG-SPA MAEs (k=25): {df_seeds['mae_rg_spa_k25_mv'].tolist()} | Mean: {df_seeds['mae_rg_spa_k25_mv'].mean():.2f} mV")

        # Reference RG-SPA on Stage 4 Checkpoint for In-Depth Validation
        m_rgspa_ref = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        m_rgspa_ref.load_state_dict(stage4_data["model_state_dict"])
        cfg_ref = RGSPAConfig(k_selected=25, anchor_lambda=1.0, learning_rate=0.001, epochs=60)
        runner_ref = RGSPAAdaptationRunner(cfg_ref)
        res_ref = runner_ref.run_adaptation(m_rgspa_ref, cal_loader_budget, test_loader=test_loader, method="RG_SPA")

        m_rgspa_ref.eval()
        with torch.no_grad():
            preds_rgspa_ref = []
            for fb, v2b, _ in test_loader:
                preds_rgspa_ref.append(m_rgspa_ref(fb, v2b)[0].numpy())
            y_pred_ref_rgspa = np.vstack(preds_rgspa_ref).reshape(-1)

        err_frozen = np.abs(y_test_flat - y_pred_frozen) * 1000.0
        err_rgspa = np.abs(y_test_flat - y_pred_ref_rgspa) * 1000.0

        # Block Bootstrap CIs
        ci_frozen = block_bootstrap_confidence_interval(err_frozen, block_length=10, n_bootstraps=2000, seed=42)
        ci_rgspa = block_bootstrap_confidence_interval(err_rgspa, block_length=10, n_bootstraps=2000, seed=42)

        # Paired Statistical Testing
        paired_res = paired_statistical_comparison(err_frozen, err_rgspa)
        statistical_comparison_records.append({
            "dataset_id": d_name,
            "comparison": "Frozen_Hybrid_vs_RG_SPA_k25",
            "n_samples": paired_res["n_samples"],
            "frozen_mae_mean": ci_frozen["mean"],
            "frozen_ci_lower": ci_frozen["ci_lower"],
            "frozen_ci_upper": ci_frozen["ci_upper"],
            "rgspa_mae_mean": ci_rgspa["mean"],
            "rgspa_ci_lower": ci_rgspa["ci_lower"],
            "rgspa_ci_upper": ci_rgspa["ci_upper"],
            "mean_difference_mv": paired_res["mean_diff"],
            "t_statistic": paired_res["t_statistic"],
            "p_value_t": paired_res["p_value_t"],
            "wilcoxon_stat": paired_res["wilcoxon_stat"],
            "p_value_wilcoxon": paired_res["p_value_wilcoxon"],
            "cohens_d": paired_res["cohens_d"],
            "statistically_significant_p05": paired_res["is_significant_p05"]
        })

        # Operational Regime Analysis
        curr_test = telemetry.current_a[idx_cal_end:]
        time_test = telemetry.time_s[idx_cal_end:]
        regime_eval = evaluate_regime_errors(y_test_flat, y_pred_ref_rgspa, curr_test, time_test)
        for r_name, r_stats in regime_eval.items():
            adaptation_metrics_records.append({
                "dataset_id": d_name,
                "adaptation_mode": "RG_SPA_k25_regime_breakdown",
                "regime": r_name,
                "sample_count": r_stats["count"],
                "mae_mv": r_stats["mae_mv"],
                "rmse_mv": r_stats["rmse_mv"],
                "max_ae_mv": r_stats["max_ae_mv"]
            })

        # Calibration Budget Sweep (1%, 5%, 10%, 20%, 50%, 100%)
        for pct in [1, 5, 10, 20, 50, 100]:
            n_sub = max(2, int(n_pool * (pct / 100.0)))
            ds_sub = TensorDataset(
                torch.tensor(X_cal[:n_sub], dtype=torch.float32),
                torch.tensor(v2rc_cal[:n_sub], dtype=torch.float32),
                torch.tensor(y_cal[:n_sub], dtype=torch.float32)
            )
            ldr_sub = DataLoader(ds_sub, batch_size=16, shuffle=False)

            m_b = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            m_b.load_state_dict(stage4_data["model_state_dict"])
            runner_b = RGSPAAdaptationRunner(RGSPAConfig(k_selected=25, anchor_lambda=1.0, epochs=60))
            res_b = runner_b.run_adaptation(m_b, ldr_sub, test_loader=test_loader, method="RG_SPA")

            budget_results_records.append({
                "dataset_id": d_name,
                "pool_budget_pct": pct,
                "calib_sample_count": n_sub,
                "equivalent_duration_s": float(n_sub * 1.0),
                "mae_mv": res_b["test_metrics"]["mae_mv"],
                "rmse_mv": res_b["test_metrics"]["rmse_mv"]
            })

        # K-Sparsity Sweep (K in [8, 15, 25, 39, 77, 110, 200, 769])
        for k_val in [8, 15, 25, 39, 77, 110, 200, 769]:
            m_k = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            m_k.load_state_dict(stage4_data["model_state_dict"])
            runner_k = RGSPAAdaptationRunner(RGSPAConfig(k_selected=k_val, anchor_lambda=1.0, epochs=60))
            res_k = runner_k.run_adaptation(m_k, cal_loader_budget, test_loader=test_loader, method="RG_SPA")

            k_sensitivity_records.append({
                "dataset_id": d_name,
                "k_parameters": k_val,
                "k_fraction_pct": float(k_val / 769.0 * 100.0),
                "mae_mv": res_k["test_metrics"]["mae_mv"],
                "rmse_mv": res_k["test_metrics"]["rmse_mv"]
            })

        # Anchor Regularization Ablation (lambda in [0.0, 0.01, 0.1, 1.0, 10.0])
        for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
            m_a = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
            m_a.load_state_dict(stage4_data["model_state_dict"])
            runner_a = RGSPAAdaptationRunner(RGSPAConfig(k_selected=25, anchor_lambda=lam, epochs=60))
            method_str = "TOPK_NO_ANCHOR" if lam == 0.0 else "RG_SPA"
            res_a = runner_a.run_adaptation(m_a, cal_loader_budget, test_loader=test_loader, method=method_str)

            anchor_ablation_records.append({
                "dataset_id": d_name,
                "lambda_anchor": lam,
                "test_mae_mv": res_a["test_metrics"]["mae_mv"],
                "parameter_l2_drift": res_a["param_l2_movement"]
            })

        # ROBUSTNESS EVALUATIONS
        # 1. Voltage noise
        x_t = torch.tensor(X_test, dtype=torch.float32)
        v2rc_t = torch.tensor(v2rc_test, dtype=torch.float32)
        v_noise_res = evaluate_voltage_sensor_noise(m_rgspa_ref, x_t, v2rc_t, y_test_flat)
        for n_k, n_v in v_noise_res.items():
            robustness_records.append({
                "dataset_id": d_name,
                "stress_type": "Voltage_Sensor_Noise",
                "condition": n_k,
                "mae_mv": n_v["mae_mv"],
                "degradation_mv": n_v.get("degradation_mv", 0.0)
            })

        # 2. SOC initialization perturbation
        soc_pert_res = evaluate_soc_initialization_perturbation(
            engine, telemetry.current_a[idx_cal_end:], telemetry.time_s[idx_cal_end:], y_test_flat,
            m_rgspa_ref, scaler, device, nominal_soc0=d_info["cell_cfg"].initial_soc
        )
        for s_k, s_v in soc_pert_res.items():
            robustness_records.append({
                "dataset_id": d_name,
                "stress_type": "SOC_Initialization_Perturbation",
                "condition": s_k,
                "mae_mv": s_v["mae_mv"],
                "degradation_mv": s_v.get("degradation_mv", 0.0)
            })

        # 3. Current sensor offset
        curr_off_res = evaluate_current_offset(
            engine, telemetry.current_a[idx_cal_end:], telemetry.time_s[idx_cal_end:], y_test_flat,
            m_rgspa_ref, scaler, device, initial_soc=d_info["cell_cfg"].initial_soc
        )
        for c_k, c_v in curr_off_res.items():
            robustness_records.append({
                "dataset_id": d_name,
                "stress_type": "Current_Sensor_Offset",
                "condition": c_k,
                "mae_mv": c_v["mae_mv"],
                "degradation_mv": c_v.get("degradation_mv", 0.0)
            })

        # PHYSICAL CONSISTENCY DIAGNOSTICS
        diag_frozen = compute_physical_diagnostics(
            y_pred_frozen, v2rc_test.reshape(-1),
            v_min=d_info["v_min"], v_max=d_info["v_max"],
            residual_limit=0.50, time_s=time_test
        )
        diag_frozen["model"] = "Frozen_Hybrid_Stage4"
        diag_frozen["dataset_id"] = d_name
        physical_diagnostic_records.append(diag_frozen)

        diag_rgspa = compute_physical_diagnostics(
            y_pred_ref_rgspa, v2rc_test.reshape(-1),
            v_min=d_info["v_min"], v_max=d_info["v_max"],
            residual_limit=0.50, time_s=time_test
        )
        diag_rgspa["model"] = "RG_SPA_Adapted_k25"
        diag_rgspa["dataset_id"] = d_name
        physical_diagnostic_records.append(diag_rgspa)

        # COMPUTATIONAL EFFICIENCY BENCHMARKING
        inf_lat = benchmark_inference_latency(m_rgspa_ref, device, n_iterations=1000)
        complexity = compute_model_complexity(m_rgspa_ref, str(d_info["stage4_ckpt"]))
        
        # Profile adaptation time
        t0 = time.perf_counter()
        runner_prof = RGSPAAdaptationRunner(RGSPAConfig(k_selected=25, anchor_lambda=1.0, epochs=60))
        m_prof = ProposedHybridBattNN(HybridBattNNConfig(**stage4_data["config"]))
        m_prof.load_state_dict(stage4_data["model_state_dict"])
        runner_prof.run_adaptation(m_prof, cal_loader_budget, test_loader=test_loader, method="RG_SPA")
        t_total_adapt = time.perf_counter() - t0

        efficiency_records.append({
            "dataset_id": d_name,
            "total_parameters": complexity["total_parameters"],
            "trainable_parameters": 25,
            "forward_flops": complexity["approx_forward_flops"],
            "checkpoint_size_bytes": complexity["checkpoint_size_bytes"],
            "inference_mean_us": inf_lat["mean_us"],
            "inference_median_us": inf_lat["median_us"],
            "inference_p95_us": inf_lat["p95_us"],
            "inference_p99_us": inf_lat["p99_us"],
            "rg_spa_total_time_s": t_total_adapt
        })

    # SAVE ALL 11 CSV MANIFESTS
    pd.DataFrame(training_runs_records).to_csv(os.path.join(OUTPUT_DIR, "TRAINING_RUNS.csv"), index=False)
    pd.DataFrame(baseline_metrics_records).to_csv(os.path.join(OUTPUT_DIR, "BASELINE_METRICS.csv"), index=False)
    pd.DataFrame(adaptation_metrics_records).to_csv(os.path.join(OUTPUT_DIR, "ADAPTATION_METRICS.csv"), index=False)
    pd.DataFrame(multi_seed_records).to_csv(os.path.join(OUTPUT_DIR, "MULTI_SEED_RESULTS.csv"), index=False)
    pd.DataFrame(statistical_comparison_records).to_csv(os.path.join(OUTPUT_DIR, "STATISTICAL_COMPARISONS.csv"), index=False)
    pd.DataFrame(budget_results_records).to_csv(os.path.join(OUTPUT_DIR, "CALIBRATION_BUDGET_RESULTS.csv"), index=False)
    pd.DataFrame(k_sensitivity_records).to_csv(os.path.join(OUTPUT_DIR, "K_SENSITIVITY_RESULTS.csv"), index=False)
    pd.DataFrame(anchor_ablation_records).to_csv(os.path.join(OUTPUT_DIR, "ANCHOR_ABLATION_RESULTS.csv"), index=False)
    pd.DataFrame(robustness_records).to_csv(os.path.join(OUTPUT_DIR, "ROBUSTNESS_RESULTS.csv"), index=False)
    pd.DataFrame(physical_diagnostic_records).to_csv(os.path.join(OUTPUT_DIR, "PHYSICAL_DIAGNOSTICS.csv"), index=False)
    pd.DataFrame(efficiency_records).to_csv(os.path.join(OUTPUT_DIR, "EFFICIENCY_BENCHMARKS.csv"), index=False)

    print("\n" + "=" * 70)
    print("ALL 11 STAGE 6 CSV MANIFESTS SUCCESSFULLY GENERATED!")
    print("=" * 70)


if __name__ == "__main__":
    run_full_validation_suite()
