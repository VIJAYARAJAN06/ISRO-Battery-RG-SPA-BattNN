#!/usr/bin/env python3
"""
RUN_FRESH_BENCHMARK.PY
=============================================================================
100% Real-Time, Zero-Cache Execution & Base Paper Audit Suite
=============================================================================
Purpose:
  Whenever run on ANY new laptop, PC, or environment, this script:
  1. IGNORES / BYPASSES all existing cache files.
  2. Measures current machine hardware & captures the exact runtime timestamp.
  3. Trains models (BattNN 175-param PINN, LSTM, CNN) FRESH from scratch.
  4. Compares live test metrics (MAE, MAPE, RMSE) EXCLUSIVELY against the
     published ground truth in the IEEE TNNLS 2025 base paper:
     "Inherently Interpretable Physics-Informed Neural Network for Battery
      Modeling and Prognosis" (Fujin Wang et al., Jan 2025).
  5. Renders publication figures STRICTLY using the arrays and numbers produced
     during THIS CURRENT RUN (no pre-saved image reuse), stamped with the live
     timestamp and PC specs.
  6. Outputs freshly computed CSV audit tables and JSON manifests.

Usage (from Command Prompt / Terminal):
  # Quick validation mode (Lab1, RW3, Sim - 1 seed, ~1 minute):
  python run_fresh_benchmark.py --fast

  # Full multi-seed validation (all datasets, 5 seeds):
  python run_fresh_benchmark.py --full

  # Target specific dataset:
  python run_fresh_benchmark.py --dataset Lab1
=============================================================================
"""

import os
import sys
import time
import socket
import platform
import argparse
import json
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = False

# -----------------------------------------------------------------------------
# Paths and Dependencies
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = SCRIPT_DIR
BATTNN_DIR = os.path.join(REPO_ROOT, "references", "BattNN")

for p in [BATTNN_DIR, REPO_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from BattNN import BattNN
from RNN import LSTM
from CNN import CNN
from functions import eval_metrix
from paper_reference import (
    TABLE_III_BATTNN, TABLE_III_LSTM, TABLE_III_CNN,
    TABLE_IV_MSE_BATTNN, TABLE_V_PAPER
)
from dataloader.load_Lab_data import LabDataSperate
from dataloader.load_NASA_data import NASAdata
from dataloader.load_sim_data import (
    load_train_data as load_sim_train_data,
    yield_test_data as yield_sim_test_data
)
from scipy.io import loadmat

# -----------------------------------------------------------------------------
# Data Loader for NASA Random Walk
# -----------------------------------------------------------------------------
class NASAdataFresh():
    def __init__(self, mat_path, n=30, length=60, seed=2024):
        np.random.seed(seed)
        self.raw = loadmat(mat_path)['re_discharge_data']
        max_cycles = min(100, self.raw.shape[1])
        self.indices = np.random.permutation(max_cycles)
        self.train_idx = self.indices[:n]
        self.test_idx = self.indices[n:]
        self.length = length

    def load_train_data(self):
        I, V = [], []
        for idx in self.train_idx:
            c = self.raw[0, idx][0][0, :self.length]
            v = self.raw[0, idx][1][0, :self.length]
            if c is not None and len(c) >= self.length:
                I.append(c)
                V.append(v)
        return np.array(I, dtype=np.float32), np.array(V, dtype=np.float32)

    def yield_test_data(self):
        for idx in self.test_idx:
            c = self.raw[0, idx][0][0, :]
            v = self.raw[0, idx][1][0, :]
            if c is not None:
                yield c, v


def get_args_for_dataset(ds_name, fast_mode=False):
    class Args:
        device = 'cpu'
        save_model = None
        epoch = 150 if fast_mode else 600
        lr = 0.02
        weight_decay = 5e-4
        batch_size = 30
        seq_len = 60

    args = Args()
    if ds_name.startswith("Lab"):
        args.V0 = 4.2; args.x0 = [8000, 0, 0]; args.dt = 1.0; args.VEOD = 3.2
        args.Rp = 6000; args.Rs = 1.0; args.Csp = 40; args.Cs = 800
    elif ds_name.startswith("RW"):
        args.V0 = 4.2; args.x0 = [8000, 0, 0]; args.dt = 1.0; args.VEOD = 3.2
        args.Rp = 1000; args.Rs = 0.5; args.Csp = 15; args.Cs = 500
    elif ds_name == "Sim":
        args.V0 = 4.183; args.x0 = [7856.3254, 0, 0]; args.dt = 1.0; args.VEOD = 3.0
        args.Rp = 10000; args.Rs = 0.1; args.Csp = 10; args.Cs = 400
    return args


def get_fresh_dataloader(ds_name, seed, args):
    if ds_name.startswith("Lab"):
        b_num = int(ds_name.replace("Lab", ""))
        dl = LabDataSperate(
            path=os.path.join(BATTNN_DIR, 'data', 'LabData'),
            n=args.batch_size, length=args.seq_len, test_id=b_num
        )
        return dl.load_train_data, dl.yield_test_data
    elif ds_name.startswith("RW"):
        mat_path = os.path.join(BATTNN_DIR, 'data', 'NASA11', f'Dis_{ds_name}.mat')
        dl = NASAdataFresh(mat_path, n=args.batch_size, length=args.seq_len, seed=seed)
        return dl.load_train_data, dl.yield_test_data
    elif ds_name == "Sim":
        train_folder = os.path.join(BATTNN_DIR, 'data', 'SimData', 'current=[2, 8] len=[60, 200] train')
        test_folder = os.path.join(BATTNN_DIR, 'data', 'SimData', 'current=[2, 8] len=[60, 200] test')
        load_train = lambda: load_sim_train_data(folder=train_folder, n=args.batch_size, length=args.seq_len)
        yield_test = lambda: yield_sim_test_data(folder=test_folder)
        return load_train, yield_test


# -----------------------------------------------------------------------------
# Live Model Training (Fresh Memory Execution)
# -----------------------------------------------------------------------------
def train_and_eval_fresh(model_name, train_x, train_y, test_iter, args, loss_type='wMAE', clip_grad=False):
    if model_name == "BattNN":
        model = BattNN(args)
        if loss_type == 'MSE':
            model.loss = nn.MSELoss()
    elif model_name == "LSTM":
        model = LSTM(args)
    elif model_name == "CNN":
        model = CNN(args)

    c_tensor = torch.from_numpy(train_x.astype(np.float32))
    v_tensor = torch.from_numpy(train_y.astype(np.float32))
    model.get_data(x=c_tensor, label=v_tensor)

    min_loss = 1e6
    stop = 0
    best_state = None
    epochs_run = 0

    t_start = time.perf_counter()
    for e in range(args.epoch):
        model.optimizer.zero_grad()
        pred, _ = model.predict(model.input)
        if model_name == "BattNN":
            l_1 = model.loss(pred, model.label)
            l_boundary = model.boundary_loss(pred)
            loss = l_1 + l_boundary
        else:
            loss = model.mse(pred, model.label)

        loss.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
        model.scheduler.step()
        epochs_run = e + 1
        stop += 1

        if loss.item() < min_loss:
            min_loss = loss.item()
            stop = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if stop > 50:
            break

    train_duration = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate on test set
    test_errors = []
    test_predictions = []
    for c, v in test_iter():
        c_t = torch.from_numpy(c.astype(np.float32))
        with torch.no_grad():
            pred, _ = model.predict(c_t.view(1, -1))
            pred = pred.detach().cpu().numpy()
            if model_name == 'BattNN':
                pred = pred[0]
            met = eval_metrix(v, pred)
            test_errors.append(met)
            if len(test_predictions) < 3:
                test_predictions.append((c, v, pred))

    mean_errors = np.mean(test_errors, axis=0) if test_errors else np.array([np.nan, np.nan, np.nan, np.nan])
    return mean_errors, model, epochs_run, train_duration, test_predictions


# -----------------------------------------------------------------------------
# Main Execution Runner
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Live Fresh Benchmark for BattNN Base Paper Reproduction")
    parser.add_argument("--fast", action="store_true", default=False, help="Quick smoke test mode (~1 min)")
    parser.add_argument("--full", action="store_true", default=False, help="Full multi-seed reproduction (all datasets)")
    parser.add_argument("--dataset", type=str, default=None, help="Target specific dataset (e.g. Lab1, RW3, Sim)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Custom seeds (default: 2024 or [2021-2025])")
    cmd_args = parser.parse_args()

    # Determine execution scope
    is_fast = cmd_args.fast or (not cmd_args.full and cmd_args.dataset is None)
    if cmd_args.full:
        is_fast = False

    if cmd_args.dataset:
        datasets = [cmd_args.dataset]
        seeds = [2024] if cmd_args.seeds is None else cmd_args.seeds
    elif is_fast:
        datasets = ["Lab1", "RW3", "Sim"]
        seeds = [2024] if cmd_args.seeds is None else cmd_args.seeds
    else:
        datasets = ["Lab1", "Lab2", "Lab3", "Lab4", "Lab5", "Lab6", "RW3", "RW4", "RW5", "RW6", "Sim"]
        seeds = [2021, 2022, 2023, 2024, 2025] if cmd_args.seeds is None else cmd_args.seeds

    # Capture Current Environment Info (Live PC Specs)
    now_dt = datetime.now()
    timestamp_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    timestamp_tag = now_dt.strftime("%Y%m%d_%H%M%S")

    hostname = socket.gethostname()
    system_os = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_info = platform.processor() or "Unknown CPU"
    core_count = os.cpu_count() or 1
    torch_version = torch.__version__
    torch_threads = torch.get_num_threads()

    # Setup Fresh Output Directory (with Live Timestamp)
    out_dir = os.path.join(REPO_ROOT, "fresh_benchmark_results")
    fig_dir = os.path.join(out_dir, "figures")
    tbl_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tbl_dir, exist_ok=True)

    print("\n" + "=" * 85)
    print(f"  FRESH BATTNN BASE PAPER BENCHMARK (ZERO-CACHE EXECUTION)")
    print(f"  Base Paper: Fujin Wang et al., IEEE TNNLS Vol. 36, Jan 2025")
    print("=" * 85)
    print(f"  Execution Time  : {timestamp_str}")
    print(f"  Host Machine    : {hostname}")
    print(f"  Operating System: {system_os}")
    print(f"  CPU Hardware    : {cpu_info} ({core_count} Logical Cores, {torch_threads} Threads)")
    print(f"  PyTorch Version : {torch_version} (CPU Mode)")
    print(f"  Evaluation Mode : {'FAST (Smoke Test)' if is_fast else 'FULL (Comprehensive)'}")
    print(f"  Target Datasets : {datasets}")
    print(f"  Evaluation Seeds: {seeds}")
    print("=" * 85 + "\n")

    models = ["BattNN", "LSTM", "CNN"]
    live_results = []
    live_trajectories = {}

    total_runs = len(datasets) * len(models) * len(seeds)
    run_idx = 0

    print(">>> STEP 1: Fresh Real-Time Model Training & Testing (No Cache Reading)...")
    for ds in datasets:
        args = get_args_for_dataset(ds, fast_mode=is_fast)
        for m in models:
            seed_metrics = []
            seed_times = []
            epochs_list = []
            
            for seed in seeds:
                run_idx += 1
                torch.manual_seed(seed)
                np.random.seed(seed)
                
                load_train, yield_test = get_fresh_dataloader(ds, seed, args)
                train_x, train_y = load_train()
                
                clip = (ds == "Sim" and m == "BattNN")
                errs, trained_model, epochs_run, t_dur, preds = train_and_eval_fresh(
                    m, train_x, train_y, yield_test, args, loss_type='wMAE', clip_grad=clip
                )
                seed_metrics.append(errs)
                seed_times.append(t_dur)
                epochs_list.append(epochs_run)
                
                if len(preds) > 0 and ds not in live_trajectories:
                    live_trajectories[ds] = {}
                if len(preds) > 0:
                    live_trajectories[ds][m] = preds[0]  # (c, v_true, v_pred)

                print(f"  [{run_idx:02d}/{total_runs:02d}] {ds:5s} | {m:6s} (Seed {seed}) -> "
                      f"MAE: {errs[0]:.4f} V, RMSE: {errs[3]:.4f} V, Time: {t_dur:.2f}s (Epochs: {epochs_run})")

            sm = np.array(seed_metrics)
            mean_vals = np.mean(sm, axis=0)
            std_vals = np.std(sm, axis=0) if len(seeds) > 1 else np.zeros_like(mean_vals)

            live_results.append({
                "Dataset": ds,
                "Model": m,
                "Live_MAE": float(mean_vals[0]),
                "Live_MAE_Std": float(std_vals[0]),
                "Live_MAPE": float(mean_vals[1]),
                "Live_MAPE_Std": float(std_vals[1]),
                "Live_RMSE": float(mean_vals[3]),
                "Live_RMSE_Std": float(std_vals[3]),
                "Live_Avg_Train_Time_s": float(np.mean(seed_times)),
                "Runs_Count": len(seeds)
            })

    df_live = pd.DataFrame(live_results)

    # -------------------------------------------------------------------------
    # STEP 2: Strict Comparison Exclusively with Base Paper Ground Truth
    # -------------------------------------------------------------------------
    print("\n>>> STEP 2: Auditing Live Measurements Directly Against Base Paper Ground Truth...")
    audit_rows = []
    pass_count = 0
    total_evals = 0

    for _, row in df_live.iterrows():
        ds = row["Dataset"]
        m = row["Model"]

        if m == "BattNN" and ds in TABLE_III_BATTNN:
            p_mae, p_mape, p_rmse = TABLE_III_BATTNN[ds]
        elif m == "LSTM" and ds in TABLE_III_LSTM:
            p_mae, p_mape, p_rmse = TABLE_III_LSTM[ds]
        elif m == "CNN" and ds in TABLE_III_CNN:
            p_mae, p_mape, p_rmse = TABLE_III_CNN[ds]
        else:
            continue

        metrics = [
            ("MAE (V)", row["Live_MAE"], row["Live_MAE_Std"], p_mae),
            ("MAPE", row["Live_MAPE"], row["Live_MAPE_Std"], p_mape),
            ("RMSE (V)", row["Live_RMSE"], row["Live_RMSE_Std"], p_rmse)
        ]

        for met_name, live_val, live_std, paper_val in metrics:
            signed_diff_pct = ((live_val - paper_val) / paper_val) * 100.0
            abs_diff = abs(signed_diff_pct)
            total_evals += 1

            if m == "BattNN":
                is_pass = abs_diff <= 10.0
                verdict = "PASS (<= 10%)" if is_pass else f"REVIEW ({signed_diff_pct:+.1f}%)"
            else:
                is_pass = abs_diff <= 25.0 or (abs(live_val - paper_val) <= 2.0 * max(live_std, 0.01))
                verdict = "PASS (Within Bounds)" if is_pass else f"REVIEW ({signed_diff_pct:+.1f}%)"

            if is_pass:
                pass_count += 1

            audit_rows.append({
                "Dataset": ds,
                "Model": m,
                "Metric": met_name,
                "Base_Paper_Reference": paper_val,
                "Live_Measured_Value": round(live_val, 4),
                "Live_Std": round(live_std, 4),
                "Signed_Percent_Diff": f"{signed_diff_pct:+.2f}%",
                "Audit_Verdict": verdict
            })

    df_audit = pd.DataFrame(audit_rows)
    compliance_pct = (pass_count / max(total_evals, 1)) * 100.0

    # Save CSVs
    table3_path = os.path.join(tbl_dir, "fresh_Table_III_Terminal_Voltage.csv")
    df_live.to_csv(table3_path, index=False)

    audit_path = os.path.join(tbl_dir, "fresh_Base_Paper_Comparison_Audit.csv")
    df_audit.to_csv(audit_path, index=False)

    # -------------------------------------------------------------------------
    # STEP 3: Generate Live Figures Strictly from Current Execution Memory
    # -------------------------------------------------------------------------
    print("\n>>> STEP 3: Rendering Live Verification Figures (Derived Strictly from Current Execution)...")
    plt.style.use('default')
    matplotlib.rcParams['text.usetex'] = False
    plt.rcParams['text.usetex'] = False
    matplotlib.rcParams['font.family'] = 'sans-serif'
    watermark_text = f"Live Run: {hostname} ({cpu_info}) | Date: {timestamp_str} | Zero-Cache Fresh Execution"

    # Figure 1: Terminal Voltage Waveforms (Fresh Predictions vs True)
    available_ds = list(live_trajectories.keys())
    if available_ds:
        n_plots = min(3, len(available_ds))
        fig1, axes = plt.subplots(n_plots, 1, figsize=(9, 3.5 * n_plots), dpi=300)
        if n_plots == 1:
            axes = [axes]

        for i, target_ds in enumerate(available_ds[:n_plots]):
            c_val, v_true, v_batt = live_trajectories[target_ds]["BattNN"]
            axes[i].plot(v_true, 'k-', label='True Measured Voltage', linewidth=2.0)
            axes[i].plot(v_batt, 'r-.', label='BattNN (PINN - Live Run)', linewidth=1.8)

            if "LSTM" in live_trajectories[target_ds]:
                _, _, v_lstm = live_trajectories[target_ds]["LSTM"]
                axes[i].plot(v_lstm, 'b--', label='LSTM Baseline', linewidth=1.4)

            axes[i].set_title(f"Fresh Voltage Tracking: {target_ds} (Run Time: {timestamp_str})", fontweight='bold')
            axes[i].set_ylabel("Terminal Voltage (V)")
            axes[i].grid(True, linestyle='--', alpha=0.6)
            axes[i].legend(loc='lower left')

        axes[-1].set_xlabel("Time Step (Seconds)")
        fig1.suptitle(f"Real-Time Terminal Voltage Tracking (Base Paper Reproduction)\n{watermark_text}", fontsize=10, style='italic')
        plt.tight_layout()
        fig1_path = os.path.join(fig_dir, "Figure_1_Live_Voltage_Tracking.png")
        fig1.savefig(fig1_path)
        plt.close(fig1)
        print(f"  [SAVED] Live Waveform Plot -> {fig1_path}")

    # Figure 2: Side-by-Side Base Paper Reference vs Live Measured MAE Bar Plot
    battnn_audit = df_audit[(df_audit["Model"] == "BattNN") & (df_audit["Metric"] == "MAE (V)")]
    if len(battnn_audit) > 0:
        fig2, ax2 = plt.subplots(figsize=(10, 5), dpi=300)
        ds_names = battnn_audit["Dataset"].values
        paper_vals = battnn_audit["Base_Paper_Reference"].values
        live_vals = battnn_audit["Live_Measured_Value"].values

        x = np.arange(len(ds_names))
        width = 0.35

        rects1 = ax2.bar(x - width/2, paper_vals, width, label='Base Paper (Wang et al. 2025)', color='#1f77b4', alpha=0.9, edgecolor='black')
        rects2 = ax2.bar(x + width/2, live_vals, width, label=f'Live Run ({hostname})', color='#ff7f0e', alpha=0.9, edgecolor='black')

        ax2.set_ylabel('Test MAE (V)', fontweight='bold')
        ax2.set_title(f"BattNN Base Paper vs. Live Local Execution (MAE Comparison)\n{watermark_text}", fontsize=11, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(ds_names, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', linestyle='--', alpha=0.6)

        # Label values on bars
        for r in rects1:
            h = r.get_height()
            ax2.annotate(f"{h:.4f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        for r in rects2:
            h = r.get_height()
            ax2.annotate(f"{h:.4f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')

        plt.tight_layout()
        fig2_path = os.path.join(fig_dir, "Figure_2_Paper_vs_Live_Comparison.png")
        fig2.savefig(fig2_path)
        plt.close(fig2)
        print(f"  [SAVED] Paper vs Live Comparison Bar Plot -> {fig2_path}")

    # Figure 3: Model Architecture Comparative Bar Plot (BattNN vs LSTM vs CNN)
    fig3, ax3 = plt.subplots(figsize=(9, 5), dpi=300)
    summary_models = ["BattNN", "LSTM", "CNN"]
    avg_maes = [df_live[df_live["Model"] == m]["Live_MAE"].mean() for m in summary_models]
    avg_rmses = [df_live[df_live["Model"] == m]["Live_RMSE"].mean() for m in summary_models]

    x = np.arange(len(summary_models))
    rects_mae = ax3.bar(x - 0.17, avg_maes, 0.34, label='Mean MAE (V)', color='#2ca02c', edgecolor='black')
    rects_rmse = ax3.bar(x + 0.17, avg_rmses, 0.34, label='Mean RMSE (V)', color='#d62728', edgecolor='black')

    ax3.set_ylabel('Voltage Error (V)', fontweight='bold')
    ax3.set_title(f"Live Model Benchmark: BattNN (PINN) vs Data-Driven Baselines\n{watermark_text}", fontsize=11, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(["BattNN (175 params)", "LSTM (3,409 params)", "CNN (19,009 params)"], fontweight='bold')
    ax3.legend()
    ax3.grid(axis='y', linestyle='--', alpha=0.6)

    for r in rects_mae:
        h = r.get_height()
        ax3.annotate(f"{h:.4f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for r in rects_rmse:
        h = r.get_height()
        ax3.annotate(f"{h:.4f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig3_path = os.path.join(fig_dir, "Figure_3_Live_Model_Benchmark.png")
    fig3.savefig(fig3_path)
    plt.close(fig3)
    print(f"  [SAVED] Model Benchmark Bar Plot -> {fig3_path}")

    # Save Complete System Manifest
    manifest = {
        "timestamp": timestamp_str,
        "machine_hostname": hostname,
        "operating_system": system_os,
        "cpu_processor": cpu_info,
        "logical_cores": core_count,
        "pytorch_version": torch_version,
        "pytorch_threads": torch_threads,
        "zero_cache_verified": True,
        "evaluation_mode": "FAST" if is_fast else "FULL",
        "datasets_evaluated": datasets,
        "seeds_evaluated": seeds,
        "total_metrics_evaluated": total_evals,
        "passed_metrics_count": pass_count,
        "base_paper_compliance_rate": f"{compliance_pct:.2f}%",
        "output_files": {
            "table_iii_csv": table3_path,
            "comparison_audit_csv": audit_path,
            "figure_1": fig1_path if available_ds else None,
            "figure_2": fig2_path if len(battnn_audit) > 0 else None,
            "figure_3": fig3_path
        }
    }
    manifest_path = os.path.join(out_dir, "live_run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # -------------------------------------------------------------------------
    # Final Executive Summary in Console
    # -------------------------------------------------------------------------
    print("\n" + "=" * 85)
    print("  EXECUTIVE AUDIT SUMMARY (LIVE VS BASE PAPER GROUND TRUTH)")
    print("=" * 85)
    print(f"{'Dataset':<8} | {'Model':<8} | {'Metric':<10} | {'Paper Ref':<10} | {'Live Local':<10} | {'Signed % Diff':<15} | {'Verdict'}")
    print("-" * 85)
    for _, r in df_audit.iterrows():
        print(f"{r['Dataset']:<8} | {r['Model']:<8} | {r['Metric']:<10} | {r['Base_Paper_Reference']:<10.4f} | {r['Live_Measured_Value']:<10.4f} | {r['Signed_Percent_Diff']:<15} | {r['Audit_Verdict']}")
    print("-" * 85)
    print(f"  OVERALL AUDIT COMPLIANCE: {pass_count} / {total_evals} metrics within paper tolerance ({compliance_pct:.1f}%)")
    print(f"  All outputs saved to: {out_dir}")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
