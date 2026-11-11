#!/usr/bin/env python3
"""
RUN_VERIFIED_FRESH.PY
=============================================================================
Strict Zero-Cache, Fully Verifiable Base Paper Reproduction Suite
Base Paper:
  "Inherently Interpretable Physics-Informed Neural Network for Battery
   Modeling and Prognosis", F. Wang et al., IEEE TNNLS Vol. 36 No. 1, Jan 2025.
=============================================================================
"""

import os
import sys

# Headless matplotlib configuration must happen first
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = False

import time
import socket
import platform
import argparse
import json
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import loadmat, savemat

# Setup relative paths
REPO_ROOT = Path(__file__).resolve().parent
BATTNN_DIR = REPO_ROOT / "references" / "BattNN"
if str(BATTNN_DIR) not in sys.path:
    sys.path.insert(0, str(BATTNN_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Scienceplots safe guard
try:
    import scienceplots  # noqa
except Exception:
    pass
plt.style.use('default')
matplotlib.rcParams['text.usetex'] = False
plt.rcParams['text.usetex'] = False

from BattNN import BattNN
from RNN import LSTM
from CNN import CNN
from functions import eval_metrix
from paper_reference import (
    TABLE_III_BATTNN, TABLE_III_LSTM, TABLE_III_CNN,
    TABLE_IV_MSE_BATTNN, TABLE_V_PAPER
)
from dataloader.load_Lab_data import LabDataSperate
from dataloader.load_sim_data import (
    load_train_data as load_sim_train_data,
    yield_test_data as yield_sim_test_data
)

# -----------------------------------------------------------------------------
# Color definitions (Fixed, offline safe)
# -----------------------------------------------------------------------------
COLOR_BATTNN = "#0066FF"   # Electric blue
COLOR_LSTM   = "#FF4444"   # Coral red
COLOR_CNN    = "#2ECC71"   # Forest green
COLOR_PAPER  = "#FFD700"   # Gold
COLOR_TRUE   = "#111111"   # Dark charcoal / black


# -----------------------------------------------------------------------------
# NASA Data Loader with deterministic seed per run
# -----------------------------------------------------------------------------
class NASAdataMulti():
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
        epoch = 150 if fast_mode else 800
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


def get_dataloader(ds_name, seed, args):
    if ds_name.startswith("Lab"):
        b_num = int(ds_name.replace("Lab", ""))
        dl = LabDataSperate(
            path=str(BATTNN_DIR / 'data' / 'LabData'),
            n=args.batch_size, length=args.seq_len, test_id=b_num
        )
        return dl.load_train_data, dl.yield_test_data
    elif ds_name.startswith("RW"):
        mat_path = str(BATTNN_DIR / 'data' / 'NASA11' / f'Dis_{ds_name}.mat')
        dl = NASAdataMulti(mat_path, n=args.batch_size, length=args.seq_len, seed=seed)
        return dl.load_train_data, dl.yield_test_data
    elif ds_name == "Sim":
        train_folder = str(BATTNN_DIR / 'data' / 'SimData' / 'current=[2, 8] len=[60, 200] train')
        test_folder = str(BATTNN_DIR / 'data' / 'SimData' / 'current=[2, 8] len=[60, 200] test')
        load_train = lambda: load_sim_train_data(folder=train_folder, n=args.batch_size, length=args.seq_len)
        yield_test = lambda: yield_sim_test_data(folder=test_folder)
        return load_train, yield_test


# -----------------------------------------------------------------------------
# Training function - Always Live, Never Cached
# -----------------------------------------------------------------------------
def train_and_eval_live(model_name, train_x, train_y, test_iter, args, loss_type='wMAE', clip_grad=False):
    if model_name == "BattNN":
        model = BattNN(args)
        if loss_type == 'MSE':
            model.loss = nn.MSELoss()
    elif model_name == "LSTM":
        model = LSTM(args)
    elif model_name == "CNN":
        model = CNN(args)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    c_tensor = torch.from_numpy(train_x.astype(np.float32))
    v_tensor = torch.from_numpy(train_y.astype(np.float32))
    model.get_data(x=c_tensor, label=v_tensor)

    min_loss = float('inf')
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

        loss_val = loss.item()
        if loss_val < min_loss:
            min_loss = loss_val
            stop = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if stop > 50:
            break

    elapsed_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate on test set
    test_errors = []
    test_predictions = []
    for c, v in test_iter():
        c_t = torch.from_numpy(c.astype(np.float32))
        with torch.no_grad():
            pred, _ = model.predict(c_t.view(1, -1))
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            if model_name == 'BattNN':
                pred = pred[0]
            met = eval_metrix(v, pred)
            test_errors.append(met)
            if len(test_predictions) < 3:
                test_predictions.append((c, v, pred))

    mean_errors = np.mean(test_errors, axis=0) if test_errors else np.array([np.nan, np.nan, np.nan, np.nan])
    return mean_errors, model, epochs_run, elapsed_time, test_predictions


# -----------------------------------------------------------------------------
# Export weights to MATLAB .mat
# -----------------------------------------------------------------------------
def export_battnn_to_mat(model, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sd = model.state_dict()
    weights = {
        'f1_W1': sd['SOC.0.weight'].cpu().numpy(),
        'f1_b1': sd['SOC.0.bias'].cpu().numpy(),
        'f1_W2': sd['SOC.1.weight'].cpu().numpy(),
        'f1_b2': sd['SOC.1.bias'].cpu().numpy(),
        'f2_W1': sd['f.0.weight'].cpu().numpy(),
        'f2_b1': sd['f.0.bias'].cpu().numpy(),
        'f2_W2': sd['f.2.weight'].cpu().numpy(),
        'f2_b2': sd['f.2.bias'].cpu().numpy(),
        'f2_W3': sd['f.4.weight'].cpu().numpy(),
        'f2_b3': sd['f.4.bias'].cpu().numpy(),
        'f3_W1': sd['g.0.weight'].cpu().numpy(),
        'f3_b1': sd['g.0.bias'].cpu().numpy(),
        'f3_W2': sd['g.2.weight'].cpu().numpy(),
        'f3_b2': sd['g.2.bias'].cpu().numpy(),
        'f3_W3': sd['g.4.weight'].cpu().numpy(),
        'f3_b3': sd['g.4.bias'].cpu().numpy(),
    }
    savemat(str(out_path), weights)


# -----------------------------------------------------------------------------
# Main Runner
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Live Fresh Verified BattNN Reproduction Suite")
    parser.add_argument("--fast", action="store_true", help="Quick mode (Lab1+Lab2+RW3+Sim, seed 2024, 150 epochs)")
    parser.add_argument("--threads", type=int, default=None, help="Set torch CPU threads")
    args_cli = parser.parse_args()

    start_iso = datetime.now().isoformat()
    start_perf = time.perf_counter()

    # Hardware & Environment Identity
    hostname = socket.gethostname()
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_info = platform.processor() or "Unknown CPU"
    logical_cores = os.cpu_count() or 1
    py_ver = platform.python_version()
    torch_ver = torch.__version__

    if args_cli.threads is not None and args_cli.threads > 0:
        torch.set_num_threads(args_cli.threads)
    torch_threads = torch.get_num_threads()

    now_dt = datetime.now()
    timestamp_compact = now_dt.strftime("%Y%m%d_%H%M%S")
    timestamp_iso = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    # -------------------------------------------------------------------------
    # Task 1a: Cache Clearing (Hard Delete, Abort on Failure)
    # -------------------------------------------------------------------------
    reproduced_base = REPO_ROOT / "reproduction_pkg" / "reproduced_results"
    cache_dirs_to_clean = [
        reproduced_base / "cache",
        REPO_ROOT / "fresh_benchmark_results" / "cache"
    ]
    deleted_files = []

    for c_dir in cache_dirs_to_clean:
        if c_dir.exists():
            for f in c_dir.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files.append(str(f))
                except Exception as e:
                    print(f"FATAL: Failed to delete cache file {f}: {e}")
                    sys.exit(1)

    # Check and remove any FAST_SMOKE_TEST_* files
    if reproduced_base.exists():
        for f in reproduced_base.glob("FAST_SMOKE_TEST_*"):
            try:
                if f.is_file():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f)
                deleted_files.append(str(f))
            except Exception as e:
                print(f"FATAL: Failed to delete FAST_SMOKE_TEST file {f}: {e}")
                sys.exit(1)

    print(f"CACHE CLEARED: {len(deleted_files)} files deleted")

    # -------------------------------------------------------------------------
    # Create Timestamped Output Folder
    # -------------------------------------------------------------------------
    run_folder_name = f"LIVE_{hostname}_{timestamp_compact}"
    run_output_dir = reproduced_base / run_folder_name
    tables_dir = run_output_dir / "tables"
    figures_dir = run_output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    mode_name = "FAST" if args_cli.fast else "FULL"
    file_prefix = f"FAST_{hostname}_{timestamp_compact}_" if args_cli.fast else ""

    if args_cli.fast:
        datasets = ["Lab1", "Lab2", "RW3", "Sim"]
        seeds = [2024]
        sweep_lens = [30, 60]
        sweep_samples = [10, 30]
        t5_runs = 2
    else:
        datasets = ["Lab1", "Lab2", "Lab3", "Lab4", "Lab5", "Lab6", "RW3", "RW4", "RW5", "RW6", "Sim"]
        seeds = [2021, 2022, 2023, 2024, 2025]
        sweep_lens = list(range(20, 110, 10))
        sweep_samples = list(range(10, 110, 10))
        t5_runs = 20

    print("=" * 80)
    print(f"LIVE REPRODUCIBILITY EXECUTION — {hostname} — {timestamp_iso}")
    print(f"CPU: {cpu_info} ({logical_cores} cores, {torch_threads} threads) | OS: {os_info}")
    print(f"PyTorch: {torch_ver} (CPU) | Mode: {mode_name}")
    print(f"Output Directory: {run_output_dir}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Task 1b: Train Table III & Table IV (wMAE vs MSE)
    # -------------------------------------------------------------------------
    table3_records = []
    table4_records = []
    models = ["BattNN", "LSTM", "CNN"]
    live_sample_trajectories = {}
    last_trained_lab1_battnn = None

    for ds in datasets:
        args = get_args_for_dataset(ds, fast_mode=args_cli.fast)

        # Standard training across models
        for m in models:
            seed_metrics = []
            for seed in seeds:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                load_train, yield_test = get_dataloader(ds, seed, args)
                train_x, train_y = load_train()

                clip = (ds == "Sim" and m == "BattNN")
                errs, trained_model, epochs_run, elapsed_s, preds = train_and_eval_live(
                    m, train_x, train_y, yield_test, args, loss_type='wMAE', clip_grad=clip
                )
                print(f"[LIVE] {ds:5s} {m:6s} Seed {seed} Epochs {epochs_run:3d} MAE {errs[0]:.4f} V  {elapsed_s:.1f}s")
                seed_metrics.append(errs)

                if ds == "Lab1" and m == "BattNN":
                    last_trained_lab1_battnn = trained_model

                if ds not in live_sample_trajectories:
                    live_sample_trajectories[ds] = {}
                if len(preds) > 0 and m not in live_sample_trajectories[ds]:
                    live_sample_trajectories[ds][m] = preds[0]

            sm = np.array(seed_metrics)
            mean_vals = np.mean(sm, axis=0)
            std_vals = np.std(sm, axis=0) if len(seeds) > 1 else np.zeros_like(mean_vals)

            table3_records.append({
                "Dataset": ds,
                "Model": m,
                "MAE_Mean": float(mean_vals[0]),
                "MAE_Std": float(std_vals[0]),
                "MAPE_Mean": float(mean_vals[1]),
                "MAPE_Std": float(std_vals[1]),
                "RMSE_Mean": float(mean_vals[3]),
                "RMSE_Std": float(std_vals[3]),
                "Runs": len(seeds)
            })

        # Table IV: BattNN with MSE loss ablation
        mse_seed_metrics = []
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            load_train, yield_test = get_dataloader(ds, seed, args)
            train_x, train_y = load_train()
            errs, _, epochs_run, elapsed_s, _ = train_and_eval_live(
                "BattNN", train_x, train_y, yield_test, args, loss_type='MSE'
            )
            print(f"[LIVE] {ds:5s} BattNN-MSE Seed {seed} Epochs {epochs_run:3d} MAE {errs[0]:.4f} V  {elapsed_s:.1f}s")
            mse_seed_metrics.append(errs)

        mse_sm = np.array(mse_seed_metrics)
        mse_mean = np.mean(mse_sm, axis=0)[0]
        mse_std = np.std(mse_sm, axis=0)[0] if len(seeds) > 1 else 0.0

        # Retrieve BattNN wMAE mean
        wmae_row = [r for r in table3_records if r["Dataset"] == ds and r["Model"] == "BattNN"][-1]
        wmae_mean = wmae_row["MAE_Mean"]
        wmae_std = wmae_row["MAE_Std"]
        adv_pct = ((mse_mean - wmae_mean) / mse_mean) * 100.0 if mse_mean > 0 else 0.0

        table4_records.append({
            "Dataset": ds,
            "Proposed_wMAE_MAE": f"{wmae_mean:.4f} ± {wmae_std*1000:.1f}",
            "Ablation_MSE_MAE": f"{mse_mean:.4f} ± {mse_std*1000:.1f}",
            "Proposed_wMAE_Mean": wmae_mean,
            "Proposed_wMAE_Std": wmae_std,
            "Ablation_MSE_Mean": mse_mean,
            "Ablation_MSE_Std": mse_std,
            "wMAE_Advantage_Pct": round(adv_pct, 2)
        })

    df_t3 = pd.DataFrame(table3_records)
    df_t4 = pd.DataFrame(table4_records)

    # -------------------------------------------------------------------------
    # Task 1b: Table V Training Benchmark (Live Runs)
    # -------------------------------------------------------------------------
    print(f"\n[LIVE] Running Table V Training Benchmark ({t5_runs} runs per model)...")
    args_t5 = get_args_for_dataset("Lab1", fast_mode=args_cli.fast)
    dummy_x = np.random.randn(30, 60).astype(np.float32)
    dummy_y = (np.ones((30, 60)) * 3.7 + np.random.randn(30, 60) * 0.1).astype(np.float32)

    table5_records = []
    for m in ["BattNN", "LSTM", "CNN"]:
        durations = []
        epochs_logged = []
        for r in range(t5_runs):
            t0 = time.perf_counter()
            if m == "BattNN":
                mod = BattNN(args_t5)
            elif m == "LSTM":
                mod = LSTM(args_t5)
            elif m == "CNN":
                mod = CNN(args_t5)
            mod.get_data(x=torch.from_numpy(dummy_x), label=torch.from_numpy(dummy_y))
            mod.train()
            durations.append(time.perf_counter() - t0)
            epochs_logged.append(getattr(mod, 'iter', 0))

        mean_dur = float(np.mean(durations))
        std_dur = float(np.std(durations)) if t5_runs > 1 else 0.0
        paper_dur = TABLE_V_PAPER[m]["training_time_s"]
        paper_params = TABLE_V_PAPER[m]["learnable_params"]
        local_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)

        table5_records.append({
            "Model": m,
            "Paper_Learnable_Params": paper_params,
            "Local_Learnable_Params": local_params,
            "Param_Match": "EXACT" if local_params == paper_params else "MISMATCH",
            "Paper_Training_Time_s": paper_dur,
            "Local_Training_Time_s": f"{mean_dur:.2f} ± {std_dur:.2f}",
            "Local_Mean_s": round(mean_dur, 2),
            "Local_Std_s": round(std_dur, 2),
            "Avg_Epochs_Run": round(float(np.mean(epochs_logged)), 1),
            "Hardware_Identity": f"{hostname} | {cpu_info} | {torch_threads} Threads"
        })
        print(f"[LIVE] Table V: {m:6s} | Params: {local_params} | Time: {mean_dur:.2f}s ± {std_dur:.2f}s")

    df_t5 = pd.DataFrame(table5_records)

    # -------------------------------------------------------------------------
    # Task 1b: Live Sweeps for Fig 14 (Sequence Length) & Fig 15 (Samples)
    # -------------------------------------------------------------------------
    print("\n[LIVE] Executing Sequence Length Sensitivity Sweep (SimData)...")
    sim_train_folder = str(BATTNN_DIR / 'data' / 'SimData' / 'current=[2, 8] len=[60, 200] train')
    sim_test_folder = str(BATTNN_DIR / 'data' / 'SimData' / 'current=[2, 8] len=[60, 200] test')

    fig14_sweep_data = {"BattNN": [], "LSTM": []}
    for sl in sweep_lens:
        args_sl = get_args_for_dataset("Sim", fast_mode=args_cli.fast)
        args_sl.seq_len = sl
        train_x, train_y = load_sim_train_data(folder=sim_train_folder, n=args_sl.batch_size, length=sl)
        err_b, _, _, _, _ = train_and_eval_live("BattNN", train_x, train_y, lambda: yield_sim_test_data(folder=sim_test_folder), args_sl)
        err_l, _, _, _, _ = train_and_eval_live("LSTM", train_x, train_y, lambda: yield_sim_test_data(folder=sim_test_folder), args_sl)
        fig14_sweep_data["BattNN"].append(float(err_b[0]))
        fig14_sweep_data["LSTM"].append(float(err_l[0]))
        print(f"[LIVE] SeqLen {sl:3d} | BattNN MAE: {err_b[0]:.4f} V | LSTM MAE: {err_l[0]:.4f} V")

    print("\n[LIVE] Executing Training Sample Count Sensitivity Sweep (SimData)...")
    fig15_sweep_data = {"BattNN": [], "LSTM": []}
    for sc in sweep_samples:
        args_sc = get_args_for_dataset("Sim", fast_mode=args_cli.fast)
        args_sc.batch_size = sc
        train_x, train_y = load_sim_train_data(folder=sim_train_folder, n=sc, length=60)
        err_b, _, _, _, _ = train_and_eval_live("BattNN", train_x, train_y, lambda: yield_sim_test_data(folder=sim_test_folder), args_sc)
        err_l, _, _, _, _ = train_and_eval_live("LSTM", train_x, train_y, lambda: yield_sim_test_data(folder=sim_test_folder), args_sc)
        fig15_sweep_data["BattNN"].append(float(err_b[0]))
        fig15_sweep_data["LSTM"].append(float(err_l[0]))
        print(f"[LIVE] Samples {sc:3d} | BattNN MAE: {err_b[0]:.4f} V | LSTM MAE: {err_l[0]:.4f} V")

    # -------------------------------------------------------------------------
    # Task 3 & 5: Build Comparison Audit & Verdicts
    # -------------------------------------------------------------------------
    comparison_rows = []
    pass_count = 0
    total_rows = 0
    battnn_pass_count = 0
    battnn_total = 0
    review_rows_manifest = []

    # Table III Auditing
    for _, row in df_t3.iterrows():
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
            ("MAE (V)", row["MAE_Mean"], row["MAE_Std"], p_mae),
            ("MAPE", row["MAPE_Mean"], row["MAPE_Std"], p_mape),
            ("RMSE (V)", row["RMSE_Mean"], row["RMSE_Std"], p_rmse)
        ]

        for met_name, loc_val, loc_std, ref_val in metrics:
            total_rows += 1
            if m == "BattNN":
                battnn_total += 1

            signed_diff_pct = ((loc_val - ref_val) / ref_val) * 100.0
            abs_diff = abs(signed_diff_pct)

            if m == "BattNN":
                is_pass = abs_diff <= 10.0
                verdict = "PASS (<= 10%)" if is_pass else f"REVIEW ({signed_diff_pct:+.1f}%)"
            else:
                is_pass = (abs_diff <= 25.0) or (abs(loc_val - ref_val) <= 2.0 * max(loc_std, 1e-4))
                verdict = "PASS (Within Bounds)" if is_pass else f"REVIEW ({signed_diff_pct:+.1f}%)"

            if is_pass:
                pass_count += 1
                if m == "BattNN":
                    battnn_pass_count += 1
            else:
                review_rows_manifest.append({
                    "dataset": ds,
                    "model": m,
                    "metric": met_name,
                    "paper_value": float(ref_val),
                    "local_value": round(float(loc_val), 4),
                    "diff_pct": f"{signed_diff_pct:+.2f}%"
                })

            comparison_rows.append({
                "Section": "Table III Tracking",
                "Dataset": ds,
                "Model": m,
                "Metric": met_name,
                "Paper_Reference_Value": ref_val,
                "Local_Reproduced_Mean": round(float(loc_val), 4),
                "Local_Std": round(float(loc_std), 4),
                "Signed_Percent_Diff": f"{signed_diff_pct:+.2f}%",
                "Validation_Verdict": verdict,
                "wMAE_Better_Than_MSE": "N/A"
            })

    # Table IV Auditing
    for _, row in df_t4.iterrows():
        ds = row["Dataset"]
        if ds in TABLE_IV_MSE_BATTNN:
            ref_mse_mae = TABLE_IV_MSE_BATTNN[ds]
            loc_mse_mae = row["Ablation_MSE_Mean"]
            loc_mse_std = row["Ablation_MSE_Std"]
            loc_wmae_mae = row["Proposed_wMAE_Mean"]

            total_rows += 1
            battnn_total += 1

            signed_diff_pct = ((loc_mse_mae - ref_mse_mae) / ref_mse_mae) * 100.0
            is_pass = abs(signed_diff_pct) <= 15.0
            verdict = "PASS (<= 15%)" if is_pass else f"REVIEW ({signed_diff_pct:+.1f}%)"

            if is_pass:
                pass_count += 1
                battnn_pass_count += 1
            else:
                review_rows_manifest.append({
                    "dataset": ds,
                    "model": "BattNN-MSE",
                    "metric": "MSE-loss MAE (V)",
                    "paper_value": float(ref_mse_mae),
                    "local_value": round(float(loc_mse_mae), 4),
                    "diff_pct": f"{signed_diff_pct:+.2f}%"
                })

            comparison_rows.append({
                "Section": "Table IV Ablation",
                "Dataset": ds,
                "Model": "BattNN-MSE",
                "Metric": "MSE-loss MAE (V)",
                "Paper_Reference_Value": ref_mse_mae,
                "Local_Reproduced_Mean": round(float(loc_mse_mae), 4),
                "Local_Std": round(float(loc_mse_std), 4),
                "Signed_Percent_Diff": f"{signed_diff_pct:+.2f}%",
                "Validation_Verdict": verdict,
                "wMAE_Better_Than_MSE": "yes" if loc_wmae_mae < loc_mse_mae else "no"
            })

    df_comp = pd.DataFrame(comparison_rows)

    # Save Tables
    t3_path = tables_dir / f"{file_prefix}Table_III_LIVE.csv"
    t4_path = tables_dir / f"{file_prefix}Table_IV_LIVE.csv"
    t5_path = tables_dir / f"{file_prefix}Table_V_LIVE.csv"
    comp_path = tables_dir / f"{file_prefix}comparison_LIVE.csv"

    df_t3.to_csv(t3_path, index=False)
    df_t4.to_csv(t4_path, index=False)
    df_t5.to_csv(t5_path, index=False)
    df_comp.to_csv(comp_path, index=False)

    # -------------------------------------------------------------------------
    # Task 2: Figures (Fig11, Fig12, Fig13, Fig14, Fig15) - Live Rendered
    # -------------------------------------------------------------------------
    print("\n[LIVE] Rendering all 5 publication figures from memory arrays...")
    plt.style.use('default')
    matplotlib.rcParams['text.usetex'] = False
    plt.rcParams['text.usetex'] = False
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'

    watermark_stamp = f"LIVE RUN: {hostname} | {cpu_info} | {timestamp_iso}"
    corner_watermark = f"© {hostname} {timestamp_iso[:10]}"

    def apply_watermark(ax):
        ax.text(0.98, 0.02, corner_watermark,
                transform=ax.transAxes, fontsize=8, color='gray',
                alpha=0.6, ha='right', va='bottom', style='italic')

    # Fig 11: Voltage Tracking Waveforms
    fig11_ds_list = [d for d in ["Lab1", "RW3", "Sim"] if d in live_sample_trajectories]
    fig11, axes11 = plt.subplots(len(fig11_ds_list), 1, figsize=(7, 3.2 * len(fig11_ds_list)), dpi=300)
    if len(fig11_ds_list) == 1:
        axes11 = [axes11]

    for i, target_ds in enumerate(fig11_ds_list):
        c, v_true, v_b = live_sample_trajectories[target_ds]["BattNN"]
        axes11[i].plot(v_true, color=COLOR_TRUE, linestyle='-', label='True Voltage', linewidth=1.5)
        axes11[i].plot(v_b, color=COLOR_BATTNN, linestyle='-.', label='BattNN (PINN)', linewidth=1.4)
        if "LSTM" in live_sample_trajectories[target_ds]:
            _, _, v_l = live_sample_trajectories[target_ds]["LSTM"]
            axes11[i].plot(v_l, color=COLOR_LSTM, linestyle='--', label='LSTM Baseline', linewidth=1.2)
        axes11[i].set_title(f"Figure 11 — Terminal Voltage Tracking on {target_ds}\n{watermark_stamp}", fontsize=9, fontweight='bold')
        axes11[i].set_ylabel('Voltage (V)')
        axes11[i].grid(True, linestyle='--', alpha=0.5)
        axes11[i].legend(loc='lower left', framealpha=0.85)
        apply_watermark(axes11[i])

    axes11[-1].set_xlabel('Time Step (s)')
    fig11.tight_layout()
    fig11_path = figures_dir / f"{file_prefix}Fig11_LIVE.png"
    fig11.savefig(fig11_path)
    plt.close(fig11)

    # Fig 12: Lab MAE Bar Plot with Error Bars
    lab_rows = df_t3[df_t3["Dataset"].str.startswith("Lab")]
    if len(lab_rows) > 0:
        fig12, ax12 = plt.subplots(figsize=(8, 4.5), dpi=300)
        ds_list = sorted(list(set(lab_rows["Dataset"])))
        x = np.arange(len(ds_list))
        w = 0.25
        model_color_map = {"CNN": COLOR_CNN, "LSTM": COLOR_LSTM, "BattNN": COLOR_BATTNN}
        for idx_m, m in enumerate(["CNN", "LSTM", "BattNN"]):
            m_sub = lab_rows[lab_rows["Model"] == m]
            means = [m_sub[m_sub["Dataset"] == d]["MAE_Mean"].values[0] for d in ds_list]
            stds = [m_sub[m_sub["Dataset"] == d]["MAE_Std"].values[0] for d in ds_list]
            ax12.bar(x + (idx_m - 1) * w, means, yerr=stds, width=w, capsize=3,
                     label=m, color=model_color_map[m], edgecolor='black', alpha=0.9)
        ax12.set_xticks(x)
        ax12.set_xticklabels(ds_list, fontweight='bold')
        ax12.set_ylabel('Test MAE (V)')
        ax12.set_title(f"Figure 12 — Test MAE across Lab Batteries with Real Error Bars\n{watermark_stamp}", fontsize=10, fontweight='bold')
        ax12.legend()
        ax12.grid(axis='y', linestyle='--', alpha=0.5)
        apply_watermark(ax12)
        fig12.tight_layout()
        fig12_path = figures_dir / f"{file_prefix}Fig12_LIVE.png"
        fig12.savefig(fig12_path)
        plt.close(fig12)

    # Fig 13: NASA RW Error Bars
    rw_rows = df_t3[df_t3["Dataset"].str.startswith("RW")]
    if len(rw_rows) > 0:
        fig13, ax13 = plt.subplots(figsize=(7, 4.5), dpi=300)
        rw_list = sorted(list(set(rw_rows["Dataset"])))
        x_rw = np.arange(len(rw_list))
        w_rw = 0.25
        for idx_m, m in enumerate(["CNN", "LSTM", "BattNN"]):
            m_sub = rw_rows[rw_rows["Model"] == m]
            means = [m_sub[m_sub["Dataset"] == d]["MAE_Mean"].values[0] for d in rw_list]
            stds = [m_sub[m_sub["Dataset"] == d]["MAE_Std"].values[0] for d in rw_list]
            ax13.bar(x_rw + (idx_m - 1) * w_rw, means, yerr=stds, width=w_rw, capsize=3,
                     label=m, color=model_color_map[m], edgecolor='black', alpha=0.9)
        ax13.set_xticks(x_rw)
        ax13.set_xticklabels(rw_list, fontweight='bold')
        ax13.set_ylabel('Test MAE (V)')
        ax13.set_title(f"Figure 13 — Test MAE across NASA Random Walk Batteries\n{watermark_stamp}", fontsize=10, fontweight='bold')
        ax13.legend()
        ax13.grid(axis='y', linestyle='--', alpha=0.5)
        apply_watermark(ax13)
        fig13.tight_layout()
        fig13_path = figures_dir / f"{file_prefix}Fig13_LIVE.png"
        fig13.savefig(fig13_path)
        plt.close(fig13)

    # Fig 14: Sequence Length Sweep
    fig14, ax14 = plt.subplots(figsize=(6, 4), dpi=300)
    ax14.plot(sweep_lens, fig14_sweep_data["BattNN"], color=COLOR_BATTNN, marker='o', label='BattNN (PINN)', linewidth=1.8)
    ax14.plot(sweep_lens, fig14_sweep_data["LSTM"], color=COLOR_LSTM, marker='s', linestyle='--', label='LSTM Baseline', linewidth=1.6)
    ax14.set_xlabel('Sequence Length')
    ax14.set_ylabel('Test MAE (V)')
    ax14.set_title(f"Figure 14 — Influence of Sequence Length on Sim Data\n{watermark_stamp}", fontsize=10, fontweight='bold')
    ax14.legend()
    ax14.grid(True, linestyle='--', alpha=0.5)
    apply_watermark(ax14)
    fig14.tight_layout()
    fig14_path = figures_dir / f"{file_prefix}Fig14_LIVE.png"
    fig14.savefig(fig14_path)
    plt.close(fig14)

    # Fig 15: Training Samples Sweep
    fig15, ax15 = plt.subplots(figsize=(6, 4), dpi=300)
    ax15.plot(sweep_samples, fig15_sweep_data["BattNN"], color=COLOR_BATTNN, marker='o', label='BattNN (PINN)', linewidth=1.8)
    ax15.plot(sweep_samples, fig15_sweep_data["LSTM"], color=COLOR_LSTM, marker='s', linestyle='--', label='LSTM Baseline', linewidth=1.6)
    ax15.set_xlabel('Number of Training Samples')
    ax15.set_ylabel('Test MAE (V)')
    ax15.set_title(f"Figure 15 — Influence of Sample Count on Sim Data\n{watermark_stamp}", fontsize=10, fontweight='bold')
    ax15.legend()
    ax15.grid(True, linestyle='--', alpha=0.5)
    apply_watermark(ax15)
    fig15.tight_layout()
    fig15_path = figures_dir / f"{file_prefix}Fig15_LIVE.png"
    fig15.savefig(fig15_path)
    plt.close(fig15)

    # -------------------------------------------------------------------------
    # Task 7: Optional MATLAB Verification
    # -------------------------------------------------------------------------
    matlab_status = "MATLAB: NOT AVAILABLE"
    if last_trained_lab1_battnn is not None:
        mat_export_path = REPO_ROOT / "matlab" / "BattNN-Lab-batch_size=30-seq_len=60.mat"
        export_battnn_to_mat(last_trained_lab1_battnn, mat_export_path)

        matlab_bin = shutil.which("matlab")
        if matlab_bin is not None:
            cmd = f'"{matlab_bin}" -batch "cd(\'{REPO_ROOT / "matlab"}\'); verify_vs_pytorch; compare_battnn_ecm; exit;"'
            try:
                res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
                matlab_status = f"EXECUTED (Exit Code: {res.returncode})"
            except Exception as e:
                matlab_status = f"EXECUTION FAILED ({e})"

    # -------------------------------------------------------------------------
    # Task 4: run_manifest_LIVE.json
    # -------------------------------------------------------------------------
    end_iso = datetime.now().isoformat()
    total_duration = time.perf_counter() - start_perf
    compliance_rate = (pass_count / max(total_rows, 1)) * 100.0

    manifest = {
        "run_id": run_folder_name,
        "machine": {
            "hostname": hostname,
            "cpu": cpu_info,
            "os": os_info,
            "python_version": py_ver,
            "torch_version": torch_ver,
            "threads": torch_threads,
            "logical_cores": logical_cores
        },
        "execution": {
            "start_iso8601": start_iso,
            "end_iso8601": end_iso,
            "duration_seconds": round(total_duration, 2),
            "mode": mode_name,
            "seeds": seeds,
            "datasets": datasets
        },
        "cache_cleared": {
            "files_deleted": deleted_files,
            "count": len(deleted_files)
        },
        "compliance": {
            "total_rows": total_rows,
            "pass_count": pass_count,
            "review_count": len(review_rows_manifest),
            "compliance_rate_pct": round(compliance_rate, 2),
            "battnn_pass_count": battnn_pass_count,
            "battnn_total": battnn_total
        },
        "review_rows": review_rows_manifest,
        "matlab_integration": matlab_status
    }

    manifest_path = run_output_dir / "run_manifest_LIVE.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # -------------------------------------------------------------------------
    # Task 9: Final Terminal Summary Block
    # -------------------------------------------------------------------------
    review_summary_list = [f"{r['dataset']} {r['model']} {r['metric']} {r['diff_pct']}" for r in review_rows_manifest]

    print("\n" + "=" * 80)
    print(f"LIVE RUN COMPLETE — {hostname} — {timestamp_iso}")
    print(f"CPU: {cpu_info} | OS: {os_info} | PyTorch: {torch_ver}")
    print(f"Cache cleared: {len(deleted_files)} files deleted before run")
    print(f"Datasets trained: {datasets}  Seeds: {seeds}")
    print(f"BattNN compliance: {battnn_pass_count}/{battnn_total} rows PASS")
    print(f"Overall compliance: {pass_count}/{total_rows} rows ({compliance_rate:.1f}%)")
    print(f"REVIEW rows: {review_summary_list}")
    print(f"Output folder: {run_output_dir}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

