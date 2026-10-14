"""
Controlled Benchmark Runner for BattNN (Paper B).

Strict Rules:
- Evaluates on available datasets: Cells B1-B6 (Leave-One-Cell-Out), NASA RW3-RW6, and SimData.
- Explicitly flags Cells B7 and B8 as missing from author local repository.
- Runs 5 repeated trials per experiment.
- Follows exact evaluation protocol: evaluates each test cycle completely, computes MAE, MAPE, RMSE,
  then averages across all test cycles of that cell.
- Records exact seeds, split indices, and per-trial outputs into manifest files.
"""

import os
import sys
import json
import time
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import scienceplots

# Ensure reference repo is on path
_this_dir = Path(__file__).resolve().parent
_ref_path = str(_this_dir.parent / "references" / "BattNN")
if _ref_path not in sys.path:
    sys.path.insert(0, _ref_path)

from BattNN import BattNN
from dataloader.load_Lab_data import LabDataSperate
from dataloader.load_NASA_data import NASAdata
import dataloader.load_sim_data as sim_loader
from sklearn import metrics
import numpy as np
import pandas as pd
import torch

def eval_metrix(true_label, pred_label):
    mae = float(metrics.mean_absolute_error(true_label, pred_label))
    mape = float(metrics.mean_absolute_percentage_error(true_label, pred_label))
    mse = float(metrics.mean_squared_error(true_label, pred_label))
    rmse = float(np.sqrt(mse))
    return mae, mape, mse, rmse

def run_trial(args, train_x, train_y, data_iter, seed):
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = BattNN(args)
    c_tensor = torch.from_numpy(train_x.astype(np.float32)).to(args.device)
    v_tensor = torch.from_numpy(train_y.astype(np.float32)).to(args.device)
    
    model.get_data(x=c_tensor, label=v_tensor)
    
    # Train
    for epoch in range(args.epoch):
        model.train_one_epoch(print_per=10000)
        
    # Evaluate across all test cycles
    errors = []
    for c, v in data_iter():
        c_t = torch.from_numpy(c.astype(np.float32)).to(args.device).view(1, -1)
        with torch.no_grad():
            pred, _ = model.predict(c_t)
        pred_np = pred.detach().cpu().numpy()[0]
        err = eval_metrix(v, pred_np)
        errors.append(err)
        
    mean_errors = np.mean(errors, axis=0)
    return {
        "MAE": mean_errors[0],
        "MAPE": mean_errors[1],
        "MSE": mean_errors[2],
        "RMSE": mean_errors[3]
    }

def main():
    print("==================================================================")
    print("CONTROLLED BATTNN REPRODUCTION BENCHMARK (PHASE 2)")
    print("==================================================================")
    
    device = "cpu"
    base_seed = 2022
    trial_seeds = [2022, 2023, 2024, 2025, 2026]
    
    per_trial_records = []
    split_manifest = []
    run_manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": "NVIDIA RTX 4050 / CPU",
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "model": "BattNN (175 params)",
        "trials_per_case": 5,
        "seeds": trial_seeds,
        "experiments": []
    }
    
    # -------------------------------------------------------------
    # 1. LAB DATA EXPERIMENTS (Cells B1 to B6)
    # -------------------------------------------------------------
    lab_args = SimpleNamespace(
        V0=4.2, x0=[8000, 0, 0], dt=1.0, VEOD=3.2,
        Rp=6000, Rs=1.0, Csp=40, Cs=800,
        batch_size=30, seq_len=60, device=device,
        epoch=200, lr=2e-2, weight_decay=5e-4,
        save_model=None
    )
    
    for cell_id in range(1, 7):
        case_name = f"Lab_Cell_B{cell_id}"
        print(f"\n[Running] {case_name} across 5 trials...")
        
        # Load dataset ensuring non-npy files like readme.md are excluded BEFORE slicing
        test_battery = f"B{cell_id}"
        all_npy = [f for f in sorted(os.listdir("references/BattNN/data/LabData")) if f.endswith(".npy")]
        test_files = [f for f in all_npy if test_battery in f]
        other_files = [f for f in all_npy if test_battery not in f]
        
        # Use author seed 2022 to shuffle other_files and pick exactly batch_size (30) files
        np.random.seed(2022)
        np.random.shuffle(other_files)
        train_files = other_files[:lab_args.batch_size]
        
        # Build training arrays of exact shape (batch_size, seq_len)
        I_list, V_list = [], []
        for f in train_files:
            arr = np.load(os.path.join("references/BattNN/data/LabData", f))
            I_list.append(arr[0, :lab_args.seq_len])
            V_list.append(arr[1, :lab_args.seq_len])
        train_x = np.array(I_list, dtype=np.float32)
        train_y = np.array(V_list, dtype=np.float32)
        
        def lab_test_iter(tfiles=test_files):
            for tf in tfiles:
                d = np.load(os.path.join("references/BattNN/data/LabData", tf))
                yield d[0, :], d[1, :]
        
        split_manifest.append({
            "Dataset": "LabData",
            "Case": f"B{cell_id}",
            "Train_Cycles_Count": len(train_files),
            "Test_Cycles_Count": len(test_files),
            "Train_Files_Sample": ";".join(train_files[:5]),
            "Test_Files_Sample": ";".join(test_files[:5])
        })
        
        case_maes, case_mapes, case_rmses = [], [], []
        for t_idx, seed in enumerate(trial_seeds, start=1):
            res = run_trial(lab_args, train_x, train_y, lab_test_iter, seed=seed)
            per_trial_records.append({
                "Dataset": "LabData",
                "Case": f"B{cell_id}",
                "Trial": t_idx,
                "Seed": seed,
                "MAE": res["MAE"],
                "MAPE": res["MAPE"],
                "RMSE": res["RMSE"]
            })
            case_maes.append(res["MAE"])
            case_mapes.append(res["MAPE"])
            case_rmses.append(res["RMSE"])
            print(f"  Trial {t_idx} (Seed {seed}): MAE={res['MAE']:.4f} V, MAPE={res['MAPE']:.4f}, RMSE={res['RMSE']:.4f} V")
            
        print(f"  --> {case_name} Mean: MAE={np.mean(case_maes):.4f} +/- {np.std(case_maes):.4f} V")
        run_manifest["experiments"].append({
            "case": case_name,
            "mean_mae": float(np.mean(case_maes)),
            "std_mae": float(np.std(case_maes)),
            "mean_mape": float(np.mean(case_mapes)),
            "mean_rmse": float(np.mean(case_rmses))
        })
        
    # Mark B7 and B8 explicitly as UNAVAILABLE
    for missing_id in [7, 8]:
        split_manifest.append({
            "Dataset": "LabData",
            "Case": f"B{missing_id}",
            "Train_Cycles_Count": 0,
            "Test_Cycles_Count": 0,
            "Train_Files_Sample": "NOT AVAILABLE IN LOCAL REPO",
            "Test_Files_Sample": "NOT AVAILABLE IN LOCAL REPO"
        })
        run_manifest["experiments"].append({
            "case": f"Lab_Cell_B{missing_id}",
            "status": "UNAVAILABLE LOCALLY (Not cloned in author repo)"
        })

    # -------------------------------------------------------------
    # 2. NASA DATA EXPERIMENTS (RW3, RW4, RW5, RW6)
    # -------------------------------------------------------------
    nasa_args = SimpleNamespace(
        V0=4.2, x0=[8000, 0, 0], dt=1.0, VEOD=3.2,
        Rp=1000, Rs=0.5, Csp=15, Cs=500,
        batch_size=30, seq_len=60, device=device,
        epoch=200, lr=2e-2, weight_decay=5e-4,
        save_model=None
    )
    
    nasa_files = ["Dis_RW3.mat", "Dis_RW4.mat", "Dis_RW5.mat", "Dis_RW6.mat"]
    for nf in nasa_files:
        cell_name = nf.replace("Dis_", "").replace(".mat", "")
        case_name = f"NASA_{cell_name}"
        print(f"\n[Running] {case_name} across 5 trials...")
        
        mat_path = os.path.join("references/BattNN/data/NASA11", nf)
        ds = NASAdata(path=mat_path, n=nasa_args.batch_size, length=nasa_args.seq_len)
        train_x, train_y = ds.load_train_data()
        
        split_manifest.append({
            "Dataset": "NASA11",
            "Case": cell_name,
            "Train_Cycles_Count": len(ds.train_index),
            "Test_Cycles_Count": len(ds.test_index),
            "Train_Files_Sample": f"Indices: {list(ds.train_index[:5])}",
            "Test_Files_Sample": f"Indices: {list(ds.test_index[:5])}"
        })
        
        case_maes, case_mapes, case_rmses = [], [], []
        for t_idx, seed in enumerate(trial_seeds, start=1):
            res = run_trial(nasa_args, train_x, train_y, ds.yield_test_data, seed=seed)
            per_trial_records.append({
                "Dataset": "NASA11",
                "Case": cell_name,
                "Trial": t_idx,
                "Seed": seed,
                "MAE": res["MAE"],
                "MAPE": res["MAPE"],
                "RMSE": res["RMSE"]
            })
            case_maes.append(res["MAE"])
            case_mapes.append(res["MAPE"])
            case_rmses.append(res["RMSE"])
            print(f"  Trial {t_idx} (Seed {seed}): MAE={res['MAE']:.4f} V, MAPE={res['MAPE']:.4f}, RMSE={res['RMSE']:.4f} V")
            
        print(f"  --> {case_name} Mean: MAE={np.mean(case_maes):.4f} +/- {np.std(case_maes):.4f} V")
        run_manifest["experiments"].append({
            "case": case_name,
            "mean_mae": float(np.mean(case_maes)),
            "std_mae": float(np.std(case_maes)),
            "mean_mape": float(np.mean(case_mapes)),
            "mean_rmse": float(np.mean(case_rmses))
        })

    # -------------------------------------------------------------
    # 3. SYNTHETIC SIMDATA EXPERIMENT
    # -------------------------------------------------------------
    sim_args = SimpleNamespace(
        V0=4.2, x0=[8000, 0, 0], dt=1.0, VEOD=3.2,
        Rp=10000, Rs=0.0538926, Csp=14.8223, Cs=234.387,
        batch_size=30, seq_len=60, device=device,
        epoch=200, lr=2e-2, weight_decay=5e-4,
        save_model=None
    )
    
    print("\n[Running] NASA Synthetic SimData across 5 trials...")
    sim_train_folder = "references/BattNN/data/SimData/current=[2, 8] len=[60, 200] train"
    sim_test_folder = "references/BattNN/data/SimData/current=[2, 8] len=[60, 200] test"
    
    sim_train_x, sim_train_y = sim_loader.load_train_data(folder=sim_train_folder, n=sim_args.batch_size, length=sim_args.seq_len)
    
    train_files_sim = os.listdir(sim_train_folder)
    test_files_sim = os.listdir(sim_test_folder)
    
    split_manifest.append({
        "Dataset": "SimData",
        "Case": "Sim",
        "Train_Cycles_Count": len(train_files_sim),
        "Test_Cycles_Count": len(test_files_sim),
        "Train_Files_Sample": ";".join(train_files_sim[:5]),
        "Test_Files_Sample": ";".join(test_files_sim[:5])
    })
    
    case_maes, case_mapes, case_rmses = [], [], []
    for t_idx, seed in enumerate(trial_seeds, start=1):
        def sim_test_iter():
            return sim_loader.yield_test_data(folder=sim_test_folder)
        res = run_trial(sim_args, sim_train_x, sim_train_y, sim_test_iter, seed=seed)
        per_trial_records.append({
            "Dataset": "SimData",
            "Case": "Sim",
            "Trial": t_idx,
            "Seed": seed,
            "MAE": res["MAE"],
            "MAPE": res["MAPE"],
            "RMSE": res["RMSE"]
        })
        case_maes.append(res["MAE"])
        case_mapes.append(res["MAPE"])
        case_rmses.append(res["RMSE"])
        print(f"  Trial {t_idx} (Seed {seed}): MAE={res['MAE']:.4f} V, MAPE={res['MAPE']:.4f}, RMSE={res['RMSE']:.4f} V")
        
    print(f"  --> SimData Mean: MAE={np.mean(case_maes):.4f} +/- {np.std(case_maes):.4f} V")
    run_manifest["experiments"].append({
        "case": "SimData",
        "mean_mae": float(np.mean(case_maes)),
        "std_mae": float(np.std(case_maes)),
        "mean_mape": float(np.mean(case_mapes)),
        "mean_rmse": float(np.mean(case_rmses))
    })

    # Save CSVs and Manifests
    df_trials = pd.DataFrame(per_trial_records)
    df_trials.to_csv("results/battnn_per_trial_metrics.csv", index=False)
    print("\nSaved: results/battnn_per_trial_metrics.csv")
    
    # Compute summary table
    df_summary = df_trials.groupby(["Dataset", "Case"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std")
    ).reset_index()
    df_summary.to_csv("results/battnn_summary_metrics.csv", index=False)
    print("Saved: results/battnn_summary_metrics.csv")
    
    df_splits = pd.DataFrame(split_manifest)
    df_splits.to_csv("results/battnn_dataset_split_manifest.csv", index=False)
    print("Saved: results/battnn_dataset_split_manifest.csv")
    
    with open("results/battnn_run_manifest.json", "w") as f:
        json.dump(run_manifest, f, indent=2)
    print("Saved: results/battnn_run_manifest.json")
    print("==================================================================")
    print("BENCHMARK EXECUTION COMPLETE!")

if __name__ == "__main__":
    main()
