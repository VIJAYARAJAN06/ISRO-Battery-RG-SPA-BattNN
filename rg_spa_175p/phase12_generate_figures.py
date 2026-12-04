from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "phase12_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Baseline Comparison (MAE & RMSE)
    bm = pd.read_csv(OUT_DIR / "benchmark_summary.csv").sort_values("mae_mean")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(bm))
    ax.bar(x - 0.18, bm["mae_mean"], width=0.35, yerr=bm["mae_std"], capsize=3, label="MAE (mV)")
    ax.bar(x + 0.18, bm["rmse_mean"], width=0.35, label="RMSE (mV)")
    ax.set_xticks(x)
    ax.set_xticklabels(bm["model"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Error (mV)")
    ax.set_title("Benchmark Comparison on Target Test (5 Seeds, n=25)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_baseline_comparison.png", dpi=150)
    plt.close()

    # 2. Ablation: k and lambda sweep
    sw = pd.read_csv(OUT_DIR / "stage4_cal_sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k_val, grp in sw.groupby("k"):
        ax[0].plot(grp["lambda"].astype(str), grp["cal_mae_mv"], marker="o", label=f"k={k_val}")
        ax[1].plot(grp["lambda"].astype(str), grp["l2_drift"], marker="s", label=f"k={k_val}")
    ax[0].set_title("Calibration MAE vs Anchor Strength (lambda)")
    ax[0].set_xlabel("lambda"); ax[0].set_ylabel("Cal MAE (mV)"); ax[0].legend()
    ax[1].set_title("Parameter L2 Drift vs Anchor Strength (lambda)")
    ax[1].set_xlabel("lambda"); ax[1].set_ylabel("L2 Drift"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_ablation_k_lambda.png", dpi=150)
    plt.close()

    # 3. Sensitivity Ranking (Top-35)
    sens = pd.read_csv(OUT_DIR / "stage3_sensitivity_ranking.csv").head(35)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = sens["subnet"].map({"MLP_g": "tab:blue", "MLP_SOC": "tab:orange", "MLP_f": "tab:green"}).fillna("gray")
    ax.bar(np.arange(len(sens)), sens["sensitivity"], color=colors)
    ax.set_title("Top-35 Parameter Sensitivity Ranking (Color-Coded by Subnetwork)")
    ax.set_xlabel("Rank"); ax.set_ylabel("Mean |dL/dtheta|")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_sensitivity_top35.png", dpi=150)
    plt.close()

    # 4. Cell-wise Zero-Shot Domain Shift
    ds = pd.read_csv(OUT_DIR / "stage2_domain_shift_summary.csv")
    te = ds[ds["split"] == "target_test"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(te["cell"], te["mae_mv"], color="tab:red", alpha=0.8)
    ax.set_title("Zero-Shot Domain Shift on LabData Target Test")
    ax.set_xlabel("Cell"); ax.set_ylabel("MAE (mV)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_zero_shot_cells.png", dpi=150)
    plt.close()

    print(f"Saved 4 Phase 12 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
