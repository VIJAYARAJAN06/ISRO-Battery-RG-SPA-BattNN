import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "references" / "BattNN" / "data"
OUT_DIR = Path(__file__).resolve().parent / "phase02_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_nasa11():
    rows = []
    all_I, all_V, lens = [], [], []
    sample_traj = None
    for mat_path in sorted((DATA_DIR / "NASA11").glob("Dis_RW*.mat")):
        cell = mat_path.stem.replace("Dis_", "")
        raw = loadmat(mat_path)["re_discharge_data"]
        n_cycles = raw.shape[1]
        for idx in range(n_cycles):
            I = raw[0, idx][0].reshape(-1).astype(np.float64)
            V = raw[0, idx][1].reshape(-1).astype(np.float64)
            nan_cnt = int(np.isnan(I).sum() + np.isnan(V).sum())
            inf_cnt = int(np.isinf(I).sum() + np.isinf(V).sum())
            rows.append({
                "domain": "NASA11",
                "cell": cell,
                "cycle": idx + 1,
                "file": mat_path.name,
                "n_samples": len(I),
                "I_min": float(np.min(I)),
                "I_max": float(np.max(I)),
                "I_mean": float(np.mean(I)),
                "V_min": float(np.min(V)),
                "V_max": float(np.max(V)),
                "V_mean": float(np.mean(V)),
                "nan_count": nan_cnt,
                "inf_count": inf_cnt,
            })
            all_I.append(I)
            all_V.append(V)
            lens.append(len(I))
            if sample_traj is None and cell == "RW3" and idx == 0:
                sample_traj = (I, V, f"NASA11 {cell} Cycle 1")
    return pd.DataFrame(rows), np.concatenate(all_I), np.concatenate(all_V), lens, sample_traj


def audit_labdata():
    rows = []
    all_I, all_V, lens = [], [], []
    sample_traj = None
    for npy_path in sorted((DATA_DIR / "LabData").glob("*.npy")):
        m = re.match(r"^(B\d+)-cycle(\d+)-len(\d+)\.npy$", npy_path.name)
        if not m:
            continue
        cell, cyc = m.group(1), int(m.group(2))
        arr = np.load(npy_path)
        I = np.abs(arr[0].reshape(-1).astype(np.float64))
        V = arr[1].reshape(-1).astype(np.float64)
        nan_cnt = int(np.isnan(I).sum() + np.isnan(V).sum())
        inf_cnt = int(np.isinf(I).sum() + np.isinf(V).sum())
        rows.append({
            "domain": "LabData",
            "cell": cell,
            "cycle": cyc,
            "file": npy_path.name,
            "n_samples": len(I),
            "I_min": float(np.min(I)),
            "I_max": float(np.max(I)),
            "I_mean": float(np.mean(I)),
            "V_min": float(np.min(V)),
            "V_max": float(np.max(V)),
            "V_mean": float(np.mean(V)),
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
        })
        all_I.append(I)
        all_V.append(V)
        lens.append(len(I))
        if sample_traj is None and cell == "B1" and cyc == 1:
            sample_traj = (I, V, f"LabData {cell} Cycle 1")
    return pd.DataFrame(rows), np.concatenate(all_I), np.concatenate(all_V), lens, sample_traj


def main():
    df_nasa, I_nasa, V_nasa, lens_nasa, traj_nasa = audit_nasa11()
    df_lab, I_lab, V_lab, lens_lab, traj_lab = audit_labdata()
    df_all = pd.concat([df_nasa, df_lab], ignore_index=True)
    df_all.to_csv(OUT_DIR / "dataset_audit_per_cycle.csv", index=False)

    summary = df_all.groupby(["domain", "cell"]).agg(
        cycles=("cycle", "count"),
        min_len=("n_samples", "min"),
        max_len=("n_samples", "max"),
        I_min=("I_min", "min"),
        I_max=("I_max", "max"),
        V_min=("V_min", "min"),
        V_max=("V_max", "max"),
        nan_total=("nan_count", "sum"),
        inf_total=("inf_count", "sum"),
    ).reset_index()
    summary.to_csv(OUT_DIR / "dataset_audit_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nTotal NaNs: {df_all['nan_count'].sum()}, Total Infs: {df_all['inf_count'].sum()}")

    # 1. Current vs Time
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(traj_nasa[0][:200], color="tab:blue")
    ax[0].set_title(f"{traj_nasa[2]} - Current vs Time")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Current (A)")
    ax[1].plot(traj_lab[0], color="tab:orange")
    ax[1].set_title(f"{traj_lab[2]} - Current vs Time")
    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Current (A)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "fig1_current_vs_time.png", dpi=150); plt.close()

    # 2. Voltage vs Time
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(traj_nasa[1][:200], color="tab:blue")
    ax[0].set_title(f"{traj_nasa[2]} - Voltage vs Time")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Voltage (V)")
    ax[1].plot(traj_lab[1], color="tab:orange")
    ax[1].set_title(f"{traj_lab[2]} - Voltage vs Time")
    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Voltage (V)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "fig2_voltage_vs_time.png", dpi=150); plt.close()

    # 3. Current Distribution
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(I_nasa, bins=40, alpha=0.6, density=True, label="NASA11 (Source)")
    ax.hist(I_lab, bins=40, alpha=0.6, density=True, label="LabData (Target)")
    ax.set_title("Current Distribution"); ax.set_xlabel("Current (A)"); ax.set_ylabel("Density")
    ax.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / "fig3_current_distribution.png", dpi=150); plt.close()

    # 4. Voltage Distribution
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(V_nasa, bins=40, alpha=0.6, density=True, label="NASA11 (Source)")
    ax.hist(V_lab, bins=40, alpha=0.6, density=True, label="LabData (Target)")
    ax.set_title("Voltage Distribution"); ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Density")
    ax.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / "fig4_voltage_distribution.png", dpi=150); plt.close()

    # 5. Cycle Length Distribution
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(lens_nasa, bins=25, alpha=0.6, label="NASA11")
    ax.hist(lens_lab, bins=25, alpha=0.6, label="LabData")
    ax.set_title("Cycle Length Distribution"); ax.set_xlabel("Samples per Cycle"); ax.set_ylabel("Count")
    ax.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / "fig5_cycle_length_distribution.png", dpi=150); plt.close()

    # 6. Source vs Target Domain Distributions (2D scatter)
    fig, ax = plt.subplots(figsize=(6, 4))
    idx_n = np.random.default_rng(42).choice(len(I_nasa), size=min(3000, len(I_nasa)), replace=False)
    idx_l = np.random.default_rng(42).choice(len(I_lab), size=min(3000, len(I_lab)), replace=False)
    ax.scatter(I_nasa[idx_n], V_nasa[idx_n], s=5, alpha=0.35, label="NASA11 (Source)")
    ax.scatter(I_lab[idx_l], V_lab[idx_l], s=5, alpha=0.35, label="LabData (Target)")
    ax.set_title("Source vs Target (I, V) Domain Distribution")
    ax.set_xlabel("Current (A)"); ax.set_ylabel("Voltage (V)")
    ax.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / "fig6_source_vs_target_domain.png", dpi=150); plt.close()

    print(f"Saved 6 audit figures and CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
