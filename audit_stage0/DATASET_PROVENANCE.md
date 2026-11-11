# Dataset Provenance, Data Splits, and Leakage Audit

**Audit Scope:** Data lineage, empirical vs. synthetic sources, sampling intervals, train/cal/test partitioning, and data leakage risks.

---

## 1. Complete Dataset Lineage Matrix

| Dataset Identifier | Physical File Path | Rows / Points | Provenance Class | Description / Origin |
| :--- | :--- | :--- | :--- | :--- |
| **`BasePaper_Lab1`** | `custom_bms_pinn/datasets/BasePaper_Lab1.csv` | 189 points | **Empirical Measured** | Extracted from `references/BattNN/data/LabData/B1-cycle1-len189.npy`. Commercial LISHEN 18650 cell, constant current discharge $\approx 2.0\,\text{A}$, $\Delta t = 1.0\,\text{s}$. |
| **`ISRO_LEO_Satellite_Orbit`** | `custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv` | 600 points | **Synthetic Simulated** | Generated locally by `generate_mission_datasets.py`. Simulates 35-min eclipse discharge ($1.5\,\text{A} - 5.0\,\text{A}$) with transponder pulses + 55-min solar charge ($-2.2\,\text{A}$). |
| **`Aerospace_DST_Dynamic_Stress`** | `custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv` | 600 points | **Synthetic Simulated** | Generated locally by `generate_mission_datasets.py`. Dynamic Stress Test profile with regenerative braking/charge bursts. |
| **`Multi_Stage_Aging`** | `custom_bms_pinn/datasets/Multi_Stage_Aging_Degradation_Summary.csv` | 200 cycles | **Synthetic Simulated** | Generated locally by `generate_mission_datasets.py`. Synthetic multi-cycle capacity fade profile. |
| **`NASA11 (Dis_RW3 - RW6)`** | `references/BattNN/data/NASA11/Dis_RW*.mat` | ~100,000 pts | **Empirical Measured** | NASA Ames Prognostics Center of Excellence. Random walk current profile ($0.5\,\text{A} - 4.0\,\text{A}$) on commercial 18650 cells. |
| **`LISHEN (LabData B1-B6)`** | `references/BattNN/data/LabData/B*-cycle*.npy` | ~120 cycles | **Empirical Measured** | Multi-cycle discharge profiles ($2.0\,\text{A} - 8.0\,\text{A}$) across 6 individual cells. |
| **`SimData`** | `references/BattNN/data/SimData/` | Variable | **Synthetic Simulated** | Pure ECM numerical simulations generated for Table III verification in IEEE paper. |

---

## 2. Train / Calibration / Test Splitting Audit

### 2.1 Upstream Paper Split Specification:
In the base paper (`BattNN`, F. Wang et al.) and the `RG-SPA-BattNN` specification (PDF page 10, section 12.3):
- **NASA Source Domain:** Used for pre-training source weights $\theta_s^*$.
- **LISHEN Target Domain:**
  - **Calibration Split ($D_{\text{cal}}^t$):** Cycles 1–5 across cells B1–B3.
  - **Test Split ($D_{\text{test}}^t$):** Cycles 6–20 across all cells (strictly sequestered).
  - *Rule:* Individual time steps within a single discharge trajectory must never be randomly split across calibration and test partitions.

### 2.2 Current Active Script Inspection (`custom_bms_pinn/simulation/run_custom_simulation.py`):
```python
N = min(len(df), 300)
time_vec = df[time_col].values[:N]
curr_vec = df[curr_col].values[:N]
volt_vec = df[volt_col].values[:N]

I_tensor = torch.tensor(curr_vec, dtype=torch.float32).unsqueeze(0)
V_tensor = torch.tensor(volt_vec, dtype=torch.float32).unsqueeze(0)

# Pre-training
base_optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
for ep in range(120):
    out = model(I_tensor, q0=cfg["q0"])
    loss = torch.nn.functional.mse_loss(out["v_pred"], V_tensor)
    loss.backward()

# RG-SPA Sensitivity & Adaptation on the SAME I_tensor, V_tensor
rg_engine.compute_sensitivities_and_mask(I_tensor, V_tensor, q0=cfg["q0"])
rg_engine.adapt_sparse_parameters(I_tensor, V_tensor, q0=cfg["q0"], epochs=80)
```

---

## 3. Data Leakage and Scientific Validity Findings

> [!WARNING]
> **CRITICAL SCIENTIFIC FINDING: In-Sample Calibration Leakage in `run_custom_simulation.py`**
> 
> In the current test harness (`run_custom_simulation.py`), the model is:
> 1. Pre-trained on `I_tensor, V_tensor` (the first 300 steps of `ISRO_LEO`, `DST_Stress`, or `Lab1`).
> 2. The sensitivity mask $M$ is computed on that exact same `I_tensor, V_tensor`.
> 3. The sparse adaptation is performed on that exact same `I_tensor, V_tensor`.
> 4. The reported test metrics (e.g. `MAE = 39.27 mV`, `R2 = 95.11%`) are evaluated on that **exact same `I_tensor, V_tensor`**.
>
> **Implication:**  
> The currently reported metrics in `Custom_Models_Simulation_Summary.csv` reflect **training fit / in-sample calibration error**, NOT true out-of-sample cross-domain generalization.  
> In rigorous ML research, $D_{\text{cal}}$ must be separated from $D_{\text{test}}$ (e.g. cycle 1 for calibration, cycle 2–20 for testing).

---

## 4. Synthetic vs. Measured Classification

To prevent misattribution in technical publications:
- **`ISRO_LEO_Satellite_Orbit`**: Must be explicitly documented as a **Simulated Synthetic Orbit Profile**. It is derived from physical orbital Keplerian eclipse timing (35 min / 55 min) and ECM equations, but is not measured flight telemetry from an active satellite bus.
- **`Aerospace_DST_Dynamic_Stress`**: Must be explicitly documented as a **Simulated Synthetic Drive Cycle**.
- **`BasePaper_Lab1`**: Is **Measured Empirical Experimental Data** from real LISHEN 18650 cells.

