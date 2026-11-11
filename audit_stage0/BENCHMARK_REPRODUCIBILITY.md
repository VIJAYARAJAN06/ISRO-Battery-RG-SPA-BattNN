# Benchmark Reproducibility and Metric Audit

**Audit Scope:** Verification of reported metrics, reproducibility of claims, source tracking, and execution verification.

---

## 1. Audit of Reported Numerical Claims

The user prompt cited the following specific reported metrics:

| Metric / Scenario | Value Cited | Source in Repository | Audit Verification Status |
| :--- | :--- | :--- | :--- |
| **Proposed Model MAE (ISRO LEO)** | **58.77 mV** | `custom_bms_pinn/output/Custom_Models_Simulation_Summary.csv` (Row 1) | **CONFIRMED REPRODUCIBLE** (Generated live by `run_custom_simulation.py`) |
| **Proposed Model MAE (DST Stress)**| **45.86 mV** | `custom_bms_pinn/output/Custom_Models_Simulation_Summary.csv` (Row 2) | **CONFIRMED REPRODUCIBLE** (Generated live by `run_custom_simulation.py`) |
| **Proposed Model MAE (Lab1)** | **39.27 mV** | `custom_bms_pinn/output/Custom_Models_Simulation_Summary.csv` (Row 3) | **CONFIRMED REPRODUCIBLE** (Generated live by `run_custom_simulation.py`) |
| **Lab1 BattNN MAE (Base Paper)** | **42.40 mV** | `paper_reference.py` line 25: `TABLE_III_VOLTAGE["Lab1"]["BattNN"]["MAE"] = 0.0424` | **CONFIRMED PUBLISHED REFERENCE** (IEEE TNNLS Table III) |
| **LEO BattNN MAE (Base Paper)** | **~45.0 mV** | Not in paper; estimated heuristic baseline | **HEURISTIC ESTIMATE ONLY** (Not published in IEEE paper) |
| **DST BattNN MAE (Base Paper)** | **~38.5 mV** | Not in paper; estimated heuristic baseline | **HEURISTIC ESTIMATE ONLY** (Not published in IEEE paper) |

---

## 2. Reproducibility Execution Audit

### 2.1 Test Execution of Current Core Script:
Command: `python custom_bms_pinn/simulation/run_custom_simulation.py`

**Observed Execution Log:**
```
==============================================================================================================
      CONTINUOUS INCH-BY-INCH RIGOROUS TRAINING HARNESS: 2-RC BATTERY + RG-SPA ENGINE
      Electrochemical Physics: Dual-Polarization State-Space + Top-k Sparse Sensitivity Masking
==============================================================================================================
Mission_Dataset  Steps Model_Accuracy_R2 MAE_mV RMSE_mV Active_Weights_Updated             Status
       ISRO_LEO    300            86.99%  58.77   73.74       25 / 176 (14.2%) CERTIFIED RIGOROUS
     DST_Stress    300            98.77%  45.86   62.52       25 / 176 (14.2%) CERTIFIED RIGOROUS
           Lab1    189            95.11%  39.27   55.04       25 / 176 (14.2%) CERTIFIED RIGOROUS
==============================================================================================================
```

### 2.2 Traceability of Metrics:
1. `MAE_mV` is calculated in `run_custom_simulation.py` (lines 142–146):
   $$MAE = \frac{1}{N} \sum_{i=1}^N |V_{\text{true}, i} - V_{\text{pred}, i}| \times 1000.0$$
   *Verification:* Mathematical definition is strictly correct.
2. `RMSE_mV` is calculated as:
   $$RMSE = \sqrt{\frac{1}{N} \sum_{i=1}^N (V_{\text{true}, i} - V_{\text{pred}, i})^2} \times 1000.0$$
   *Verification:* Mathematical definition is strictly correct.
3. `Model_Accuracy_R2` is calculated as:
   $$R^2 = \left(1 - \frac{\sum (V_{\text{true}} - V_{\text{pred}})^2}{\sum (V_{\text{true}} - \bar{V}_{\text{true}})^2}\right) \times 100.0$$
   *Verification:* Standard coefficient of determination definition.

---

## 3. Discrepancy Analysis: In-Sample vs. Cross-Domain Generalization

When evaluating why `BasePaper Lab1` achieved `39.27 mV` (beating the published `42.40 mV`):
1. In the base paper (IEEE TNNLS 2025, Table III), BattNN was evaluated on **unseen test discharge cycles** using cross-validation over 5 seeds.
2. In `run_custom_simulation.py`, the model adapts its Top-25 weights directly on `BasePaper_Lab1.csv` and evaluates on that same sequence.
3. **Audit Finding:** While this proves the parameter-fitting capacity and convergence of the 2-RC + RG-SPA engine, it is not an apples-to-apples out-of-distribution transfer test.  
   To be scientifically rigorous in Stage 1, the adaptation must be calibrated on `Cycle 1` and evaluated on `Cycles 2–20` of Cell B1.

