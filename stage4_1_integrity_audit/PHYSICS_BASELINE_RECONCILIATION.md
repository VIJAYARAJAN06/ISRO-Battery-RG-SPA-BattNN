# Physics Baseline Reconciliation & Partition Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4.1 — Scientific Integrity, Benchmark Fairness & Stage 5 Entry Audit  
**Document ID:** REPORT-ENG-STAGE4-1-RECONCILE-V1  
**Status:** RECONCILED & REPRODUCIBLE  

---

## 1. Discrepancy Statement

A discrepancy was noted between the baseline physics MAE reported in Stage 3 and the baseline physics MAE reported in Stage 4:

| Dataset | Stage 3 Full-Trajectory MAE | Stage 4 Physics-Test MAE | Discrepancy |
| :--- | :---: | :---: | :---: |
| **BasePaper_Lab1** | 330.84 mV | 632.91 mV | $+302.07\text{ mV}$ |
| **ISRO_LEO_Satellite_Orbit** | 141.41 mV | 48.56 mV | $-92.85\text{ mV}$ |
| **Aerospace_DST_Dynamic_Stress** | 619.69 mV | 564.02 mV | $-55.67\text{ mV}$ |

---

## 2. Root Cause & Partition Audit

The discrepancy is **not an error or inconsistency in calculation**. It is the natural mathematical result of evaluating over two completely different subsets of the time-series:

1. **Stage 3 Baseline:** Evaluated over the **Full Trajectory (100% of samples)** from initial state to end of mission.
2. **Stage 4 Physics-Test Baseline:** Evaluated strictly over the **Held-Out Test Partition (quarantined 15% tail)** to enable direct, apple-to-apple comparison with the trained neural models.

---

## 3. Physical Explanation of Discrepancies

### 3.1 BasePaper_Lab1 ($330.84\text{ mV} \to 632.91\text{ mV}$)
- **Why error increased on the test tail:**
  In `BasePaper_Lab1`, the initial discharge steps occur on the high-voltage plateau ($4.1\text{ V} - 3.8\text{ V}$), where the synthetic OCV curve aligns relatively well with the empirical cell. 
  The held-out test partition (last 15%, samples 160 to 189) corresponds to deep discharge near the steep electrochemical "knee" ($< 3.4\text{ V}$). The uncalibrated 2-RC model deviates most severely in this deep discharge regime, causing test-tail MAE to rise to $632.91\text{ mV}$.

### 3.2 ISRO_LEO_Satellite_Orbit ($141.41\text{ mV} \to 48.56\text{ mV}$)
- **Why error decreased on the test tail:**
  In `ISRO_LEO`, the full trajectory contains the initial orbital transient and dynamic eclipse discharge spikes (samples 0 to 240, where dynamic pulse error is largest).
  The held-out test partition (samples 510 to 600) covers the stable, constant-current taper charging regime at end-of-charge, where the 2-RC circuit tracks the smooth voltage curve with very low error ($48.56\text{ mV}$).

### 3.3 Aerospace_DST_Dynamic_Stress ($619.69\text{ mV} \to 564.02\text{ mV}$)
- **Behavior:** Relatively uniform dynamic error throughout the profile, with slightly lower pulse amplitude near the end of the test cycle.

---

## 4. Reconciled Metrics Table

Permanently recorded in [`PHYSICS_BASELINE_RECONCILIATION.csv`](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/stage4_1_integrity_audit/PHYSICS_BASELINE_RECONCILIATION.csv):

| Dataset | Evaluated Partition | Samples | MAE (mV) | RMSE (mV) | Mean Signed Bias (mV) | Max Error (mV) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | Full Trajectory (100%) | 189 | 330.84 mV | 382.31 mV | $+330.84\text{ mV}$ | 897.85 mV |
| | Held-Out Test (15%) | 29 | 632.91 mV | 640.21 mV | $+632.91\text{ mV}$ | 897.85 mV |
| **ISRO_LEO_Satellite_Orbit** | Full Trajectory (100%) | 600 | 141.41 mV | 174.81 mV | $+75.30\text{ mV}$ | 332.47 mV |
| | Held-Out Test (15%) | 90 | 48.56 mV | 48.59 mV | $-48.56\text{ mV}$ | 51.89 mV |
| **Aerospace_DST_Dynamic_Stress**| Full Trajectory (100%) | 600 | 619.69 mV | 672.15 mV | $+494.51\text{ mV}$ | 1072.48 mV |
| | Held-Out Test (15%) | 90 | 564.02 mV | 602.83 mV | $+372.52\text{ mV}$ | 880.82 mV |

All models in Stage 4 and Stage 4.1 are now strictly compared on the identical **Held-Out Test Partition (15%)**.

