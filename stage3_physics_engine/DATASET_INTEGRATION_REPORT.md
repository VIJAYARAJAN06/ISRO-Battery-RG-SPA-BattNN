# Dataset Integration & Simulation Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 3 — 2-RC Battery Physics Engine Development  
**Document ID:** REPORT-ENG-STAGE3-DATASET-INTEG-V1  
**Status:** COMPLETE & RECORDED  

---

## 1. Executive Summary

This report documents the integration and baseline evaluation of the pure mathematical 2-RC physics engine against the three Stage 2 battery telemetry datasets:
1. `BasePaper_Lab1.csv` (Laboratory experimental benchmark)
2. `ISRO_LEO_Satellite_Orbit.csv` (Aerospace low Earth orbit satellite mission)
3. `Aerospace_DST_Dynamic_Stress.csv` (Dynamic stress profile)

This integration serves to establish the **uncalibrated pure physics baseline error**. In accordance with Stage 3 rules:
- No neural network or residual predictor was active.
- No model parameter optimization or adaptation was conducted.
- Telemetry datasets were treated as immutable inputs.

---

## 2. Quantitative Baseline Results

The runner script (`custom_bms_pinn/physics_core/run_dataset_integration.py`) executed the continuous simulation and produced the following metrics, permanently recorded in `stage3_physics_engine/DATASET_SIMULATION_METRICS.csv`:

| Dataset Name | Samples | Duration (s) | Final SOC | Physics Baseline RMSE (mV) | Physics Baseline MAE (mV) | Max Absolute Error (mV) | Diagnostics Encountered |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BasePaper_Lab1** | 189 | 1,890.0 s | 91.21% | **382.31 mV** | **330.84 mV** | 897.85 mV | None (Nominal) |
| **ISRO_LEO_Satellite_Orbit** | 600 | 6,000.0 s | 95.04% | **174.81 mV** | **141.41 mV** | 332.47 mV | `VOLTAGE_OVERFLOW` (1 instance) |
| **Aerospace_DST_Dynamic_Stress** | 600 | 6,000.0 s | 73.46% | **672.15 mV** | **619.69 mV** | 1072.48 mV | None (Nominal) |

---

## 3. Scientific Analysis of Baseline Residuals

### 3.1 BasePaper_Lab1 (RMSE = 382.31 mV)
- **Profile:** Multi-step constant discharge and relaxation.
- **Physical Observation:** The pure 2-RC equivalent circuit tracks the relaxation curve shape accurately, but exhibits an offset due to the difference between the synthetic OCV curve and the real cell's specific chemistry.
- **Role for BattNN (Stage 4):** The neural network residual model $\Delta V_{\text{NN}}$ will learn to compensate for the electrochemically non-linear OCV discrepancy and unmodeled diffusion overpotentials.

### 3.2 ISRO_LEO_Satellite_Orbit (RMSE = 174.81 mV)
- **Profile:** Alternating charge (sunlit) and discharge (eclipse) cycles with orbital periodicity.
- **Physical Observation:** Low baseline error (174.8 mV) indicates that the 2-RC circuit captures the bulk orbital dynamics well. One step triggered `VOLTAGE_OVERFLOW` near the end-of-charge taper when terminal voltage reached $4.21\text{ V}$ against the $4.20\text{ V}$ cutoff.
- **Role for RG-SPA (Stage 5):** The slight accumulation of charge and over-voltage provides an ideal target for sparse parameter adaptation of $R_0$ and $R_1$.

### 3.3 Aerospace_DST_Dynamic_Stress (RMSE = 672.15 mV)
- **Profile:** Highly dynamic pulse train with rapid current spikes.
- **Physical Observation:** High baseline error (672.1 mV) occurs because linear lumped $R_1-C_1$ branches cannot fully capture high-frequency electrochemical charge-transfer transients and ohmic hysteresis without adaptation.
- **Role for Hybrid Model:** This dynamic dataset serves as the stress benchmark where the PINN + RG-SPA combination must achieve dramatic error reduction ($< 30\text{ mV}$).

---

## 4. Verification Check

All three simulation runs completed without numerical instability, without NaNs or Infs, and strictly adhered to the chronological time ordering of the data engine.

