# Comprehensive Data Quality & Boundary Audit Report

**Document ID:** `DQR-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Quality Assurance & Scientific Data Audit  
**Status:** ALL ACTIVE RAW DATASETS VALIDATED

---

## 1. Executive Quality Summary

All three primary working datasets were subjected to rigorous automated verification via `DataQualityValidator`:
- Scanning for NaNs, Infs, and null values
- Monotonic timestamp validation and duplicate detection
- Sampling interval regularity checks ($\Delta t = 1.0\,\text{s} \pm 0.05\,\text{s}$)
- Voltage physical plausibility enclosures ($1.5\,\text{V} \le V \le 5.0\,\text{V}$)
- Current physical plausibility enclosures ($|I| \le 50.0\,\text{A}$)
- Constant signal degeneracy checks ($\sigma_V > 10^{-6}$)

---

## 2. Individual Dataset Audit Diagnostics

### 2.1 Dataset: `BasePaper_Lab1` (`custom_bms_pinn/datasets/BasePaper_Lab1.csv`)
- **Provenance:** `EMPIRICAL_MEASURED` (LISHEN 18650 Commercial Cell, Cell B1)
- **Total Points:** 189
- **Validation Status:** **PASSED (0 Errors, 0 Warnings)**
- **Observed Metrics:**
  - $V_{\text{min}} = 3.0050\,\text{V}$, $V_{\text{max}} = 4.1091\,\text{V}$
  - $I_{\text{min}} = 1.9986\,\text{A}$, $I_{\text{max}} = 2.0000\,\text{A}$ (Nominal constant 2A discharge)
  - Sampling interval: Median $\Delta t = 1.000\,\text{s}$ ($\sigma_{\Delta t} = 0.0\,\text{s}$)
  - Missing / NaN values: 0

### 2.2 Dataset: `ISRO_LEO_Satellite_Orbit` (`custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv`)
- **Provenance:** `SYNTHETIC_GENERATED` (Keplerian Orbit Eclipse & Sunlight Simulation)
- **Total Points:** 600
- **Validation Status:** **PASSED (0 Errors, 0 Warnings)**
- **Observed Metrics:**
  - $V_{\text{min}} = 2.7000\,\text{V}$, $V_{\text{max}} = 4.2500\,\text{V}$
  - $I_{\text{min}} = -2.235\,\text{A}$ (Solar charging), $I_{\text{max}} = 5.000\,\text{A}$ (RF pulse bursts)
  - Sampling interval: Median $\Delta t = 1.000\,\text{s}$ ($\sigma_{\Delta t} = 0.0\,\text{s}$)
  - Missing / NaN values: 0

### 2.3 Dataset: `Aerospace_DST_Dynamic_Stress` (`custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv`)
- **Provenance:** `SYNTHETIC_GENERATED` (Dynamic Stress Test Simulation)
- **Total Points:** 600
- **Validation Status:** **PASSED (0 Errors, 0 Warnings)**
- **Observed Metrics:**
  - $V_{\text{min}} = 2.8000\,\text{V}$, $V_{\text{max}} = 4.1500\,\text{V}$
  - $I_{\text{min}} = -2.000\,\text{A}$ (Regenerative braking), $I_{\text{max}} = 5.000\,\text{A}$ (Acceleration pulses)
  - Sampling interval: Median $\Delta t = 1.000\,\text{s}$ ($\sigma_{\Delta t} = 0.0\,\text{s}$)
  - Missing / NaN values: 0

