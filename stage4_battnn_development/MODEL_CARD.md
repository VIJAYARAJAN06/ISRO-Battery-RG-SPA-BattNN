# Model Card: Proposed 2-RC Physics-Informed BattNN
**Project:** Unified 2-RC RG-SPA-BattNN  
**Model Name:** `Proposed_2RC_PI_BattNN`  
**Version:** 1.0.0 (Stage 4 Pre-Trained Release)  
**Date:** 2026-11-04  

---

## 1. Model Overview

- **Model Type:** Hybrid Physics-Informed Neural Network (PINN).
- **Primary Function:** High-reliability battery terminal voltage estimation and residual overpotential compensation for lithium-ion cells.
- **Physics Backbone:** 2-RC Equivalent Circuit Model with exact Zero-Order-Hold (ZOH) analytical exponential integration.
- **Neural Compensator:** 3-layer MLP ($6 \to 32 \to 16 \to 1$) with scaled $\tanh$ residual saturation bound ($S_{\text{max}} = \pm 0.50\text{ V}$).
- **Total Trainable Parameters:** **769 parameters** ($3.07\text{ KB}$ FP32 memory).

---

## 2. Intended Use & Applications

- **Intended Uses:**
  - Offline battery simulation and digital twin modeling.
  - Pre-training baseline for cross-battery sparse adaptation (Stage 5 RG-SPA).
  - Diagnostic residual tracking for battery health and degradation monitoring.
- **Out of Scope & Prohibited Uses:**
  - Flight-critical real-time flight controllers without secondary hardware limiters.
  - Certified safety-critical Battery Management Systems (BMS).
  - Safety-instrumented cutoff switches for EV automotive traction packs.

---

## 3. Inputs and Outputs

- **Inputs (Dimension = 6):**
  1. `soc_bounded` (0.0 to 1.0)
  2. `current_A` (Amperes, positive = discharge)
  3. `v_fast_V` (Volts)
  4. `v_slow_V` (Volts)
  5. `ocv_V` (Volts)
  6. `v_ohmic_V` (Volts)
- **Output:** Predicted terminal voltage $V_{\text{terminal}}$ in Volts.

---

## 4. Performance Summary

| Dataset Domain | Provenance | Held-Out Test MAE | Baseline Physics MAE | Error Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **Lab Experimental Benchmark** | Empirical Lab | **180.10 mV** | 632.91 mV | **71.5%** |
| **LEO Satellite Orbit** | Aerospace Synthetic | **3.00 mV** | 48.56 mV | **93.8%** |
| **Dynamic Stress Profile** | Aerospace Synthetic | **154.72 mV** | 564.02 mV | **72.6%** |

---

## 5. Limitations & Caveats

1. **Synthetic Data Dependency:** Performance on `ISRO_LEO` and `Aerospace_DST` is evaluated against numerical synthetic simulations; real spaceflight deployment requires thermal-vacuum chamber validation.
2. **Fixed Thermal Assumption:** The current pre-trained weights assume nominal ambient temperature ($25^\circ\text{C}$). Thermal overpotential coupling must be addressed when thermal data becomes available.

