# Stage 8: Python vs. MATLAB Comprehensive Cross-Validation Results

## 1. Executive Summary Table

This document provides a consolidated cross-language comparison between the Python reference implementation and the independent MATLAB/Simulink implementations across all evaluated domains.

| Domain / Subsystem | Evaluated Quantity | Benchmark Target | Achieved Max Discrepancy | Achieved Mean Discrepancy | Compliance Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Physics: Fast RC** | $V_{\mathrm{fast}}$ (Branch 1) | $\le 10^{-12}\text{ V}$ | **$0.0000\text{e}+00\text{ V}$** | **$0.0000\text{e}+00\text{ V}$** | **EXACT MATCH** |
| **Physics: Slow RC** | $V_{\mathrm{slow}}$ (Branch 2) | $\le 10^{-12}\text{ V}$ | **$0.0000\text{e}+00\text{ V}$** | **$0.0000\text{e}+00\text{ V}$** | **EXACT MATCH** |
| **Physics: Coulomb Counting**| $SOC_{\mathrm{phys}}$ Integration | $\le 10^{-10}$ | **$6.9944 \times 10^{-15}$** | **$4.0461 \times 10^{-15}$** | **EXACT MATCH** |
| **Physics: OCV Lookup** | $V_{\mathrm{oc}}(SOC)$ Interpolation | $\le 10^{-12}\text{ V}$ | **$1.0658 \times 10^{-14}\text{ V}$** | **$6.1515 \times 10^{-15}\text{ V}$** | **EXACT MATCH** |
| **Physics: Terminal Voltage** | $V_{2RC}$ KVL Output | $\le 10^{-12}\text{ V}$ | **$1.0658 \times 10^{-14}\text{ V}$** | **$6.1562 \times 10^{-15}\text{ V}$** | **EXACT MATCH** |
| **Neural: Base Pretrained** | $\Delta V_\theta$ Residual | $\le 10^{-5}\text{ V}$ | **$9.6714 \times 10^{-8}\text{ V}$** | **$1.2104 \times 10^{-8}\text{ V}$** | **PASSED** |
| **Neural: Base Pretrained** | $V_{\mathrm{pred}} = V_{2RC} + \Delta V$ | $\le 10^{-5}\text{ V}$ | **$3.1982 \times 10^{-7}\text{ V}$** | **$6.9898 \times 10^{-8}\text{ V}$** | **PASSED** |
| **Neural: RG-SPA Adapted** | $\Delta V_\theta$ Residual | $\le 10^{-5}\text{ V}$ | **$1.3797 \times 10^{-7}\text{ V}$** | **$1.2930 \times 10^{-8}\text{ V}$** | **PASSED** |
| **Neural: RG-SPA Adapted** | $V_{\mathrm{pred}} = V_{2RC} + \Delta V$ | $\le 10^{-5}\text{ V}$ | **$2.6740 \times 10^{-7}\text{ V}$** | **$7.4116 \times 10^{-8}\text{ V}$** | **PASSED** |
| **Adaptation: RG-SPA Invariance**| 744 Unselected Weights | $\equiv 0.00\text{ V}$ | **$0.0000\text{e}+00$** | **$0.0000\text{e}+00$** | **BITWISE INVARIANT** |
| **Simulink: Fast RC Filter** | $V_{\mathrm{fast}}$ Discrete Filter | $\le 10^{-5}\text{ V}$ | **$2.3461 \times 10^{-8}\text{ V}$** | **$2.2954 \times 10^{-8}\text{ V}$** | **PASSED** |
| **Simulink: Slow RC Filter** | $V_{\mathrm{slow}}$ Discrete Filter | $\le 10^{-5}\text{ V}$ | **$2.0423 \times 10^{-6}\text{ V}$** | **$1.8057 \times 10^{-6}\text{ V}$** | **PASSED** |

---

## 2. Dataset-by-Dataset Discrepancy Breakdown

### BasePaper_Lab1 (Constant 2A Discharge)
- $V_{\mathrm{fast}}$ Diff: $0.0\text{ V}$
- $V_{\mathrm{slow}}$ Diff: $0.0\text{ V}$
- $SOC$ Diff: $6.99 \times 10^{-15}$
- $V_{2RC}$ Diff: $1.07 \times 10^{-14}\text{ V}$
- Pretrained $V_{\mathrm{pred}}$ Diff: $2.46 \times 10^{-7}\text{ V}$
- Adapted $V_{\mathrm{pred}}$ Diff: $2.29 \times 10^{-7}\text{ V}$

### ISRO_LEO_Satellite_Orbit (Dynamic Satellite Orbit)
- $V_{\mathrm{fast}}$ Diff: $0.0\text{ V}$
- $V_{\mathrm{slow}}$ Diff: $0.0\text{ V}$
- $SOC$ Diff: $1.89 \times 10^{-15}$
- $V_{2RC}$ Diff: $3.55 \times 10^{-15}\text{ V}$
- Pretrained $V_{\mathrm{pred}}$ Diff: $2.55 \times 10^{-7}\text{ V}$
- Adapted $V_{\mathrm{pred}}$ Diff: $2.65 \times 10^{-7}\text{ V}$

### Aerospace_DST_Dynamic_Stress (Dynamic Stress Pulses)
- $V_{\mathrm{fast}}$ Diff: $0.0\text{ V}$
- $V_{\mathrm{slow}}$ Diff: $0.0\text{ V}$
- $SOC$ Diff: $1.33 \times 10^{-15}$
- $V_{2RC}$ Diff: $2.22 \times 10^{-15}\text{ V}$
- Pretrained $V_{\mathrm{pred}}$ Diff: $3.20 \times 10^{-7}\text{ V}$
- Adapted $V_{\mathrm{pred}}$ Diff: $2.67 \times 10^{-7}\text{ V}$

