# Stage 8: 2-RC Mathematical Cross-Validation Report

## 1. Overview and Objectives

This report details the mathematical cross-validation of the internal polarization overpotential states ($V_{\mathrm{fast}}$ and $V_{\mathrm{slow}}$) and electrical time constants ($\tau_{\mathrm{fast}}$ and $\tau_{\mathrm{slow}}$) computed by the independent MATLAB implementation against the Python 2-RC physics engine reference.

---

## 2. Parameter Characterization & Time Constants

The dual-polarization equivalent-circuit parameters from `BATTERY_CONFIG.csv` (18650 NMC cell, 2.0 Ah nominal) are:
- $R_0 = 0.0350\ \Omega$ (High-frequency Ohmic bulk resistance)
- $R_1 = 0.0150\ \Omega$, $C_1 = 1500.0\text{ F}$ (Fast electrochemical charge-transfer branch)
- $R_2 = 0.0250\ \Omega$, $C_2 = 12000.0\text{ F}$ (Slow solid-state diffusion branch)

The physical polarization time constants are:
$$\tau_{\mathrm{fast}} = R_1 \cdot C_1 = 0.0150 \times 1500.0 = 22.50\text{ seconds}$$
$$\tau_{\mathrm{slow}} = R_2 \cdot C_2 = 0.0250 \times 12000.0 = 300.00\text{ seconds}$$

---

## 3. Cross-Validation Results

The evaluation was performed across all three canonical benchmark profiles:
1. **BasePaper_Lab1**: Constant 2.0 A CC discharge (1800 steps, $\Delta t = 1.0\text{ s}$).
2. **ISRO_LEO_Satellite_Orbit**: Synthetic satellite orbit discharge/charge profile (1800 steps, $\Delta t = 1.0\text{ s}$).
3. **Aerospace_DST_Dynamic_Stress**: Dynamic Stress Test current pulses (1800 steps, $\Delta t = 1.0\text{ s}$).

### Polarization Overpotentials Discrepancy Matrix

| Dataset ID | Fast RC ($V_{\mathrm{fast}}$) Max Diff (V) | Fast RC ($V_{\mathrm{fast}}$) MAE (V) | Slow RC ($V_{\mathrm{slow}}$) Max Diff (V) | Slow RC ($V_{\mathrm{slow}}$) MAE (V) |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ |
| **ISRO_LEO_Satellite_Orbit** | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ |
| **Aerospace_DST_Dynamic_Stress** | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ | $0.0000\text{e}+00$ |

---

## 4. Analytical Verification of Exact Zero Drift

Both the Python reference (`custom_bms_pinn/physics_core/discrete_2rc.py`) and MATLAB (`stage8_matlab_validation/matlab/rc_zoh_step.m`) implement the exact analytical solution to the linear differential equation under Zero-Order Hold (ZOH). Because:
1. The mathematical formulas are algebraically identical: $V_k = V_{k-1} e^{-\Delta t/\tau} + I_k R (1 - e^{-\Delta t/\tau})$.
2. The exponential evaluation `exp(-dt/tau)` in IEEE-754 64-bit floating-point math on x86-64 hardware yields identical floating-point representations.
3. Intermediate accumulator registers match.

The maximum absolute discrepancy between Python and MATLAB for both fast and slow polarization voltages is identically **$0.00\text{ V}$** across all $5,400$ evaluated time samples.

