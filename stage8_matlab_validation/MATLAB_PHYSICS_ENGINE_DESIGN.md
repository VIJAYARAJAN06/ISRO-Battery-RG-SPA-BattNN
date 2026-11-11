# Stage 8: Independent MATLAB 2-RC Physics Engine Design & Implementation

## 1. Executive Summary

This document specifies the software architecture, mathematical contracts, and implementation details of the independent MATLAB equivalent-circuit model (ECM) physics engine developed for Stage 8 cross-validation of the **Unified 2-RC RG-SPA-BattNN** project.

To eliminate circular dependencies and ensure true third-party numerical independence, the MATLAB physics engine is constructed entirely from native MATLAB functions (`.m` files) without invoking any Python interpreters, ctypes bindings, or IPC pipes during execution.

---

## 2. Architectural Structure

The MATLAB physics engine resides in `stage8_matlab_validation/matlab/` and is divided into modular, functional units:

```
stage8_matlab_validation/matlab/
├── load_battery_config.m         # Parses BATTERY_CONFIG.csv into typed struct
├── validate_battery_config.m     # Enforces physical non-negativity and range bounds
├── rc_zoh_step.m                 # Zero-Order Hold exact state discretization
├── soc_step.m                    # Coulomb counting state-of-charge integrator
├── ocv_lookup.m                  # Piecewise-linear monotonic OCV interpolator
├── terminal_voltage.m            # Kirchhoff's Voltage Law terminal equation
└── simulate_2rc.m                # End-to-end discrete-time trajectory simulator
```

---

## 3. Mathematical Formulations & Exact Discretization

### 3.1 Sign Convention
In alignment with the master project specification:
- **Discharge Current**: $I(t) > 0$
- **Charge Current**: $I(t) < 0$

### 3.2 State-of-Charge Integration (`soc_step.m`)
The discrete-time Coulomb counting update over sample interval $\Delta t = t_k - t_{k-1}$ is defined by:
$$SOC_k = SOC_{k-1} - \frac{\eta_c \cdot I_k \cdot \Delta t}{3600 \cdot Q_n}$$
where:
- $\eta_c = 1.0$ (Coulombic efficiency under normal operating temperatures)
- $Q_n = 2.0\text{ Ah}$ (Nominal 18650 cell capacity)
- $SOC_{\text{phys}}$ is tracked unbounded, while $SOC_{\text{bounded}} = \min(\max(SOC_{\text{phys}}, 0.0), 1.0)$ is fed to the OCV lookup table.

### 3.3 Polarization Dynamics: Zero-Order Hold (ZOH) (`rc_zoh_step.m`)
Continuous-time differential equation for an RC branch $i \in \{\text{fast}, \text{slow}\}$:
$$\frac{dV_i(t)}{dt} = -\frac{1}{R_i C_i} V_i(t) + \frac{1}{C_i} I(t)$$
Defining time constant $\tau_i = R_i C_i$:
Under the Zero-Order Hold assumption that current $I(t) = I_k$ is constant across the interval $[t_{k-1}, t_k]$ of duration $\Delta t$:
$$V_{i,k} = V_{i,k-1} \cdot e^{-\frac{\Delta t}{\tau_i}} + I_k \cdot R_i \cdot \left(1 - e^{-\frac{\Delta t}{\tau_i}}\right)$$

### 3.4 Open-Circuit Voltage Lookup (`ocv_lookup.m`)
Given tabulated monotonic pairs $(SOC_j, OCV_j)$:
$$OCV(SOC) = OCV_j + \frac{OCV_{j+1} - OCV_j}{SOC_{j+1} - SOC_j} \cdot (SOC - SOC_j)$$
Flat boundary extrapolation is applied for $SOC < 0$ and $SOC > 1$ matching Python's `np.interp`.

### 3.5 Terminal Voltage Reconstruction (`terminal_voltage.m`)
By Kirchhoff's Voltage Law:
$$V_{\mathrm{term}, k} = OCV(SOC_k) - I_k \cdot R_0 - V_{\mathrm{fast}, k} - V_{\mathrm{slow}, k}$$

---

## 4. Numerical Determinism & Vectorized Simulation

The high-level simulator `simulate_2rc.m` iterates step-by-step through incoming telemetry arrays. Pre-allocation of state vectors ensures $O(N)$ runtime scaling and deterministic IEEE-754 double precision execution.

