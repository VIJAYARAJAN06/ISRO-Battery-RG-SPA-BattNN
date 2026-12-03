# Stage 8: System Limitations & Engineering Qualifications

## 1. Scope & Purpose

This document provides transparent documentation of the environmental constraints, hardware dependencies, and methodological limitations identified during Stage 8 cross-validation.

---

## 2. Identified Limitations

### 2.1 Host Environment & Trial License Dependency
- **License Status**: MATLAB R2026b and Simulink 26.2 were executed on the developer workstation using an evaluation license expiring immediately. 
- **Impact**: In environments without a valid MATLAB or Simulink commercial or academic license, the native `.m` functions and `.slx` block diagram cannot be executed or recompiled.
- **Mitigation**: The core Python package (`custom_bms_pinn`) remains 100% open-source, fully self-contained, and free from any MATLAB runtime dependencies. The cross-language test suite gracefully skips MATLAB tests if the `matlab` command-line executable is absent from system `PATH`.

### 2.2 Discrete Filter Discretization Phase Lag in Simulink
- **Observation**: The discrete Simulink implementation demonstrated a maximum overpotential difference of $2.04\ \mu\mathrm{V}$ on $V_{\mathrm{slow}}$ and an initial SOC step error of $2.78 \times 10^{-4}$.
- **Root Cause**: Forward Euler integration and discrete transfer functions introduce a single-step ($1.0\text{ s}$) zero-order sample hold delay when initialized from workspace arrays, compared to synchronous vectorized MATLAB array updates.
- **Qualification**: This phase lag is an artifact of discrete sample discretization at $1\text{ Hz}$ and diminishes linearly with smaller simulation step sizes ($T_s < 0.1\text{ s}$).

### 2.3 Single-Precision vs. Double-Precision Floating Point
- **Observation**: BattNN predictions match PyTorch to $\approx 3.20 \times 10^{-7}\text{ V}$ rather than exact zero.
- **Root Cause**: PyTorch performs tensor forward passes using 32-bit single precision (`float32`), while MATLAB executes numeric calculations by default in 64-bit double precision (`float64`).
- **Qualification**: For battery voltage telemetry, where sensor quantization is rarely better than $50\ \mu\mathrm{V}$, an error of $0.32\ \mu\mathrm{V}$ is completely imperceptible and represents mathematical equivalence.

### 2.4 Lack of Hardware-in-the-Loop (HIL) Execution
- **Observation**: Cross-validation in Stage 8 was conducted in software simulation on an x86-64 desktop CPU host.
- **Qualification**: Real-time execution on embedded microcontroller hardware (e.g., ARM Cortex-M or TI C2000 DSP) or aerospace target FPGA boards has not yet been demonstrated and is reserved for future hardware qualification stages.

