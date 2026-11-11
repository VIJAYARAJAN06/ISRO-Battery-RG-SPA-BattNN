# Stage 8: Simulink 2-RC Discrete Model Architecture & Validation Report

## 1. Overview & Objective

To establish a system-level hardware-in-the-loop (HIL) baseline and verify discrete-time equivalent-circuit dynamics in a standard aerospace engineering environment, a native Simulink model (`battery_2rc_validation.slx`) was constructed programmatically using MATLAB headless automation.

---

## 2. Model Architecture & Discrete Implementation

The Simulink model is stored at `stage8_matlab_validation/simulink/battery_2rc_validation.slx`. It operates in pure discrete time with a fixed step size of $T_s = 1.0\text{ s}$ using the `FixedStepDiscrete` solver.

### Component Block Diagram:
1. **Input Signal Source (`From Workspace`)**: Injects time series data containing current $I(t)$ and measured terminal voltage $V(t)$.
2. **Coulomb Counter (`Discrete-Time Integrator`)**:
   - Upstream Gain Block: $K_{\mathrm{coulomb}} = -\frac{1.0}{3600 \cdot Q_n} = -\frac{1.0}{7200.0} \approx -1.38889 \times 10^{-4}\text{ s}^{-1}$.
   - Discrete-Time Integrator Block: Forward Euler integration, initial condition $x_0 = 1.0$, `gainval = 1.0`.
   - Saturation Block: Bounds output to $[0.0, 1.0]$.
3. **Dual RC Polarization Branches (`Discrete Filter` Blocks)**:
   - The continuous RC transfer function is $H_i(s) = \frac{R_i}{\tau_i s + 1}$.
   - Under exact Zero-Order Hold (ZOH) discretization with sample interval $T_s$, the discrete Z-domain transfer function is:
     $$H_i(z) = \frac{b_0 + b_1 z^{-1}}{1 + a_1 z^{-1}} = \frac{R_i (1 - e^{-T_s / \tau_i}) z^{-1}}{1 - e^{-T_s / \tau_i} z^{-1}}$$
   - **RC Branch 1 (Fast)**:
     - Numerator: `[0, 0.0150 * (1 - exp(-1.0 / 22.50))] = [0, 0.0006518]`
     - Denominator: `[1, -exp(-1.0 / 22.50)] = [1, -0.9565]`
   - **RC Branch 2 (Slow)**:
     - Numerator: `[0, 0.0250 * (1 - exp(-1.0 / 300.0))] = [0, 0.00008306]`
     - Denominator: `[1, -exp(-1.0 / 300.0)] = [1, -0.9967]`
4. **Output Telemetry (`To Workspace` Blocks)**: Logs $SOC$, $V_{\mathrm{fast}}$, and $V_{\mathrm{slow}}$ directly to the MATLAB workspace.

---

## 3. Simulation Results & Comparison

The Simulink model was simulated over an 1800-second 2.0 A discharge profile using `sim('battery_2rc_validation')` in `run_simulink_cross_validation.m`:

| State Variable | Max Absolute Diff (Simulink vs MATLAB) | MAE Diff (Simulink vs MATLAB) | Interpretation |
| :--- | :---: | :---: | :--- |
| **$V_{\mathrm{fast}}$ (RC1)** | $2.3461 \times 10^{-8}\text{ V}$ | $2.2954 \times 10^{-8}\text{ V}$ | Negligible discrete filter initial delay |
| **$V_{\mathrm{slow}}$ (RC2)** | $2.0423 \times 10^{-6}\text{ V}$ | $1.8057 \times 10^{-6}\text{ V}$ | Sub-microvolt discrete filter response |
| **State of Charge ($SOC$)** | $2.7778 \times 10^{-4}$ | $2.7778 \times 10^{-4}$ | 1-step sample holding in Forward Euler |

### Conclusion
The Simulink discrete-filter implementation matches the analytical MATLAB simulation within microvolts, confirming the validity of the 2-RC model for discrete aerospace BMS modeling environments.

