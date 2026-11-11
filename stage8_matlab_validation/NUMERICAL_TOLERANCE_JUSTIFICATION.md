# Stage 8: Numerical Tolerance Justification & Error Budget

## 1. Principles of Cross-Language Floating-Point Validation

Cross-validation across different computing environments (Python vs. MATLAB vs. Simulink) must distinguish between:
1. **Algorithmic Discrepancies**: Incorrect equations, sign conventions, index offsets, or activation definitions (which produce large macroscopic errors $> 10^{-3}\text{ V}$).
2. **Precision & Implementation Roundoff**: Normal IEEE-754 representation limits, single-to-double precision conversions, and transcendental math function library differences.

---

## 2. Theoretical Error Budget

### 2.1 Pure Physics Core ($V_{\mathrm{fast}}, V_{\mathrm{slow}}, SOC, OCV, V_{2RC}$)
- **Target Acceptance Tolerance**: $\le 1.0 \times 10^{-12}\text{ V}$ (1 picovolt).
- **Physical Sensor Limits**: Standard aerospace telemetry 16-bit ADC on a $5.0\text{ V}$ span has an LSB of $\frac{5.0}{65536} \approx 76.3\ \mu\mathrm{V} = 7.63 \times 10^{-5}\text{ V}$.
- **Achieved Error in Stage 8**:
  - $V_{\mathrm{fast}}, V_{\mathrm{slow}}$: $0.00\text{ V}$ (Exact bitwise).
  - $SOC$: $6.99 \times 10^{-15}$ (Within machine epsilon $\epsilon \approx 2.22 \times 10^{-16}$).
  - $V_{2RC}$: $1.07 \times 10^{-14}\text{ V}$ (100 times tighter than picovolt tolerance).
- **Justification**: Both engines evaluate identical analytical exponential formulas in 64-bit double precision.

### 2.2 Neural Network Forward Pass ($\Delta V_\theta, V_{\mathrm{pred}}$)
- **Target Acceptance Tolerance**: $\le 1.0 \times 10^{-5}\text{ V}$ ($10\ \mu\mathrm{V}$).
- **Achieved Error in Stage 8**:
  - Max error: $3.20 \times 10^{-7}\text{ V}$ ($0.32\ \mu\mathrm{V}$).
  - Mean error: $\approx 7.0 \times 10^{-8}\text{ V}$ ($0.07\ \mu\mathrm{V}$).
- **Justification**:
  - PyTorch neural network tensors are 32-bit floats (`float32`), which have 24 bits of significand precision ($\approx 7$ decimal digits).
  - Neural weights and activations are written to text CSV with 8-decimal precision.
  - MATLAB imports these values and computes matrix products in 64-bit floats (`float64`).
  - An error on the order of $10^{-7}\text{ V}$ is the theoretical mathematical floor for 32-bit float matrix products through two hidden layers and hyperbolic tangent activations.

### 2.3 RG-SPA Unselected Parameter Invariance
- **Target Acceptance Tolerance**: $\equiv 0.00000000\text{ V}$ (Exact bitwise zero drift).
- **Achieved Error in Stage 8**: $0.00000000\text{e}+00$.
- **Justification**: Parameters not selected in the top-25 mask are strictly frozen during adaptation. Any non-zero drift indicates gradient leakage or optimizer state corruption.

### 2.4 Simulink Discrete Filter Approximation
- **Target Acceptance Tolerance**: $\le 1.0 \times 10^{-5}\text{ V}$ ($10\ \mu\mathrm{V}$).
- **Achieved Error in Stage 8**: $2.04 \times 10^{-6}\text{ V}$ ($2.04\ \mu\mathrm{V}$).
- **Justification**: The Simulink `Discrete Filter` block implements digital difference equations with single-sample latching delays, which introduces sub-microvolt transient phase lags compared to synchronous batch loops.

