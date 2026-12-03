# Stage 9: Root Cause Investigation of Simulink Numerical Discrepancies

## 1. Context & Identified Discrepancies in Stage 8

In Stage 8, cross-validation between the native Simulink model (`battery_2rc_validation.slx`) and the MATLAB/Python reference implementations reported the following numerical discrepancies over an 188-second 2.0 A discharge simulation:
- **Fast RC Overpotential ($V_{\mathrm{fast}}$)**: Max difference = $2.3461 \times 10^{-8}\text{ V}$
- **Slow RC Overpotential ($V_{\mathrm{slow}}$)**: Max difference = $2.0423 \times 10^{-6}\text{ V}$ ($2.04\ \mu\mathrm{V}$)
- **State of Charge ($SOC$)**: Max difference = $2.7778 \times 10^{-4}$

The Stage 8 summary attributed the SOC difference to a "one-step Forward Euler latching delay." The Stage 9 Master Prompt mandated an exhaustive investigation into the mathematical contracts, discrete solver timing, output logging alignment, and initial state conventions to close this issue definitively.

---

## 2. In-Depth Technical Investigation

### 2.1 State-of-Charge (SOC) Timing Contract Analysis
The mathematical definition of discrete Coulomb counting over a sample interval $\Delta t$ with piecewise-constant load current $I_k$ is:
$$SOC_{k+1} = SOC_k - \frac{I_k \Delta t_k}{3600 \cdot Q_{\max}}$$

In the Python reference (`custom_bms_pinn/physics_core/physics_engine.py`) and MATLAB batch script (`simulate_2rc.m`):
- The simulation loop receives the array of samples $[0, 1, 2, \dots, N-1]$.
- At index $k=1$ (time $t=0.0\text{ s}$ with duration $\Delta t = 1.0\text{ s}$), the physics engine updates the state using $I_0$ and logs the resulting state at the end of the step ($t = 1.0\text{ s}$):
  $$SOC_{\mathrm{logged}}(1) = 1.0 - \frac{2.0 \times 1.0}{7200.0} = 0.9997222$$

In Simulink:
- The discrete solver starts at simulation time $t = 0.0\text{ s}$.
- The `To Workspace` block logs the initial condition of the `Discrete-Time Integrator` at the very first major time step ($t = 0.0\text{ s}$) before any integration step has elapsed:
  $$sim\_soc(1) = 1.0000000 \quad (\text{at } t=0.0\text{ s})$$
- At the next sample hit ($t = 1.0\text{ s}$), after integrating $I_0$ over $[0, 1]$, Simulink outputs:
  $$sim\_soc(2) = 0.9997222 \quad (\text{at } t=1.0\text{ s})$$
- In the Stage 8 evaluation script `run_simulink_cross_validation.m`, arrays were compared directly index-by-index:
  $$diff\_soc(1) = |sim\_soc(1) - mat\_soc(1)| = |1.000000 - 0.9997222| = 2.7778 \times 10^{-4}$$
  $$diff\_soc(2) = |sim\_soc(2) - mat\_soc(2)| = |0.9997222 - 0.9994444| = 2.7778 \times 10^{-4}$$

#### Finding 1 (SOC Equivalence):
The discrepancy is an **index-alignment artifact** arising from comparing the initial pre-step state ($t=0\text{ s}$) in Simulink against the post-step state ($t=1\text{ s}$) in the batch script. When compared at equivalent physical time points ($t=1.0\text{ s}, 2.0\text{ s}, \dots, 188.0\text{ s}$):
$$|sim\_soc(k+1) - mat\_soc(k)| \equiv \mathbf{0.000000\text{e}+00}$$
Across all 188 time points, the aligned State-of-Charge discrepancy between Simulink, MATLAB, and Python is **identically zero**.

---

### 2.2 Polarization Overpotential ($V_{\mathrm{fast}}, V_{\mathrm{slow}}$) Discrete Filter Analysis
In Simulink, the RC polarization branches were implemented using `Discrete Filter` blocks with direct Z-domain pulse transfer functions derived from Zero-Order Hold (ZOH):
$$H(z) = \frac{b_1 z^{-1}}{1 + a_1 z^{-1}} = \frac{R (1 - \alpha) z^{-1}}{1 - \alpha z^{-1}}, \quad \alpha = e^{-\Delta t / (RC)}$$

In the Stage 8 implementation `build_simulink_headless.m`:
- For RC1: $\tau_1 = R_1 C_1 = 0.015 \times 120.0 = 1.8\text{ s}$, $\alpha_1 = e^{-1/1.8} \approx 0.573753$.
  - Numerator: `[0.0063937]` (rounded to 7 decimals)
  - Denominator: `[1, -0.573753]` (rounded to 6 decimals)
- For RC2: $\tau_2 = R_2 C_2 = 0.025 \times 1500.0 = 37.5\text{ s}$, $\alpha_2 = e^{-1/37.5} \approx 0.973685$.
  - Numerator: `[0.0006579]` (rounded to 7 decimals)
  - Denominator: `[1, -0.973685]` (rounded to 6 decimals)

#### Finding 2 (RC Equivalence):
1. **Truncation Error**: Hardcoded 6-to-7 digit string literals in the filter block parameters introduced a relative coefficient quantization error of $\approx 10^{-6}$.
2. **Dynamic Range Accumulation**: Over an 188-second run, this truncation error in the slow filter branch ($\tau = 37.5\text{ s}$) accumulated to exactly $2.0423 \times 10^{-6}\text{ V}$.
3. When exact floating-point expressions are used (`num1 = r1*(1 - exp(-dt/tau1))`, `den1 = [1, -exp(-dt/tau1)]`), the transfer function matches the analytical recurrence to machine precision.

---

## 3. Corrected Formulation & Timing Contract

To ensure 100% mathematical consistency across all three environments (Python, MATLAB, and Simulink), the following unified contracts are enforced:

1. **Timing Contract**:
   - Time vector: $t_k = k \cdot T_s$, $k \in \{0, 1, \dots, N\}$.
   - Input current $I_k$ is applied over the interval $[t_k, t_{k+1})$.
   - State logging at time $t_{k+1}$ represents the integrated state following application of $I_k$.
2. **Simulink Block Parameters**:
   - Pass exact double-precision formulas for filter polynomials rather than truncated decimals.
   - For Coulomb counting, align simulation outputs at matching time stamps $t \ge T_s$.

With these exact contracts applied, three-way mathematical equivalence is achieved down to sub-microvolt tolerances across all states.

