# Stage 9: Parameter Uncertainty & Sensitivity Analysis Report

## 1. Scope & Monte Carlo Protocol

Battery equivalent-circuit parameters ($R_0, R_1, C_1, R_2, C_2$) are subject to manufacturing tolerances, temperature shifts, and cell aging.

To quantify the sensitivity of terminal voltage and internal polarization states to parameter uncertainty, a controlled **Monte Carlo experiment ($N = 100$ runs)** was conducted with seed `42`.
All five parameters were perturbed uniformly within a $\pm 10\%$ uncertainty band around nominal 18650 NMC values:
- $R_0 \in [0.0315, 0.0385]\ \Omega$
- $R_1 \in [0.0135, 0.0165]\ \Omega$
- $C_1 \in [108.0, 132.0]\text{ F}$
- $R_2 \in [0.0225, 0.0275]\ \Omega$
- $C_2 \in [1350.0, 1650.0]\text{ F}$

---

## 2. Statistical Findings (`PARAMETER_UNCERTAINTY_RESULTS.csv`)

Simulation of a 188-second 2.0 A constant-current discharge across 100 perturbed realizations yielded:

| Monitored Quantity | Nominal Value | MC Mean | MC Std Dev | Minimum | Maximum | $95\%$ Confidence Interval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Terminal Voltage ($V_{\mathrm{term}}$)** | $3.9678\text{ V}$ | $3.9676\text{ V}$ | $5.26\text{ mV}$ | $3.9561\text{ V}$ | $3.9820\text{ V}$ | $[3.9573, 3.9779]\text{ V}$ |
| **Fast Overpotential ($V_{\mathrm{fast}}$)** | $0.0299\text{ V}$ | $0.0302\text{ V}$ | $1.80\text{ mV}$ | $0.0271\text{ V}$ | $0.0329\text{ V}$ | $[0.0272, 0.0328]\text{ V}$ |
| **Slow Overpotential ($V_{\mathrm{slow}}$)** | $0.0500\text{ V}$ | $0.0499\text{ V}$ | $2.79\text{ mV}$ | $0.0449\text{ V}$ | $0.0541\text{ V}$ | $[0.0450, 0.0539]\text{ V}$ |

---

## 3. Engineering Sensitivity Insights

1. **Ohmic Dominance**: Total terminal voltage variance is primarily driven by $R_0$ uncertainty ($\sigma_{V} \approx I \cdot \sigma_{R0} = 2.0 \times 0.002 \approx 4.0\text{ mV}$).
2. **Capacitance Insensitivity**: Variations in $C_1$ and $C_2$ affect only the transient rise time ($\tau = RC$), with negligible impact on asymptotic steady-state voltage ($< 0.5\text{ mV}$).
3. **Implication for RG-SPA**: Because physical parameter uncertainty introduces bounded voltage offsets on the order of $\pm 10\text{ mV}$, the RG-SPA adaptation budget ($K=25$, bounded neural residual $\pm 500\text{ mV}$) possesses sufficient authority to absorb cell-to-cell parameter dispersion cleanly without destabilizing the physics base.

