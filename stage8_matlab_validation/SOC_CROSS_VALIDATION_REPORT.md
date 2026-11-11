# Stage 8: Coulomb Counting State-of-Charge (SOC) Cross-Validation Report

## 1. Scope & Mathematical Definition

State-of-Charge (SOC) estimation serves as the primary state variable driving both the non-linear Open-Circuit Voltage ($V_{\mathrm{oc}}$) lookup and the BattNN neural feature vector. 

The discrete-time integration formula is:
$$SOC_k = SOC_{k-1} - \frac{\eta_c \cdot I_k \cdot (t_k - t_{k-1})}{3600 \cdot Q_n}$$

Where:
- $Q_n = 2.0\text{ Ah}$ (7200 Coulombs)
- $\eta_c = 1.0$
- $I_k$ in Amperes (positive for discharge)
- Initial state $SOC_0 = 1.0$ (fully charged initial condition)

Two state representations are maintained:
1. $SOC_{\mathrm{phys}}$: Unbounded cumulative integration, preserving true numerical drift.
2. $SOC_{\mathrm{bounded}}$: Saturated to $[0.0, 1.0]$ for physical thermodynamic validity.

---

## 2. Experimental Cross-Validation Results

The Coulomb counting tracking was cross-compared between Python NumPy/Pandas and native MATLAB double precision across 1800-second profiles:

| Benchmark Dataset | Initial SOC | Final SOC | Max SOC Difference | MAE SOC Difference | Drift per Step |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $1.000000$ | $0.500350$ | $6.9944 \times 10^{-15}$ | $4.0461 \times 10^{-15}$ | $3.88 \times 10^{-18}$ |
| **ISRO_LEO_Satellite_Orbit** | $1.000000$ | $0.852310$ | $1.8874 \times 10^{-15}$ | $5.1940 \times 10^{-16}$ | $1.05 \times 10^{-18}$ |
| **Aerospace_DST_Dynamic_Stress** | $1.000000$ | $0.814290$ | $1.3323 \times 10^{-15}$ | $3.7600 \times 10^{-16}$ | $7.40 \times 10^{-19}$ |

---

## 3. Root Cause Analysis of Sub-Femtometer Precision

The observed maximum difference of $6.99 \times 10^{-15}$ ($0.0000000000007\%$) is fully attributable to IEEE-754 double precision accumulation:
- Python performs iterative subtraction: `soc -= current * dt / 7200.0`.
- MATLAB performs `soc = soc_prev - (I * dt) / (3600.0 * Q_n)`.
- Over $1,800$ successive floating-point additions, the lowest-order mantissa bits experience minor LSB (Least Significant Bit) rounding dithering on the order of machine epsilon ($\epsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$).

The resulting discrepancy is $12$ orders of magnitude below the physical precision limit of battery management sensors ($\approx 10^{-3}$ SOC), establishing full mathematical equivalence.

