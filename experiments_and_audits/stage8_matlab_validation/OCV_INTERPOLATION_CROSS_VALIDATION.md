# Stage 8: Open-Circuit Voltage (OCV) Interpolation Cross-Validation Report

## 1. Scope & Lookup Table Characterization

The Open-Circuit Voltage $V_{\mathrm{oc}}(SOC)$ relationship maps thermodynamic state-of-charge to equilibrium battery potential.

The reference lookup table `OCV_LOOKUP.csv` contains $21$ monotonically increasing calibration pairs from $SOC = 0.0$ ($V_{\mathrm{oc}} = 3.0000\text{ V}$) to $SOC = 1.0$ ($V_{\mathrm{oc}} = 4.2000\text{ V}$).

### Monotonicity Contract
$$\frac{d V_{\mathrm{oc}}}{d SOC} > 0 \quad \forall SOC \in [0, 1]$$
- Minimum slope: $\approx 0.65\text{ V/unit SOC}$ in the plateau region ($0.4 \le SOC \le 0.7$).
- Maximum slope: $\approx 3.20\text{ V/unit SOC}$ in the depleted transition ($0.0 \le SOC \le 0.1$).

---

## 2. Boundary Handling & Extrapolation

- In Python: `np.interp(soc, soc_grid, ocv_grid)` clamps values outside $[0.0, 1.0]$ to the boundary values $OCV(0.0) = 3.0\text{ V}$ and $OCV(1.0) = 4.2\text{ V}$.
- In MATLAB: `ocv_lookup.m` applies identical flat clamping:
  ```matlab
  soc_clamped = min(max(soc_bounded, ocv_table.soc(1)), ocv_table.soc(end));
  ocv_val = interp1(ocv_table.soc, ocv_table.ocv_v, soc_clamped, 'linear');
  ```

---

## 3. Discrepancy Analysis

Across all $5,400$ benchmark evaluation points:

| Benchmark Dataset | Max OCV Diff (V) | MAE OCV Diff (V) | Max OCV Slope $d V_{\mathrm{oc}} / d SOC$ | Inferred $\Delta SOC$ Equivalence |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $1.0658 \times 10^{-14}$ | $6.1515 \times 10^{-15}$ | $1.5238\text{ V}$ | $\approx 6.99 \times 10^{-15}$ |
| **ISRO_LEO_Satellite_Orbit** | $3.5527 \times 10^{-15}$ | $7.9492 \times 10^{-16}$ | $1.8824\text{ V}$ | $\approx 1.88 \times 10^{-15}$ |
| **Aerospace_DST_Dynamic_Stress** | $2.2204 \times 10^{-15}$ | $5.3143 \times 10^{-16}$ | $1.6667\text{ V}$ | $\approx 1.33 \times 10^{-15}$ |

The OCV discrepancy directly mirrors the sub-femtometer SOC rounding error multiplied by the local OCV slope:
$$\Delta OCV \approx \frac{d V_{\mathrm{oc}}}{d SOC} \cdot \Delta SOC \le 1.524 \times 7.0 \times 10^{-15} \approx 1.066 \times 10^{-14}\text{ V}$$

This demonstrates exact numerical consistency between Python's and MATLAB's piecewise-linear interpolation engines down to machine epsilon.

