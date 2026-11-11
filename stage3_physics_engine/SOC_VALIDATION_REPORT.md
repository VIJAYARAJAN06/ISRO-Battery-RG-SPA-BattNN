# State of Charge (SOC) Estimation & Validation Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 3 — 2-RC Battery Physics Engine Development  
**Document ID:** REPORT-ENG-STAGE3-SOC-VAL-V1  
**Status:** VALIDATED  

---

## 1. Executive Summary

This report documents the design, verification, and diagnostics of the `StrictCoulombEstimator` component implemented in `custom_bms_pinn/physics_core/soc_estimator.py`.

The module adheres to the following principles:
1. **SI Unit Dimensional Consistency**: Nominal capacity is represented and integrated in Coulombs ($C = \text{Ah} \times 3600$).
2. **Strict Sign Convention**: Current $I > 0$ denotes discharge (extracts charge, decreasing SOC); $I < 0$ denotes charge (injects charge, increasing SOC).
3. **Transparent State Decoupling**: Physical SOC (`soc_physical`) is tracked without hard saturation clipping to prevent numerical concealment of capacity balance errors, while bounded SOC (`soc_bounded`) is provided for OCV mapping.
4. **Diagnostic Out-of-Bounds Signalling**: Explicit flags (`SOC_UNDERFLOW`, `SOC_OVERFLOW`, `SOC_OUT_OF_BOUNDS`) are raised when physical charge limits $[0.0, 1.0]$ are breached.

---

## 2. Mathematical Formulation

### 2.1 Continuous Integral
$$q_b(t) = q_b(0) - \int_0^t \eta_c(I(\tau)) \cdot I(\tau) \, d\tau$$

Where:
$$\eta_c(I) = \begin{cases} 1.0, & I \ge 0 \quad (\text{Discharge}) \\ \eta_{\text{charge}}, & I < 0 \quad (\text{Charge Coulometric Efficiency}) \end{cases}$$

### 2.2 Discrete Integration
Over discrete time step $\Delta t$:
$$q_{b, k+1} = q_{b, k} - \eta_c(I_k) \cdot I_k \cdot \Delta t$$
$$\text{SOC}_{\text{physical}, k+1} = \frac{q_{b, k+1}}{Q_{\text{nominal}}}$$
$$\text{SOC}_{\text{bounded}, k+1} = \max\left(0.0, \min\left(1.0, \text{SOC}_{\text{physical}, k+1}\right)\right)$$

---

## 3. Coulomb Counting Verification Benchmarks

### Benchmark 1: Symmetrical Discharge & Charge
- **Condition**: Initial SOC = 1.0, Nominal Capacity = 2.0 Ah ($7200\text{ Coulombs}$).
- **Step 1**: Discharge at $I = 2.0\text{ A}$ for $1800\text{ s}$ ($0.5\text{ hour}$).
  - Theoretical charge extracted: $2.0 \times 1800 = 3600\text{ C}$ ($50\%$ capacity).
  - Evaluated SOC: $0.50000000$ (Discrepancy: $0.00000000$).
- **Step 2**: Charge at $I = -2.0\text{ A}$ for $900\text{ s}$ ($0.25\text{ hour}$).
  - Theoretical charge added: $2.0 \times 900 = 1800\text{ C}$ ($25\%$ capacity).
  - Evaluated SOC: $0.75000000$ (Discrepancy: $0.00000000$).

### Benchmark 2: Severe Over-Discharge Diagnostic Verification
- **Condition**: Initial SOC = 0.05, Nominal Capacity = 1.0 Ah ($3600\text{ C}$).
- **Action**: Discharge at $I = 2.0\text{ A}$ for $3600\text{ s}$ ($7200\text{ C}$ extracted).
- **Behavior Observed**:
  - `soc_physical`: $-1.95000000$ (Retains full negative debt for accounting).
  - `soc_bounded`: $0.00000000$ (Safely clamped for downstream lookups).
  - Diagnostic Flags: `SOC_UNDERFLOW`, `SOC_OUT_OF_BOUNDS`.
  - **Verdict**: Non-concealing diagnostics confirmed.

---

## 4. Integration with Evaluated Datasets

| Dataset | Cell Capacity (Ah) | Initial SOC | Duration (s) | Final SOC (Model) | Net Charge Extracted (Ah) | SOC Integrity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BasePaper_Lab1** | 2.0 Ah | 1.000 | 1,890 s | 0.9121 (91.21%) | 0.1758 Ah | Nominal (No flags) |
| **ISRO_LEO_Satellite_Orbit** | 3.2 Ah | 0.950 | 6,000 s | 0.9504 (95.04%) | -0.0013 Ah (Cyclic orbit) | Nominal SOC |
| **Aerospace_DST_Dynamic_Stress** | 2.5 Ah | 0.900 | 6,000 s | 0.7346 (73.46%) | 0.4135 Ah | Nominal (No flags) |

---

## 5. Conclusions & Readiness

The SOC calculation engine is dimensionally validated in Coulombs, preserves strict physical conservation of electric charge, and provides robust out-of-bounds telemetry without silently masking model divergence.

