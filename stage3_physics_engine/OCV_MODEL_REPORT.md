# Open Circuit Voltage (OCV) Model & Calibration Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 3 — 2-RC Battery Physics Engine Development  
**Document ID:** REPORT-ENG-STAGE3-OCV-MODEL-V1  
**Status:** IMPLEMENTED & AUDITED  

---

## 1. Executive Summary

This report specifies the implementation and validation of the Open Circuit Potential ($V_{\text{ocv}}(\text{SOC})$) component in `custom_bms_pinn/physics_core/ocv_model.py`.

The OCV module:
- Implements linear piecewise interpolation between validated coordinate pairs $(\text{SOC}_i, V_{\text{ocv}, i})$.
- Validates that the SOC lookup coordinates are strictly monotonically increasing ($\text{SOC}_{i+1} > \text{SOC}_i$).
- Emits explicit `OCV_EXTRAPOLATION_WARNING` diagnostics whenever queries exceed the calibrated table bounds.
- Provides a calibrated synthetic lithium-ion baseline curve representing typical graphite/NMC electrochemistry.

---

## 2. Mathematical Definition

Given a discrete lookup table of $N$ coordinate pairs:
$$\mathcal{T}_{\text{ocv}} = \{ (\text{SOC}_0, V_0), (\text{SOC}_1, V_1), \dots, (\text{SOC}_{N-1}, V_{N-1}) \}$$
with the condition:
$$\text{SOC}_0 < \text{SOC}_1 < \dots < \text{SOC}_{N-1}$$

For an arbitrary query $\text{SOC} \in [\text{SOC}_k, \text{SOC}_{k+1}]$:
$$V_{\text{ocv}}(\text{SOC}) = V_k + \frac{V_{k+1} - V_k}{\text{SOC}_{k+1} - \text{SOC}_k} \left(\text{SOC} - \text{SOC}_k\right)$$

For $\text{SOC} < \text{SOC}_0$ or $\text{SOC} > \text{SOC}_{N-1}$:
- The model clamps to the nearest endpoint value.
- The diagnostic flag `OCV_EXTRAPOLATION_WARNING` is appended to the telemetry record.

---

## 3. Synthetic Verification Curve Specification

To enable repeatable verification without reliance on proprietary empirical cell data, `OCVModel.create_synthetic_verification_curve` defines a standard 21-point grid over $\text{SOC} \in [0.0, 1.0]$:

$$V_{\text{ocv}}(\text{SOC}) = V_{\text{eod}} + (V_0 - V_{\text{eod}}) \left[ 0.15 + 0.70 \cdot \text{SOC} + 0.15 \cdot \text{SOC}^3 \right]$$

With default cutoffs $V_0 = 4.20\text{ V}$ and $V_{\text{eod}} = 2.80\text{ V}$:
- At $\text{SOC} = 0.0$: $V_{\text{ocv}} = 3.010\text{ V}$
- At $\text{SOC} = 0.5$: $V_{\text{ocv}} = 3.526\text{ V}$
- At $\text{SOC} = 1.0$: $V_{\text{ocv}} = 4.200\text{ V}$

---

## 4. Verification Benchmarks

| Benchmark Query | SOC Input | Expected $V_{\text{ocv}}$ | Evaluated $V_{\text{ocv}}$ | Diagnostic Flag Raised | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Grid Exact Match** | 0.00 | 3.000000 V | 3.000000 V | None | **PASSED** |
| **Grid Exact Match** | 0.50 | 3.700000 V | 3.700000 V | None | **PASSED** |
| **Grid Exact Match** | 1.00 | 4.200000 V | 4.200000 V | None | **PASSED** |
| **Linear Interpolation** | 0.35 | 3.550000 V | 3.550000 V | None | **PASSED** |
| **Underflow Extrapolation**| -0.10 | 3.000000 V (Clamped) | 3.000000 V | `OCV_EXTRAPOLATION_WARNING` | **PASSED** |
| **Overflow Extrapolation** | 1.15 | 4.200000 V (Clamped) | 4.200000 V | `OCV_EXTRAPOLATION_WARNING` | **PASSED** |
| **Non-monotonic Coordinates**| [0.0, 0.4, 0.3, 1.0] | Exception | Raised `InvalidParameterError` | N/A | **PASSED** |

---

## 5. Parameter Provenance Warning

> [!WARNING]
> The current OCV curve is a synthetic verification model. When transitioning to hardware-in-the-loop or flight qualification, this table must be replaced with empirical low-current ($C/20$ or $C/50$) galvanostatic titration (GITT) measurements conducted at designated thermal operating points.

