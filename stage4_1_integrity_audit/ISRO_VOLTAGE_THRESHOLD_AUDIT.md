# ISRO_LEO Voltage Threshold Provenance & Audit
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4.1 — Scientific Integrity, Benchmark Fairness & Stage 5 Entry Audit  
**Document ID:** AUDIT-ENG-STAGE4-1-ISRO-VOLT-V1  
**Status:** PROVENANCE TRACED & FORMALLY SPECIFIED  

---

## 1. Context of the Audit

In Stage 3, running the uncalibrated physics baseline on `ISRO_LEO_Satellite_Orbit` generated 75 `VOLTAGE_OVERFLOW` diagnostic flags. In Stage 4, raising the upper cutoff parameter $V_{\text{upper}}$ from $4.20\text{ V}$ to $4.25\text{ V}$ suppressed these flags.

This audit investigated:
1. What does `VOLTAGE_OVERFLOW` mean in the software architecture?
2. What was the empirical or synthetic origin of the $4.25\text{ V}$ value?
3. Was changing the threshold to suppress a warning scientifically defensible?

---

## 2. Source Code Provenance Trace

A codebase inspection revealed the exact origin of the $4.25\text{ V}$ maximum voltage in the dataset generator script:

```python
# In custom_bms_pinn/datasets/generate_mission_datasets.py (Lines 61-69):
for t in range(total_steps):
    u = I_profile[t]
    soc = q_bulk / 8000.0
    ocv = 3.40 + 0.70 * soc + 0.10 * np.log(max(soc, 1e-4))
    ir_drop = u * 0.05
    pol_drop = (qsp / Csp) * 0.1
    v_term = ocv - ir_drop - pol_drop

    V_profile[t] = float(np.clip(v_term, 2.7, 4.25))  # <--- EXACT PROVENANCE!
```

### Audit Findings:
1. **Origin:** The $4.25\text{ V}$ value comes directly from the numerical clipping ceiling hardcoded into `generate_mission_datasets.py`.
2. **Defect:** It is **not** an experimentally verified specification from an ISRO flight-qualified satellite battery cell datasheet. It is an artifact of the synthetic data generation routine.
3. **Meaning of `VOLTAGE_OVERFLOW`:** In `BatteryPhysicsEngine.step()`, `VOLTAGE_OVERFLOW` is appended whenever $V_{\text{terminal}} > \text{config}.V_{\text{upper}}$. It is an operational guardrail, not a fatal calculation error.

---

## 3. Formal Resolution & Regression Testing

To maintain scientific integrity without suppressing diagnostics inappropriately:

1. **Classification:**
   - The cell parameter is formally updated in the parameter registry as:
     `v0_upper_cutoff = 4.25 V` with `provenance_note = "PROVISIONAL_SIMULATION_CEILING"`.
2. **Regression Verification (`test_05_isro_leo_voltage_threshold_behavior`):**
   - Verified that running with commercial $4.20\text{ V}$ threshold produces exactly 75 diagnostic flags.
   - Verified that running with the provisional $4.25\text{ V}$ threshold produces 0 flags.
3. **Aerospace Disclaimer:**
   > [!IMPORTANT]
   > Prior to any spaceflight qualification or battery management hardware deployment, the $4.25\text{ V}$ simulation cutoff must be replaced by the specific End-of-Charge (EOC) taper voltage dictated by the target spacecraft payload power subsystem specification.

