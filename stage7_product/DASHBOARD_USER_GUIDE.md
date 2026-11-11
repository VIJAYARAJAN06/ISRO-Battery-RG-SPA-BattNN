# DASHBOARD USER GUIDE
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `DASHBOARD_USER_GUIDE.md`  
**Stage:** 7 of 10  

---

## 1. Accessing the Engineering Dashboard

The interactive web dashboard is served directly from the embedded application server at:
```
http://127.0.0.1:8000/dashboard
```

---

## 2. Dashboard Interface Panels

1. **Top KPI Bar**:
   - **PREDICTED VOLTAGE**: Current hybrid terminal voltage ($\hat{V}_{\text{pred}} = V_{\text{2RC}} + \Delta V_\theta$).
   - **MEASURED VOLTAGE**: Current measured cell terminal voltage.
   - **MEAN ABS ERROR (MAE)**: Rolling mean absolute error in millivolts (mV).
   - **STATE OF CHARGE (SOC)**: Physical cell state of charge in percentage.
   - **INFERENCE LATENCY**: Microseconds consumed by forward prediction pass.
   - **ACTIVE CHECKPOINT**: SHA-256 short hash of the active neural model.

2. **Operator Control Panel**:
   - `Start CSV Replay`: Initiates streaming from the selected dataset.
   - `Step 1 Sample`: Manually steps forward exactly one telemetry packet.
   - `Pause / Resume`: Temporarily suspends or resumes sequential processing.
   - `Reset State`: Resets internal physical Coulomb counter and RC voltages.
   - `Trigger RG-SPA Calibration`: Opens the authorized calibration collection buffer.

3. **Live Waveform Charts**:
   - **Terminal Voltage Chart**: Plots real-time traces for Predicted (cyan), Measured (dashed green), and Pure 2-RC Physics baseline (gray).
   - **Residual & Error Chart**: Traces instantaneous error (red) and neural residual correction (yellow).

4. **Telemetry & Diagnostics Table**:
   - Shows the last 10 processed samples with sample ID, physical states, neural corrections, and real-time diagnostic flags (`NOMINAL`, `RESIDUAL_HEAD_SATURATION`, `NON_MONOTONIC_TIMESTAMP`, etc.).

