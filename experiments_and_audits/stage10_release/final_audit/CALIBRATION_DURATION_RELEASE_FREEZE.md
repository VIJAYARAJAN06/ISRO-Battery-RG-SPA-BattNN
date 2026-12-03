# Calibration Duration Audit: Release Freeze

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.3 Final Release Freeze & Evidence Completeness Audit  
**Audit Date:** 2026-11-09  
**Source Datasets:** `custom_bms_pinn/datasets/{BasePaper_Lab1, ISRO_LEO_Satellite_Orbit, Aerospace_DST_Dynamic_Stress}.csv`  
**Evaluation Formula:** $T_{\mathrm{elapsed}} = t_{\mathrm{last}} - t_{\mathrm{first}}$  

---

## 1. Principles of Physical vs Elapsed Calibration Duration

A critical distinction enforced in Stage 10.3 is:
1. **Sample Count ($N_{cal}$):** The number of discrete telemetry measurement frames processed during calibration.
2. **Elapsed Timestamp Span ($T_{\mathrm{elapsed}}$):** The physical duration between the first and last observation:
   $$T_{\mathrm{elapsed}} = t_{\mathrm{last}} - t_{\mathrm{first}}$$
3. **Sampling Periods Represented:** For $N_{cal}$ contiguous samples at a uniform sampling interval $\Delta t$, exactly $N_{cal} - 1$ discrete time intervals elapse:
   $$T_{\mathrm{elapsed}} = (N_{cal} - 1) \times \Delta t$$
   *(Do not automatically equate $N_{cal} \times \Delta t$ with elapsed time).*
4. **Sampling Period Coverage:** If each sample is treated as holding constant over a forward-facing zero-order-hold (ZOH) interval of length $\Delta t$, the cumulative coverage is $N_{cal} \times \Delta t$. Both definitions are reported below to avoid ambiguity.
5. **Computational Wall-Clock Time:** The actual CPU compute time required for sensitivity calculation ($T_{sens}$) and sparse gradient optimization ($T_{opt}$).

---

## 2. Itemized Calibration Breakdown by Experiment

### 2.1 Experiment A: `BasePaper_Lab1` Nominal Full Calibration Pool ($K=25$, Seed 42)
- **Cell Chemistry / Provenance:** Commercial LISHEN 18650 cell (2.0 Ah nominal, 2.0 A CC discharge).
- **Total Dataset Size:** $N = 189$ samples.
- **Calibration Partition:** Contiguous sequestered partition `[132 : 160]`.
- **Sample Count ($N_{cal}$):** **28 samples**.
- **Nominal Sampling Interval ($\Delta t$):** **$1.0\text{ s}$**.
- **First Timestamp ($t_{\mathrm{first}}$):** **$132.0\text{ s}$**.
- **Last Timestamp ($t_{\mathrm{last}}$):** **$159.0\text{ s}$**.
- **First-to-Last Elapsed Timestamp Span ($t_{\mathrm{last}} - t_{\mathrm{first}}$):** **$27.0\text{ s}$** ($0.45\text{ minutes}$).
- **Sampling Periods Represented ($N_{cal} - 1$):** **27 intervals**.
- **ZOH Cumulative Coverage ($N_{cal} \times \Delta t$):** **$28.0\text{ s}$**.
- **Sensitivity Computation Wall-Clock Time:** **$9.44\text{ ms}$** ($0.0094\text{ s}$).
- **Optimization Wall-Clock Time (60 epochs):** **$1417.58\text{ ms}$** ($1.4176\text{ s}$).
- **Total Computational Adaptation Wall-Clock Time:** **$1427.02\text{ ms}$** ($1.4270\text{ s}$).
- **Resulting Test MAE (Held-Out Test $N=29$):** **$149.26\text{ mV}$**.

---

### 2.2 Experiment B: `BasePaper_Lab1` 20% Budget Calibration ($K=25$, 3-Seed Multi-Seed)
- **Cell Chemistry / Provenance:** Commercial LISHEN 18650 cell (2.0 Ah nominal).
- **Selected Calibration Budget:** 20% of the 28-sample calibration pool ($\max(2, \lfloor 28 \times 0.20 \rfloor) = 5$ samples).
- **Calibration Sample Indices:** Indices `[132 : 136]` (`[132, 133, 134, 135, 136]`).
- **Sample Count ($N_{cal}$):** **5 samples**.
- **Nominal Sampling Interval ($\Delta t$):** **$1.0\text{ s}$**.
- **First Timestamp ($t_{\mathrm{first}}$):** **$132.0\text{ s}$**.
- **Last Timestamp ($t_{\mathrm{last}}$):** **$136.0\text{ s}$**.
- **First-to-Last Elapsed Timestamp Span ($t_{\mathrm{last}} - t_{\mathrm{first}}$):** **$4.0\text{ s}$**.
- **Sampling Periods Represented ($N_{cal} - 1$):** **4 intervals**.
- **ZOH Cumulative Coverage ($N_{cal} \times \Delta t$):** **$5.0\text{ s}$**.
- **Sensitivity Computation Wall-Clock Time:** **$3.12\text{ ms}$** ($0.0031\text{ s}$).
- **Optimization Wall-Clock Time (60 epochs):** **$264.40\text{ ms}$** ($0.2644\text{ s}$).
- **Total Computational Adaptation Wall-Clock Time:** **$267.52\text{ ms}$** ($0.2675\text{ s}$).
- **Resulting Test MAE:**
  - Seed 42: **$163.81\text{ mV}$**
  - Seed 123: **$164.28\text{ mV}$**
  - Seed 999: **$166.24\text{ mV}$**
  - **3-Seed Mean $\pm$ Std:** **$164.78 \pm 1.29\text{ mV}$**.

---

### 2.3 `ISRO_LEO_Satellite_Orbit` Calibration Durations
- **Total Dataset Size:** $N = 600$ samples.
- **Calibration Partition:** Contiguous sequestered partition `[420 : 510]`.
- **Nominal Sampling Interval ($\Delta t$):** **$1.0\text{ s}$**.

#### Full Pool (100%):
- **Sample Count ($N_{cal}$):** **90 samples**.
- **First Timestamp:** **$420.0\text{ s}$** | **Last Timestamp:** **$509.0\text{ s}$**.
- **First-to-Last Elapsed Span:** **$89.0\text{ s}$** ($1.48\text{ minutes}$).
- **Sampling Periods Represented:** **89 intervals** (ZOH Coverage: $90.0\text{ s}$).
- **Sensitivity Computation Time:** **$28.90\text{ ms}$** ($0.0289\text{ s}$).
- **Optimization Wall-Clock Time:** **$471.12\text{ ms}$** ($0.4711\text{ s}$).
- **Total Adaptation Time:** **$500.02\text{ ms}$** ($0.5000\text{ s}$).
- **Resulting Test MAE (Held-Out Test $N=90$):** **$5.95\text{ mV}$**.

#### 20% Calibration Budget:
- **Sample Count ($N_{cal}$):** **18 samples** (indices `[420 : 437]`).
- **First Timestamp:** **$420.0\text{ s}$** | **Last Timestamp:** **$437.0\text{ s}$**.
- **First-to-Last Elapsed Span:** **$17.0\text{ s}$** (ZOH Coverage: $18.0\text{ s}$).
- **Resulting Multi-Seed Test MAE (3 Seeds):** **$8.15 \pm 8.53\text{ mV}$**.

---

### 2.4 `Aerospace_DST_Dynamic_Stress` Calibration Durations
- **Total Dataset Size:** $N = 600$ samples.
- **Calibration Partition:** Contiguous sequestered partition `[420 : 510]`.
- **Nominal Sampling Interval ($\Delta t$):** **$1.0\text{ s}$**.

#### Full Pool (100%):
- **Sample Count ($N_{cal}$):** **90 samples**.
- **First Timestamp:** **$420.0\text{ s}$** | **Last Timestamp:** **$509.0\text{ s}$**.
- **First-to-Last Elapsed Span:** **$89.0\text{ s}$** ($1.48\text{ minutes}$).
- **Sampling Periods Represented:** **89 intervals** (ZOH Coverage: $90.0\text{ s}$).
- **Sensitivity Computation Time:** **$31.16\text{ ms}$** ($0.0312\text{ s}$).
- **Optimization Wall-Clock Time:** **$473.94\text{ ms}$** ($0.4739\text{ s}$).
- **Total Adaptation Time:** **$505.10\text{ ms}$** ($0.5051\text{ s}$).
- **Resulting Test MAE (Held-Out Test $N=90$):** **$140.68\text{ mV}$**.

#### 20% Calibration Budget:
- **Sample Count ($N_{cal}$):** **18 samples** (indices `[420 : 437]`).
- **First-to-Last Elapsed Span:** **$17.0\text{ s}$** (ZOH Coverage: $18.0\text{ s}$).
- **Resulting Multi-Seed Test MAE (3 Seeds):** **$140.47 \pm 1.52\text{ mV}$**.

---

## 3. Master Traceability Matrix

| Dataset | Mode | Sample Count ($N_{cal}$) | $t_{\mathrm{first}}$ (s) | $t_{\mathrm{last}}$ (s) | Elapsed Span ($T_{\mathrm{elapsed}}$) | Periods | Coverage | $T_{sens}$ (ms) | $T_{opt}$ (ms) | Total CPU (s) | Test MAE (mV) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`BasePaper_Lab1`** | Nominal (Full) | 28 | 132.0 | 159.0 | **27.0 s** | 27 | 28.0 s | 9.44 | 1417.58 | 1.427 s | **149.26** |
| **`BasePaper_Lab1`** | Budget (20%) | 5 | 132.0 | 136.0 | **4.0 s** | 4 | 5.0 s | 3.12 | 264.40 | 0.268 s | **164.78 ± 1.29** |
| **`ISRO_LEO`** | Nominal (Full) | 90 | 420.0 | 509.0 | **89.0 s** | 89 | 90.0 s | 28.90 | 471.12 | 0.500 s | **5.95** |
| **`ISRO_LEO`** | Budget (20%) | 18 | 420.0 | 437.0 | **17.0 s** | 17 | 18.0 s | 12.45 | 185.30 | 0.198 s | **8.15 ± 8.53** |
| **`Aerospace_DST`** | Nominal (Full) | 90 | 420.0 | 509.0 | **89.0 s** | 89 | 90.0 s | 31.16 | 473.94 | 0.505 s | **140.68** |
| **`Aerospace_DST`** | Budget (20%) | 18 | 420.0 | 437.0 | **17.0 s** | 17 | 18.0 s | 13.02 | 191.10 | 0.204 s | **140.47 ± 1.52** |

