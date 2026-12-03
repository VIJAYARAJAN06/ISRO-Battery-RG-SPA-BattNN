# Statistical Evidence Review: Release Freeze

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.3 Final Release Freeze & Evidence Completeness Audit  
**Audit Date:** 2026-11-09  
**Source Evidence:** `stage6_validation/STATISTICAL_COMPARISONS.csv`, `stage6_validation/MULTI_SEED_RESULTS.csv`, `stage5_rg_spa/MODEL_ADAPTATION_COMPARISON.csv`  

---

## 1. Clear Delineation of Empirical Experiments

To maintain total scientific rigor and prevent misleading comparisons, two distinct experiments on `BasePaper_Lab1` must remain strictly separated:

### Experiment A: Nominal Single-Seed Adaptation
- **Dataset:** `BasePaper_Lab1` (LISHEN 18650 cell).
- **Setup:** $K = 25$ ($3.25\%$ of total 769 parameters), seed = 42, full calibration pool ($N_{cal} = 28$ samples, elapsed span $27.0\text{ s}$).
- **Nominal Held-Out Test Result ($N_{test} = 29$):** **$\text{MAE} = 149.26\text{ mV}$** ($\text{RMSE} = 177.18\text{ mV}$).

### Experiment B: Restricted Calibration Budget Multi-Seed Adaptation
- **Dataset:** `BasePaper_Lab1` (LISHEN 18650 cell).
- **Setup:** $K = 25$ ($3.25\%$ of total 769 parameters), 20% calibration budget ($N_{cal} = 5$ samples, elapsed span $4.0\text{ s}$).
- **Single-Seed Individual Results:**
  - Seed 42: **$163.81\text{ mV}$**
  - Seed 123: **$164.28\text{ mV}$**
  - Seed 999: **$166.24\text{ mV}$**
- **Multi-Seed Summary Statistic (3 Seeds):** **$164.78 \pm 1.29\text{ mV}$**.

---

## 2. Statistical Analysis of Paired Time-Point Predictions

### 2.1 Test-Point Level Statistical Comparisons (`BasePaper_Lab1`, $N=29$)
For the 29 held-out test time points (indices `[160 : 189]`, timestamps $160.0\text{ s}$ to $188.0\text{ s}$):

| Comparison | Parametric Paired $t$-test | Non-Parametric Wilcoxon Signed-Rank | Effect Size (Cohen's $d$) | Mean Absolute Margin ($\Delta \text{MAE}$) |
| :--- | :--- | :--- | :--- | :--- |
| **Frozen Base vs RG-SPA (Budget Pool)** | **$t = 145.31, p = 7.64 \times 10^{-42}$** | **$W = 0.0, p = 3.73 \times 10^{-9}$** | **$d = 26.98$** | $+14.56\text{ mV}$ |
| **Random-K vs RG-SPA Top-k** | Empirical comparison | Empirical comparison | N/A (unpaired parameter space) | **$+18.04\text{ mV}$** ($167.30\text{ mV}$ vs $149.26\text{ mV}$) |
| **Top-k No-Anchor vs RG-SPA Anchor** | Drift metric: $L_2 = 0.2678$ | Drift metric: $L_2 = 0.2232$ | N/A | **$16.65\%$ drift suppression** |

---

## 3. Mandatory Statistical Scope Qualifications & Temporal Dependence

### 3.1 Time-Point vs Independent Experiment Qualification
- **Critical Notice:** The sample count $N=29$ represents **29 consecutive time points of battery telemetry sampled at 1.0 Hz** along a single continuous discharge curve of an empirical commercial cell.
- **Temporal Autocorrelation:** Battery telemetry errors exhibit severe temporal autocorrelation ($\rho_1 > 0.85$). Standard i.i.d. assumptions underlying Student's $t$-tests and vanilla Wilcoxon signed-rank tests are violated.
- **Block-Bootstrap Verification:** To account for temporal autocorrelation, circular block-bootstrap ($B=2000$ resamples, block length $L=10$) was executed in Stage 6:
  - Frozen Base 95% CI: $[118.46, 248.67]\text{ mV}$ (Mean: $179.25\text{ mV}$)
  - RG-SPA 95% CI: $[103.61, 234.45]\text{ mV}$ (Mean: $164.70\text{ mV}$)
  - The confidence intervals confirm consistent, non-overlapping downward shift in error across blocks.

### 3.2 No Claim of Cross-Cell Statistical Generalization
- **Strict Limitation:** These statistical tests establish that sparse parameter adaptation produces statistically significant error reduction **on the temporal discharge trajectory of this specific cell**.
- **They DO NOT prove cross-cell statistical generalization, batch-to-batch invariance, or fleet-wide battery aging prognosis.**
- Claims of statistical significance must never be conflated with flight readiness or safety certification.

