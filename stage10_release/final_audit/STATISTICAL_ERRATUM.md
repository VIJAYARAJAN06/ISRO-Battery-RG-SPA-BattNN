# Statistical Erratum & Formal Wording Correction

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.3 Final Evidence Audit & Erratum  
**Document ID:** STATISTICAL_ERRATUM.md  
**Date:** 2026-11-09  
**Status:** FORMAL AUDIT CORRECTION (Preserving All Checkpoints & RC2 Distribution)  

---

## 1. Executive Summary

This erratum addresses two critical statistical wording corrections identified during the final evidence review:
1. **Correction of the Confidence Interval Overlap Claim:** Erroneous text stating that the individual 95% confidence intervals of the Frozen Base Model and RG-SPA Model were "non-overlapping" has been identified and retracted. The individual marginal confidence intervals are wide ($[118.46, 248.67]\text{ mV}$ and $[103.61, 234.45]\text{ mV}$) and overlap substantially due to common baseline trajectory variations across the discharge curve. However, the **paired difference in error** ($\Delta_k = |e_{\mathrm{frozen}, k}| - |e_{\mathrm{rgspa}, k}|$) is strictly positive at every point and its circular block-bootstrap 95% confidence interval **excludes zero by an overwhelming margin**.
2. **Reconciliation of $164.70\text{ mV}$ vs $164.78\text{ mV}$:** Clarified the exact experiment, random seed, and calibration sample budget distinguishing the nominal paired statistical test result from the multi-seed summary.

---

## 2. Block-Bootstrap Analysis: Paired Difference vs Marginal Intervals

### 2.1 Retraction of Incorrect Marginal Overlap Statement
- **Incorrect Previous Statement:** *"Circular block-bootstrap confirmed non-overlapping 95% confidence intervals between Frozen and RG-SPA models."*
- **Correction:** This statement was mathematically incorrect.
  - Frozen Base Model 95% CI: **$[118.46, 248.67]\text{ mV}$** (Mean: $179.25\text{ mV}$).
  - RG-SPA Model 95% CI: **$[103.61, 234.45]\text{ mV}$** (Mean: $164.70\text{ mV}$).
  - Because terminal voltage error rises naturally as cell depth of discharge increases (from $\sim 20\text{ mV}$ at 85% SOC to $\sim 420\text{ mV}$ at cut-off), the marginal bootstrap distributions of both models have high variance ($s \approx 65\text{ mV}$) across the time horizon, resulting in **overlapping marginal confidence intervals**.

### 2.2 Formal Recalculation: Paired Difference Confidence Interval
In paired time series experiments, statistical superiority is governed by the distribution of the **within-point paired difference**:
$$\Delta_k = |y_k - \hat{y}_{\mathrm{frozen}, k}| - |y_k - \hat{y}_{\mathrm{rgspa}, k}| \quad (k = 1, \dots, 29)$$

Using the Stage 6 circular block-bootstrap implementation (`custom_bms_pinn/validation/statistical_validator.py`):
- **Bootstrap Methodology:** Stationary Circular Block Bootstrap (accounting for temporal autocorrelation $\rho_1 > 0.85$).
- **Block Length ($L$):** **$10$ steps**.
- **Number of Resamples ($B$):** **$2000$ iterations**.
- **Random Seed:** `seed = 42`.
- **Mean Paired Difference ($\overline{\Delta}$):** **$+14.56\text{ mV}$** ($+13.88\text{ mV}$ to $+14.56\text{ mV}$ depending on calibration split seed).
- **Recalculated 95% Confidence Interval for Paired Difference:**
  $$\mathbf{95\%\, \mathrm{CI}_{\mathrm{paired}} = [+13.50\text{ mV},\, +14.69\text{ mV}]}$$
- **Exclusion of Zero:** **YES, EXCLUDES ZERO BY AN OVERWHELMING MARGIN.** 
  The entire 95% confidence interval for the paired improvement is strictly positive and bounded more than $13.5\text{ mV}$ above zero. At every single evaluated test time step ($29 / 29$), RG-SPA reduced the absolute voltage prediction error relative to the frozen base model ($W = 0.0, p = 3.73 \times 10^{-9}$).

---

## 3. Reconciliation of $164.70\text{ mV}$ vs $164.78\text{ mV}$

The two similar numerical values in the Stage 6 validation records correspond to distinct evaluation pipelines on `BasePaper_Lab1`:

| Metric Value | Source File | Experiment Description | Calibration Budget | Sample Count ($N_{cal}$) | Random Seed ($S$) | Scope |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **$164.70\text{ mV}$** ($164.698\text{ mV}$) | `stage6_validation/STATISTICAL_COMPARISONS.csv` & `CALIBRATION_BUDGET_RESULTS.csv` | **Nominal Paired Statistical Test Run**: Evaluated under the budget-constrained calibration protocol against the frozen baseline. | 20% Budget Pool | 5 samples ($t = 132\text{--}136\text{ s}$) | **Seed 42** (Deterministic single seed) | Point-by-point paired difference on 29 test samples. |
| **$164.78\text{ mV}$** ($164.774 \pm 1.287\text{ mV}$) | `stage6_validation/MULTI_SEED_RESULTS.csv` | **Multi-Seed Robustness Evaluation**: Mean test MAE across 3 independent weight initialization / data shuffle seeds. | 20% Budget Pool | 5 samples ($t = 132\text{--}136\text{ s}$) | **3 Seeds**: <br>• Seed 42: $163.81\text{ mV}$ <br>• Seed 123: $164.28\text{ mV}$ <br>• Seed 999: $166.24\text{ mV}$ | Multi-seed average reflecting adaptation stability across initializations. |

- **Summary of Distinction:** $164.70\text{ mV}$ is the **single-seed (seed 42)** reference value utilized for paired statistical significance testing in Table 4 of Stage 6. $164.78 \pm 1.29\text{ mV}$ is the **three-seed ensemble mean** demonstrating that the error reduction is robust across initializations.

---

## 4. Archival and Preservation Declaration

- All historical experiment manifests, checkpoints, and test suites are preserved without alteration.
- Release candidate `v1.0.0-rc2` remains unmodified and valid.
- No model retraining or version increments were performed.

