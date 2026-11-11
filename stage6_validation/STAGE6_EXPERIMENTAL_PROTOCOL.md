# STAGE 6: EXPERIMENTAL BENCHMARKING & STATISTICAL PROTOCOL
**Unified 2-RC RG-SPA-BattNN Architecture**  
**Document ID:** `STAGE6_EXPERIMENTAL_PROTOCOL.md`  
**Classification:** Scientific Benchmark & Validation Standard  

---

## 1. Executive Protocol Summary

Stage 6 establishes the empirical, statistical, and numerical verification standard for the **Unified 2-RC RG-SPA-BattNN** battery modeling system. The objective of this protocol is to transition research-grade algorithmic prototypes into an auditable, statistically defensible benchmarking suite without fabricating data, manipulating baselines, or claiming unverified flight qualifications.

### Primary Directives
1. **Mathematical Baseline Reconciliation**: Reconcile exact reported numbers between Stage 4.1 final training summaries and Stage 5 frozen checkpoint evaluations.
2. **Efficiency Recalculation**: Mathematically audit relative adaptation efficiency $E_{\text{relative}}$ across all datasets and parameter subsets.
3. **Temporal Verification**: Quantify exact calibration durations using physical sampling rates ($\Delta t = 1.0\text{ s}$) rather than uncalibrated sample counts.
4. **Data Leakage Immunity**: Enforce chronological non-overlapping data partitioning ($70\%$ train, $15\%$ calibration pool, $15\%$ sequestered test).
5. **Multi-Seed Statistical Significance**: Validate performance across $\ge 3$ random initialization seeds ($42, 123, 999$) with block bootstrap confidence intervals and paired parametric/non-parametric tests.
6. **Cross-Cell Boundary Assessment**: Formally audit multi-cell generalization claims based exclusively on repository-resident data.

---

## 2. Experimental Data Partitioning Schema

All benchmark datasets follow strict chronological boundaries to eliminate future-sample leakage:

```
[================= Train Partition (70%) =================] [== Calibration Pool (15%) ==] [== Sequestered Test (15%) ==]
0%                                                       70%                            85%                          100%
```

- **Training Partition ($[0\%, 70\%]$)**: Used exclusively for Stage 4 pretraining of the base Hybrid BattNN and data-driven baseline models.
- **Calibration Pool Partition ($[70\%, 85\%]$)**: Sequestered post-training validation segment. The RG-SPA adaptation budget evaluates subsets (e.g. $1\%, 5\%, 10\%, 20\%, 50\%, 100\%$) strictly extracted chronologically from the start of this pool.
- **Sequestered Test Partition ($[85\%, 100\%]$)**: Strictly isolated held-out test data used exclusively for model evaluation. No gradient computation, parameter adaptation, or scaler fitting accesses this segment.

---

## 3. Statistical Testing Methodology

### 3.1 Block Bootstrap for Autocorrelated Time Series
Battery voltage telemetry exhibits significant temporal autocorrelation. Standard independent and identically distributed (i.i.d.) bootstrapping underestimates metric variance. Stage 6 implements a **Circular Block Bootstrap** with:
- Block length $L = 10$ timesteps ($10\text{ s}$).
- Resampling iterations $B = 2000$.
- Two-sided significance level $\alpha = 0.05$ ($95\%$ empirical confidence intervals).

### 3.2 Paired Hypothesis Testing
For each test sequence, the absolute point-wise errors $|y_i - \hat{y}_i|$ are compared between the frozen base model and adapted configurations:
- **Parametric**: Student's paired $t$-test (evaluates mean difference $\mu_d$).
- **Non-Parametric**: Wilcoxon signed-rank test with Pratt zero-handling (evaluates median difference without normality assumption).
- **Effect Size**: Cohen's $d$ for paired observations:
  $$d = \frac{\bar{x}_d}{s_d}$$

---

## 4. Operational Regime Segmentation

Battery dynamics vary across operational states. Model errors are categorized by regime:
- **Discharge**: Current $I > 0.05\text{ A}$.
- **Charge**: Current $I < -0.05\text{ A}$.
- **Rest / OCV Relaxation**: $|I| \le 0.05\text{ A}$.
- **Dynamic Pulse Transitions**: $|\frac{\Delta I}{\Delta t}| \ge 0.50\text{ A/s}$.

---

## 5. Artifact & Deliverable Registry

The validation suite outputs 11 standardized CSV manifests in `stage6_validation/`:
1. `BASELINE_RECONCILIATION.csv`
2. `TRAINING_RUNS.csv`
3. `BASELINE_METRICS.csv`
4. `ADAPTATION_METRICS.csv`
5. `MULTI_SEED_RESULTS.csv`
6. `STATISTICAL_COMPARISONS.csv`
7. `CALIBRATION_BUDGET_RESULTS.csv`
8. `K_SENSITIVITY_RESULTS.csv`
9. `ANCHOR_ABLATION_RESULTS.csv`
10. `ROBUSTNESS_RESULTS.csv`
11. `PHYSICAL_DIAGNOSTICS.csv`
12. `EFFICIENCY_BENCHMARKS.csv`

