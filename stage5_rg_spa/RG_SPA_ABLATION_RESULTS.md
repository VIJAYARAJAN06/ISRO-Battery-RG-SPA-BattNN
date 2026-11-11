# RG-SPA Component Ablation Analysis
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** REPORT-ENG-STAGE5-ABLATION-V1  
**Status:** COMPLETE & AUDITED  

---

## 1. Executive Summary

This report analyzes the specific contributions of:
1. First-order residual sensitivity selection vs. Random parameter selection.
2. Anchor regularization ($\lambda_a = 1.0$) vs. Unanchored sparse tuning ($\lambda_a = 0.0$).

---

## 2. Sensitivity Selection vs Random Selection ($K = 25$)

On held-out test partitions across all three datasets:

| Dataset | Random-K Selection ($K=25$, 3 seeds) | RG-SPA Sensitivity Selection ($K=25$) | Error Reduction |
| :--- | :---: | :---: | :---: |
| **BasePaper_Lab1** | $169.85 \pm 1.95\text{ mV}$ | **$149.26\text{ mV}$** | **$20.59\text{ mV}$ lower error** |
| **ISRO_LEO_Satellite_Orbit** | $6.49 \pm 0.17\text{ mV}$ | **$5.95\text{ mV}$** | **$0.54\text{ mV}$ lower error** |
| **Aerospace_DST_Dynamic_Stress** | $143.23 \pm 1.07\text{ mV}$ | **$140.68\text{ mV}$** | **$2.55\text{ mV}$ lower error** |

### Finding:
Across all domains, deterministic first-order sensitivity selection consistently outperforms random weight selection, confirming that gradient sensitivity accurately isolates the specific weights responsible for local overpotential error.

---

## 3. Anchor Regularization Impact ($K = 25$)

| Evaluation Metric | Top-K Without Anchor ($\lambda_a = 0.0$) | RG-SPA With Anchor ($\lambda_a = 1.0$) | Engineering Implication |
| :--- | :---: | :---: | :--- |
| **BasePaper Parameter Movement** | $0.2677$ | **$0.2232$** | **16.6% less weight drift** |
| **ISRO_LEO Parameter Movement** | $0.0263$ | **$0.0132$** | **49.8% less weight drift** |
| **Aerospace_DST Parameter Movement**| $0.0869$ | **$0.0771$** | **11.3% less weight drift** |
| **Test Accuracy Impact** | Marginal ($< 1.5\text{ mV}$) | Competitive | Preserves inductive source bias |

### Finding:
Anchor regularization acts as a stiff spring against the pre-trained weights, cutting parameter drift by up to **50%** while achieving virtually identical (or superior) test accuracy.

