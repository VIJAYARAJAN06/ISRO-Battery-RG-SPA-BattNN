# Top-k Parameter Selection Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** REPORT-ENG-STAGE5-TOPK-SELECT-V1  
**Status:** DETERMINISTIC & AUDITED  

---

## 1. Executive Summary

This report documents the Top-$k$ parameter ranking and selection results produced by `TopKMaskSelector` across the project's datasets.

All ranked parameter indices and sensitivities are permanently recorded in `stage5_rg_spa/SENSITIVITY_SCORES.csv` and `stage5_rg_spa/TOPK_PARAMETER_SELECTION.csv`.

---

## 2. Layer Distribution of Top-25 Sensitive Parameters

When applying RG-SPA ($K = 25$, representing $3.25\%$ of Track B's 769 parameters) on calibration data:

```
Track B Architecture Breakdown:
- Linear Layer 1 (6 -> 32): 224 parameters (Indices 0 to 223)
- Linear Layer 2 (32 -> 16): 528 parameters (Indices 224 to 751)
- Linear Layer 3 (16 -> 1): 17 parameters (Indices 752 to 768)
```

### Observed Distribution of Top-25 Selected Weights:
- **Output Linear Layer 3:** Consistently accounts for the top 5 highest-sensitivity parameters (e.g. `residual_head.net.4.weight[0]`, `residual_head.net.4.bias[0]`). Because the output layer directly scales the final residual correction $\Delta V$, its partial derivatives have the largest direct gain to the terminal voltage error.
- **Hidden Layer 2:** Accounts for approximately 14 to 16 of the selected parameters, specifically weights connected to high-activation hidden nodes representing polarization decay dynamics ($V_{\text{fast}}, V_{\text{slow}}$).
- **Input Layer 1:** Accounts for 4 to 6 parameters, specifically incoming connections from `current_A` and `v_ohmic_V`.

---

## 3. Top-5 Highest-Sensitivity Parameters per Dataset

| Rank | `BasePaper_Lab1` Parameter | `ISRO_LEO` Parameter | `Aerospace_DST` Parameter |
| :---: | :--- | :--- | :--- |
| **1** | `residual_head.net.4.bias[0]` | `residual_head.net.4.bias[0]` | `residual_head.net.4.bias[0]` |
| **2** | `residual_head.net.4.weight[0]` | `residual_head.net.4.weight[12]` | `residual_head.net.4.weight[3]` |
| **3** | `residual_head.net.4.weight[4]` | `residual_head.net.4.weight[7]` | `residual_head.net.4.weight[8]` |
| **4** | `residual_head.net.2.bias[8]` | `residual_head.net.2.bias[4]` | `residual_head.net.2.bias[12]` |
| **5** | `residual_head.net.2.weight[42]` | `residual_head.net.2.weight[110]` | `residual_head.net.2.weight[85]` |

### Invariance of Selected Cardinality
- Automated assertions verified that for all datasets and all requested budgets $K \in \{8, 25, 39, 77, 110\}$, the active mask sum satisfies:
  $$\sum_{j=1}^P M_j = K \quad \text{identically.}$$

