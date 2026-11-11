# Adaptation Data Protocol & Partitioning
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** PROTO-ENG-STAGE5-ADAPT-DATA-V1  
**Status:** SPECIFIED & AUDITED  

---

## 1. Partition Hygiene & Boundary Allocations

To guarantee strict scientific reproducibility and zero data leakage, Stage 5 enforces chronological head partitioning:

| Dataset Name | Total Samples ($N$) | Source Pre-Training Partition ($70\%$) | **Sequestered Calibration Partition ($D_{\text{cal}}$, $15\%$)** | **Held-Out Test Partition ($D_{\text{test}}$, $15\%$)** |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | 189 | Samples $[0, 132)$ | **Samples $[132, 160)$ ($28$ samples)** | **Samples $[160, 189)$ ($29$ samples)** |
| **ISRO_LEO_Satellite_Orbit** | 600 | Samples $[0, 420)$ | **Samples $[420, 510)$ ($90$ samples)** | **Samples $[510, 600)$ ($90$ samples)** |
| **Aerospace_DST_Dynamic_Stress**| 600 | Samples $[0, 420)$ | **Samples $[420, 510)$ ($90$ samples)** | **Samples $[510, 600)$ ($90$ samples)** |

---

## 2. Operational Rules for Calibration Access

1. **Quarantined Sensitivity Estimation:**
   - Parameter sensitivity scores $s_j = \frac{1}{N_c} \sum |\nabla \ell_i|$ and Top-$k$ masks are computed **strictly from the sequestered calibration partition $D_{\text{cal}}$**.
   - Zero test data is accessible during sensitivity calculation or parameter adaptation.
2. **Standardization Scaler Frozen:**
   - Feature normalizers (`FeatureScaler`) are not re-fitted on calibration data. The frozen scaler parameters ($\mu_{\text{train}}, \sigma_{\text{train}}$) loaded from the Stage 4 pre-trained checkpoint are applied directly.
3. **Budget Partitioning ($1\%, 5\%, 10\%, 20\%$):**
   - When evaluating restricted calibration budgets, subsets are drawn strictly from the beginning of the calibration partition: $D_{\text{cal}}[0 : N_{\text{budget}}]$.
   - Temporal ordering is strictly preserved.

