# Data Leakage & Split Verification Audit
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4.1 — Scientific Integrity, Benchmark Fairness & Stage 5 Entry Audit  
**Document ID:** AUDIT-ENG-STAGE4-1-LEAKAGE-VERIF-V1  
**Status:** AUDITED & VERIFIED LEAKAGE-FREE  

---

## 1. Split Definitions & Partition Boundaries

The data pipeline utilizes strict chronological head partitioning implemented in `custom_bms_pinn/data_engine/splitter.py`:

| Dataset Name | Total Length ($N$) | Training Partition (70%) | Validation Partition (15%) | Held-Out Test Partition (15%) |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | 189 | Indices $[0, 132)$ | Indices $[132, 160)$ | Indices $[160, 189)$ (29 samples) |
| **ISRO_LEO_Satellite_Orbit** | 600 | Indices $[0, 420)$ | Indices $[420, 510)$ | Indices $[510, 600)$ (90 samples) |
| **Aerospace_DST_Dynamic_Stress**| 600 | Indices $[0, 420)$ | Indices $[420, 510)$ | Indices $[510, 600)$ (90 samples) |

---

## 2. Leakage Protection Verification

1. **Zero Index Overlap:** Automated tests (`test_12_test_partition_isolation`) confirm that $\text{indices}(\text{Train}) \cap \text{indices}(\text{Test}) = \emptyset$.
2. **Scaler Hygiene:** Normalization statistics ($\mu_{\text{train}}, \sigma_{\text{train}}$) are fitted strictly on the training partition. Held-out validation and test sets are transformed without re-estimating parameters (`test_11_scaler_training_partition_only`).
3. **Quarantined Evaluation:** Early stopping, learning rate plateau scheduling, and best checkpoint selection are keyed strictly to the validation loss. The held-out test partition is evaluated exactly once after training concludes.
4. **Causality of Features:** All 6 input features are computed using data strictly at or prior to time $t_k$. No future observations or target voltage measurements are fed into the network.

---

## 3. Generalization Scope Limitation

> [!WARNING]
> **Scientific Scope of Stage 4 Claims:**  
> The evaluations conducted in Stage 4 and Stage 4.1 demonstrate **temporal extrapolation within the same cell trajectory**.  
> They do **not** constitute evidence of **cross-cell generalization** (e.g. evaluating on an independent physical cell of differing capacity or age).  
> Genuine cross-cell adaptation is the explicit research objective of **Stage 5 (RG-SPA)**.

