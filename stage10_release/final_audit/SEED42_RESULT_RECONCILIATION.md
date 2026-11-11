# Lineage Reconciliation: BasePaper_Lab1 Seed 42 Results

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.3 Final Lineage Audit  
**Document ID:** SEED42_RESULT_RECONCILIATION.md  
**Date:** 2026-11-09  
**Status:** FORENSIC AUDIT COMPLETE (Classified as Two Separate Experiments)  

---

## 1. Executive Summary

A forensic inspection of the codebase (`custom_bms_pinn/validation/master_runner.py`), experiment manifests, and source CSV files (`stage6_validation/STATISTICAL_COMPARISONS.csv` and `stage6_validation/MULTI_SEED_RESULTS.csv`) was performed to determine why `BasePaper_Lab1` evaluated under Seed 42 and the 20% calibration budget (5 samples) yields two distinct values:
- **$164.698\text{ mV}$** in `STATISTICAL_COMPARISONS.csv`
- **$163.81\text{ mV}$** in `MULTI_SEED_RESULTS.csv`

**Conclusive Finding:**  
These two results originate from **two distinct experiments** with different source baseline checkpoints:
1. **$164.698\text{ mV}$** originates from adapting the **canonical Stage 4 pretrained checkpoint** (`stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt`, baseline test MAE = **$179.25\text{ mV}$**).
2. **$163.81\text{ mV}$** originates from adapting a **Stage 6 independently retrained base model** (`HybridBattNN_Retrained`, trained from scratch under seed 42 in `TRAINING_RUNS.csv`, baseline test MAE = **$175.75\text{ mV}$**).

Both experiments are scientifically valid, but they evaluate adaptation starting from different initial weight manifolds. Neither historical result is altered.

---

## 2. Side-by-Side Lineage Comparison

| Dimension | Experiment 1: Reference Adaptation (`STATISTICAL_COMPARISONS.csv`) | Experiment 2: Multi-Seed Retrained Adaptation (`MULTI_SEED_RESULTS.csv`) |
| :--- | :--- | :--- |
| **Experiment ID / Purpose** | `BasePaper_Lab1_Ref_RGSPA_k25` <br>*(Nominal paired statistical test against frozen base)* | `BasePaper_Lab1_MultiSeed_s42` <br>*(Multi-seed training & adaptation stability evaluation)* |
| **Base Model Provenance** | **Stage 4 Canonical Checkpoint** (`Frozen_Hybrid_BattNN_Stage4`) | **Stage 6 In-Situ Retrained Model** (`HybridBattNN_Retrained_s42`) |
| **Source Checkpoint Path** | `stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt` | Dynamically trained in memory (saved best state of 150 epochs) |
| **Source Checkpoint SHA-256** | `eefdadc4a31a87968a36f218a376c18382e39f4ff4bee39098c74ec7e113173c` | Ephemeral state dict generated during Stage 6 Seed 42 loop |
| **Pre-Adaptation Baseline MAE** | **$179.25\text{ mV}$** ($179.253537\text{ mV}$) | **$175.75\text{ mV}$** ($175.751390\text{ mV}$) |
| **Pre-Adaptation Baseline RMSE** | $202.60\text{ mV}$ | $199.48\text{ mV}$ |
| **Pre-Training Epochs / Seed** | Pretrained in Stage 4 (Epoch 145, Adam lr=1e-3) | Trained in Stage 6 (150 epochs, seed 42, `DataLoader(shuffle=True)`) |
| **Calibration Budget** | 20% of pool ($N_{cal} = 5$ samples) | 20% of pool ($N_{cal} = 5$ samples) |
| **Calibration Sample IDs** | Indices `[132, 133, 134, 135, 136]` | Indices `[132, 133, 134, 135, 136]` |
| **Calibration Timestamps** | $t = 132.0\text{ s}$ to $136.0\text{ s}$ ($4.0\text{ s}$ elapsed) | $t = 132.0\text{ s}$ to $136.0\text{ s}$ ($4.0\text{ s}$ elapsed) |
| **Active Parameters ($K$)** | $K = 25$ ($3.25\%$ of 769 parameters) | $K = 25$ ($3.25\%$ of 769 parameters) |
| **Anchor Regularization ($\lambda_a$)** | $\lambda_a = 1.0$ (Normalized) | $\lambda_a = 1.0$ (Normalized) |
| **Adaptation Optimizer** | Adam ($\text{lr} = 0.001, \beta_1 = 0.9, \beta_2 = 0.999$) | Adam ($\text{lr} = 0.001, \beta_1 = 0.9, \beta_2 = 0.999$) |
| **Adaptation Epochs / Early Stop** | 60 epochs (No early stopping) | 60 epochs (No early stopping) |
| **Evaluation Partition** | Test indices `[160 : 189]` ($N_{test} = 29$ samples) | Test indices `[160 : 189]` ($N_{test} = 29$ samples) |
| **Post-Adaptation Test MAE** | **$164.70\text{ mV}$** ($164.697877\text{ mV}$) | **$163.81\text{ mV}$** ($163.809184\text{ mV}$) |
| **Absolute Voltage Improvement** | **$+14.56\text{ mV}$** ($179.25\text{ mV} \rightarrow 164.70\text{ mV}$) | **$+11.94\text{ mV}$** ($175.75\text{ mV} \rightarrow 163.81\text{ mV}$) |

---

## 3. Detailed Root-Cause Analysis

In `custom_bms_pinn/validation/master_runner.py`:
1. **The Multi-Seed Loop (Lines 220–325):**  
   For each seed $s \in \{42, 123, 999\}$, the runner explicitly initializes a new instance of `ProposedHybridBattNN` and trains it from scratch for 150 epochs on `X_train` (`DataLoader(shuffle=True)`). For Seed 42, this fresh training produced a base model with a test MAE of **$175.75\text{ mV}$**. Subsequent RG-SPA adaptation ($K=25, \lambda_a=1.0$) on the 5-sample budget adapted this specific retrained model to **$163.81\text{ mV}$**.
2. **The Reference In-Depth Validation Block (Lines 333–370):**  
   To conduct paired hypothesis testing against the canonical frozen checkpoint released in Stage 4, the runner explicitly loaded `stage4_data["model_state_dict"]` (the frozen base checkpoint whose test MAE is **$179.25\text{ mV}$**). Adapting this canonical checkpoint on the identical 5-sample budget yielded **$164.70\text{ mV}$**.

Because the base models had slightly different initial starting weights ($179.25\text{ mV}$ vs $175.75\text{ mV}$ baseline MAE), their adapted states reached $164.70\text{ mV}$ and $163.81\text{ mV}$, respectively.

---

## 4. Archival and Classification Conclusion

- Both results are mathematically valid and reflect deterministic execution under their respective protocols.
- **Classification:**
  - **`STATISTICAL_COMPARISONS.csv` ($164.70\text{ mV}$):** Canonical Checkpoint Adaptation Benchmark.
  - **`MULTI_SEED_RESULTS.csv` ($163.81\text{ mV}$):** In-Situ Retrained Adaptation Seed 42 Instance (part of the 3-seed ensemble $164.78 \pm 1.29\text{ mV}$).
- Release candidate `v1.0.0-rc2` remains unmodified and intact.

