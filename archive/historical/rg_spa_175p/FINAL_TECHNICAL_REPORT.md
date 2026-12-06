# RG-SPA-BattNN (175-Parameter Exact Architecture) — Final Technical Report

**Date:** 2026-12-04  
**Workspace:** `rg_spa_175p/`  
**Single Source-of-Truth RG-SPA Config:** `k = 35` (`20.0%` of `175` parameters), `lambda = 0.0` ([stage4_selected_config.json](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/stage4_selected_config.json))  
**Architecture:** Exact 175-parameter BattNN (`MLP_SOC` 13p + `MLP_f` 105p + `MLP_g` 57p), forward-Euler $\Delta t = 1.0\text{ s}$, `[2.80, 4.20] V` voltage bounds.

---

## 1. Data Provenance & Split Disjointness
All splits are enforced disjoint at the code level via [SPLIT_MANIFEST.csv](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/SPLIT_MANIFEST.csv):
- **Source Train (`NASA11 Dis_RW3`, `EMPIRICAL_MEASURED`):** 30 cycles
- **Source Test (`NASA11 Dis_RW3`, `EMPIRICAL_MEASURED`):** 70 cycles
- **Target Calibration (`LabData B1–B3 c1–5`, `EMPIRICAL_MEASURED`):** 15 cycles (split internally into `cal_train = 10` cycles / `cal_val = 5` cycles for `(k, lambda)` selection)
- **Target Test (`LabData B1–B5 c6–20`, `EMPIRICAL_MEASURED`):** 75 cycles
- **Held-Out Same-Domain Cells (`NASA11 Dis_RW4–RW6`, `EMPIRICAL_MEASURED`):** 300 cycles (100 cycles/cell; same-domain generalization check, not cross-domain)
- **`LabData B6` Exclusion:** `B6` contains only 5 cycles (`cycles 1–5`) and has no `cycles 6–20`, so it is explicitly excluded from `target_test` to avoid mixing cycle-range regimes.
- **Third Independent Empirical Dataset (Formal Limitation):** Cross-domain generalization to a non-NASA/non-LISHEN chemistry has not been empirically tested; validated only on `NASA11` $\rightarrow$ `LabData` and same-domain held-out cells (`LabData B6`, `NASA11 RW4–RW6`). Use [predict_new_dataset.py](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/predict_new_dataset.py) when an external dataset CSV is available.

---

## 2. Stage-by-Stage Results

### Stage 1: Baseline Reproduction (`stage1_baseline.py`)
- Parameter count verified: **175** (`MLP_SOC` = 13, `MLP_f` = 105, `MLP_g` = 57).
- `NASA11 RW3` source-test: **MAE = 57.19 mV**, **RMSE = 77.06 mV**, **Max = 250.49 mV**.
- Checkpoint: [theta_s_star_175p.pt](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/theta_s_star_175p.pt).

### Stage 2: Domain-Shift Quantification (`stage2_domain_shift.py`)
- Zero-shot `theta_s*` on `LabData`:
  - `target_cal`: **336.05 mV**
  - `target_test`: **344.58 mV**
  - Domain gap: **+287.40 mV** (**H1 supported**, $p = 6.62 \times 10^{-30}$).

### Stage 3: Sensitivity & Mask Construction (`stage3_sensitivity.py`)
- Per-sequence gradient sensitivity ranking ([stage3_sensitivity_ranking.csv](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/stage3_sensitivity_ranking.csv)): `MLP_g` dominates (`k=18`: 18/18 `MLP_g`; `k=25`: 25/25 `MLP_g`; `k=35`: 25 `MLP_g`, 9 `MLP_SOC`, 1 `MLP_f`).

### Stage 4: Sparse Adaptation (`stage4_sparse_adapt.py`)
- Mandatory unit tests passed (`bitwise frozen = 0.0`, `drift(lam=0) = 0.0991 > drift(lam=10) = 0.0270`).
- Model selection via `cal_train` (10 cycles) $\rightarrow$ `cal_val` (5 cycles): selected **`k = 35`**, **`lambda = 0.0`** (`cal_val_MAE = 218.58 mV`, `full_cal_MAE = 192.29 mV`, `l2_drift = 0.4298`), saved to [theta_t_star_175p.pt](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/theta_t_star_175p.pt).

### Stage 5: Independent Single-Pass Evaluation (`stage5_independent_eval.py`)
- `target_test (LabData B1-B5 c6-20)`: Zero-shot **344.58 mV** $\rightarrow$ RG-SPA (`k=35, lam=0.0`) **200.74 mV** (`0` violations).
- `held_out_same_domain (NASA11 RW4-RW6)`: Zero-shot **80.88 mV** $\rightarrow$ RG-SPA (`k=35, lam=0.0`) **165.39 mV** (`0` violations).

---

## 3. Benchmarking Gate (5 Seeds, `target_test`, $n = 25$ `(cell, seed)` units)

| Model | MAE Mean (mV) | MAE Std (mV) | RMSE Mean (mV) | Violations Total |
|---|---:|---:|---:|---:|
| **Fitted Physics (9p)** | 12.620760 | 1.591497 | 17.396551 | 0 |
| **Plain LSTM** | 193.898410 | 17.534049 | 345.285162 | 375 |
| **B1 Full FT (175p)** | 227.622212 | 11.498431 | 249.975662 | 0 |
| **B5 RG-SPA (35p, lam=0.0)** | 227.631176 | 11.498041 | 249.979899 | 0 |
| **B4 Sens-only (35p)** | 227.631176 | 11.498041 | 249.979899 | 0 |
| **B3 Random-K (35p)** | 311.939221 | 19.316278 | 338.994302 | 79 |
| **B2 Last-layer (9p)** | 344.577601 | 15.770837 | 373.203287 | 110 |
| **B0 Zero-shot** | 344.582876 | 15.770581 | 373.204577 | 110 |

### Hypothesis Verdicts
- **H1 (Domain Gap):** **Supported** (`+287.40 mV`, $p = 6.62 \times 10^{-30}$).
- **H2 (Sparse Recovery $\le 20\%$ $\approx$ Full FT):** **Supported** (`B5` = `227.63 mV` vs `B1` = `227.62 mV`, diff `-0.009 mV`).
- **H3 (Guided > Random):** **Supported** (`B5` beats `B3 Random-K (35p)` by **`+84.31 mV`**, 95% CI `[+81.36, +86.48] mV`, $p_{\text{Holm}} = 2.98 \times 10^{-7}$).
- **H4 ($L_2$ Anchor Benefit on small cal):** **Not supported** (`cal_val` selected $\lambda = 0.0$, so `B5` and `B4` are identical).
- **B2 Last-Layer Diagnostic ([test_b2_last_layer.py](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/test_b2_last_layer.py)):** `5/9` parameters in `f.4` received non-zero gradients at epoch 0 (4 ReLU units in `f.2` inactive), and weights changed (`delta_max = 0.053369`, `delta_l2 = 0.119264`), yet `B2` (`344.58 mV`) remained $\approx$ `B0` (`344.58 mV`). Thus, 9 output-layer scalars in `MLP_f` are **insufficient capacity** and target the wrong subnetwork (`V_b` rather than `MLP_g` / `1/R_sp`).

---

## 4. Deployment & Generic Entrypoints
- **TorchScript Artifact:** [rg_spa_175p_deploy.ts](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/rg_spa_175p_deploy.ts) (`0.0 V` parity error, `0` violations).
- **Python Generic Entrypoint:** [predict_new_dataset.py](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/rg_spa_175p/predict_new_dataset.py) (tested on `LabData B4 c6`: `MAE = 149.82 mV`, `RMSE = 192.73 mV`, `0` violations).
- **MATLAB Equivalent:** [predict_new_dataset.m](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/matlab_simulink/track_a_battnn/predict_new_dataset.m).

---

## 5. CHANGELOG
1. **Restored `matlab_simulink/track_a_battnn/`** from commit `cc2cb18`; confirmed `track_b_2rc_validation/` is absent.
2. **Fixed `stage4_sparse_adapt.py` model selection:** Split `target_cal` (15 cycles) into `cal_train` (10 cycles) and `cal_val` (5 cycles), selected `(k=35, lambda=0.0)` by `cal_val_MAE`, and saved `stage4_selected_config.json` + `theta_t_star_175p.pt`.
3. **Unified `benchmark_b0_b5.py` config:** Removed hardcoded `k=25, lam=1.0`; `benchmark_b0_b5.py` now reads `k` and `lambda` from `stage4_selected_config.json`.
4. **Re-ran 5-seed benchmark:** Updated `benchmark_summary.csv` and `benchmark_statistics.csv` with `k=35, lambda=0.0` and reported H1–H4 honestly.
5. **Debugged `B2 Last-layer`:** Added `test_b2_last_layer.py` confirming `5/9` non-zero gradients and `delta_max = 0.053369`, proving insufficient capacity rather than an indexing bug.
6. **Relabeled `NASA11 RW4–RW6`:** Renamed from `new_unseen` to `held_out_same_domain (NASA11 RW4-RW6)` in `stage5_independent_eval.py` and `deploy_export.py`; noted third empirical dataset as pending.
7. **Documented `LabData B6` exclusion:** Excluded `B6` (only 5 cycles, `1–5`) from `target_test` (`cycles 6–20`).
8. **Added generic prediction entrypoints:** Created `rg_spa_175p/predict_new_dataset.py` (tested end-to-end) and `matlab_simulink/track_a_battnn/predict_new_dataset.m`.
9. **Regenerated `FINAL_TECHNICAL_REPORT.md`** with the single consistent config and this `CHANGELOG`.
