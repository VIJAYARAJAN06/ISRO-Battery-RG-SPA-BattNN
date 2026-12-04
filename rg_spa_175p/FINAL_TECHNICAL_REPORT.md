# RG-SPA-BattNN (175-Parameter Exact Architecture) — Final Technical Report

**Date:** 2026-12-04  
**Workspace:** `rg_spa_175p/`  
**Architecture:** Exact 175-parameter BattNN (`MLP_SOC` 13p + `MLP_f` 105p + `MLP_g` 57p), forward-Euler $\Delta t = 1.0\text{ s}$, `[2.80, 4.20] V` voltage bounds.

---

## 1. Data Provenance & Split Disjointness
All splits are enforced disjoint at the code level via `rg_spa_175p/SPLIT_MANIFEST.csv`:
- **Source Train (`NASA11 Dis_RW3`, `EMPIRICAL_MEASURED`):** 30 cycles
- **Source Test (`NASA11 Dis_RW3`, `EMPIRICAL_MEASURED`):** 70 cycles
- **Target Calibration (`LabData B1–B5 c1–3`, `EMPIRICAL_MEASURED`):** 15 cycles
- **Target Test (`LabData B1–B5 c6–20`, `EMPIRICAL_MEASURED`):** 75 cycles
- **New Unseen (`NASA11 Dis_RW4–RW6`, `EMPIRICAL_MEASURED`):** 300 cycles (100 cycles/cell)

---

## 2. Stage-by-Stage Results

### Stage 1: Baseline Reproduction (`stage1_baseline.py`)
- Parameter count verified: **175** (`MLP_SOC` = 13, `MLP_f` = 105, `MLP_g` = 57).
- `NASA11 RW3` source-test: **MAE = 57.19 mV**, **RMSE = 77.06 mV**, **Max = 250.49 mV**.
- Checkpoint: `rg_spa_175p/theta_s_star_175p.pt`.

### Stage 2: Domain-Shift Quantification (`stage2_domain_shift.py`)
- Zero-shot `theta_s*` on `LabData`:
  - `target_cal`: **336.05 mV**
  - `target_test`: **344.58 mV**
  - Domain gap: **+287.40 mV** (**H1 supported**, $p = 6.62 \times 10^{-30}$).

### Stage 3: Sensitivity & Mask Construction (`stage3_sensitivity.py`)
- Per-sequence gradient sensitivity ranking (`stage3_sensitivity_ranking.csv`): `MLP_g` dominates (`k=18`: 18/18 `MLP_g`; `k=25`: 25/25 `MLP_g`; `k=35`: 25 `MLP_g`, 9 `MLP_SOC`, 1 `MLP_f`).

### Stage 4: Sparse Adaptation (`stage4_sparse_adapt.py`)
- Mandatory unit tests passed:
  - `bitwise frozen = 0.0`
  - `drift(lam=0) = 0.0991 > drift(lam=10) = 0.0279`
- Best calibration configuration: `k = 35`, `lam = 0.0`, `cal_MAE = 192.29 mV` (`rg_spa_175p/theta_t_star_175p.pt`).

### Stage 5: Independent Single-Pass Evaluation (`stage5_independent_eval.py`)
- `target_test (LabData B1-B5 c6-20)`: Zero-shot **344.58 mV** $\rightarrow$ RG-SPA (`k=35`) **200.74 mV** (`0` violations).
- `new_unseen (NASA11 RW4-RW6)`: Zero-shot **80.88 mV** $\rightarrow$ RG-SPA (`k=35`) **165.39 mV** (`0` violations).

---

## 3. Benchmarking Gate (5 Seeds, `target_test`, $n = 25$ `(cell, seed)` units)

| Model | MAE Mean (mV) | MAE Std (mV) | RMSE Mean (mV) | Violations Total |
|---|---:|---:|---:|---:|
| **Fitted Physics (9p)** | 12.620760 | 1.591497 | 17.396551 | 0 |
| **Plain LSTM** | 193.898410 | 17.534049 | 345.285162 | 375 |
| **B1 Full FT (175p)** | 227.622212 | 11.498431 | 249.975662 | 0 |
| **B4 Sens-only (25p)** | 227.671698 | 11.497278 | 250.010651 | 0 |
| **B5 RG-SPA (25p, lam=1)** | 260.216286 | 12.662286 | 284.541272 | 0 |
| **B3 Random-K (25p)** | 323.671559 | 17.602759 | 351.300815 | 94 |
| **B2 Last-layer (9p)** | 344.577601 | 15.770837 | 373.203287 | 110 |
| **B0 Zero-shot** | 344.582876 | 15.770581 | 373.204577 | 110 |

### Paired Statistics (`benchmark_statistics.csv`)
- **B5 vs B0 Zero-shot:** $+84.37\text{ mV}$ (`[+81.19, +86.36] mV`, $p_{\text{Holm}} = 4.49 \times 10^{-5}$)
- **B5 vs B3 Random-K (25p):** $+63.46\text{ mV}$ (`[+61.11, +65.00] mV`, $p_{\text{Holm}} = 2.98 \times 10^{-7}$) — **H3 supported**
- **B5 vs B1 Full FT (175p):** $-32.59\text{ mV}$ (`[-33.51, -31.49] mV`, $p_{\text{Holm}} = 4.49 \times 10^{-5}$) — **H2 not supported** at `k=25, lam=1.0`
- **B5 vs B4 Sens-only (25p):** $-32.54\text{ mV}$ (`[-33.46, -31.44] mV`, $p_{\text{Holm}} = 4.49 \times 10^{-5}$) — **H4 not supported** at $\lambda = 1.0$
- **B5 vs Fitted Physics (9p):** $-247.60\text{ mV}$ (`[-255.51, -236.73] mV`, $p_{\text{Holm}} = 4.49 \times 10^{-5}$)

---

## 4. Deployment Packaging & Parity (`deploy_export.py`)
- **Artifact:** `rg_spa_175p/rg_spa_175p_deploy.ts` (164,222 bytes), wrapping `theta_t_star_175p.pt` with `[2.80, 4.20] V` output clamping.
- **Numerical Parity (Eager vs TorchScript):**
  - `target_test (LabData B1-B5 c6-20)`: `max_parity_diff_v = 0.0 V` (`< 1e-5 V` PASS), MAE = `200.74 mV`, `0` violations.
  - `new_unseen (NASA11 RW4-RW6)`: `max_parity_diff_v = 0.0 V` (`< 1e-5 V` PASS), MAE = `165.39 mV`, `0` violations.

---

## 5. Sign-Off Checklist
- [x] Zero data leakage enforced via `SPLIT_MANIFEST.csv`
- [x] Exact 175-parameter BattNN reproduced and verified
- [x] All 5 stages + 5-seed benchmarking executed and logged
- [x] Negative results (`Fitted Physics (9p)`, `Plain LSTM`, `B1`, `B4` vs `B5`) reported plainly
- [x] TorchScript deployment artifact exported with `0.0 V` parity error and `0` boundary violations
