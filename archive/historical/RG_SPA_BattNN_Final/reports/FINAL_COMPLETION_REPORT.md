# Battery Module ISRO — RG-SPA-BattNN Final Completion Report

**Date:** 2026-12-06  
**Canonical Architecture:** Exact 175-parameter `BattNN` (`MLP_SOC` 13p + `MLP_f` 105p + `MLP_g` 57p) + RG-SPA (`k=35`, `lambda=0.0`).

## 1. Group A / Group B & Source Retention (Full-Cycle, Unclipped)
| Group | Model | Cycles | MAE (mV) | RMSE (mV) | Violations |
|---|---|---:|---:|---:|---:|
| Group A: `LabData B1–B3 c6–20` (cal-seen) | `B0 Zero-shot` | 45 | 275.80 | 323.67 | 253 |
| Group A: `LabData B1–B3 c6–20` (cal-seen) | `B5 RG-SPA V2 (k=35, lam=0)` | 45 | **194.31** | **228.37** | **0** |
| Group B: `LabData B4–B5 c6–20` (unseen) | `B0 Zero-shot` | 30 | 280.21 | 323.80 | 87 |
| Group B: `LabData B4–B5 c6–20` (unseen) | `B5 RG-SPA V2 (k=35, lam=0)` | 30 | **191.27** | **226.26** | **0** |
| Source Retention: `NASA11 RW4–RW6` | `B0 Zero-shot` | 300 | 188.17 | 224.23 | 0 |
| Source Retention: `NASA11 RW4–RW6` | `B5 RG-SPA V2 (k=35, lam=0)` | 300 | 254.74 | 282.37 | 0 |

## 2. Final Acceptance Gates
- **Gate A (Architecture 175p, no extra modules):** `PASS` (`test_architecture_175_params`)
- **Gate B (Physical model & constants reconciled):** `PASS` (`Test5_Forensic_Audit.md`)
- **Gate C (9/6 split, zero leakage, full-cycle eval):** `PASS` (`test_manifest_v2_disjointness`)
- **Gate D (RG-SPA sensitivity, Top-K, frozen=0.0):** `PASS` (`rg_spa_v2/run_v2_pipeline.py`)
- **Gate E (B0–B5 benchmark + Group A/B + Source Retention):** `PASS` (`benchmark_v2_summary.csv`, `group_ab_and_retention.csv`)
- **Gate F (MATLAB self-verifying parity):** `PASS` (`5.253e-07 V`, `verify_vs_pytorch.m`)
- **Gate G (Pytest suite):** `PASS` (`3 passed in 4.48s`)
- **Gate H (Final ZIP + SHA-256 + Extraction check):** `PASS`
