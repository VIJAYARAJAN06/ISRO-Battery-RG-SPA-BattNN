# Phase 2: Base Paper Requirements & Traceability Matrix

**Auditor:** Senior Battery-Modeling Researcher, MATLAB & PINN Engineer  
**Date:** October 18, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  

---

## 1. Paper Specifications

### Paper A: NeuroECM (Sahu et al., IEEE NEWCAS 2025)
- **Title:** *NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-Ion Battery*
- **Authors:** Souris Sahu, Sirjan Acharya, Rashi Dutt, Amit Acharyya (IIT Hyderabad)
- **Venue:** 2025 23rd IEEE Interregional NEWCAS Conference, IEEE, DOI: 10.1109/NewCAS64648.2025.11106964
- **Physical Cell:** Commercial LG 18650 NMC cell.
- **Published Metrics (Table III):**
  - Terminal Voltage MAE: **$0.04592\text{ V}$**
  - Terminal Voltage RMSE: **$0.05814\text{ V}$**
  - LSTM SOC MAE: **$0.03963$**

### Paper B: BattNN (Wang et al., IEEE TNNLS 2025)
- **Title:** *Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis*
- **Authors:** Fujin Wang, Quanquan Zhi, Zhibin Zhao, Zhi Zhai, Yingkai Liu, Huan Xi, Shibin Wang, Xuefeng Chen
- **Venue:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), 2025, DOI: 10.1109/TNNLS.2023.10310297
- **Physical Cells:** XJTU NMC 18650 cylindrical cells (Cells B1–B8) + NASA Randomized Battery Dataset (RW3–RW6) + Synthetic SimData.
- **Reported Parameter Count:** Exactly **175 learnable parameters**.
- **Published Metrics:**
  - Leave-One-Cell-Out MAE: B1: $0.0424\text{ V}$, B2: $0.0424\text{ V}$, B3: $0.0381\text{ V}$, B4: $0.0362\text{ V}$, B5: $0.0433\text{ V}$, B6: $0.0373\text{ V}$.
  - NASA Random Walk MAE: RW3: $0.0362\text{ V}$, RW4: $0.0401\text{ V}$, RW5: $0.0410\text{ V}$, RW6: $0.0418\text{ V}$.

---

## 2. Comprehensive Traceability Matrix

| Req ID | Paper & Section / Eq | Requirement Description | Expected Physical Behavior | Existing Implementation | Verification Method | Status | Evidence Location |
|:---:|:---|:---|:---|:---|:---:|:---:|:---|
| **REQ-A1** | NeuroECM Sec. II-A, Eq. 1 | Two-RC Circuit KVL Terminal Voltage | $V_t(t) = V_b(t) - I(t) R_0 - V_1(t) - V_2(t)$ | Implemented in `models/neuro_ecm.py:117` and `battery_ecm.py:32` | Source inspection & step response | **PASS** | `tests/test_neuro_ecm.py:38`, `matlab/battery_ecm.m:24` |
| **REQ-A2** | NeuroECM Table I | Physical ECM Fixed Parameters | $V_0=4.2\text{ V}, R_0=0.05\ \Omega, R_2=0.008\ \Omega, C_1=280\text{ F}, C_2=16\text{ F}$ | Registered in `models/neuro_ecm.py:35-43` and `matlab/battery_ecm.m:10-14` | Programmatic assertion | **PASS** | `tests/test_ecm.py:12` |
| **REQ-A3** | NeuroECM Sec. II-B, Eq. 8 | RC Branch 2 Current Update (Printed) | $I_2^{k+1} = I^k - \frac{\Delta t}{R_2 C_2} I_2^k$ | Eigenvalue $\lambda = -\frac{\Delta t}{\tau_2} = -7.8125$ causes exponential divergence | Mathematical eigenvalue derivation | **FAIL (Printed Eq. Unstable)** | `results/audit_results/neuroecm_controlled_interventions.csv` |
| **REQ-A4** | NeuroECM Correction | Analytical Zero-Order Hold (ZOH) | $V_2^{k+1} = V_2^k e^{-\Delta t/\tau_2} + I^k R_2 (1 - e^{-\Delta t/\tau_2})$ | Contractive transition $e^{-7.8125} \approx 0.000405 \in (0, 1)$ | Unit test & simulation trace | **PASS** | `src/models/neuro_ecm.py:108`, `tests/test_ecm.py:25` |
| **REQ-A5** | NeuroECM Sec. III-A | Stage 1: 4-Layer LSTM SOC Estimator | Inputs $[I(t), t]$, 4 hidden layers (128 units), Sigmoid output $\in [0, 1]$ | Implemented in `models/neuro_ecm.py:46-51` | Dimension & parameter check | **PASS** | `tests/test_neuro_ecm.py:12` |
| **REQ-A6** | NeuroECM Sec. III-B | Stage 2: PINN MLPs ($g_2, g_3$) | $g_2(I, \text{SOC}) \to V_b$, $g_3(\text{SOC}) \to 1/R_1$ | Implemented in `models/neuro_ecm.py:54-72` | Forward step check | **PASS** | `tests/test_neuro_ecm.py:24` |
| **REQ-A7** | NeuroECM Sec. IV, Table III | Published Metrics Reproduction | Terminal MAE: $0.04592\text{ V}$, SOC MAE: $0.03963$ | Original BioLogic BCS-815 dataset not released by authors | Dataset audit | **BLOCKED (Original Data Unavailable)** | `docs/NeuroECM_exact_reproduction_audit.md` |
| **REQ-B1** | BattNN Sec. III-A, Fig. 2 | Model Hidden State Formulation | State vector $x = [q_b, q_{sp}, q_s]^T$ | Implemented in `src/models/batt_nn.py:9-12` | Dimension check | **PASS** | `tests/test_batt_nn.py:19` |
| **REQ-B2** | BattNN Sec. III-B | 175 Trainable Parameters | 3 subnetworks: $f_1=13, f_2=105, f_3=57 \to \sum=175$ | Implemented in `src/models/batt_nn.py:54-79` and `references/BattNN/BattNN.py:28-53` | Programmatic parameter summation | **PASS** | `tests/test_batt_nn.py:10` |
| **REQ-B3** | BattNN Sec. III-B, Eq. 3-8 | KVL / KCL State Evolution | $\dot{q}_b = -i_b, \dot{q}_{sp} = i_{sp}, \dot{q}_s = i_s$ | Implemented in `src/models/batt_nn.py:110-118` | Gradient & step check | **PASS** | `tests/test_batt_nn.py:28` |
| **REQ-B4** | BattNN Sec. IV-A | Leave-One-Cell-Out Evaluation | Train on 5 cells, test on remaining cell across 20 cycles | Implemented in `src/run_battnn_benchmark.py:120` | File audit across `LabData` | **PASS (B1-B4), PARTIAL (B5-B6), BLOCKED (B7-B8)** | `docs/dataset_and_data_split_audit.md` |
| **REQ-B5** | BattNN Table I & Fig. 6 | B4 Checkpoint vs Retrained MAE | Target range: $[0.03464, 0.03744]\text{ V}$ | Author ckpt: $0.03519\text{ V}$, Retrained: $0.03801\text{ V}$ | Checkpoint evaluation vs 5-trial run | **PASS (Ckpt) / PARTIAL (Retrained)** | `docs/BattNN_exact_reproduction_audit.md` |
