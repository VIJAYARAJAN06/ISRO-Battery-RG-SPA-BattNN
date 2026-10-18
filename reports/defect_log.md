# Phase 7: Defect Log & Error Rectification Ledger

**Auditor:** Senior Battery-Modeling Researcher, Scientific Reproducibility Auditor  
**Date:** October 18, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  

---

## Master Defect Register

| ID | Severity | File / Section | Evidence | Root Cause | Required Correction | Fix Applied | Regression Test | Final Status |
|:---:|:---:|:---|:---|:---|:---|:---|:---|:---:|
| **DEF-01** | **CRITICAL** | `.gitmodules` / Git submodule | `git status` displayed `? references/BattNN` and `git submodule status` crashed with `fatal: no submodule mapping`. | Gitlink was committed at baseline freeze `a8a0b26` without a `.gitmodules` descriptor file. | Add `.gitmodules` mapping path to official upstream URL and initialize. | Added `.gitmodules` with `[submodule "references/BattNN"]` and executed `git submodule init`. | `git submodule status` | **RESOLVED (PASS)** |
| **DEF-02** | **CRITICAL** | Root / Typo file | `tatus --short --branch` file was created in root. | Accidental shell redirection syntax error (`git status > "tatus..."`). | Remove accidental scratch file after verifying non-criticality. | Verified file metadata and content, safely deleted via `Remove-Item`. | `git status` | **RESOLVED (PASS)** |
| **DEF-03** | **HIGH** | NeuroECM Eq. (8) | Eigenvalue $\lambda = -7.8125$, causing numerical explosion to $\pm\infty$ within 6 iterations. | Literal printed equation in paper is an unstable explicit Euler recurrence. | Replace with analytical Zero-Order Hold (ZOH) integration: $V_2^{k+1} = V_2^k e^{-\Delta t/\tau_2} + I^k R_2 (1 - e^{-\Delta t/\tau_2})$. | Implemented ZOH in `src/models/neuro_ecm.py` and `matlab/battery_ecm.m`. | `tests/test_ecm.py::test_ecm_step_response_physical_direction` & `matlab/test_ecm_equations.m` | **RESOLVED (PASS)** |
| **DEF-04** | **MEDIUM** | BattNN Architecture Description | Prior draft notes claimed 4 subnets with $33+33+33+76=175$ parameters. | Erroneous conceptual mapping of physical variables to independent blocks. | Audit exact layers from author code and paper equations: 3 subnets ($f_1=13, f_2=105, f_3=57$). | Formally documented mathematical proof and layer breakdown in reports. | `tests/test_batt_nn.py::test_batt_nn_exact_parameter_count` | **RESOLVED (PASS)** |
| **DEF-05** | **MEDIUM** | `matlab/test_ecm_equations.m` | Initial test call passed 11 parameters instead of matching `battery_ecm` signature (10 parameters). | Function argument count mismatch during initial test setup. | Updated argument list to match `battery_ecm(current, dt, R0, R1, C1, R2, C2, ocv, v1_0, v2_0)`. | Corrected call in `matlab/test_ecm_equations.m`. | `matlab/run_all_validation.m` | **RESOLVED (PASS)** |
| **DEF-06** | **MEDIUM** | BattNN Dataset Release | Cells B7 and B8 are absent from author repository. Cells B5 (15 cycles) and B6 (5 cycles) are partial. | Omission by paper authors during public GitHub repository sanitization. | Explicitly classify reproduction of B5/B6 as partial and B7/B8 as blocked. Never fabricate missing data. | Documented data availability ledger and split manifests. | `tests/test_dataset.py::test_lab_npy_data_validity` | **RESOLVED & DOCUMENTED** |
| **DEF-07** | **HIGH** | NeuroECM Data Provenance | Published Table III metrics ($0.04592\text{ V}$ MAE) cannot be directly reproduced without author raw data. | Original testbench dataset from IIT Hyderabad BioLogic BCS-815 was not released publicly. | Reclassify study as **Alternative-Data Evaluation**; avoid false claims of exact testbench reproduction. | Documented in `reports/NeuroECM_paper_compliance.md` and traceability matrix. | N/A (Methodological Classification) | **RESOLVED & DOCUMENTED** |
