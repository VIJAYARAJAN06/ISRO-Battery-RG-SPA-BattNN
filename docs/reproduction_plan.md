# 3-Day Scientific Reproduction Plan

This execution plan guides our three-day research reproduction adhering to strict scientific integrity.

---

## Day 1: Foundation, Data Audit, & Environment Setup
- [x] **Step 1.1:** Workspace inspection, hardware check (RTX 4050, MATLAB R2026b), PDF extraction.
- [x] **Step 1.2:** Locate official repositories & datasets (`wang-fujin/BattNN` cloned).
- [x] **Step 1.3:** Create documentation suite (`paper_A_analysis.md`, `paper_B_analysis.md`, `equation_reference.md`, `dataset_sources.md`).
- [ ] **Step 1.4:** Setup project-local virtual environment (`.venv`) with PyTorch (CUDA enabled).
- [ ] **Step 1.5:** Implement automated dataset validation script (`src/data_loader.py` and `tests/test_dataset.py`) to verify shapes, physical voltage bounds (3.0 V to 4.2 V), and sampling consistency.
- [ ] **Step 1.6:** Implement minimal smoke test of BattNN forward step.

---

## Day 2: Paper B (BattNN) Full Reproduction & Independent MATLAB Verification
- [ ] **Step 2.1:** Implement modular BattNN model in `src/models/batt_nn.py` with the 3 sub-MLPs ($f_1, f_2, f_3$) and physical update equations.
- [ ] **Step 2.2:** Implement weighted smooth MAE loss ($L_{\text{wMAE}}$) and boundary loss ($L_{\text{boundary}}$) in `src/loss.py`.
- [ ] **Step 2.3:** Run clean training loop on LabData Cell 1 with 30 samples and evaluate against test cycles.
- [ ] **Step 2.4:** Calculate MAE, MAPE, RMSE metrics and verify against Table III of Paper B.
- [ ] **Step 2.5:** Create independent MATLAB validation scripts (`matlab/battery_ecm.m`, `matlab/validate_ecm.m`) to simulate the exact circuit equations and compare numeric traces with Python outputs.
- [ ] **Step 2.6:** Generate comparison plots: predicted vs. measured terminal voltage, internal state trajectories ($q_b, V_{sp}, V_s$).

---

## Day 3: Paper A (NeuroECM) Implementation, Evaluation & Final Synthesis
- [ ] **Step 3.1:** Implement NeuroECM model in `src/models/neuro_ecm.py`:
  - Stage 1: 4-layer LSTM for Coulomb-counting SOC estimation.
  - Stage 2: MLP sub-networks $g_2(I, \text{SOC}) \to V_b$ and $g_3(\text{SOC}) \to 1/R_1$.
  - 2-RC discrete voltage update equations.
- [ ] **Step 3.2:** Train NeuroECM on the matched 18650 dataset.
- [ ] **Step 3.3:** Compare BattNN vs. NeuroECM: parameter efficiency, training stability, interpretability, and MAE/RMSE.
- [ ] **Step 3.4:** Compile comprehensive scientific reproduction report in `docs/final_reproduction_report.md`.
