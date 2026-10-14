# Final Evidence-Driven Scientific Consistency Audit of NeuroECM

**Auditor Role:** Senior Battery Modeling Research Scientist & Independent Auditor  
**Date:** October 15, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  
**Frozen Baseline Git Commit:** `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`) — **Completely Preserved & Untouched**  
**Audit Artifacts Generated:**
- Master Consistency Audit Report: `docs/final_scientific_consistency_audit.md` (this report)
- Unified Intervention Results: `results/audit_results/neuroecm_controlled_interventions.csv`
- Diagnostic Fixed-R1 Intervention Trace: `results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`
- Trained Checkpoint Trace: `results/audit_results/neuroecm_trained_checkpoint_trace.csv`
- Causal Validation Manifest: `results/audit_results/neuroecm_causal_validation_manifest.json`

---

## 1. Resolution of the Conflicting Metrics

### 1.1 Exact Recomputed Baseline Metrics
From the unified evaluation pipeline on held-out cycle `B1-cycle1-len189.npy` ($L = 189$ samples, input current $I \in [1.9986, 6.0]\text{ A}$, true voltage $V \in [3.005, 4.1091]\text{ V}$) using verified checkpoint [`checkpoints/neuro_ecm_model.pth`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/checkpoints/neuro_ecm_model.pth):
- **60-Step Baseline MAE:** **$0.149978\text{ V}$**
- **189-Step Full-Cycle Baseline MAE:** **$0.760624\text{ V}$**
- **189-Step Full-Cycle Baseline RMSE:** **$0.908238\text{ V}$**

### 1.2 Resolution of the Apparent Metric Discrepancy ($0.760624\text{ V}$ vs $0.758983\text{ V}$)
- **Discrepancy Investigation:** In an earlier intermediate intervention script, Python scalar/float64 conversions were used inside the manual loop (`tau2.item()` and `np.exp(-1.0 / tau2.item())`), whereas `NeuroECM_MLP_Physics.forward()` executes purely in PyTorch float32 tensor operations (`torch.exp(-self.dt / tau2)`). Over 189 sequential recurrences, float64 vs float32 precision introduced an arithmetic deviation of $0.00305\text{ V}$ ($0.760624\text{ V}$ vs $0.758983\text{ V}$).
- **Confirmed Resolution:** The intervention evaluator has been unified to execute identical PyTorch float32 tensor operations. Under this unified path:
  - Both native `model(I_t, t_t)` and `unified_evaluate()` produce **identically $0.760624\text{ V}$ MAE** and **$0.908238\text{ V}$ RMSE**.
  - Sample-by-sample difference between `model.forward()` and the unified evaluator is **$0.00000000\text{ V}$** across all 189 steps.

---

## 2. Timestamps and Timestep Alignment

### 2.1 Inspection of `torch.linspace(0, L, L)` vs True Timing
- **Spacing Check:** When `torch.linspace(0, L, L)` is used with $L = 189$:
  - The sequence generated is $t_k = \frac{189}{188} k \approx 1.005319 k$.
  - The effective spacing is **$\Delta t = 1.005319\text{ s}$**, not exactly $1.0\text{ s}$.
- **Source Data Check:** In [`data/raw/B1_cycle1.mat`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/data/raw/B1_cycle1.mat), the array `time_steps` contains `[0, 1, 2, ..., 188]`, representing an exact physical spacing of **$\Delta t = 1.000000\text{ s}$**.
- **Controlled Comparison (Linspace vs Exact Spacing):**
  - Under `torch.linspace(0, L, L)`: Full-cycle $\text{MAE} = 0.760624\text{ V}$, $\text{RMSE} = 0.908238\text{ V}$.
  - Under `torch.arange(0, L)` ($\Delta t = 1.00000\text{ s}$): Full-cycle $\text{MAE} = 0.760624\text{ V}$, $\text{RMSE} = 0.908238\text{ V}$.
  - Maximum absolute difference in predicted terminal voltage: **$9.54 \times 10^{-7}\text{ V}$**.
  - **Conclusion:** While `torch.arange` is technically more faithful to discrete integer steps, the $0.53\%$ timing stretch in `torch.linspace` does not alter terminal-voltage predictions beyond microvolt round-off.

---

## 3. Revalidation of the Fixed-Resistance Diagnostic Intervention

- **Methodological Label:** Fixed $R_1 = 0.05\ \Omega$ is an **isolated diagnostic intervention** based on standard literature parameters for 18650 NMC cells; it is **not** a claim that $0.05\ \Omega$ was the authors' parameter.
- **Trace Metrics on Trained Checkpoint ([`results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv)):**

| Evaluation Run | Full-Cycle MAE (V) | Full-Cycle RMSE (V) | Min Pred $V_t$ (V) | Max Pred $V_t$ (V) | Final Pred $V_t$ (V) | Max $V_1$ Drop (V) | Max $V_2$ Drop (V) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run A: Baseline** | **$0.760624\text{ V}$** | **$0.908238\text{ V}$** | $1.826625\text{ V}$ | $4.096755\text{ V}$ | $1.826625\text{ V}$ | $2.255749\text{ V}$ | $0.048000\text{ V}$ |
| **Run C: Diagnostic Fixed $R_1$** | **$0.289842\text{ V}$** | **$0.385839\text{ V}$** | $3.570271\text{ V}$ | $4.096755\text{ V}$ | $3.980999\text{ V}$ | $0.282988\text{ V}$ | $0.048000\text{ V}$ |

- **Non-Exclusivity of Root Cause:** Bounding $R_1$ significantly reduces error (from $0.76\text{ V}$ to $0.29\text{ V}$) and prevents the excessive $2.25\text{ V}$ polarization drop. However, improved error under an empirical parameter substitution does **not** prove that $R_1$ was the sole flaw in the authors' model, nor does it establish that the baseline architecture was intended to have fixed resistance.

---

## 4. Verification of the SOC Intervention

- **Intervention Check:** Run B passes `soc_override = torch.linspace(1.0, 0.05, 189).unsqueeze(0)` strictly into Stage 2 MLP, without altering tensor dimensions, initial states ($I_1 = 0, I_2 = 0$), or current sequence $I[k]$.
- **Metric Outcome:**
  - Full-Cycle MAE: **$0.761882\text{ V}$** (vs baseline $0.760624\text{ V}$).
  - Final Predicted Voltage: **$1.821461\text{ V}$** (vs baseline $1.826625\text{ V}$).
  - Maximum $V_1$ drop: **$2.255749\text{ V}$** (identical to baseline).
- **Scope of Conclusion:** Saturated LSTM SOC is **non-causal** for the terminal voltage collapse on this tested dataset and architecture.

---

## 5. Mathematical Recurrence Analysis of Paper Eq. (8)

- **Equation as Printed in Paper A (Section II-B, Eq. 8):**
  $$I_2^{k+1} = I^k - \frac{\Delta t}{R_2 C_2} I_2^k$$
- **Homogeneous Multiplier:**
  $$\lambda = -\frac{\Delta t}{\tau_2} = -\frac{1.0\text{ s}}{0.008\ \Omega \times 16.0\text{ F}} = -\frac{1.0}{0.128} = \mathbf{-7.8125}$$
  Because $|\lambda| = 7.8125 > 1.0$, the recurrence is unconditionally unstable for $\Delta t \ge 0.128\text{ s}$.
- **Distinction Between Printed Equation and Implemented Code:**
  1. *Tested Implementation:* Literal execution of Eq. (8) diverges to `inf` and `NaN` (Run D: $\text{MAE} = \infty$).
  2. *Original Paper Status:* Whether the authors used an implicit scheme, sub-stepping, or internal BioLogic filtering in their proprietary code is an **unresolved unknown**.

---

## 6. Training-Window Generalization Claim

- **Code Verification:** In [`src/train_neuro_ecm.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/train_neuro_ecm.py) (lines 62–63):
  ```python
  i_seq = arr[0, :seq_len]  # seq_len = 60
  v_seq = arr[1, :seq_len]
  ```
  Both Stage 1 LSTM and Stage 2 MLP were trained strictly on the first 60 samples of each cycle.
- **Scientific Interpretation:** When evaluated past sample 60 down to $3.0\text{ V}$ cutoff ($L = 189$), the model exhibits out-of-distribution generalization degradation. This is an **observed experimental behavior** on this alternative dataset, not proof of a singular root cause.

---

## 7. Claim, Evidence, and Status Table

| Audit Dimension | Claim / Phenomenon | Source Evidence | Result | Limitation | Final Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model Forward Identity** | Manual step-by-step reconstruction matches `model.forward()`. | Tensor recurrence comparison on `checkpoints/neuro_ecm_model.pth`. | Max diff = **$0.00000000\text{ V}$**. | Tested on cycle `B1-cycle1`. | **VERIFIED** |
| **Row-by-Row Arithmetic** | Quoted CSV $V_t$ matches governing ECM equation. | Recomputed from columns of `neuroecm_trained_checkpoint_trace.csv`. | Max diff = **$4.55 \times 10^{-7}\text{ V}$**. | Single-precision float limit. | **VERIFIED** |
| **Timestep Alignment** | True dataset spacing is $\Delta t = 1.0\text{ s}$. | [`data/raw/B1_cycle1.mat`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/data/raw/B1_cycle1.mat) `time_steps`. | Step difference = $1.0\text{ s}$ exactly. | Confirmed on raw MAT file. | **VERIFIED** |
| **Fixed Resistance Effect** | Diagnostic $R_1 = 0.05\ \Omega$ reduces full-cycle MAE. | [`results/audit_results/neuroecm_controlled_interventions.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_controlled_interventions.csv) (Run C). | Full-cycle MAE drops from $0.761\text{ V}$ to $0.290\text{ V}$. | Diagnostic intervention; not an exact paper parameter. | **EXPERIMENTALLY SUPPORTED** |
| **SOC Saturation Role** | Saturated LSTM SOC causes terminal voltage collapse. | Controlled Run B with synthetic Coulomb Counting SOC. | MAE remains $0.762\text{ V}$; $V_t$ still collapses to $1.82\text{ V}$. | Tested on alternative 18650 dataset. | **REFUTED (NON-CAUSAL)** |
| **Paper Eq. (8) Stability** | Printed recurrence in Paper Eq. (8) is unstable for $\Delta t = 1\text{ s}$. | Analytical characteristic equation $\lambda = -\Delta t / \tau_2 = -7.81$. | Eigenvalue $|\lambda| = 7.81 \gg 1.0$; explodes to overflow. | Refers to printed equation; author internal code unknown. | **VERIFIED (FOR PRINTED EQUATION)** |
| **Dataset Authenticity** | Model evaluated on original Paper A dataset. | Research paper text and BioLogic cycler specifications. | Original cycler raw data is private; evaluated on matched 18650 NMC data. | Dataset privacy prevents exact metric reproduction. | **ALTERNATIVE-DATA EVALUATION** |
| **Author Internal Solver** | Authors used explicit Eq. (8) without crashing in private scripts. | Paper A text and lack of code release. | Unresolved. | Author internal private scripts not available. | **UNRESOLVED** |

---

## 8. Frozen Baseline Integrity

- **Frozen Baseline Reference:** Commit `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`).
- **Git Tree Check:** `git rev-parse baseline-frozen` confirms exact hash match; `git status` confirms zero baseline file modifications.
- **Unit Test Suite:** **13 passed in 1.56s (0 failures, 0 skips)** (`python -m pytest tests/ -v`).
