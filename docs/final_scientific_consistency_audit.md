# Final Calibrated Scientific Consistency Audit: NeuroECM

**Auditor Role:** Senior Battery Modeling Research Scientist & Independent Auditor  
**Date:** October 15, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  
**Frozen Baseline Git Commit:** `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`) — **Completely Preserved & Untouched**  
**Audit Artifacts:**
- Master Consistency Audit Report: `docs/final_scientific_consistency_audit.md` (this calibrated report)
- Calibrated Intervention Results: `results/audit_results/neuroecm_controlled_interventions.csv`
- Diagnostic Fixed-R1 Intervention Trace: `results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`
- Trained Checkpoint Trace: `results/audit_results/neuroecm_trained_checkpoint_trace.csv`
- Causal Validation Manifest: `results/audit_results/neuroecm_causal_validation_manifest.json`

---

## 1. Resolution of the Evaluation Metric Consistency

### 1.1 Recomputed Checkpoint Baseline Metrics
Using the verified trained checkpoint [`checkpoints/neuro_ecm_model.pth`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/checkpoints/neuro_ecm_model.pth) (SHA256: `dda3085473b0a0ca340b2d6e4645c14a24a29c0c7b2a0ce90dc751a5485c50c7`) on cycle `B1-cycle1-len189.npy` ($L = 189$ samples, input current $I \in [1.9986, 6.0]\text{ A}$, true voltage $V \in [3.005, 4.1091]\text{ V}$):
- **60-Step Baseline MAE:** **$0.149978\text{ V}$**
- **189-Step Full-Cycle Baseline MAE:** **$0.760624\text{ V}$**
- **189-Step Full-Cycle Baseline RMSE:** **$0.908238\text{ V}$**

### 1.2 Unified Precision & Step-by-Step Identity
- **Precision Resolution:** In earlier scratch scripts, manual loops converted intermediate PyTorch tensors to NumPy float64 scalars (`tau2.item()` and `np.exp(-1.0 / tau2.item())`), introducing a minor round-off deviation ($0.760624\text{ V}$ vs $0.758983\text{ V}$).
- **Confirmed Evaluation Path:** Both the native `model(I_t, t_t)` pass and the unified step-by-step loop now execute identical PyTorch float32 tensor operations (`torch.exp(-self.dt / tau2)`).
- **Sample-by-Sample Identity:** The maximum absolute difference between `model.forward()` and the step-by-step tensor recurrence across all 189 samples is **$0.00000000\text{ V}$** (exact algebraic and numerical identity).

---

## 2. Timestamps and Timestep Alignment

- **Dataset Timestamps:** In [`data/raw/B1_cycle1.mat`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/data/raw/B1_cycle1.mat), the array `time_steps` contains `[0, 1, 2, ..., 188]`, representing an exact physical spacing of **$\Delta t = 1.000000\text{ s}$**.
- **Model Time Vector:** `torch.linspace(0, L, L)` with $L = 189$ generates $t_k = \frac{189}{188} k \approx 1.005319 k$, giving an effective spacing of **$\Delta t = 1.005319\text{ s}$**.
- **Controlled Timing Comparison:**
  - Under `torch.linspace(0, L, L)` ($\Delta t \approx 1.00532\text{ s}$): Full-cycle $\text{MAE} = 0.760624\text{ V}$, $\text{RMSE} = 0.908238\text{ V}$.
  - Under `torch.arange(0, L)` ($\Delta t = 1.00000\text{ s}$): Full-cycle $\text{MAE} = 0.760624\text{ V}$, $\text{RMSE} = 0.908238\text{ V}$.
  - Maximum absolute difference in predicted terminal voltage: **$9.54 \times 10^{-7}\text{ V}$**.
  - **Deduction:** The $0.53\%$ timing stretch in `torch.linspace` does not alter terminal-voltage predictions beyond microvolt round-off.

---

## 3. Calibrated Controlled Interventions Table

Evaluated using the unified tensor pipeline on held-out cycle `B1-cycle1-len189.npy` ([`results/audit_results/neuroecm_controlled_interventions.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_controlled_interventions.csv)):

| Run ID | Factor Tested | Experimental Modification | 60-Step MAE (V) | Full-Cycle MAE (V) | Full-Cycle RMSE (V) | Final Pred $V_t$ (V) | Max $V_1$ Drop (V) | Calibrated Scientific Interpretation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Run A** | **Baseline** | Exact trained checkpoint & native ZOH recurrence | **$0.149978$** | **$0.760624$** | **$0.908238$** | $1.826625$ | $2.255749$ | Baseline evaluated (exact checkpoint & ZOH recurrence). |
| **Run B** | **SOC Intervention** | Substituted synthetic linear SOC ($1.0 \to 0.05$) | **$0.149966$** | **$0.761882$** | **$0.910009$** | $1.821461$ | $2.255749$ | **The tested synthetic SOC intervention did not materially improve error on this sequence.** |
| **Run C** | **Resistance Intervention** | Substituted diagnostic fixed $R_1 = 0.05\ \Omega$ | **$0.020951$** | **$0.289842$** | **$0.385839$** | $3.980999$ | $0.282988$ | **Diagnostic intervention with $R_1 = 0.05\ \Omega$ (illustrative parameter, not claimed as correct physical resistance or unique root cause).** |
| **Run D** | **Paper Eq. (8) Discretization** | Implemented literal Paper Eq. (8) explicit Forward Euler | **$\infty$ (inf)** | **$\infty$ (inf)** | **$\infty$ (inf)** | $\infty$ | $5999.99$ | **Literal printed Eq. (8) recurrence tested is unstable under specified conditions (intended implementation unresolved).** |
| **Run E** | **Timestep Intervention** | Imposed sampling timestep $\Delta t = 8.0\text{ s}$ | **$2.165452$** | **$9.193961$** | **$10.818276$** | $-13.880964$ | $17.963339$ | **Sensitivity to an imposed timestep change demonstrated.** |

---

## 4. Re-Derivation and Stability Analysis of Paper Eq. (8)

### 4.1 Literal Printed Recurrence
In Paper A (Section II-B, Equation 8):
$$I_2^{k+1} = I^k - \frac{\Delta t}{R_2 C_2} I_2^k$$
Let $I_2^k = \lambda^k \cdot c + I_{2, \text{ss}}$. The homogeneous recurrence is:
$$\lambda^{k+1} = -\frac{\Delta t}{\tau_2} \lambda^k \implies \mathbf{\lambda = -\frac{\Delta t}{\tau_2}}$$
- **Parameter Values from Paper A Table I:** $R_2 = 0.008\ \Omega, C_2 = 16.0\text{ F} \implies \tau_2 = 0.128\text{ s}$.
- At timestep $\Delta t = 1.0\text{ s}$:
  $$\lambda = -\frac{1.0}{0.128} = \mathbf{-7.8125}$$
  Because $|\lambda| = 7.8125 > 1.0$, the recurrence is unconditionally unstable for $\Delta t \ge 0.128\text{ s}$.
- **Distinction Between Tested Implementation and Original Publication:**
  1. *Tested Implementation:* Literal execution of Eq. (8) diverges to `inf` and `NaN` (Run D).
  2. *Original Paper Status:* Because the notation, sub-stepping scheme, or internal cycler integration used by the authors was not released, the authors' intended implementation remains an **unresolved unknown**.

---

## 5. Validation of the Training-Window Claim

- **Source Code Verification:** In [`src/train_neuro_ecm.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/train_neuro_ecm.py) (lines 62–63):
  ```python
  i_seq = arr[0, :seq_len]  # seq_len = 60
  v_seq = arr[1, :seq_len]
  ```
  Both Stage 1 LSTM and Stage 2 MLP training scripts truncate training files to `seq_len = 60` samples.
- **Scientific Interpretation:** When evaluated past sample 60 down to $3.0\text{ V}$ cutoff ($L = 189$), the model exhibits out-of-distribution generalization degradation on this alternative dataset. This is an **experimentally observed behavior**, not proof of a singular root cause.

---

## 6. Master Claim, Evidence, and Status Table

| Audit Dimension | Claim / Phenomenon | Source Evidence | Result | Limitation | Final Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model Forward Identity** | Manual step-by-step reconstruction matches `model.forward()`. | Tensor recurrence comparison on `checkpoints/neuro_ecm_model.pth`. | Max diff = **$0.00000000\text{ V}$**. | Tested on cycle `B1-cycle1`. | **VERIFIED** |
| **Row-by-Row Arithmetic** | Quoted CSV $V_t$ matches governing ECM equation. | Recomputed from columns of `neuroecm_trained_checkpoint_trace.csv`. | Max diff = **$4.55 \times 10^{-7}\text{ V}$**. | Single-precision float limit. | **VERIFIED** |
| **Timestep Alignment** | True dataset spacing is $\Delta t = 1.0\text{ s}$. | [`data/raw/B1_cycle1.mat`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/data/raw/B1_cycle1.mat) `time_steps`. | Step difference = $1.0\text{ s}$ exactly. | Confirmed on raw MAT file. | **VERIFIED** |
| **Diagnostic Fixed $R_1$** | Diagnostic $R_1 = 0.05\ \Omega$ reduces full-cycle MAE on this sequence. | [`results/audit_results/neuroecm_controlled_interventions.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_controlled_interventions.csv) (Run C). | Full-cycle MAE drops from $0.761\text{ V}$ to $0.290\text{ V}$. | Diagnostic intervention; illustrative parameter, not claimed as unique root cause. | **EXPERIMENTALLY SUPPORTED** |
| **Synthetic SOC Role** | The tested synthetic SOC intervention did not materially improve error on this sequence. | Controlled Run B with synthetic linear Coulomb Counting SOC. | MAE remains $0.762\text{ V}$; $V_t$ still reaches $1.82\text{ V}$. | Tested on alternative 18650 dataset. | **EXPERIMENTALLY SUPPORTED** |
| **Imposed Timestep Effect** | Sensitivity to an imposed timestep change demonstrated. | Controlled Run E with $\Delta t = 8.0\text{ s}$. | Full-cycle MAE increases from $0.761\text{ V}$ to $9.194\text{ V}$. | Tested on alternative 18650 dataset. | **EXPERIMENTALLY SUPPORTED** |
| **Paper Eq. (8) Recurrence** | Literal printed Eq. (8) recurrence tested is unstable under specified conditions. | Analytical characteristic equation $\lambda = -\Delta t / \tau_2 = -7.81$. | Eigenvalue $|\lambda| = 7.81 \gg 1.0$; explodes to overflow. | Refers to literal printed equation; author internal code unknown. | **VERIFIED (FOR PRINTED EQUATION)** |
| **Author Internal Solver** | Authors used explicit Eq. (8) without crashing in private scripts. | Paper A text and lack of code release. | Unresolved. | Author internal private scripts not available. | **UNRESOLVED** |
| **Dataset Authenticity** | Model evaluated on original Paper A dataset. | Research paper text and BioLogic cycler specifications. | Original cycler raw data is private; evaluated on matched 18650 NMC data. | Dataset privacy prevents exact metric reproduction. | **ALTERNATIVE-DATA EVALUATION** |
| **Stage 2 60-Point Sampling** | Training code truncates cycles to 60 samples. | `src/train_neuro_ecm.py:62-63` (`arr[0, :seq_len]`). | Truncation confirmed in code. | Confirmed in training pipeline. | **VERIFIED** |

---

## 7. Frozen Baseline Integrity

- **Frozen Baseline Reference:** Commit `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`).
- **Git Tree Check:** `git rev-parse baseline-frozen` confirms exact hash match; `git status` confirms zero baseline file modifications.
- **Unit Test Suite:** **13 passed in 1.56s (0 failures, 0 skips)** (`python -m pytest tests/ -v`).
