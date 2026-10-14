# NeuroECM Exact Scientific Reproduction Audit

**Auditor Role:** Senior Battery Modeling Research Scientist & Independent Reproduction Auditor  
**Date:** October 15, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  
**Frozen Baseline Git Commit:** `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`) — **Completely Preserved & Untouched**  
**Audit Artifacts & Results:**
- Master Scientific Consistency Audit: [`docs/final_scientific_consistency_audit.md`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/docs/final_scientific_consistency_audit.md)
- Controlled Interventions CSV: [`results/audit_results/neuroecm_controlled_interventions.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_controlled_interventions.csv)
- Diagnostic Fixed-R1 Trace: [`results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv)
- Trained Checkpoint Trace: [`results/audit_results/neuroecm_trained_checkpoint_trace.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_trained_checkpoint_trace.csv)
- Model Checkpoint: [`checkpoints/neuro_ecm_model.pth`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/checkpoints/neuro_ecm_model.pth) (SHA256: `dda3085473b0a0ca340b2d6e4645c14a24a29c0c7b2a0ce90dc751a5485c50c7`)

---

## 1. Executive Summary & Audit Status Overview

This report provides a strict, evidence-based reproduction audit of **NeuroECM** (*"NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-ion Battery"*, S. Sahu, S. Acharya, R. Dutt, and A. Acharyya, IEEE NEWCAS, 2025).

### Master Findings Summary
1. **Target Metric Discrepancy Resolved:**
   - Previous draft notes cited an unverified $0.0125\text{ V}$.
   - Verified directly against Paper A Table III (p. 4): The published experimental baseline is **$\text{MAE} = 0.04592\text{ V}$** (RMSE $0.05814\text{ V}$) for terminal voltage and **$\text{MAE} = 0.03963$** for LSTM SOC.
2. **Dataset Provenance & Availability:**
   - The authors collected data from an experimental testbench using a **BioLogic BCS-815 battery cycler** on LG 18650 NMC cells at IIT Hyderabad.
   - **The authors did not release their raw dataset, training scripts, or model checkpoints publicly.**
   - Consequently, direct reproduction of the exact published metrics is **BLOCKED BY MISSING ORIGINAL DATASET**.
   - Evaluation was conducted on a matched 18650 NMC random walk dataset under identical physical cell parameters.
3. **Status Classification:**
   - Architecture & Governing Equations: **PASS** (exact implementation of two-stage PINN fusion).
   - Literal Paper Eq. (8) Discretization: **UNSTABLE / INTENDED IMPLEMENTATION UNRESOLVED** (Euler recurrence diverges).
   - Numerical Reproduction on Original Data: **BLOCKED (UNAVAILABLE ORIGINAL DATA)**.
   - Alternative-Data Evaluation: **DOCUMENTED** ($60$-point $\text{MAE} = 0.149978\text{ V}$; full-cycle $189$-step $\text{MAE} = 0.760624\text{ V}$).

---

## 2. Model Architecture, Parameters, and Governing Equations

### 2.1 Two-Stage Network Architecture
1. **Stage 1: LSTM SOC Estimator:**
   - Inputs: $[I(t), t]$ ($2$ features).
   - Architecture: $4$-layer LSTM with hidden dimension $128$, followed by a linear projection to $1$ dimension and a Sigmoid activation:
     $$\xi(t) = \text{Sigmoid}(W_{\text{fc}} h_L(t) + b_{\text{fc}}) \in [0, 1]$$
   - Optimizer: Adam ($\text{lr} = 0.00015$), MSE loss against Coulomb Counting SOC, trained for $100$ epochs on $60$-sample truncated windows.
2. **Stage 2: Physics-Informed MLP Sub-networks:**
   - **$g_2(I, \xi(t)) \to V_b(t)$ (Open-Circuit Voltage):**
     $$\text{Linear}(2 \to 8) \to \text{ReLU} \to \text{Linear}(8 \to 8) \to \text{ReLU} \to \text{Linear}(8 \to 1) \to \text{Sigmoid} \times V_0$$
   - **$g_3(\xi(t)) \to 1/R_1$ (Branch 1 Conductance):**
     $$\text{Linear}(1 \to 8) \to \text{ReLU} \to \text{Linear}(8 \to 4) \to \text{ReLU} \to \text{Linear}(4 \to 1) \to \text{ReLU}$$
   - **Terminal Voltage Reconstruction:**
     $$V_t(t) = V_b(t) - I(t) R_0 - V_1(t) - V_2(t)$$

### 2.2 Physical Parameter Values (Paper A Table I)
- $V_0 = 4.2\text{ V}$ (Nominal open-circuit voltage scale)
- $R_0 = 0.05\ \Omega$ (Ohmic resistance)
- $R_2 = 0.008\ \Omega$ (Branch 2 diffusion resistance)
- $C_1 = 280.0\text{ F}$ (Branch 1 capacitance)
- $C_2 = 16.0\text{ F}$ (Branch 2 capacitance)
- Fixed time constant: $\tau_2 = R_2 C_2 = 0.008 \times 16.0 = \mathbf{0.128\text{ s}}$

---

## 3. Discretization Stability Audit: Paper Eq. (8) vs ZOH Recurrence

### 3.1 Literal Printed Paper Eq. (8)
In Paper A (Section II-B, Equation 8):
$$I_2^{k+1} = I^k - \frac{\Delta t}{R_2 C_2} I_2^k$$
The homogeneous discrete update is:
$$I_{2, \text{hom}}^{k+1} = \left(-\frac{\Delta t}{R_2 C_2}\right) I_{2, \text{hom}}^k = \lambda I_{2, \text{hom}}^k$$
Evaluating the eigenvalue at timestep $\Delta t = 1.0\text{ s}$ and $\tau_2 = 0.128\text{ s}$:
$$\lambda = -\frac{1.0}{0.128} = \mathbf{-7.8125}$$
Because $|\lambda| = 7.8125 \gg 1.0$, any perturbation or non-zero initial current explodes exponentially as $(-7.8125)^k$.
- Controlled Run D in [`results/audit_results/neuroecm_controlled_interventions.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_controlled_interventions.csv) confirms that literal execution of Eq. (8) overflows to $\pm \infty$ within 6 steps.
- **Audit Conclusion:** The literal printed recurrence is unconditionally unstable under standard second-level sampling. The authors' internal sub-stepping or integration scheme remains **unresolved**.

### 3.2 Exact Implemented ZOH Recurrence
To avoid the instability of explicit Euler, the baseline implementation in [`src/models/neuro_ecm.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/models/neuro_ecm.py) employs Zero-Order Hold (ZOH) analytical integration:
$$V_2^{k+1} = V_2^k e^{-\Delta t/\tau_2} + I^k R_2 (1 - e^{-\Delta t/\tau_2})$$
Since $e^{-1.0/0.128} = e^{-7.8125} \approx 0.000405 \in (0, 1)$, this recurrence is strictly contractive and unconditionally stable.
- Maximum difference between `model.forward()` and the step-by-step ZOH recurrence across all 189 samples is **$0.00000000\text{ V}$**.

---

## 4. Controlled Intervention Analysis on Alternative Dataset

Evaluated on held-out cycle `B1-cycle1-len189.npy` ($L=189$ samples):

| Run ID | Factor Tested | Experimental Modification | 60-Step MAE (V) | Full-Cycle MAE (V) | Full-Cycle RMSE (V) | Final Pred $V_t$ (V) | Max $V_1$ Drop (V) | Scientific Interpretation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Run A** | **Baseline** | Exact trained checkpoint & native ZOH recurrence | **$0.149978$** | **$0.760624$** | **$0.908238$** | $1.826625$ | $2.255749$ | Baseline evaluated on alternative dataset. |
| **Run B** | **SOC Intervention** | Substituted synthetic linear SOC ($1.0 \to 0.05$) | **$0.149966$** | **$0.761882$** | **$0.910009$** | $1.821461$ | $2.255749$ | **The tested synthetic SOC intervention did not materially improve error on this sequence.** |
| **Run C** | **Resistance Intervention**| Substituted diagnostic fixed $R_1 = 0.05\ \Omega$ | **$0.020951$** | **$0.289842$** | **$0.385839$** | $3.980999$ | $0.282988$ | **Diagnostic intervention with $R_1 = 0.05\ \Omega$ (illustrative parameter, not claimed as unique root cause).** |
| **Run D** | **Paper Eq. (8) Discretization** | Implemented literal Paper Eq. (8) explicit Forward Euler | **$\infty$ (inf)** | **$\infty$ (inf)** | **$\infty$ (inf)** | $\infty$ | $5999.99$ | **Literal printed Eq. (8) recurrence tested is unstable under specified conditions (intended implementation unresolved).** |
| **Run E** | **Timestep Intervention** | Imposed sampling timestep $\Delta t = 8.0\text{ s}$ | **$2.165452$** | **$9.193961$** | **$10.818276$** | $-13.880964$ | $17.963339$ | **Sensitivity to an imposed timestep change demonstrated.** |

---

## 5. Visual Artifacts
- NeuroECM Full-Cycle Voltage Drift Prediction Trace:
  ![NeuroECM B1 Cycle 1 Prediction](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/figures/neuro_ecm_B1_cycle1_prediction.png)
- Raw B1 Cycle 1 Dynamic Current & Voltage Profile:
  ![B1 Cycle 1 Profile](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/figures/B1_cycle1_raw_profile.png)

---

## 6. Audit Verdict & Status by Dimension

| Dimension | Target Paper Spec | Implementation / Finding | Status |
| :--- | :--- | :--- | :---: |
| **Network Architecture** | 4-layer LSTM (128 hidden) + 2 MLPs | Exactly implemented in [`src/models/neuro_ecm.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/models/neuro_ecm.py) | **PASS** |
| **Circuit Constants** | $R_0=0.05\Omega, R_2=0.008\Omega, C_1=280F, C_2=16F$ | Exactly matched to Table I | **PASS** |
| **Stage 2 60-Point Sampling** | 60 points selected per cycle | Verified in [`src/train_neuro_ecm.py:62-63`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/train_neuro_ecm.py#L62-L63) | **PASS** |
| **Equation 8 Discretization** | Explicit Euler in text | Literal formula unstable ($|\lambda|=7.81$); ZOH stable | **PARTIAL** |
| **Original Dataset** | BioLogic BCS-815 IIT Hyderabad LG 18650 | Private data; not publicly released | **BLOCKED** |
| **Numerical Metrics** | $\text{MAE} = 0.04592\text{ V}$ on private data | Evaluated on alternative dataset ($0.14998\text{ V}$ 60-pt / $0.76062\text{ V}$ full-cycle) | **ALTERNATIVE DATA** |
