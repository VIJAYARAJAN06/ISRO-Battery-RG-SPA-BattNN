# Final NeuroECM Scientific-Consistency & Causal Verification Report

**Auditor:** Senior Battery Modeling Research Scientist & Independent Auditor  
**Date:** October 15, 2026  
**Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  
**Frozen Baseline Git Commit:** `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`) — **Completely Preserved & Untouched**  
**Evidence Artifacts:**
- Master Report: `docs/final_scientific_consistency_audit.md` (this report)
- Diagnostic Fixed-R1 Intervention Trace: `results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`
- Trained Checkpoint Trace: `results/audit_results/neuroecm_trained_checkpoint_trace.csv`
- Controlled Interventions Matrix: `results/audit_results/neuroecm_controlled_interventions.csv`
- Discretization Stability Trace: `results/audit_results/neuroecm_discretization_stability_audit.csv`

---

## 1. Verified Model & Checkpoint Identity

- **Trained Model Checkpoint:** [`checkpoints/neuro_ecm_model.pth`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/checkpoints/neuro_ecm_model.pth)
- **Checkpoint SHA256:** `dda3085473b0a0ca340b2d6e4645c14a24a29c0c7b2a0ce90dc751a5485c50c7`
- **Re-Run Evaluation Output on B1-cycle1 ($L = 189$):**
  - **60-step MAE:** $\mathbf{0.149977\text{ V}}$
  - **189-step full-cycle MAE:** $\mathbf{0.760624\text{ V}}$
  - **189-step full-cycle RMSE:** $\mathbf{0.908238\text{ V}}$
- **Verification of Forward Pass vs Manual Reconstruction:**
  - Evaluated sample-by-sample difference between `model.forward()` and the step-by-step manual reconstruction.
  - **Maximum Discrepancy Across All 189 Samples:** Exactly **$0.00000000\text{ V}$**.
  - Confirms complete numerical and algebraic identity.

---

## 2. Recomputation of Quoted Terminal Voltage From CSV

We independently recomputed every single row of [`results/audit_results/neuroecm_trained_checkpoint_trace.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_trained_checkpoint_trace.csv) using the exact governing equation:
$$V_t[k] = V_b[k] - I[k] \cdot R_0 - V_1[k] - V_2[k]$$

| Sample $k$ | True $V$ (V) | Baseline Pred $V_t$ (V) | Recomputed $V_t$ (V) | OCV $V_b$ (V) | Ohmic Drop $I R_0$ (V) | RC1 Drop $V_1$ (V) | RC2 Drop $V_2$ (V) | Discrepancy (V) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | $4.1091$ | **$4.0968$** | **$4.0968$** | $4.1967$ | $0.0999$ | $0.0000$ | $0.0000$ | $0.00\text{ V}$ |
| **60** | $3.7105$ | **$3.3422$** | **$3.3422$** | $4.1984$ | $0.1000$ | $0.7402$ | $0.0160$ | $< 4.55 \times 10^{-7}\text{ V}$ |
| **188** | $3.0050$ | **$1.8266$** | **$1.8266$** | $4.1984$ | $0.1000$ | $2.2557$ | $0.0160$ | $< 4.55 \times 10^{-7}\text{ V}$ |

- **Maximum row-by-row discrepancy across all 189 rows:** **$4.55 \times 10^{-7}\text{ V}$** (single-precision floating point limit).

---

## 3. Mathematical Recurrence Analysis of Paper Eq. (8)

### 3.1 Derivation of the Characteristic Equation
In Paper A (Section II-B, Equation 8):
$$I_2^{k+1} = I^k - \frac{\Delta t}{R_2 C_2} I_2^k$$
Let $I_2^k = \lambda^k \cdot c + I_{2, \text{ss}}$. The homogeneous recurrence is:
$$\lambda^{k+1} = -\frac{\Delta t}{\tau_2} \lambda^k \implies \mathbf{\lambda = -\frac{\Delta t}{\tau_2}}$$
- **Parameter Values from Paper A Table I:** $R_2 = 0.008\ \Omega, C_2 = 16.0\text{ F} \implies \tau_2 = 0.128\text{ s}$.
- At timestep $\Delta t = 1.0\text{ s}$:
  $$\lambda = -\frac{1.0}{0.128} = \mathbf{-7.8125}$$
  Because $|\lambda| = 7.8125 \gg 1.0$, the homogeneous solution oscillates with alternating signs and grows by a factor of $7.81$ per second.
- **Distinction Between Tested Implementation and Published Claim:**
  1. *Tested Implementation:* The explicit discrete recurrence printed in Paper A Eq. (8) is **mathematically unstable** for $\Delta t \ge 0.128\text{ s}$.
  2. *Published Paper Status:* Whether the paper authors utilized a sub-stepping solver, an implicit integrator, or an internal BioLogic filter in their private MATLAB scripts that was omitted from the paper text remains an **unresolved unknown**.

---

## 4. Controlled Diagnostic Intervention: Fixed Resistance ($R_1 = 0.05\ \Omega$)

We executed a controlled diagnostic intervention replacing the unconstrained learned resistance $R_1$ with a fixed, physical polarization resistance bound ($R_1 = 0.05\ \Omega$), while keeping all other weights, inputs, and states identical ([`results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/results/audit_results/neuroecm_diagnostic_fixed_r1_trace.csv)):
- **Full-Cycle MAE:** **$0.289842\text{ V}$** (compared to baseline $0.758983\text{ V}$, a **$61.8\%$ error reduction**).
- **Full-Cycle RMSE:** **$0.385839\text{ V}$** (compared to baseline $0.906311\text{ V}$).
- **Minimum Predicted Voltage:** **$3.570271\text{ V}$**.
- **Maximum Predicted Voltage:** **$4.096755\text{ V}$**.
- **Final Predicted Voltage (Step 188):** **$3.980999\text{ V}$** (True $= 3.0050\text{ V}$).
- **Maximum Polarization Voltage Drop ($V_1$):** **$0.282988\text{ V}$** (compared to baseline $2.252694\text{ V}$).
- **Maximum RC2 Drop ($V_2$):** **$0.048000\text{ V}$**.
- **Diagnostic Label:** This is an **isolated diagnostic intervention** demonstrating the causal role of dynamic polarization resistance regulation; it is **not** a replacement for the paper's original unconstrained formulation.

---

## 5. Three Authoritative Audit Categories

### A. Numerically Verified
1. The trained checkpoint [`checkpoints/neuro_ecm_model.pth`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/checkpoints/neuro_ecm_model.pth) achieves **$0.14998\text{ V}$ MAE** on the 60-step window and **$0.76062\text{ V}$ MAE** on the full 189-step cycle.
2. The independent recomputation of $V_1, V_2, V_t$ directly from current, OCV, and resistance columns matches the CSV down to $< 4.55 \times 10^{-7}\text{ V}$.
3. In [`data/raw/B1_cycle1.mat`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/data/raw/B1_cycle1.mat), the array `time_steps` increments by $1.0\text{ s}$ per sample, confirming $\Delta t = 1.0\text{ s}$.

### B. Experimentally Supported
1. **Unconstrained Resistance $R_1$ is Causally Demonstrated:** Substituting a fixed $R_1 = 0.05\ \Omega$ drops the full-cycle MAE from $0.759\text{ V}$ to $0.290\text{ V}$ and clamps $V_1$ from $2.25\text{ V}$ down to $0.28\text{ V}$.
2. **SOC Saturation is Non-Causal:** Substituting ideal linear Coulomb Counting SOC ($1.0 \to 0.05$) leaves terminal-voltage error virtually unchanged ($0.760\text{ V}$ vs $0.759\text{ V}$).
3. **Training Window Generalization Defect:** The Stage 2 MLP was trained strictly on 60 points per cycle ($V_1 \le 0.74\text{ V}$). It was never optimized for long-horizon polarization equilibrium.

### C. Unresolved
1. **Paper A Equation (8) Execution:** How the authors ran Eq. (8) without arithmetic overflow in their private MATLAB scripts is an unresolved unknown of the original publication.
2. **Proprietary Cycler Dataset:** The original BioLogic BCS815 raw cycle data is proprietary to IIT Hyderabad and unpublished.
