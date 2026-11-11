# Feature and Label Specification
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** SPEC-ENG-STAGE4-FEAT-LABEL-V1  
**Status:** SPECIFIED & TESTED  

---

## 1. Feature Vector Definition

All inputs to the Track B neural residual head $\Delta V_{\theta}(X)$ are causal, physically interpretable, and derived strictly from information available up to the current discrete time step $t_k$.

The input feature vector $X_k \in \mathbb{R}^6$ is defined as:

| Index | Feature Name | Physical Meaning | Physical SI Unit | Causal Generation Mechanism |
| :---: | :--- | :--- | :---: | :--- |
| **0** | `soc_bounded` | Clamped State of Charge | Dimensionless $[0.0, 1.0]$ | Integrated via `StrictCoulombEstimator` up to $t_k$ |
| **1** | `current_A` | Instantaneous load current | Amperes ($A$) | Measured telemetry sample $I_k$ ($+ = \text{Discharge}$) |
| **2** | `v_fast_V` | Fast polarization drop across $R_1-C_1$ | Volts ($V$) | Propagated via analytical ZOH update up to $t_k$ |
| **3** | `v_slow_V` | Slow diffusion drop across $R_2-C_2$ | Volts ($V$) | Propagated via analytical ZOH update up to $t_k$ |
| **4** | `ocv_V` | Equilibrium Open Circuit Voltage | Volts ($V$) | Tabulated linear lookup $V_{\text{ocv}}(\text{SOC}_k)$ |
| **5** | `v_ohmic_V` | Ohmic IR drop across $R_0$ | Volts ($V$) | Calculated algebraically: $I_k \cdot R_0$ |

---

## 2. Prediction Target (Label)

- **Label Name:** `v_terminal_measured_V`
- **Physical Meaning:** Ground-truth cell terminal voltage measured across battery terminals.
- **Unit:** Volts ($V$).
- **Constraints:** Strictly omitted from input features $X_k$. No future measurements or test-partition statistics are accessible during prediction.

---

## 3. Normalization Protocol & Leakage Protection

1. **Standard Z-Score Standardization**:
   $$\tilde{X}_k = \frac{X_k - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
2. **Leakage Control**:
   - Mean vector $\mu_{\text{train}} \in \mathbb{R}^6$ and standard deviation vector $\sigma_{\text{train}} \in \mathbb{R}^6$ are computed **strictly on the 70% chronological training partition**.
   - The validation (15%) and held-out test (15%) partitions are transformed using the frozen training parameters.
   - For constant or low-variance features ($\sigma < 10^{-8}$), the scale is clamped to $1.0$ to prevent floating-point division blowups.
3. **Artifact Persistence**:
   - The fitted `FeatureScaler` dictionary is serialized directly into the PyTorch model checkpoint.

