# RG-SPA Mathematical Formulation & Theoretical Analysis
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** SPEC-ENG-STAGE5-MATH-RGSPA-V1  
**Status:** MATHEMATICALLY VERIFIED & ADOPTED  

---

## 1. Executive Summary

This document presents the complete mathematical foundation and algorithmic derivation of **Residual-Guided Sparse Parameter Adaptation (RG-SPA)** developed in `custom_bms_pinn/adaptation_engine/`.

RG-SPA is designed for high-reliability transfer learning in electrochemical digital twins. When adapting a pre-trained battery model to a new cell variant or operational condition with limited calibration data ($D_{\text{cal}}$):
- Full-model fine-tuning destroys inductive physical priors and causes catastrophic forgetting.
- Random parameter selection fails to target the specific weights driving output residuals.
- RG-SPA utilizes first-order residual gradient sensitivity analysis to isolate and update only the most critical subset of $K$ parameters while mathematically freezing the remaining $P - K$ weights.

---

## 2. Mathematical State & Sensitivity Derivation

Let $f_{\theta}(X_i, V_{\text{2RC}, i}) = V_{\text{2RC}, i} + \Delta V_{\theta}(X_i)$ represent the pre-trained hybrid model with parameters $\theta_0 \in \mathbb{R}^P$.

### 2.1 Per-Sample Residual Loss
Given a calibration trajectory $D_{\text{cal}} = \{(X_i, V_{\text{2RC}, i}, V_{\text{meas}, i})\}_{i=1}^{N_c}$, the local residual error at discrete time step $i$ is:
$$r_i(\theta) = f_{\theta}(X_i, V_{\text{2RC}, i}) - V_{\text{meas}, i}$$

The per-sample loss is evaluated using the robust Huber formulation with threshold $\beta = 0.02\text{ V}$:
$$\ell_i(\theta) = \begin{cases} \frac{1}{2\beta} r_i(\theta)^2, & |r_i(\theta)| \le \beta \\ |r_i(\theta)| - \frac{1}{2}\beta, & |r_i(\theta)| > \beta \end{cases}$$

### 2.2 First-Order Sensitivity Metric (Eliminating Gradient Cancellation)
Crucially, standard batch backpropagation computes the gradient of the mean loss:
$$\nabla_{\theta} \bar{\mathcal{L}} = \frac{1}{N_c} \sum_{i=1}^{N_c} \nabla_{\theta} \ell_i$$
In cyclic battery trajectories (alternating charge and discharge pulses), gradients $\nabla_{\theta} \ell_i$ have opposing signs across samples. Calculating $||\nabla_{\theta} \bar{\mathcal{L}}||$ results in severe catastrophic cancellation, causing critical charge-transfer weights to appear falsely insensitive.

To eliminate gradient cancellation, RG-SPA computes the **mean absolute per-sample sensitivity**:
$$\boxed{s_j = \frac{1}{N_c} \sum_{i=1}^{N_c} \left| \frac{\partial \ell_i(\theta_0)}{\partial \theta_j} \right|, \quad \forall j \in \{1, 2, \dots, P\}}$$

Where $\theta_j$ is an individual scalar trainable parameter.

---

## 3. Deterministic Top-k Selection & Mask Generation

Let $\mathbf{s} = [s_1, s_2, \dots, s_P]^T \in \mathbb{R}_{\ge 0}^P$ be the vector of sensitivity scores.
For a target parameter budget $K \in \{1, \dots, P\}$:
1. Parameters are sorted descendingly by sensitivity score $s_j$.
2. To guarantee 100% deterministic reproducibility across platforms, ties ($s_a = s_b$) are broken strictly by canonical flat index:
   $$j_a \prec j_b \iff (s_a > s_b) \lor (s_a = s_b \land j_a < j_b)$$
3. The Top-$k$ parameter indices are designated as the active set $\mathcal{M}_K$:
   $$\mathcal{M}_K = \{ j_{(1)}, j_{(2)}, \dots, j_{(K)} \}$$
4. The binary sparse parameter mask $M \in \{0, 1\}^P$ is formed:
   $$M_j = \begin{cases} 1, & j \in \mathcal{M}_K \\ 0, & j \notin \mathcal{M}_K \end{cases}$$
   Satisfying:
   $$\sum_{j=1}^P M_j = K, \quad \rho = \frac{K}{P} \times 100\%$$

---

## 4. Sparse Optimization with Anchor Regularization

### 4.1 Optimization Objective
During calibration adaptation, active parameters are updated to minimize calibration loss while penalizing squared Euclidean drift from the source pre-trained weights $\theta_0$:

$$\boxed{\mathcal{L}_{\text{RGSPA}}(\theta) = \frac{1}{N_c} \sum_{i=1}^{N_c} \ell_i(\theta) + \frac{\lambda_a}{K} \sum_{j=1}^P M_j \left(\theta_j - \theta_{0, j}\right)^2}$$

Where:
- $\lambda_a \ge 0$ is the configurable anchor strength.
- Normalization by $K$ ensures that the regularization penalty scale remains constant and directly interpretable regardless of whether $K = 8$ or $K = 769$.

### 4.2 Gradient Masking & Invariance Enforcement
To ensure that unselected parameters ($M_j = 0$) remain **bitwise unchanged**:
1. Zeroing Gradients:
   $$g_j \leftarrow g_j \cdot M_j$$
2. Parameter Snapping:
   After the optimizer update step, the unselected parameters are snapped to their source values:
   $$\theta_j \leftarrow M_j \cdot \theta_j + (1 - M_j) \cdot \theta_{0, j}$$
   This completely eliminates numerical drift from internal optimizer momentum buffers or floating-point accumulator leakage.

