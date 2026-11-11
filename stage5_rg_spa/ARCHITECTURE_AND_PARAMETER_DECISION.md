# Architecture and Parameter Decision Record (Stage 5)
**Project:** Unified 2-RC RG-SPA-BattNN  
**Document ID:** ADR-ENG-STAGE5-ARCH-PARAM-V1  
**Status:** APPROVED & ADOPTED  

---

## 1. Context and Problem Statement

In Stage 1 (`stage1_architecture/ARCHITECTURE_DECISIONS.md`, `PRODUCT_REQUIREMENTS.md` FR-SPA-01..03), RG-SPA sparse parameter adaptation was initially conceptualized around a legacy nominal parameter count:
- Target parameter count: approximately $P = 176$ parameters ($175$ neural weights + $1$ scalar $R_0$).
- Target sparse parameter budget: $K \le 25$ parameters.
- Target sparsity ratio: $\rho = \frac{25}{176} \times 100\% \approx 14.2\%$.

However, the rigorous implementation in Stages 3, 4, and 4.1 established the following verified architectural realities:
1. **Track A (Base-Paper BattNN Reconstruction):** Contains exactly **175 trainable parameters** ($13 + 105 + 57$). However, Track A uses continuous Euler differential updates that suffer from severe numerical stiffness over non-uniform dynamic cycles, yielding high errors on dynamic datasets ($> 670\text{ mV}$ on ISRO LEO, $> 880\text{ mV}$ on Aerospace DST).
2. **Track B (Proposed 2-RC Physics-Informed BattNN):** Contains exactly **769 trainable parameters** in its neural residual head ($224 + 528 + 17$). It anchors predictions to the exact ZOH 2-RC physics engine and achieves state-of-the-art predictive accuracy (**3.00 mV** on ISRO LEO).
3. **The Mismatch:** Applying a fixed $K = 25$ to Track B yields:
   $$\rho = \frac{25}{769} \times 100\% \approx 3.25\%$$
   Conversely, maintaining the Stage 1 intended ratio $\rho \approx 14.2\%$ on Track B requires:
   $$K = \lceil 0.142 \times 769 \rceil = 110 \text{ parameters}$$

---

## 2. Decision

1. **Primary Adaptation Target:**  
   **Track B (Proposed 2-RC Physics-Informed BattNN, $P = 769$)** is formally designated as the **Primary Target Model** for RG-SPA algorithm development, multi-budget evaluation, and cross-domain calibration.
2. **Dual-Evaluation Policy:**  
   To honor both the historic fixed-$K$ constraint and the percentage-budget contract, Stage 5 shall evaluate a comprehensive $K$-sensitivity sweep spanning:
   - $K = 8$ ($\rho = 1.04\%$, ultra-sparse)
   - $K = 25$ ($\rho = 3.25\%$, preserves the exact historical Stage 1 fixed-K budget)
   - $K = 39$ ($\rho = 5.07\%$)
   - $K = 77$ ($\rho = 10.01\%$)
   - $K = 110$ ($\rho = 14.30\%$, preserves the Stage 1 intended $\approx 14.2\%$ adaptation ratio)
   - $K = 769$ ($\rho = 100\%$, full dense fine-tuning baseline)
3. **Reference Architecture Preservation:**  
   Track A ($P = 175$) is retained as an independently testable reference architecture and evaluated under $K = 25$ ($\rho = 14.29\%$).
4. **Physical Inductive Bias Protection:**  
   Only the trainable neural residual parameters are eligible for RG-SPA mask selection. Immutable battery physical constants ($R_0, R_1, C_1, R_2, C_2, Q_{\text{max}}$) and tabulated OCV lookup coordinates are excluded from sensitivity ranking.

---

## 3. Requirements Traceability Update

| Stage 1 Requirement | Original Text | Updated Stage 5 Interpretation | Compliance Status |
| :--- | :--- | :--- | :--- |
| **FR-NN-01** | Totaling exactly 175 weights + 1 scalar $R_0 = 176$ | Track A preserves 175 weights. Track B uses 769 weights for the full 2-RC hybrid head. | **RECONCILED** |
| **FR-SPA-02** | Selects exactly $k \le 25$ ($14.2\%$) | Evaluates both $K=25$ ($3.25\%$ on Track B) and $K=110$ ($14.3\%$ on Track B) alongside $K \in \{8, 39, 77\}$. | **RECONCILED** |
| **FR-SPA-03** | Anchor Regularization with frozen $\theta_s$ | Enforces $\mathcal{L}_{\text{adapt}} = \mathcal{L}_{\text{cal}} + \frac{\lambda_a}{K} \sum_{j \in M} (\theta_j - \theta_{0, j})^2$. Normalized by $K$. | **FULLY COMPLIANT** |

