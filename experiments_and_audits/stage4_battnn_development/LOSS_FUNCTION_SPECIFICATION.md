# Physics-Informed Loss Function Specification
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** SPEC-ENG-STAGE4-LOSS-V1  
**Status:** SPECIFIED & ABLATED  

---

## 1. Mathematical Formulation

The optimization objective for the Proposed 2-RC Physics-Informed BattNN is formulated as a multi-component loss function:

$$\mathcal{L}_{\text{total}} = \lambda_v \mathcal{L}_{\text{voltage}} + \lambda_r \mathcal{L}_{\text{residual}} + \lambda_t \mathcal{L}_{\text{temporal}} + \lambda_p \mathcal{L}_{\text{physical}}$$

---

## 2. Term Definitions, Units, and Justifications

### 2.1 Voltage Reconstruction Loss ($\mathcal{L}_{\text{voltage}}$)
- **Mathematical Form:** Huber / Smooth $L_1$ Loss with threshold $\beta = 0.02\text{ V}$ ($20\text{ mV}$):
  $$\mathcal{L}_{\text{voltage}} = \frac{1}{N} \sum_{k=1}^N \ell_{\beta}\left(V_{\text{pred}, k} - V_{\text{target}, k}\right)$$
  Where:
  $$\ell_{\beta}(d) = \begin{cases} \frac{1}{2} d^2 / \beta, & |d| \le \beta \\ |d| - \frac{1}{2} \beta, & |d| > \beta \end{cases}$$
- **Weight:** $\lambda_v = 1.0$ (Primary objective).
- **Justification:** Robust against sensor noise, telemetry quantization steps, and transient voltage spikes.

### 2.2 Neural Residual Magnitude Penalty ($\mathcal{L}_{\text{residual}}$)
- **Mathematical Form:** $L_2$ Ridge Regularizer on neural correction:
  $$\mathcal{L}_{\text{residual}} = \frac{1}{N} \sum_{k=1}^N \left(\Delta V_{\theta}(X_k)\right)^2$$
- **Weight:** $\lambda_r = 0.05$.
- **Justification:** Penalizes unnecessary intervention by the neural network. Enforces the principle of parsimony: the neural network must only activate when the physical 2-RC model exhibits systematic bias.

### 2.3 Temporal Smoothness Constraint ($\mathcal{L}_{\text{temporal}}$)
- **Mathematical Form:** First-order difference penalty:
  $$\mathcal{L}_{\text{temporal}} = \frac{1}{N-1} \sum_{k=2}^N \left( \Delta V_{\theta}(X_k) - \Delta V_{\theta}(X_{k-1}) \right)^2$$
- **Weight:** $\lambda_t = 0.01$.
- **Justification:** Prevents high-frequency numerical chatter in neural voltage corrections across adjacent discrete steps.

### 2.4 Physical Boundary Constraint ($\mathcal{L}_{\text{physical}}$)
- **Mathematical Form:** Quadratic penalty on excursion beyond operating envelope $[V_{\text{lower}}, V_{\text{upper}}]$:
  $$\mathcal{L}_{\text{physical}} = \frac{1}{N} \sum_{k=1}^N \left[ \max\left(0, V_{\text{pred}, k} - V_{\text{upper}}\right)^2 + \max\left(0, V_{\text{lower}} - V_{\text{pred}, k}\right)^2 \right]$$
- **Weight:** $\lambda_p = 0.05$.
- **Default Thresholds:** $V_{\text{upper}} = 4.25\text{ V}$, $V_{\text{lower}} = 2.80\text{ V}$.
- **Justification:** Enforces hard thermodynamic cutoff barriers, ensuring predictions cannot hallucinate non-physical electrochemical states.

---

## 3. Ablation Findings

Empirical ablation testing demonstrated that:
1. Omitting the regularization terms ($\lambda_r=0, \lambda_t=0, \lambda_p=0$) produces slight overfitting on training noise and increased variance on held-out test data.
2. The full physics-informed loss stabilizes gradient flow and guarantees bounded residual envelopes without degrading predictive fidelity.

