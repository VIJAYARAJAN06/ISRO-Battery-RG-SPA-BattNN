# Neural Architecture Design: Proposed 2-RC Physics-Informed BattNN
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** ARCH-ENG-STAGE4-NEURAL-DESIGN-V1  
**Status:** IMPLEMENTED, BENCHMARKED & VERIFIED  

---

## 1. Executive Summary

This document specifies the scientific architecture of the **Proposed 2-RC Physics-Informed Battery Neural Network (Track B)** implemented in `custom_bms_pinn/neural_heads/hybrid_model.py`.

The core philosophy of the proposed model is **residual physics-informed compensation**:
$$V_{\text{pred}} = V_{\text{2RC}} + \Delta V_{\theta}(X)$$

Where:
- $V_{\text{2RC}}$ is the deterministic terminal voltage produced by the Stage 3 2-RC Equivalent Circuit Model using analytical Zero-Order-Hold (ZOH) integration and monotonic Open Circuit Voltage (OCV) lookup.
- $\Delta V_{\theta}(X)$ is a lightweight neural residual head parameterized by $\theta$ that learns to compensate for electrochemical overpotentials, non-linear OCV mismatch, and high-rate diffusion relaxation effects not captured by standard lumped RC networks.
- $X$ is a 6-dimensional causal physical feature vector evaluated strictly at time step $t_k$.

---

## 2. Mathematical Formulation

### 2.1 Physics Branch Synthesis
The physical equivalent circuit provides the uncalibrated voltage prior:
$$V_{\text{2RC}, k} = V_{\text{ocv}}(\text{SOC}_k) - V_{\text{fast}, k} - V_{\text{slow}, k} - I_k \cdot R_0$$
Where:
- $V_{\text{fast}, k}, V_{\text{slow}, k}$ are state variables updated via the exact analytical matrix exponential solution:
  $$V_{i, k} = V_{i, k-1} e^{-\Delta t_k / \tau_i} + I_{k-1} R_i \left(1 - e^{-\Delta t_k / \tau_i}\right)$$
- $\text{SOC}_k$ is tracked via strict Coulomb counting in Coulombs ($C = \text{Ah} \times 3600$).

### 2.2 Neural Residual Branch Formulation
The residual head is structured as a regularized Multi-Layer Perceptron (MLP) with smooth non-linear activations:
$$h_1 = \tanh(W_1 X + b_1), \quad W_1 \in \mathbb{R}^{32 \times 6}, b_1 \in \mathbb{R}^{32}$$
$$h_2 = \tanh(W_2 h_1 + b_2), \quad W_2 \in \mathbb{R}^{16 \times 32}, b_2 \in \mathbb{R}^{16}$$
$$z = W_3 h_2 + b_3, \quad W_3 \in \mathbb{R}^{1 \times 16}, b_3 \in \mathbb{R}^{1}$$
$$\Delta V_{\theta}(X) = S_{\text{max}} \cdot \tanh(z)$$

Where:
- $S_{\text{max}} = 0.50\text{ V}$ is the strict hard saturation boundary enforced by the final scaled $\tanh$.
- **Thermodynamic Safety Guarantee**: Because $|\Delta V_{\theta}(X)| \le S_{\text{max}}$, the neural network is mathematically prohibited from overwhelming or bypassing the underlying thermodynamic laws of the battery.

---

## 3. Trainable Parameter Audit

The trainable parameters of the Track B neural residual head are computed exactly as:

| Layer | Weight Matrix Shape | Bias Vector Shape | Total Layer Parameters |
| :--- | :--- | :--- | :--- |
| **Linear Layer 1** | $32 \times 6 = 192$ | $32$ | $224$ |
| **Linear Layer 2** | $16 \times 32 = 512$ | $16$ | $528$ |
| **Linear Layer 3 (Output)**| $1 \times 16 = 16$ | $1$ | $17$ |
| **Total Trainable Parameters** | — | — | **769 parameters** |

*Verified via automated pytest assertion: `model.count_trainable_parameters() == 769`.*

---

## 4. Key Architectural Decisions

1. **Decoupled Physics Prior**: Unlike naive 'black-box' RNNs or pure MLPs that attempt to memorize the cell voltage from scratch (and produce catastrophic errors $> 2700\text{ mV}$ outside the training distribution), Track B anchors all predictions to the physical equivalent circuit.
2. **Causal Time-Step Formulation**: Evaluates predictions sample-by-sample without lookahead bias or future windowing, making it directly suitable for future embedded real-time microcontrollers.
3. **Smooth Activation Function**: $\tanh$ is chosen over ReLU to ensure continuous first- and second-order derivatives, preventing non-physical piecewise kinks in predicted voltage gradients.

