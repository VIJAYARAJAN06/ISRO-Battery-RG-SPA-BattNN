# NeuroECM: Equation-to-Code Traceability Audit

This document traces every physical equation from Paper A (*"NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-ion Battery"*, Sahu et al., IEEE NEWCAS 2025) directly to its source code implementation, units, assumptions, and validation tests.

---

## 1. Traceability Matrix

| Eq # | Mathematical Formula | Physical Meaning | Code Function / Line | Hand-Calculable Case | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Eq. (1)** | $V_t = V_b - I R_0 - V_1 - V_2$ | Terminal voltage in 2-RC model equals bulk OCV ($V_b$) minus Ohmic drop ($I R_0$) minus dynamic polarization drops ($V_1, V_2$). | `src/models/neuro_ecm.py:NeuroECM_MLP_Physics.forward()` | If $V_b = 4.2\,\text{V}$, $I = 2.0\,\text{A}$, $R_0 = 0.05\,\Omega$, $V_1 = 0.02\,\text{V}$, $V_2 = 0.01\,\text{V}$, then $V_t = 4.07\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (2)** | $V_b = \frac{1}{C_b} \int_0^t I(\tau) d\tau$ | Bulk open-circuit voltage accumulated from integrated current. | Learned by MLP $g_2(I, \xi(t))$ (`src/models/neuro_ecm.py:self.g2_ocv`) | In practice, $V_b$ is non-linear with SOC and bounded between $3.0\,\text{V}$ and $4.2\,\text{V}$. | **VERIFIED, IMPLEMENTED** |
| **Eq. (3)** | $V_1 = \frac{1}{C_1} \int_0^t I_1(\tau) d\tau$ | Overpotential drop across short-term electrochemical double layer ($R_1 \parallel C_1$). | Computed dynamically in recurrent loop (`src/models/neuro_ecm.py`) | Handled via exact discrete zero-order hold state matrix update to prevent Euler instability. | **VERIFIED, TESTED** |
| **Eq. (4)** | $V_2 = \frac{1}{C_2} \int_0^t I_2(\tau) d\tau$ | Overpotential drop across long-term solid-state diffusion branch ($R_2 \parallel C_2$). | Computed via fixed discrete time-constant update with $R_2 = 0.008\,\Omega, C_2 = 16\,\text{F}$. | $\tau_2 = R_2 C_2 = 0.128\,\text{s}$. At $\Delta t = 1.0\,\text{s}$, $a_2 = e^{-1/0.128} \approx 0.0004$. | **VERIFIED, TESTED** |
| **Eq. (5)** | $\xi(t) = \xi(0) + \frac{1}{C_b} \int_0^t I(\tau) d\tau$ | True reference State of Charge (Coulomb Counting). In discharge mode with $I > 0$, sign is negative: $\xi(t) = 1 - \frac{1}{Q_{\max}} \int I dt$. | `src/train_neuro_ecm.py:compute_coulomb_counting_soc()` | For 2 Ah cell ($7200\,\text{As}$), drawing $2\,\text{A}$ for $360\,\text{s}$ drains $720\,\text{As} = 10\%$ SOC $\implies \xi = 0.90$. | **VERIFIED, TESTED** |
| **Eq. (8)** | $\xi(t) = g_1(I, t)$ | Stage 1: 4-layer LSTM mapping historical current $[I, t]$ to scalar SOC $\xi(t)$. | `src/models/neuro_ecm.py:NeuroECM_LSTM_SOC` | Takes shape $(B, \text{seq\_len}, 2)$, outputs $\xi \in [0, 1]$ via Sigmoid. | **VERIFIED, TESTED** |
| **Eq. (9)** | $V_b(t) = g_2(I, \xi(t))$ | Stage 2: Sub-network $g_2$ mapping $[I, \xi] \to V_b$ (OCV). | `src/models/neuro_ecm.py:self.g2_ocv` (`Linear(2,8)` $\to$ `ReLU` $\to$ `Linear(8,8)` $\to$ `ReLU` $\to$ `Linear(8,1)` $\to$ `Sigmoid`) | Scaled to $V_0 = 4.2\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (10)** | $\frac{1}{R_1} = g_3(\xi(t))$ | Stage 2: Sub-network $g_3$ mapping $\xi \to 1/R_1$ (reciprocal resistance / conductance). | `src/models/neuro_ecm.py:self.g3_inv_r1` (`Linear(1,8)` $\to$ `ReLU` $\to$ `Linear(8,4)` $\to$ `ReLU` $\to$ `Linear(4,1)` $\to$ `ReLU`) | Prevents gradient explosion as $R_1 \to 0$. | **VERIFIED, TESTED** |
| **Eq. (11)** | $\theta^k = [I^k, I_1^k, I_2^k]$ | State vector of branch currents at time step $k$. | `src/models/neuro_ecm.py:forward()` | Propagated across time sequence. | **VERIFIED, IMPLEMENTED** |
| **Eq. (12-13)** | $L_{\text{wMAE}} = \frac{1}{n} \sum w_i L_i$ | Weighted smooth MAE loss for MLP training. | `src/loss.py:WeightedSmoothMAELoss` | Threshold $\zeta = 0.1$, descending weight vector $w$. | **VERIFIED, TESTED** |
| **Eq. (14)** | $L_{\text{boundary}} = \sum \max(0, U_{\text{EOD}} - u_i) + \sum \max(0, u_i - U_0)$ | Physical boundary penalty for voltages outside $[U_{\text{EOD}}, U_0]$. | `src/loss.py:BatteryBoundaryLoss` | $U_{\text{EOD}} = 3.0\,\text{V}, U_0 = 4.2\,\text{V}$. | **VERIFIED, TESTED** |

---

## 2. Parameter Budget & Model Comparison

- **Stage 1 (LSTM SOC Estimator):**
  - Layer 1: LSTM `input_size=2, hidden_size=128, num_layers=4`.
  - Parameters: Layer 1 = $4 \times (2 \times 128 + 128^2 + 128) = 67,584$.
  - Layers 2–4 = $3 \times [4 \times (128 \times 128 + 128^2 + 128)] = 3 \times 132,096 = 396,288$.
  - Linear head: $128 \times 1 + 1 = 129$.
  - **Total Stage 1 Parameters:** $\mathbf{\sim 464,000}$ learnable parameters!
- **Stage 2 (MLPs for $V_b$ and $1/R_1$):**
  - $g_2$: $(2 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 1 + 1) = 24 + 72 + 9 = \mathbf{105}$ parameters.
  - $g_3$: $(1 \times 8 + 8) + (8 \times 4 + 4) + (4 \times 1 + 1) = 16 + 36 + 5 = \mathbf{57}$ parameters.
- **Architectural Contrast with BattNN:**
  - BattNN integrates physics in a **single 175-parameter cell**.
  - NeuroECM delegates sequence memory to a **black-box 4-layer LSTM (>464k parameters)**, making it much more computationally intensive while remaining vulnerable to open-loop drift.
