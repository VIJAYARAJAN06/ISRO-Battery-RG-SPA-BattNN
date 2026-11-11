# Mathematical & Numerical Contracts Specification

**Document ID:** `MATH-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Canonical Mathematical Standard

---

## 1. Electrochemical 2-RC State-Space Equations

### 1.1 Continuous-Time State Formulation
The battery cell dynamics are governed by a 3-dimensional state vector $x(t) = [q_b(t), V_1(t), V_2(t)]^T$:

$$\begin{aligned}
\frac{dq_b(t)}{dt} &= -I(t) \\
\frac{dV_1(t)}{dt} &= -\frac{1}{R_1 C_1} V_1(t) + \frac{1}{C_1} I(t) \quad (\tau_1 = R_1 C_1) \\
\frac{dV_2(t)}{dt} &= -\frac{1}{R_2 C_2} V_2(t) + \frac{1}{C_2} I(t) \quad (\tau_2 = R_2 C_2)
\end{aligned}$$

Where:
- $q_b(t)$ is bulk charge in Coulombs ($C$).
- $V_1(t)$ is fast charge-transfer double-layer polarization voltage in Volts ($V$).
- $V_2(t)$ is slow solid-state diffusion overpotential in Volts ($V$).
- $I(t)$ is battery current in Amperes ($A$).

### 1.2 Sign Convention Contract
- **Discharge ($I(t) > 0$):** Decreases stored charge $q_b$, increases polarization drops ($V_1 > 0, V_2 > 0$), and reduces terminal voltage.
- **Charge ($I(t) < 0$):** Increases stored charge $q_b$, drives polarization negative ($V_1 < 0, V_2 < 0$), and elevates terminal voltage.

### 1.3 Exact Zero-Order Hold (ZOH) Discrete Contract
For sampled systems with constant sampling interval $\Delta t$ and piecewise-constant load current $I[k]$ over $[k\Delta t, (k+1)\Delta t)$, all implementations must use the exact matrix exponential discrete-time update:

$$\begin{aligned}
\alpha_1 &= \exp\left(-\frac{\Delta t}{R_1 C_1}\right), \quad \alpha_2 = \exp\left(-\frac{\Delta t}{R_2 C_2}\right) \\
V_1[k+1] &= \alpha_1 V_1[k] + R_1 (1 - \alpha_1) I[k] \\
V_2[k+1] &= \alpha_2 V_2[k] + R_2 (1 - \alpha_2) I[k] \\
q_b[k+1] &= q_b[k] - I[k] \Delta t
\end{aligned}$$

*Contract Rule:* Forward Euler approximation ($V[k+1] = V[k] + \frac{\Delta t}{C}(I[k] - \frac{V[k]}{R})$) is **strictly prohibited** in production inference because it becomes unstable when $\Delta t \ge 2\tau_1$.

---

## 2. State of Charge (SOC) Contract

$$\text{SOC}_{\text{raw}}[k] = \frac{q_b[k]}{Q_{\text{max}}}$$

### Numerical Bounds Policy:
1. Nominal cell capacity $Q_{\text{max}}$ must be specified in Coulombs ($1\,\text{Ah} = 3600\,\text{C}$).
2. State of Charge is bounded by $\text{SOC}[k] = \min(1.0, \max(0.0, \text{SOC}_{\text{raw}}[k]))$.
3. **Observability Policy:** If $\text{SOC}_{\text{raw}}[k] < 0.0$ or $\text{SOC}_{\text{raw}}[k] > 1.0$, a diagnostic counter `SOC_SATURATION_COUNT` must be incremented. Saturation must never occur silently.

---

## 3. Terminal Voltage Contract

The terminal battery voltage is evaluated as:

$$V_{\text{terminal}}[k] = V_{\text{ocv}}\big(\text{SOC}[k], I[k]\big) - V_{\text{pol}}[k] - I[k] \cdot R_0$$

Where:
- $V_{\text{ocv}} = V_0 \cdot \text{MLP}_{\text{ocv}}\big([\text{SOC}_{\text{neural}}[k], \tanh(I[k] / 2.0)]\big)$
- $\text{SOC}_{\text{neural}}[k] = \text{MLP}_{\text{soc}}(\text{SOC}[k])$
- $V_{\text{pol}}[k] = \big(V_1[k] + V_2[k]\big) \cdot \Big(1.0 + 0.05 \cdot \text{MLP}_{\text{cond}}(\text{SOC}_{\text{neural}}[k])\Big)$
- $R_0 > 0$ is internal Ohmic resistance.

---

## 4. RG-SPA Sparse Parameter Adaptation Contract

### 4.1 Calibration Residual
For calibration trajectory $D_{\text{cal}}$ of length $T$:
$$r[t] = V_{\text{measured}}[t] - \hat{V}_{\text{predicted}}(t; \theta_s)$$

### 4.2 Parameter Sensitivity Metric
Let the calibration loss be $\mathcal{L}_{\text{cal}} = \frac{1}{T} \sum_{t=1}^T \ell_{\delta}(r[t])$, where $\ell_{\delta}$ is Huber / Smooth L1 loss.  
The first-order sensitivity score $s_j$ for each parameter $\theta_j \in \mathbb{R}^P$ ($P = 176$) is:
$$s_j = \frac{1}{T} \sum_{t=1}^T \left| \frac{\partial \mathcal{L}_{\text{cal}}}{\partial \theta_j} \right|_{\theta = \theta_s}$$

### 4.3 Top-k Binary Mask Formulation
Let $\pi$ be the permutation of parameter indices sorted in descending order of sensitivity: $s_{\pi(1)} \ge s_{\pi(2)} \ge \dots \ge s_{\pi(P)}$.  
For a given sparse parameter budget $k \in [1, P]$ (default $k = 25$):
$$M_j = \begin{cases} 1.0, & \text{if } j \in \{\pi(1), \pi(2), \dots, \pi(k)\} \\ 0.0, & \text{otherwise} \end{cases}$$

### 4.4 Anchor-Regularized Optimization
The target adapted parameter vector $\theta_t^*$ is obtained via:
$$\theta_t^* = \arg\min_{\Delta \theta} \left[ \mathcal{L}_{\text{cal}}(\theta_s + M \odot \Delta \theta) + \lambda_{\text{anchor}} \sum_{j=1}^P M_j \cdot (\Delta \theta_j)^2 \right]$$

Followed by mandatory gradient projection before optimizer step:
$$\nabla_{\theta} \mathcal{L} \leftarrow \nabla_{\theta} \mathcal{L} \odot M$$

*Contract Guarantee:* Unselected parameters ($M_j = 0$) are mathematically invariant: $\theta_{t, j} \equiv \theta_{s, j}$.

