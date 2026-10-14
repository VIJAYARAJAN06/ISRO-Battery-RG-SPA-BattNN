# BattNN: Equation-to-Code Traceability Audit

This document traces every physical equation from Paper B (*"Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis"*, Wang et al., IEEE TNNLS 2025) directly to its source code implementation, units, assumptions, and validation tests.

---

## 1. Traceability Matrix

| Eq # | Mathematical Formula | Physical Meaning | Code Function / Line | Hand-Calculable Case | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Eq. (1)** | $V = V_b - V_{sp} - V_s$ | Terminal voltage equals Open-Circuit Voltage ($V_b$) minus surface overpotential ($V_{sp}$) minus diffusion overpotential ($V_s$). | `src/models/batt_nn.py:forward_step()` and `references/BattNN/BattNN.py:output()` | If $V_b = 4.0\,\text{V}$, $V_{sp} = 0.1\,\text{V}$, $V_s = 0.05\,\text{V}$, then $V_t = 3.85\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (2)** | $\sigma = 1 - \frac{q_{\max} - q_b}{C_{\max}}$ | Coulomb-counting state of charge ($\sigma \in [0, 1]$). Normalized charge remaining in bulk capacitor. | Approximated by sub-network $f_1(q_b)$ (`src/models/batt_nn.py:self.f1_soc`) | If $q_b = q_{\max}$, then $\sigma = 1.0$ (Fully charged). If $q_b = 0$, $\sigma = 0.0$. | **VERIFIED, TESTED** |
| **Eq. (3)** | $V_b = q_b / C_b$ | Open-circuit potential of bulk capacitor storage. Non-linear with respect to SOC. | Predicted by sub-network $f_2([q_b, \sigma]) \cdot V_0$ (`src/models/batt_nn.py:self.f2_ocv`) | At full charge ($q_b = 8000$), $f_2 \to 1.0 \implies V_b = 4.2\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (4)** | $V_{sp} = q_{sp} / C_{sp}$ | Surface polarization overpotential across surface capacitance $C_{sp}$. | `Vsp = qsp / self.Csp` (`src/models/batt_nn.py:compute_dx()`) | If $q_{sp} = 4.0\,\text{As}$, $C_{sp} = 40.0\,\text{F}$, then $V_{sp} = 0.1\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (5)** | $V_s = q_s / C_s$ | Diffusion overpotential across mass transport capacitance $C_s$. | `Vs = qs / self.Cs` (`src/models/batt_nn.py:compute_dx()`) | If $q_s = 80.0\,\text{As}$, $C_s = 800.0\,\text{F}$, then $V_s = 0.1\,\text{V}$. | **VERIFIED, TESTED** |
| **Eq. (6)** | $V_p = V_b - V_{sp} - V_s$ | Internal node driving potential across parasitic resistance $R_p$. | `Vp = Vb - Vsp - Vs` (`src/models/batt_nn.py:compute_dx()`) | Matches terminal voltage before series resistance drop. | **VERIFIED, TESTED** |
| **Eq. (8)** | $\dot{q}_b = -I_b$ | Rate of depletion of bulk charge equals total bulk current drawn. | `dqb = -ib` (`src/models/batt_nn.py:compute_dx()`) | Constant $I_b = 2.0\,\text{A}$ for $1\,\text{s} \implies \Delta q_b = -2.0\,\text{C}$. | **VERIFIED, TESTED** |
| **Eq. (9)** | $\dot{q}_{sp} = I_{sp}$ | Charge accumulation on surface capacitor from branch current $I_{sp}$. | `dqsp = isp` (`src/models/batt_nn.py:compute_dx()`) | Positive branch current charges polarization capacitor. | **VERIFIED, TESTED** |
| **Eq. (10)** | $\dot{q}_s = I_s$ | Charge accumulation on diffusion capacitor from branch current $I_s$. | `dqs = i_s` (`src/models/batt_nn.py:compute_dx()`) | Slower mass transport accumulation. | **VERIFIED, TESTED** |
| **Eq. (11)** | $I_p = V_p / R_p$ | Parasitic self-discharge / leakage current. | `ip = Vp / self.Rp` (`src/models/batt_nn.py:compute_dx()`) | $V_p = 4.0\,\text{V}, R_p = 6000\,\Omega \implies I_p = 0.67\,\text{mA}$. | **VERIFIED, TESTED** |
| **Eq. (12)** | $I_b = I_p + I$ | Kirchhoff's Current Law at main junction: bulk current is load current plus parasitic leakage. | `ib = u + ip` (`src/models/batt_nn.py:compute_dx()`) | If load $I = 2.0\,\text{A}$ and $I_p = 0.001\,\text{A}$, $I_b = 2.001\,\text{A}$. | **VERIFIED, TESTED** |
| **Eq. (13)** | $I_{sp} = I_b - \frac{V_{sp}}{R_{sp}}$ | Current charging surface capacitor: total bulk current minus resistive bypass. | `isp = ib - Vsp * inv_rsp` (`src/models/batt_nn.py:compute_dx()`) | Uses learned conductance $1/R_{sp}$ directly. | **VERIFIED, TESTED** |
| **Eq. (14)** | $I_s = I_b - \frac{V_s}{R_s}$ | Current charging diffusion capacitor: bulk current minus resistive bypass. | `i_s = ib - Vs / self.Rs` (`src/models/batt_nn.py:compute_dx()`) | Fixed $R_s = 1.0\,\Omega \implies I_s = I_b - V_s$. | **VERIFIED, TESTED** |
| **Eq. (16)** | $\sigma = f_1(q_b)$ | Sub-network 1: Maps charge $q_b \to \text{SOC}$. | `src/models/batt_nn.py:self.f1_soc` (`Linear(1,4)` $\to$ `Linear(4,1)` $\to$ `Sigmoid()`) | Output bounded strictly in $[0, 1]$. Parameter count = 13. | **VERIFIED, TESTED** |
| **Eq. (17)** | $V_b = f_2(q_b, \sigma) \cdot V_0$ | Sub-network 2: Maps $[q_b, \sigma] \to \text{OCV}$. | `src/models/batt_nn.py:self.f2_ocv` (`Linear(2,8)` $\to$ `Linear(8,8)` $\to$ `Linear(8,1)` $\to$ `Sigmoid()`) | Output scaled by $V_0 = 4.2\,\text{V}$. Parameter count = 105. | **VERIFIED, TESTED** |
| **Eq. (18)** | $\frac{1}{R_{sp}} = f_3(\sigma)$ | Sub-network 3: Maps $\text{SOC} \to$ surface conductance. | `src/models/batt_nn.py:self.f3_inv_rsp` (`Linear(1,8)` $\to$ `Linear(8,4)` $\to$ `Linear(4,1)` $\to$ `ReLU()`) | Non-negative conductance avoids gradient explosion. Parameter count = 57. | **VERIFIED, TESTED** |
| **Eq. (19-20)** | $L_{\text{wMAE}} = \frac{1}{n} \sum w_i l_i$ | Weighted smooth MAE loss with descending weights. | `src/loss.py:WeightedSmoothMAELoss` | Early steps receive weight $1.0$; step $n$ receives weight $0.2$. | **VERIFIED, TESTED** |
| **Eq. (22)** | $L_{\text{be}} = \text{ReLU}(\hat{v} - V_0) + \text{ReLU}(V_{\text{EOD}} - \hat{v})$ | Physical boundary loss. | `src/loss.py:BatteryBoundaryLoss` | Zero violation if $3.2 \le \hat{v} \le 4.2$. | **VERIFIED, TESTED** |

---

## 2. Parameter Budget Verification
Total learnable parameters in BattNN:
- Sub-network $f_1$: $(1 \times 4 + 4) + (4 \times 1 + 1) = 8 + 5 = \mathbf{13}$
- Sub-network $f_2$: $(2 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 1 + 1) = 24 + 72 + 9 = \mathbf{105}$
- Sub-network $f_3$: $(1 \times 8 + 8) + (8 \times 4 + 4) + (4 \times 1 + 1) = 16 + 36 + 5 = \mathbf{57}$
- **Total Trainable Parameters:** $13 + 105 + 57 = \mathbf{175}$ (Exact match to Paper B, Table I and Table V).
