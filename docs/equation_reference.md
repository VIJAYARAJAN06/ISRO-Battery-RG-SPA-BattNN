# Mathematical Equation & Symbol Reference Guide

This reference guide maps every physical variable, mathematical equation, and unit across both research papers to ensure full consistency between Python, PyTorch, and MATLAB implementations.

---

## 1. Physical Units & SI Conventions

| Quantity | Symbol | SI Unit | Representation in Code |
| :--- | :--- | :--- | :--- |
| **Time** | $t$ | Seconds ($\text{s}$) | `dt`, `t` |
| **Terminal Voltage** | $V$ or $V_t$ | Volts ($\text{V}$) | `V`, `voltage`, `pred_V` |
| **Open-Circuit Voltage (OCV)** | $V_b$ | Volts ($\text{V}$) | `Vb` |
| **Discharge Current** | $I$ | Amperes ($\text{A}$) | `I`, `current`, `u` |
| **Bulk Charge** | $q_b$ | Coulombs ($\text{C}$) or $\text{A}\cdot\text{s}$ | `qb` |
| **State of Charge (SOC)** | $\sigma$ or $\xi$ | Dimensionless ($0.0 \to 1.0$) | `SOC`, `soc` |
| **Capacitances** | $C_b, C_1, C_2, C_s, C_{sp}$ | Farads ($\text{F}$) | `Cb`, `C1`, `C2`, `Cs`, `Csp` |
| **Resistances** | $R_0, R_1, R_2, R_s, R_p, R_{sp}$ | Ohms ($\Omega$) | `R0`, `R1`, `R2`, `Rs`, `Rp`, `Rsp` |
| **Conductance** | $1/R$ | Siemens ($\text{S}$ or $\Omega^{-1}$) | `inv_R`, `1/R` |

---

## 2. Paper B (BattNN) Equation Mapping

| Equation | Math Formula | Python / PyTorch Code | MATLAB Equivalent |
| :--- | :--- | :--- | :--- |
| **Eq. (1): Terminal Voltage** | $V = V_b - V_{sp} - V_s$ | `V = Vb - Vsp - Vs` | `V = Vb - Vsp - Vs;` |
| **Eq. (3): Bulk Voltage** | $V_b = q_b / C_b$ | `Vb = self.f(torch.cat([qb, SOC], dim=1)) * self.V0` | `Vb = f_OCV(qb, SOC);` |
| **Eq. (4): Surface Voltage** | $V_{sp} = q_{sp} / C_{sp}$ | `Vsp = x[:, 1].view(-1, 1) / self.Csp` | `Vsp = q_sp / Csp;` |
| **Eq. (5): Diffusion Voltage** | $V_s = q_s / C_s$ | `Vs = x[:, 2].view(-1, 1) / self.Cs` | `Vs = q_s / Cs;` |
| **Eq. (8): Charge Deriv $\dot{q}_b$** | $\dot{q}_b = -I_b$ | `dqb = -ib` | `dq_b = -i_b;` |
| **Eq. (9): Surface Deriv $\dot{q}_{sp}$**| $\dot{q}_{sp} = I_{sp}$ | `dqsp = isp` | `dq_sp = i_sp;` |
| **Eq. (10): Diffusion Deriv $\dot{q}_s$**| $\dot{q}_s = I_s$ | `dqs = i_s` | `dq_s = i_s;` |
| **Eq. (11): Parasitic Current** | $I_p = V_p / R_p$ | `ip = Vp / self.Rp` | `ip = Vp / Rp;` |
| **Eq. (12): Bulk Current** | $I_b = I + I_p$ | `ib = u + ip` | `ib = I + ip;` |
| **Eq. (13): Surface Current** | $I_{sp} = I_b - V_{sp}/R_{sp}$ | `isp = ib - Vsp * Rsp_inv` | `isp = ib - Vsp * (1/Rsp);` |
| **Eq. (14): Diffusion Current** | $I_s = I_b - V_s / R_s$ | `i_s = ib - Vs / self.Rs` | `is = ib - Vs / Rs;` |
| **Eq. (19): Smooth Loss** | $l_i = \text{Huber}(v_i, \hat{v}_i, \beta=0.1)$ | `torch.where(diff < beta, 0.5 * diff**2 / beta, diff - 0.5 * beta)` | `huber_loss(v, v_hat, beta)` |
| **Eq. (22): Boundary Loss** | $L_{\text{be}} = \text{ReLU}(\hat{v} - V_0) + \text{ReLU}(V_{\text{EOD}} - \hat{v})$ | `torch.mean(F.relu(pred - V0) + F.relu(VEOD - pred))` | `mean(max(0, pred-V0) + max(0, VEOD-pred))` |

---

## 3. Paper A (NeuroECM) Equation Mapping

| Equation | Math Formula | Python / PyTorch Code | MATLAB Equivalent |
| :--- | :--- | :--- | :--- |
| **Eq. (1): Terminal Voltage** | $V_t = V_b - I R_0 - V_1 - V_2$ | `Vt = Vb - I * R0 - V1 - V2` | `Vt = Vb - I*R0 - V1 - V2;` |
| **Eq. (5): SOC via Coulomb** | $\xi(t) = \xi(0) - \frac{1}{C_b} \int I dt$ | `soc = soc_0 - cumtrapz(I, t) / Cb` | `soc = soc_0 - cumtrapz(t, I) / Cb;` |
| **Eq. (3, 4): RC Discrete Step** | $V_k = V_{k-1} e^{-\Delta t / (RC)} + R I (1 - e^{-\Delta t / (RC)})$ | Discrete zero-order hold state update | Standard discrete ECM recurrence |
| **Eq. (12): wMAE Loss** | $L_{\text{wMAE}} = \frac{1}{n} \sum w_i L_i$ | Weighted smooth L1 loss | Custom loss calculation |
