# Mathematical and Physical Formulation Audit

**Audit Scope:** Continuous equations, discrete implementation, numerical stability, current sign convention, units, and RG-SPA algorithm formulation.

---

## 1. 2-RC Dynamic Circuit Equations

### 1.1 Continuous-Time Formulation
The physical governing differential equations for a dual-polarization (2-RC) battery cell model are:
$$\frac{dV_{\text{fast}}}{dt} = -\frac{V_{\text{fast}}}{R_1 C_1} + \frac{I(t)}{C_1} \quad (\tau_1 = R_1 C_1)$$
$$\frac{dV_{\text{slow}}}{dt} = -\frac{V_{\text{slow}}}{R_2 C_2} + \frac{I(t)}{C_2} \quad (\tau_2 = R_2 C_2)$$

### 1.2 Actual Code Implementation Inspection
In `custom_bms_pinn/models/unified_2rc_rg_spa_model.py` (lines 114–121):
```python
alpha1 = float(np.exp(-self.dt / (self.R1 * self.C1)))
alpha2 = float(np.exp(-self.dt / (self.R2 * self.C2)))

v1 = alpha1 * v1 + (1.0 - alpha1) * (u_t * self.R1)
v2 = alpha2 * v2 + (1.0 - alpha2) * (u_t * self.R2)
```

### 1.3 Mathematical Findings:
1. **Discrete Integration Method:**  
   The implementation uses the **exact analytical solution** of a linear first-order ODE under zero-order hold (piecewise-constant input $I[k]$):
   $$V_{\text{RC}}[k+1] = e^{-\Delta t / \tau} V_{\text{RC}}[k] + R \left(1 - e^{-\Delta t / \tau}\right) I[k]$$
   This is mathematically superior to Forward Euler ($V_{k+1} = V_k + \frac{\Delta t}{C}(I_k - \frac{V_k}{R})$), which suffers from numerical stiffness when $\Delta t > 2 \tau_1$.
2. **Current Sign Convention:**  
   $I > 0$ denotes discharge (positive current lowers terminal voltage via $V_1, V_2 > 0$ and Ohmic drop $I R_0$).  
   $I < 0$ denotes charge (negative current raises terminal voltage).  
   *Assessment:* Mathematically and physically consistent across all model classes.
3. **Parameter Stability:**  
   With $R_1 = 0.012\,\Omega, C_1 = 120\,\text{F} \implies \tau_1 = 1.44\,\text{s}$.  
   With $\Delta t = 1.0\,\text{s}$, $\alpha_1 = e^{-1.0/1.44} \approx 0.499 \in (0, 1)$, guaranteeing unconditional numerical stability (spectral radius $< 1$).

---

## 2. State of Charge (SOC) Calculation Audit

### 2.1 Continuous-Time Formulation
$$\text{SOC}(t) = \text{SOC}(0) - \frac{1}{Q_{\text{max}}} \int_0^t I(\tau)\, d\tau$$

### 2.2 Actual Code Implementation Inspection
In `custom_bms_pinn/models/unified_2rc_rg_spa_model.py` (lines 124–127):
```python
qb = qb - u_t * self.dt
soc_raw = torch.clamp(qb / self.Q_max, 0.0, 1.0)
soc_neural = self.mlp_soc(soc_raw.view(1, 1)).view(1)
```

### 2.3 Mathematical Findings & Risks:
1. **Coulomb Counting Accuracy:**  
   Rectangular Riemann integration ($q_b[k+1] = q_b[k] - I[k] \Delta t$) is exact for piecewise-constant sampled current profiles ($\Delta t = 1.0\,\text{s}$).
2. **Capacity Scale Discrepancy (CRITICAL FINDING):**  
   - In `custom_bms_pinn/simulation/run_custom_simulation.py`, `Lab1` has $Q_{\text{max}} = 650.0\,\text{C}$, whereas `ISRO_LEO` and `DST_Stress` use $Q_{\text{max}} = 8000.0\,\text{C}$.  
   - *Issue:* $650\,\text{C}$ corresponds to only $\approx 0.18\,\text{Ah}$, which is the discharge window of a single cycle slice in `Lab1.csv`, not the full cell nominal capacity ($2.2\,\text{Ah} \approx 7920\,\text{C}$).  
   - *Risk:* If a model trained with $Q_{\text{max}} = 650\,\text{C}$ is evaluated on a full discharge cycle (e.g. 1500 seconds), $q_b$ hits 0 at $t \approx 325\,\text{s}$, and `torch.clamp` clamps SOC to 0.0 for the remainder of the trajectory, artificially flattening downstream OCV dynamics.
3. **SOC Clipping Behavior:**  
   `torch.clamp(qb / self.Q_max, 0.0, 1.0)` prevents out-of-bounds inputs to `mlp_soc`, but **can mask capacity estimation errors**. When $Q_{\text{max}}$ is underestimated, the gradient $\frac{\partial \text{soc\_raw}}{\partial q_b} = 0$ when clamped, causing gradient vanishing.

---

## 3. Terminal Voltage Equation Audit

### 3.1 Physics Formulation
$$V_{\text{terminal}}(t) = V_{\text{ocv}}\big(\text{SOC}(t), I(t)\big) - V_{\text{fast}}(t) - V_{\text{slow}}(t) - I(t) \cdot R_0$$

### 3.2 Actual Code Implementation Inspection
In `custom_bms_pinn/models/unified_2rc_rg_spa_model.py` (lines 131–138):
```python
cond = self.mlp_cond(soc_neural.view(1, 1)).view(1)
pol_adj = (v1 + v2) * (1.0 + 0.05 * cond)

ocv_in = torch.cat([soc_neural, torch.tanh(u_t / 2.0)]).view(1, 2)
v_ocv = (self.mlp_ocv(ocv_in).view(1) * self.V0)

v_term = v_ocv - pol_adj - (u_t * torch.abs(self.R0))
```

### 3.3 Mathematical Findings:
1. **Ohmic Drop Enforcement:**  
   `torch.abs(self.R0)` guarantees that internal resistance cannot become negative during unconstrained gradient descent, preventing non-physical anti-dissipative power generation.
2. **Polarization Conductance Modulation:**  
   $pol\_adj = (V_1 + V_2) \cdot (1 + 0.05 \cdot g(\text{SOC}))$. The multiplicative factor $1 + 0.05 g$ is an empirical scaling on the 2-RC polarization voltages. While it adds neural flexibility, it deviates slightly from standard 2-RC state equations.
3. **OCV Directional Saturation:**  
   Passing $\tanh(u_t / 2.0)$ into `mlp_ocv` provides the network with dynamic current polarity (charge vs. discharge overpotential hysteresis), consistent with electrochemical phase-transition models.

---

## 4. RG-SPA Adaptation Algorithm Audit

### 4.1 Parameter Counting Verification (Stated: 25 / 176 = 14.2%)
Checking the architecture of `Battery2RC_PINN`:
- `self.R0`: $1 \times 1 = 1$ parameter (scalar tensor)
- `mlp_soc`:
  - `Linear(1, 4)`: $1 \times 4 + 4 = 8$
  - `Linear(4, 1)`: $4 \times 1 + 1 = 5$
  - Subtotal: $13$ parameters
- `mlp_ocv`:
  - `Linear(2, 8)`: $2 \times 8 + 8 = 24$
  - `Linear(8, 8)`: $8 \times 8 + 8 = 72$
  - `Linear(8, 1)`: $8 \times 1 + 1 = 9$
  - Subtotal: $105$ parameters
- `mlp_cond`:
  - `Linear(1, 8)`: $1 \times 8 + 8 = 16$
  - `Linear(8, 4)`: $8 \times 4 + 4 = 36$
  - `Linear(4, 1)`: $4 \times 1 + 1 = 5$
  - Subtotal: $57$ parameters

$$\text{Total Parameters } P = 1 + 13 + 105 + 57 = 176 \text{ parameters}$$

**Ratio Calculation:**
$$\frac{k}{P} = \frac{25}{176} = 0.142045 \implies \mathbf{14.2\%}$$
*Audit Verdict:* **Mathematically Verified.** The code accurately selects exactly $k=25$ scalar weights across all layers.

### 4.2 Sensitivity Formulation:
In `custom_bms_pinn/models/unified_2rc_rg_spa_model.py` (lines 173–193):
$$s_j = \left| \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial \theta_j} \right|$$
Gradients are accumulated over the calibration trajectory, ranked in descending order, and the Top-25 indices are assigned $M_j = 1.0$, with all others $M_j = 0.0$.

### 4.3 Anchor Regularization & Masked Updates:
In `custom_bms_pinn/models/unified_2rc_rg_spa_model.py` (lines 220–235):
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}} + \lambda_{\text{anchor}} \sum_{j} M_j \cdot (\theta_j - \theta_{s, j})^2$$
Followed by in-place gradient masking:
```python
param.grad.data.mul_(self.active_mask[name])
```
*Audit Verdict:* **Mathematically Sound.** The gradient masking ensures that inactive weights ($\theta_j$ where $M_j = 0$) receive zero gradient update, strictly preserving their pre-trained source values throughout adaptation.

