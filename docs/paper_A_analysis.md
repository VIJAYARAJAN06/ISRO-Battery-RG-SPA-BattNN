# Paper A Analysis: NeuroECM

**Paper Title:** NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-ion Battery  
**Authors:** Souris Sahu, Sirjan Acharya, Rashi Dutt, Amit Acharyya  
**Affiliation:** AESICD Laboratory, Dept. of EE, IIT Hyderabad, Telangana, India  
**Conference:** 2025 23rd IEEE Interregional NEWCAS Conference (NEWCAS), pp. 626–630  
**DOI:** 10.1109/NEWCAS64648.2025.11106964  

---

## 1. Research Objective
Estimate both State-of-Charge (SOC) and battery terminal voltage $V_t(t)$ dynamically:
- Use an **LSTM network** to map historical current sequences directly to SOC ($\xi(t)$).
- Use compact **MLP sub-networks** constrained by equivalent circuit physics to predict Open-Circuit Voltage ($V_b$) and dynamic resistance parameter ($1/R_1$).
- Optimize training using a **Weighted Smooth Mean Absolute Error ($L_{\text{wMAE}}$)** loss function combined with physical voltage boundary constraints ($L_{\text{boundary}}$).

---

## 2. Battery Equivalent Circuit Model (ECM) Topology

The paper uses a standard **2-RC Network Model** (Fig. 1, Page 2):
- **Ohmic resistance $R_0$:** Instantaneous voltage drop across electrolyte and contacts.
- **First RC pair ($R_1 \parallel C_1$):** Short-term electrochemical charge transfer and electric double-layer dynamics.
- **Second RC pair ($R_2 \parallel C_2$):** Long-term solid-state diffusion and mass transport dynamics.
- **Bulk capacitor $C_b$:** Total charge capacity reservoir.

### Terminal Voltage Equation
$$V_t(t) = V_b(t) - I(t)R_0 - V_1(t) - V_2(t) \quad \text{(Eq. 1)}$$

Where:
$$V_b(t) = \frac{1}{C_b} \int_0^t I(\tau) d\tau \quad \text{(Eq. 2)}$$
$$V_1(t) = \frac{1}{C_1} \int_0^t I_1(\tau) d\tau \quad \text{(Eq. 3)}$$
$$V_2(t) = \frac{1}{C_2} \int_0^t I_2(\tau) d\tau \quad \text{(Eq. 4)}$$

### SOC Definition (Coulomb Counting)
$$\xi(t) = \xi(0) + \frac{1}{C_b} \int_0^t I(\tau) d\tau \quad \text{(Eq. 5)}$$

---

## 3. Proposed Neural Network Fusion Architecture

### 3.1 Stage 1: LSTM for SOC Estimation
$$\xi(t) = g_1(I, t) \quad \text{(Eq. 8)}$$
- **Input Size:** 2 ($[I(t), t]$)
- **Hidden Size:** 128
- **Number of Layers:** 4
- **Output:** Scalar SOC $\in [0, 1]$
- **Optimizer:** Adam ($\text{lr} = 0.00015$)
- **Loss:** Standard MSE loss over 100 epochs.

### 3.2 Stage 2: MLP Sub-Networks for ECM Parameters
1. **$g_2(I, \xi(t)) \to V_b(t)$ (OCV Network):**
   - Layer 1: `Linear(2 -> 8)` + `ReLU()`
   - Layer 2: `Linear(8 -> 8)` + `ReLU()`
   - Layer 3: `Linear(8 -> 1)` + `Sigmoid()`
   - Scaled to nominal voltage $V_0$.

2. **$g_3(\xi(t)) \to \frac{1}{R_1}$ (Reciprocal Resistance Network):**
   - Layer 1: `Linear(1 -> 8)` + `ReLU()`
   - Layer 2: `Linear(8 -> 4)` + `ReLU()`
   - Layer 3: `Linear(4 -> 1)` + `ReLU()`
   - **Why $1/R_1$?** Following Wang et al., predicting the conductance ($1/R_1$) directly prevents gradient explosion when $R_1 \to 0$.

### 3.3 Fixed Swept Parameters (Page 4)
The authors perform an empirical sweep and fix:
- $R_0 = 0.05\,\Omega$
- $R_2 = 0.008\,\Omega$
- $C_1 = 280\,\text{F}$
- $C_2 = 16\,\text{F}$

---

## 4. Loss Function Formulation (Page 3)

### 4.1 Weighted Smooth MAE ($L_{\text{wMAE}}$)
$$L_{\text{wMAE}} = \frac{1}{n} \sum_{i=1}^n w_i L_i \quad \text{(Eq. 12)}$$
Where $L_i$ is the Huber / Smooth L1 loss with threshold $\zeta = 0.1$:
$$L_i = \begin{cases} \frac{(u_i - \hat{u}_i)^2}{2\zeta}, & |u_i - \hat{u}_i| < \zeta \\ |u_i - \hat{u}_i| - \frac{\zeta}{2}, & \text{otherwise} \end{cases} \quad \text{(Eq. 13)}$$
Weights $w$ are linearly spaced in descending order from 1.0 down to 0.2:
$$w = \text{linspace}(n/5, 1, n) / (n/5)$$

### 4.2 Boundary Loss ($L_{\text{boundary}}$)
$$L_{\text{boundary}} = \sum_{i=1}^n \max(0, U_{\text{EOD}} - u_i) + \sum_{i=1}^n \max(0, u_i - U_0) \quad \text{(Eq. 14)}$$
Total loss:
$$L = L_{\text{wMAE}} + L_{\text{boundary}} \quad \text{(Eq. 15)}$$

---

## 5. Experimental Setup & Reported Results

- **Battery Cell:** LG 18650 Li-ion cells, nominal capacity $2\,\text{Ah}$.
- **Cycler:** Biologic BCS815 series cycler at room temperature.
- **Discharge Profile:** Random currents between $2\,\text{A}$ and $6\,\text{A}$, random pulse durations $2$ to $6\,\text{min}$, sampled every $8\,\text{s}$, down to $3.0\,\text{V}$ cut-off.
- **Sequence Length:** 100 to 250 samples per cycle. First 60 samples used for MLP training.
- **Split:** 80% train, 20% test.

### Reported Testing Errors (Table III, Page 4)
- **LSTM (SOC Estimation):**
  - $\text{MAE} = 0.03963$
  - $\text{RMSE} = 0.04720$
- **MLP (Terminal Voltage Prediction):**
  - $\text{MAE} = 0.04592\,\text{V}$
  - $\text{RMSE} = 0.05814\,\text{V}$

---

## 6. Reproduction Limitations & Risks
1. **Proprietary Data:** The authors did not release their BioLogic BCS815 raw cycle files or code publicly.
2. **Data Pipeline Strategy:** Because the cycling protocol (random pulses $[2, 6]\,\text{A}$, durations $[2, 6]\,\text{min}$, cutoff $3.0\,\text{V}$) closely mirrors the Wang et al. (Paper B) 18650 dataset, we will:
   - First validate Paper B on its exact author dataset.
   - For Paper A, train its two-stage LSTM + MLP fusion architecture on the identical physical conditions and clearly document the experiment as an alternative validated dataset test.
