# Paper B Analysis: BattNN

**Paper Title:** Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis  
**Authors:** Fujin Wang, Quanquan Zhi, Zhibin Zhao, Zhi Zhai, Yingkai Liu, Huan Xi, Shibin Wang, Xuefeng Chen  
**Journal:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), Vol. 36, No. 1, January 2025  
**DOI:** 10.1109/TNNLS.2023.3329368  
**Author Repository:** `https://github.com/wang-fujin/BattNN`  

---

## 1. Research Objective
Lithium-ion batteries in critical missions (UAVs, satellites, EVs) require precise End-of-Discharge (EOD) prediction under arbitrary, fluctuating current profiles.
- Purely empirical data-driven models (LSTMs, CNNs) are black-boxes and require thousands of training points.
- Electrochemical models (P2D, SPM) require high computational power and solve complex partial differential equations (PDEs).
- BattNN designs an Equivalent Circuit Model (ECM) directly into the neural network architecture so that every recurrent forward propagation step is physically interpretable, adheres strictly to Kirchhoff's laws, uses only **175 learnable parameters**, and achieves high precision with as few as **30 training samples**.

---

## 2. Battery Equivalent Circuit Model (ECM) Topology

The ECM adopted by BattNN (Fig. 7, Page 5) consists of:
- **Bulk capacitor $C_b$:** Stores charge $q_b$, produces the Open-Circuit Voltage $V_b$.
- **Surface overpotential branch ($R_{sp} \parallel C_{sp}$):** Fast charge transfer and overpotential drop $V_{sp}$.
- **Diffusion overpotential branch ($R_s \parallel C_s$):** Mass transport polarization voltage drop $V_s$.
- **Parasitic parallel resistance $R_p$:** Captures self-discharge and leakage current $I_p$.

### State Variables (Hidden Physical State)
At time step $t$, the state vector is:
$$x(t) = \begin{bmatrix} q_b(t) \\ q_{sp}(t) \\ q_s(t) \end{bmatrix}$$
Where:
- $q_b(t)$: Stored bulk charge [Coulombs / As]
- $q_{sp}(t)$: Stored surface charge [Coulombs / As]
- $q_s(t)$: Stored diffusion capacitor charge [Coulombs / As]

---

## 3. Mathematical Equations (Page 5–6)

### 3.1 Terminal Voltage
$$V(t) = V_b(t) - V_{sp}(t) - V_s(t) \quad \text{(Eq. 1)}$$

Where:
$$V_b = \frac{q_b}{C_b} \quad \text{(Eq. 3)}$$
$$V_{sp} = \frac{q_{sp}}{C_{sp}} \quad \text{(Eq. 4)}$$
$$V_s = \frac{q_s}{C_s} \quad \text{(Eq. 5)}$$

### 3.2 State of Charge (SOC)
$$\sigma(t) = 1 - \frac{q_{\max} - q_b(t)}{C_{\max}} \quad \text{(Eq. 2)}$$

### 3.3 Governing Differential Equations (KCL & KVL)
$$\frac{dq_b}{dt} = \dot{q}_b = -I_b \quad \text{(Eq. 8)}$$
$$\frac{dq_{sp}}{dt} = \dot{q}_{sp} = I_{sp} \quad \text{(Eq. 9)}$$
$$\frac{dq_s}{dt} = \dot{q}_s = I_s \quad \text{(Eq. 10)}$$

Currents in each branch:
$$V_p = V_b - V_{sp} - V_s \quad \text{(Eq. 6)}$$
$$I_p = \frac{V_p}{R_p} \quad \text{(Eq. 11)}$$
$$I_b = I_p + I(t) \quad \text{(Eq. 12)}$$
$$I_{sp} = I_b - \frac{V_{sp}}{R_{sp}} \quad \text{(Eq. 13)}$$
$$I_s = I_b - \frac{V_s}{R_s} \quad \text{(Eq. 14)}$$

---

## 4. Proposed BattNN Architecture (Page 6–7)

Instead of analytically guessing polynomial functions for nonlinear terms, three compact Multi-Layer Perceptrons (MLPs) learn the parameters:

1. **Sub-network $f_1(\cdot)$ — SOC Estimator:**
   $$\sigma = f_1(q_b)$$
   - Structure: `Linear(1 -> 4)` $\to$ `Linear(4 -> 1)` $\to$ `Sigmoid()`
   - Parameter count: $1 \times 4 + 4 + 4 \times 1 + 1 = 13$ parameters.

2. **Sub-network $f_2(\cdot)$ — OCV Estimator:**
   $$V_b = f_2(q_b, \sigma) \cdot V_0$$
   - Structure: `Linear(2 -> 8)` $\to$ `ReLU()` $\to$ `Linear(8 -> 8)` $\to$ `ReLU()` $\to$ `Linear(8 -> 1)` $\to$ `Sigmoid()`
   - Parameter count: $(2 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 1 + 1) = 24 + 72 + 9 = 105$ parameters.
   - Scaled by nominal fully-charged voltage $V_0$.

3. **Sub-network $f_3(\cdot)$ — Reciprocal Resistance Estimator:**
   $$\frac{1}{R_{sp}} = f_3(\sigma)$$
   - Structure: `Linear(1 -> 8)` $\to$ `ReLU()` $\to$ `Linear(8 -> 4)` $\to$ `ReLU()` $\to$ `Linear(4 -> 1)` $\to$ `ReLU()`
   - Parameter count: $(1 \times 8 + 8) + (8 \times 4 + 4) + (4 \times 1 + 1) = 16 + 36 + 5 = 57$ parameters.
   - **Why $1/R_{sp}$?** In Eq. 13, $I_{sp} = I_b - V_{sp} / R_{sp}$. Directly predicting $R_{sp}$ leads to division by small numbers and exploding gradients. Predicting conductance ($1/R_{sp}$) ensures smooth, stable gradients!

**Total Learnable Parameters:** $13 + 105 + 57 = 175$ parameters!

---

## 5. Loss Functions & Training (Page 7)

### 5.1 Weighted Smooth MAE ($L_{\text{wMAE}}$)
$$L_{\text{wMAE}} = \frac{1}{n} \sum_{i=1}^n w_i l_i \quad \text{(Eq. 19)}$$

Where $l_i$ is the Smooth L1 / Huber loss ($\beta = 0.1$):
$$l_i = \begin{cases} \frac{0.5(v_i - \hat{v}_i)^2}{\beta}, & |v_i - \hat{v}_i| < \beta \\ |v_i - \hat{v}_i| - 0.5\beta, & \text{otherwise} \end{cases}$$

And weights $w = [w_1, \dots, w_n]$ linearly decrease from $1.0$ down to $0.2$:
$$w = \text{linspace}(n/5, 1, n) / (n/5) \quad \text{(higher weight on early time-steps)}$$

### 5.2 Physical Boundary Loss ($L_{\text{be}}$)
$$L_{\text{be}} = \frac{1}{2n} \sum_{i=1}^n \left( \text{ReLU}(\hat{v}_i - V_0) + \text{ReLU}(V_{\text{EOD}} - \hat{v}_i) \right) \quad \text{(Eq. 22)}$$

Total Loss:
$$L = L_{\text{wMAE}} + L_{\text{be}} \quad \text{(Eq. 23)}$$

---

## 6. Datasets & Experimental Conditions (Page 3–5)
1. **Lab Dataset:**
   - Cells: 18650 Li-ion cells (LIShen $\text{LiNi}_{0.5}\text{Co}_{0.2}\text{Mn}_{0.3}\text{O}_2$, 2000 mAh).
   - Test rig: ACTS-5V10A-GGS-D cycler, sampling $\Delta t = 1$ s.
   - Profile: Random integers $[2, 8]$ A for random durations $[2, 6]$ min, discharge down to 3.0 V cut-off.
2. **NASA Ames Random Walk Dataset:**
   - Cells: RW3, RW4, RW5, RW6 (18650, charged to 4.2 V, discharged with random walk current between 0.5 A and 4.0 A down to 3.2 V).
3. **NASA Prognostics Synthetic SimData:**
   - Generated with NASA Prognostics Model Library `BatteryCircuit`.

---

## 7. Reported Baseline Results (Table III, Page 9)

| Dataset | Cell | BattNN MAE (V) | BattNN MAPE | BattNN RMSE (V) | LSTM MAE (V) | CNN MAE (V) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Lab** | 1 | 0.0424 | 0.0122 | 0.0554 | 0.1728 | 0.2772 |
| **Lab** | 2 | 0.0424 | 0.0123 | 0.0553 | 0.1785 | 0.2826 |
| **Lab** | 3 | 0.0381 | 0.0110 | 0.0491 | 0.1850 | 0.2331 |
| **Lab** | 4 | 0.0360 | 0.0102 | 0.0449 | 0.1850 | 0.2777 |
| **NASA** | RW3 | 0.0362 | 0.0102 | 0.0468 | 0.1400 | 0.1867 |
| **NASA** | RW4 | 0.0401 | 0.0113 | 0.0504 | 0.1008 | 0.2191 |
| **Sim** | Sim | 0.0202 | 0.0061 | 0.0251 | 0.0809 | 0.1471 |

---

## 8. Reproduction Risks & Limitations
- **Hyperparameter Sensitivity:** Fixed parameters $R_p, R_s, C_{sp}, C_s, V_0$ must match the specific cell configuration.
- **Initial State Sensitivity:** The initial state vector $x_0 = [q_b(0), q_{sp}(0), q_s(0)]$ represents a fully charged cell and must be correctly scaled.
