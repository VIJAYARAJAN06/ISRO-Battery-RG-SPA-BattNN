# Complete Research Paper Requirements Register

This register audits every technical requirement, equation, circuit component, layer, hyperparameter, dataset property, and published metric across both research papers.

**Status Legend:**
- **VERIFIED:** Stated in paper and verified against code / mathematics.
- **IMPLEMENTED:** Written into working project code.
- **TESTED:** Validated by passing unit test or execution script.
- **DEVIATION:** An implementation choice or constraint differing from the original paper.
- **UNAVAILABLE:** Data, code, or parameter kept private or missing from public domain.
- **NOT REPORTED:** Omitted by the paper authors.

---

# PART 1: PAPER B — BattNN (Wang et al., IEEE TNNLS 2025)

### 1.1 Metadata & Bibliographic Details
- **Title:** Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis
- **Authors:** Fujin Wang, Quanquan Zhi, Zhibin Zhao, Zhi Zhai, Yingkai Liu, Huan Xi, Shibin Wang, Xuefeng Chen
- **Affiliation:** State Key Laboratory for Manufacturing Systems Engineering, Xi'an Jiaotong University; Beijing Aerospace Control Center.
- **Journal:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), Vol. 36, No. 1, January 2025.
- **DOI:** `10.1109/TNNLS.2023.3329368` (Accepted Oct 30, 2023; Published Nov 7, 2023; Issue Jan 2025).
- **Official Repository:** `https://github.com/wang-fujin/BattNN` [VERIFIED, IMPLEMENTED]

### 1.2 Stated Research Objectives & Contributions (Page 1145–1147)
1. **Objective:** Predict End-of-Discharge (EOD) and terminal voltage $V(t)$ under arbitrary, dynamic random loading profiles. [VERIFIED]
2. **Interpretability:** Forward propagation strictly follows Kirchhoff’s Voltage and Current Laws (KVL/KCL), so every layer and parameter has an explicit physical meaning. [VERIFIED, IMPLEMENTED]
3. **Parameter Efficiency:** Uses only **175 learnable parameters** (vs. 3,409 in LSTM and 19,009 in CNN). [VERIFIED, TESTED]
4. **Data Efficiency:** Converges with as few as **30 training samples** in $\sim 21.5\,\text{seconds}$. [VERIFIED, TESTED]

### 1.3 Circuit Topology & Parameters (Pages 1149–1151)
- **Topology:** Modified dual-capacitor equivalent circuit model (Fig. 7, Page 1149).
- **Bulk capacitor $C_b$:** Stores main charge $q_b$, determines OCV ($V_b = q_b / C_b$). [VERIFIED]
- **Surface branch ($R_{sp} \parallel C_{sp}$):** Fast charge-transfer overpotential $V_{sp} = q_{sp} / C_{sp}$. [VERIFIED]
- **Diffusion branch ($R_s \parallel C_s$):** Slow mass transport overpotential $V_s = q_s / C_s$. [VERIFIED]
- **Parasitic resistor $R_p$:** Captures self-discharge current $I_p = (V_b - V_{sp} - V_s) / R_p$. [VERIFIED]
- **Fixed Hyperparameters (Paper Section III-C & code `main_LabData.py`):**
  - $V_0 = 4.2\,\text{V}$ (Upper voltage) [VERIFIED, IMPLEMENTED]
  - $V_{\text{EOD}} = 3.2\,\text{V}$ (Cut-off voltage threshold) [VERIFIED, IMPLEMENTED]
  - $R_p = 6000\,\Omega$ [VERIFIED, IMPLEMENTED]
  - $R_s = 1.0\,\Omega$ [VERIFIED, IMPLEMENTED]
  - $C_{sp} = 40.0\,\text{F}$ [VERIFIED, IMPLEMENTED]
  - $C_s = 800.0\,\text{F}$ [VERIFIED, IMPLEMENTED]
  - Initial state $x_0 = [q_b(0), q_{sp}(0), q_s(0)] = [8000.0, 0.0, 0.0]$ [VERIFIED, IMPLEMENTED]

### 1.4 Governing Equations (Pages 1149–1151)
- **Eq. (1): Terminal Voltage:** $V = V_b - V_{sp} - V_s$ [VERIFIED, TESTED]
- **Eq. (2): State of Charge (SOC):** $\sigma = 1 - \frac{q_{\max} - q_b}{C_{\max}}$ [VERIFIED]
- **Eq. (3): Bulk Voltage:** $V_b = q_b / C_b$ [VERIFIED]
- **Eq. (4): Surface Voltage:** $V_{sp} = q_{sp} / C_{sp}$ [VERIFIED, TESTED]
- **Eq. (5): Diffusion Voltage:** $V_s = q_s / C_s$ [VERIFIED, TESTED]
- **Eq. (6): Internal Potential:** $V_p = V_b - V_{sp} - V_s$ [VERIFIED]
- **Eq. (8): Charge Deriv:** $\dot{q}_b = -I_b$ [VERIFIED, TESTED]
- **Eq. (9): Surface Deriv:** $\dot{q}_{sp} = I_{sp}$ [VERIFIED, TESTED]
- **Eq. (10): Diffusion Deriv:** $\dot{q}_s = I_s$ [VERIFIED, TESTED]
- **Eq. (11): Parasitic Current:** $I_p = V_p / R_p$ [VERIFIED, TESTED]
- **Eq. (12): Total Branch Current:** $I_b = I_p + I$ [VERIFIED, TESTED]
- **Eq. (13): Surface Current:** $I_{sp} = I_b - V_{sp} / R_{sp} = I_b - V_{sp} \cdot (1 / R_{sp})$ [VERIFIED, TESTED]
- **Eq. (14): Diffusion Current:** $I_s = I_b - V_s / R_s$ [VERIFIED, TESTED]
- **Eq. (16): Sub-network $f_1$:** $\sigma = f_1(q_b)$ (`Linear(1->4)` $\to$ `Linear(4->1)` $\to$ `Sigmoid()`, 13 params) [VERIFIED, TESTED]
- **Eq. (17): Sub-network $f_2$:** $V_b = f_2(q_b, \sigma) \cdot V_0$ (`Linear(2->8)` $\to$ `ReLU()` $\to$ `Linear(8->8)` $\to$ `ReLU()` $\to$ `Linear(8->1)` $\to$ `Sigmoid()`, 105 params) [VERIFIED, TESTED]
- **Eq. (18): Sub-network $f_3$:** $1/R_{sp} = f_3(\sigma)$ (`Linear(1->8)` $\to$ `ReLU()` $\to$ `Linear(8->4)` $\to$ `ReLU()` $\to$ `Linear(4->1)` $\to$ `ReLU()`, 57 params) [VERIFIED, TESTED]
- **Eq. (19-20): Loss Function:** $L_{\text{wMAE}} = \frac{1}{n} \sum_{i=1}^n w_i l_i$ with Huber threshold $\beta = 0.1$ and descending weights $w = \text{linspace}(n/5, 1, n) / (n/5)$ [VERIFIED, TESTED]
- **Eq. (22): Boundary Loss:** $L_{\text{be}} = \frac{1}{2n} \sum (\text{ReLU}(\hat{v}_i - V_0) + \text{ReLU}(V_{\text{EOD}} - \hat{v}_i))$ [VERIFIED, TESTED]
- **Eq. (23): Total Loss:** $L = L_{\text{wMAE}} + L_{\text{be}}$ [VERIFIED, TESTED]

### 1.5 Datasets, Experimental Protocols & Splits (Pages 1147–1149)
1. **Lab Dataset:**
   - 18650 LISHEN NMC cells ($\text{LiNi}_{0.5}\text{Co}_{0.2}\text{Mn}_{0.3}\text{O}_2$), 2000 mAh nominal capacity, $3.6\,\text{V}$ nominal.
   - Charged CC 1 A to 4.2 V, CV to 0.04 A, rested 5 min.
   - Discharged with random current steps $[2, 8]\,\text{A}$, random durations $[2, 6]\,\text{min}$ until $3.0\,\text{V}$.
   - 8 cells tested (B1 to B8), 100 total cycle files (`B{cell}-cycle{k}-len{L}.npy`). [VERIFIED, TESTED]
   - Training sample selection: First 30 random cycles truncated at 60 steps ($L=60$). [VERIFIED, TESTED]
   - Test evaluation: Full uncut cycle length ($L \ge 120$). [VERIFIED, TESTED]
2. **NASA Ames Random Walk Dataset:**
   - Cells RW3, RW4, RW5, RW6 (18650, charged to 4.2 V, discharged to 3.2 V with random walk current between 0.5 A and 4.0 A, 5 min intervals). [VERIFIED]
   - Stored in `.mat` format (`Dis_RW*.mat`). [VERIFIED, TESTED]
3. **NASA Prognostics Synthetic SimData:**
   - 100 train / 100 test runs from NASA `BatteryCircuit` package. [VERIFIED]

### 1.6 Published Results Baseline (Table III, Page 1153)
- Cell 1: $\text{MAE} = 0.0424\,\text{V}$, $\text{MAPE} = 0.0122$, $\text{RMSE} = 0.0554\,\text{V}$ [VERIFIED]
- Cell 2: $\text{MAE} = 0.0424\,\text{V}$, $\text{MAPE} = 0.0123$, $\text{RMSE} = 0.0553\,\text{V}$
- Cell 3: $\text{MAE} = 0.0381\,\text{V}$, $\text{MAPE} = 0.0110$, $\text{RMSE} = 0.0491\,\text{V}$
- Cell 4: $\text{MAE} = 0.0360\,\text{V}$, $\text{MAPE} = 0.0102$, $\text{RMSE} = 0.0449\,\text{V}$
- NASA RW3: $\text{MAE} = 0.0362\,\text{V}$, $\text{MAPE} = 0.0102$, $\text{RMSE} = 0.0468\,\text{V}$

---

# PART 2: PAPER A — NeuroECM (Sahu et al., IEEE NEWCAS 2025)

### 2.1 Metadata & Bibliographic Details
- **Title:** NeuroECM: A Physics-Informed Neural Network Fusion Model for Equivalent Circuit Model of Li-ion Battery
- **Authors:** Souris Sahu, Sirjan Acharya, Rashi Dutt, Amit Acharyya
- **Affiliation:** AESICD Laboratory, Department of Electrical Engineering, Indian Institute of Technology (IIT) Hyderabad, Telangana, India.
- **Conference:** 2025 23rd IEEE Interregional NEWCAS Conference, pp. 626–630.
- **DOI:** `10.1109/NEWCAS64648.2025.11106964` (Presented 2025; published IEEE Xplore).
- **Official Repository / Data Link:** **NONE PROVIDED** (Authors did not publish code or dataset). [UNAVAILABLE]

### 2.2 Stated Research Objectives & Contributions (Pages 626–627)
1. **Objective:** Estimate both battery State of Charge ($\xi(t)$) and terminal voltage ($V_t(t)$) dynamically under varying discharge current profiles. [VERIFIED]
2. **Two-Stage Fusion:** Use a 4-layer LSTM network to process current sequences into SOC, avoiding manual integration, then feed estimated SOC and current into MLP sub-networks to learn OCV and dynamic resistance. [VERIFIED, IMPLEMENTED]
3. **Loss Function:** Weighted smooth MAE ($L_{\text{wMAE}}$) with physical boundary penalty ($L_{\text{boundary}}$). [VERIFIED, IMPLEMENTED]

### 2.3 Circuit Topology & Parameters (Pages 627–629)
- **Topology:** Standard 2-RC Equivalent Circuit Model (Fig. 1, Page 627).
- **Ohmic resistance $R_0$:** Instantaneous drop due to battery internal resistance. [VERIFIED]
- **RC Pair 1 ($R_1 \parallel C_1$):** Short-term transient response, charge transfer, and double-layer dynamics. [VERIFIED]
- **RC Pair 2 ($R_2 \parallel C_2$):** Long-term diffusion and mass transport effects. [VERIFIED]
- **Bulk capacitor $C_b$:** Total charge capacity storage. [VERIFIED]
- **Empirical Swept Parameter Values (Page 628):**
  - $R_0 = 0.05\,\Omega$ [VERIFIED, IMPLEMENTED]
  - $R_2 = 0.008\,\Omega$ [VERIFIED, IMPLEMENTED]
  - $C_1 = 280\,\text{F}$ [VERIFIED, IMPLEMENTED]
  - $C_2 = 16\,\text{F}$ [VERIFIED, IMPLEMENTED]
  - Swept as constants; $R_1$ is dynamic and learned by MLP. [VERIFIED]

### 2.4 Governing Equations (Pages 627–628)
- **Eq. (1): Terminal Voltage:** $V_t(t) = V_b(t) - I(t)R_0 - V_1(t) - V_2(t)$ [VERIFIED, TESTED]
- **Eq. (2-4): Voltage Drops:** $V_b = \frac{1}{C_b} \int I dt$, $V_1 = \frac{1}{C_1} \int I_1 dt$, $V_2 = \frac{1}{C_2} \int I_2 dt$ [VERIFIED]
- **Eq. (5): Coulomb Counting SOC:** $\xi(t) = \xi(0) + \frac{1}{C_b} \int_0^t I(\tau) d\tau$ (Discharge current negative in Eq. 5 sign convention; positive discharge in data loader). [VERIFIED, IMPLEMENTED]
- **Eq. (8): Stage 1 LSTM:** $\xi(t) = g_1(I, t)$ (Input size = 2, hidden size = 128, num layers = 4, output features = 1). [VERIFIED, TESTED]
- **Eq. (9): Stage 2 MLP $g_2$ (OCV):** $V_b(t) = g_2(I, \xi(t))$ (`Linear(2->8)` + `ReLU` $\to$ `Linear(8->8)` + `ReLU` $\to$ `Linear(8->1)` + `Sigmoid()`). [VERIFIED, TESTED]
- **Eq. (10): Stage 2 MLP $g_3$ (Conductance):** $1/R_1 = g_3(\xi(t))$ (`Linear(1->8)` + `ReLU` $\to$ `Linear(8->4)` + `ReLU` $\to$ `Linear(4->1)` + `ReLU()`). [VERIFIED, TESTED]
- **Eq. (11): State Vector:** $\theta^k = [I^k, I_1^k, I_2^k]$. [VERIFIED]
- **Eq. (12-13): Loss Function:** $L_{\text{wMAE}} = \frac{1}{n} \sum w_i L_i$ with Huber threshold $\zeta = 0.1$ and descending weights $w = \text{linspace}(n/5, 1, n) / (n/5)$. [VERIFIED, TESTED]
- **Eq. (14): Boundary Loss:** $L_{\text{boundary}} = \sum \max(0, U_{\text{EOD}} - u_i) + \sum \max(0, u_i - U_0)$. [VERIFIED, TESTED]
- **Eq. (15): Total Loss:** $L = L_{\text{wMAE}} + L_{\text{boundary}}$. [VERIFIED, TESTED]

### 2.5 Training Settings & Hyperparameters (Page 628)
- **LSTM Optimizer:** Adam, learning rate $\eta = 0.00015$, MSE loss, 100 epochs. [VERIFIED, IMPLEMENTED]
- **MLP Optimizer:** Adam, initial learning rate $\eta = 0.02$, MultiStepLR scheduler (factor 0.05). [VERIFIED, IMPLEMENTED]
- **Sample Truncation:** First 60 data points from each discharge cycle used for MLP training. [VERIFIED, IMPLEMENTED]
- **Train/Test Split:** 80% train, 20% test cycles. [VERIFIED]

### 2.6 Dataset Origin & Experimental Conditions (Pages 628–629)
- **Cell:** LG 18650 Li-ion batteries, nominal capacity $2\,\text{Ah}$.
- **Hardware:** BioLogic BCS815 series cycler at room temperature.
- **Protocol:** CC 1 A to 4.2 V, CV until 20 mA. Discharged with random current integers $[2, 6]\,\text{A}$, random pulse duration $[2, 6]\,\text{min}$, sampled every $\Delta t = 8\,\text{s}$ down to $3.0\,\text{V}$. Total cycle length 100 to 250 samples.
- **Public Availability:** **UNAVAILABLE** (Private laboratory dataset; no external repository provided). [UNAVAILABLE]

### 2.7 Published Reported Results (Table III, Page 629)
- **LSTM (SOC Estimation):** $\text{MAE} = 0.03963$, $\text{RMSE} = 0.04720$ [VERIFIED]
- **MLP (Terminal Voltage):** $\text{MAE} = 0.04592\,\text{V}$, $\text{RMSE} = 0.05814\,\text{V}$ [VERIFIED]

---

# PART 3: Side-by-Side Comparison Matrix

| Property | Paper B (BattNN, Wang et al.) | Paper A (NeuroECM, Sahu et al.) |
| :--- | :--- | :--- |
| **Physical Circuit Model** | Modified Dual-Capacitor ($C_b, C_{sp}, C_s, R_s, R_{sp}, R_p$) | 2-RC Thevenin ($R_0, R_1-C_1, R_2-C_2, C_b$) |
| **Physics Integration Style** | Single Recurrent PINN Cell (The model IS the circuit ODE) | Two-Stage Fusion (LSTM for SOC $\to$ MLPs for ECM params) |
| **Total Learnable Parameters**| **175** | **>200,000** (due to 4-layer 128-hidden LSTM) |
| **Code Availability** | Open Source (`wang-fujin/BattNN`) | Not released by authors |
| **Original Dataset** | Public 18650 NMC + NASA + Sim | Private LG 18650 (BioLogic BCS815) |
| **Replication Classification**| **Exact Reproduction** | **Alternative-Dataset Evaluation** |
| **Reproduction Risk** | Low (Full code and data available) | High for exact metrics (due to private dataset & 60-step truncation) |
