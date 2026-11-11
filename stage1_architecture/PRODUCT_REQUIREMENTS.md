# Product Requirements Specification (PRS)

**Document ID:** `PRS-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Engineering Specification / Product Architecture  
**Status:** DRAFT BASELINE (Derived from Stage 0 Technical Audit)

---

## 1. Product Vision & Scope
The **Unified 2-RC RG-SPA-BattNN** is a scientific software library and predictive engine for high-reliability battery voltage modeling. It couples an electrochemical dual-polarization (2-RC) equivalent circuit with lightweight neural parameterization and first-order residual-guided sparse parameter adaptation (RG-SPA). 

**Intended Applications:** Offline mission simulation, satellite power system telemetry reconstruction, defense pulse load evaluation, and laboratory battery cycling analysis.  
**Critical Boundary Disclaimer:** The product is a **modeling, simulation, and predictive analysis tool**. It is **NOT** a flight-certified safety controller, emergency cutoff unit, or hardware Battery Management System (BMS).

---

## 2. Functional Requirements

| Req ID | Title | Description | Rationale | Priority | Verification Method |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **FR-DAT-01** | Input Schema Validation | System shall validate time series data against canonical schema (`Time_s`, `Current_A`, `Measured_Voltage_V`, optional `Temperature_C`). Missing or malformed columns shall raise `SchemaValidationError`. | Prevents data misalignment during simulation. | P1 | Automated Unit Test |
| **FR-DAT-02** | Provenance Tagging | Every loaded dataset shall carry explicit metadata indicating whether it is `MEASURED_LAB` or `SYNTHETIC_SIMULATED`. | Resolves **RSK-03**; prevents misattributing synthetic data as real flight telemetry. | P1 | Metadata Inspection Test |
| **FR-DAT-03** | Split Isolation Enforcement | Calibration trajectories ($D_{\text{cal}}$) and test evaluation trajectories ($D_{\text{test}}$) shall be strictly isolated by cell ID or cycle index. In-sample evaluation is prohibited for cross-domain benchmarking. | Resolves **RSK-01**; eliminates calibration data leakage. | P1 | Leakage Assertion Test |
| **FR-CFG-01** | Physical Capacity Decoupling | Nominal cell capacity ($Q_{\text{max}}$) shall represent total electrochemical capacity in Coulombs ($C = 3600 \times Ah$), while state initialization shall accept independent initial charge $q_0 \le Q_{\text{max}}$ or $\text{SOC}_0 \in [0, 1]$. | Resolves **RSK-02**; prevents arbitrary down-scaling of $Q_{\text{max}}$ on short discharge slices. | P1 | State Initialization Test |
| **FR-CFG-02** | Parameter Range Enclosure | Configuration manager shall enforce physical sanity checks on battery parameters: $R_0, R_1, R_2 > 0\,\Omega$, $C_1, C_2 > 0\,\text{F}$, $V_0 \in [2.0, 5.0]\,\text{V}$. | Prevents non-physical energy creation or negative resistance. | P1 | Boundary Injection Test |
| **FR-PHY-01** | Analytical 2-RC Discrete Update | 2-RC polarization voltages ($V_1, V_2$) shall be updated using the exact zero-order-hold discrete exponential mapping: $V_{k+1} = \alpha V_k + R(1 - \alpha)I_k$, where $\alpha = \exp(-\Delta t / \tau)$. Forward Euler approximation is prohibited. | Guarantees unconditional stability regardless of sampling rate $\Delta t$. | P1 | Numerical Comparison Test |
| **FR-PHY-02** | Current Sign Convention | System shall adhere strictly to: Discharge $I > 0$ (decreases terminal voltage, decrements $q_b$), Charge $I < 0$ (increases terminal voltage, increments $q_b$). | Eliminates polarity inversion errors across modules. | P1 | Polarity Test |
| **FR-PHY-03** | Monotonic Coulomb Integration | Bulk charge shall integrate current via $q_b[k+1] = q_b[k] - I[k]\Delta t$. $\text{SOC}_{\text{raw}} = q_b / Q_{\text{max}}$. Soft saturation logging shall be triggered if $\text{SOC}_{\text{raw}}$ attempts to exceed $[0.0, 1.0]$. | Resolves **RSK-02**; ensures clipping is visible and does not silently conceal capacity errors. | P1 | Saturation Diagnostic Test |
| **FR-NN-01** | Modular Neural Heads | Neural component shall consist of three modular heads: (1) `MLP_SOC` [1 $\to$ 4 $\to$ 1], (2) `MLP_OCV` [2 $\to$ 8 $\to$ 8 $\to$ 1], (3) `MLP_cond` [1 $\to$ 8 $\to$ 4 $\to$ 1], totaling exactly 175 weights + 1 scalar $R_0 = 176$ parameters. | Preserves verified Stage 0 parameter budget. | P1 | Architecture Inspection |
| **FR-SPA-01** | First-Order Sensitivity Ranking | Adaptation engine shall compute parameter sensitivity scores $s_j = \frac{1}{N} \sum_{i=1}^N \|\frac{\partial \mathcal{L}}{\partial \theta_j}\|$ over calibration split $D_{\text{cal}}$ and rank parameters descendingly. | Implements verified mathematical contract of RG-SPA. | P1 | Gradient Sensitivity Test |
| **FR-SPA-02** | Top-k Sparse Masking | Engine shall construct binary mask $M \in \{0, 1\}^P$ selecting exactly $k \le 25$ ($14.2\%$) parameters with highest $s_j$. Parameters with $M_j = 0$ must receive zero gradient updates during adaptation. | Enforces strict parameter economy ($k/P \le 15\%$). | P1 | Gradient Masking Assertion |
| **FR-SPA-03** | Anchor Regularization | Sparse adaptation loss shall enforce: $\mathcal{L}_{\text{adapt}} = \mathcal{L}_{\text{MSE}} + \lambda_{\text{anchor}} \sum_j M_j (\theta_j - \theta_{s, j})^2$, where $\theta_s$ is the frozen source parameter vector. | Prevents catastrophic forgetting of physical inductive biases. | P1 | Loss Regularization Test |
| **FR-OUT-01** | Pure Numerical Telemetry | Telemetry output shall be generated in pure numerical tabular format (CSV & internal Pandas/NumPy), logging: `Time_s`, `Current_A`, `Measured_Voltage_V`, `Predicted_Voltage_V`, `Error_mV`, `V_Fast_V`, `V_Slow_V`, `SOC_Pct`. Generation of image/PNG plots during core pipeline execution is prohibited. | Fulfills zero-image requirement; enables automated CI/CD parsing. | P1 | Output Format Test |
| **FR-OUT-02** | Metric Suite Verification | Benchmark evaluation shall report MAE (mV), RMSE (mV), Max Absolute Error (mV), and Coefficient of Determination ($R^2$ Score). Metrics must be computed on strictly sequestered test partitions. | Provides standard scientific evaluation. | P1 | Metric Audit Test |
| **FR-MAT-01** | Python/MATLAB Parity | System shall provide a native MATLAB equivalent script executing identical mathematical equations (analytical 2-RC + OCV + Ohmic drop) with numerical output agreement $< 1.0\,\text{mV}$ across all shared benchmarks. | Ensures dual-platform engineering cross-validation. | P2 | Cross-Platform Parity Test |
| **FR-ERR-01** | Divergence Interception | If predicted terminal voltage violates physical battery chemistry bounds ($V_{\text{pred}} < 1.5\,\text{V}$ or $V_{\text{pred}} > 5.0\,\text{V}$), engine shall flag `NUMERICAL_DIVERGENCE_ERROR` and halt execution gracefully. | Prevents silent propagation of NaN/divergent state vectors. | P1 | Fault Injection Test |

---

## 3. Non-Functional Requirements (NFR)

| NFR ID | Target Characteristic | Specification / Target Metric | Priority | Verification Method |
| :--- | :--- | :--- | :---: | :--- |
| **NFR-ACC-01** | Out-of-Sample Accuracy | Model shall achieve out-of-sample MAE $< 45.0\,\text{mV}$ on target battery discharge test cycles ($D_{\text{test}}$) using $k \le 25$ adapted parameters. | P1 | Benchmark Reproduction Test |
| **NFR-ACC-02** | Synthetic Profile Tracking | Model shall achieve MAE $< 20.0\,\text{mV}$ and $R^2 > 99.0\%$ on continuous synthetic orbital current profiles (`ISRO_LEO`). | P1 | Mission Profile Benchmark |
| **NFR-STB-01** | Numerical Stability | Discrete 2-RC state update shall have spectral radius $\rho < 1.0$ for any positive time-step $\Delta t > 0\,\text{s}$, with zero NaN/Inf generation under step currents up to $\pm 20.0\,\text{A}$. | P1 | Extreme Stress Test |
| **NFR-PER-01** | Simulation Throughput | Python inference pipeline shall execute at $\ge 50,000$ simulation steps per second on standard x86 CPU hardware ($> 1000\times$ faster than real-time). | P2 | Benchmarking Harness |
| **NFR-MEM-01** | Memory Footprint | Peak RAM consumption during 10,000-step simulation shall not exceed $150\,\text{MB}$. Model weight footprint shall be $< 50\,\text{KB}$. | P2 | Memory Profiler Test |
| **NFR-REP-01** | Deterministic Reproducibility| Given a fixed random seed, model initialization, sensitivity ranking, and adapted weights shall be bitwise identical across clean runs on identical OS platforms. | P1 | Determinism Regression Test |
| **NFR-PRT-01** | Offline Execution | Software shall run fully offline without outbound network calls or cloud dependencies. | P1 | Network Sandbox Test |
| **NFR-MNT-01** | Clean Modularity | Core physics engine shall have zero dependency on PyTorch training internals; data ingestion shall be decoupled from neural inference. | P2 | Code Linting & Import Audit |

