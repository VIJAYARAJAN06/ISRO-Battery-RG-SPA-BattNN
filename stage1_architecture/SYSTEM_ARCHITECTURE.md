# System Architecture & Component Specification

**Document ID:** `ARCH-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Software Architecture & Component Engineering Design

---

## 1. High-Level Architectural Topology

```mermaid
flowchart TD
    subgraph Data Layer ["Data Ingestion & Contracts"]
        A1["Raw Telemetry (CSV / NPY)"] --> A2["Schema Validator & Provenance Tagging"]
        A2 --> A3["Split Sequester Engine (D_cal vs D_test)"]
    end

    subgraph Config Layer ["Configuration & Parameters"]
        B1["Battery Config Registry (V0, Q_max, SOC0, 2-RC Params)"]
    end

    subgraph Modeling Layer ["Core Battery Modeling & Simulation Engine"]
        A3 --> C1["2-RC Physics Engine (Zero-Order-Hold State-Space)"]
        B1 --> C1
        C1 --> C2["Monotonic Coulomb Tracker (qb, SOC)"]
        C1 --> C3["Dual Polarization Branches (V_fast, V_slow)"]
        
        C2 --> D1["Modular Neural Heads (MLP_SOC, MLP_OCV, MLP_cond)"]
        C3 --> D1
        D1 --> E1["Terminal Voltage Synthesizer: V_pred = V_ocv - V_pol - I*R0"]
    end

    subgraph Adaptation Layer ["RG-SPA Adaptation Controller"]
        E1 --> F1["Residual Evaluator (r = V_meas - V_pred)"]
        F1 --> F2["Sensitivity Accumulator (s_j = mean |dL/dθ_j|)"]
        F2 --> F3["Top-k Binary Mask Generator (k <= 25, 14.2%)"]
        F3 --> F4["Anchor-Regularized Optimizer (Frozen weights + L2 Penalty)"]
        F4 -.-> |Update Top-k Active Weights| D1
    end

    subgraph Telemetry Layer ["Diagnostics & Telemetry Sink"]
        E1 --> G1["Numerical Telemetry Logger (Pure CSV Logs)"]
        E1 --> G2["Metric & Audit Evaluator (MAE, RMSE, R²)"]
        G2 --> G3["Summary Audit Matrix (Custom_Models_Simulation_Summary.csv)"]
    end
```

---

## 2. Component Responsibility & Interface Matrix

### 2.1 Component 1: Data Ingestion & Validation Layer (`data_engine`)
- **Responsibility:** Ingest raw CSV/NumPy files, validate schema columns, enforce provenance tags (`MEASURED_LAB` vs `SYNTHETIC_SIMULATED`), and partition sequences into strictly isolated calibration and test sets.
- **Inputs:** File paths, dataset metadata configuration.
- **Outputs:** Validated `BatteryDataset` objects (containing structured `time`, `current`, `voltage`, `temperature`, and `split_type`).
- **State Ownership:** Read-only access to source data; stateless transformations.
- **Error Handling:** Raises `SchemaValidationError` on missing columns; raises `DataLeakageError` if test timestamps overlap with calibration windows.
- **Test Requirements:** Unit test on malformed CSV; assertion test on split isolation.

### 2.2 Component 2: Battery Configuration Registry (`config_registry`)
- **Responsibility:** Maintain cell-specific electrochemical constants ($Q_{\text{max}}$ in Coulombs, $V_0$, $V_{\text{EOD}}$, $R_0$, $R_1$, $C_1$, $R_2$, $C_2$, $\text{SOC}_0$).
- **Inputs:** JSON/YAML dictionary or Python configuration dataclass.
- **Outputs:** Immutable `BatteryConfig` instance.
- **State Ownership:** Owns physical parameter definitions.
- **Error Handling:** Enforces physical range enclosures ($R_i > 0, C_i > 0$). Raises `ParameterRangeError` if non-physical values are supplied.
- **Test Requirements:** Parameter boundary validation tests.

### 2.3 Component 3: 2-RC Physics Engine (`physics_core`)
- **Responsibility:** Advance internal electrical state vector $x(t) = [q_b(t), V_{\text{fast}}(t), V_{\text{slow}}(t)]^T$ across discrete time intervals using the analytical zero-order hold state-space equation.
- **Inputs:** Sampled current $I[k]$, time step $\Delta t$, physical parameters ($R_1, C_1, R_2, C_2, Q_{\text{max}}$).
- **Outputs:** Updated state vector: $q_b[k+1]$, $V_{\text{fast}}[k+1]$, $V_{\text{slow}}[k+1]$, $\text{SOC}_{\text{raw}}[k+1]$.
- **State Ownership:** Owns internal dynamic circuit charges and voltages.
- **Error Handling:** Detects NaN/Inf values; flags soft-clamping when $\text{SOC}_{\text{raw}} \notin [0, 1]$.
- **Test Requirements:** Step response test vs. analytical step response formula.

### 2.4 Component 4: Neural Parameterization Engine (`neural_heads`)
- **Responsibility:** Map continuous electrochemical states into nonlinear battery potentials via three modular multi-layer perceptrons ($P = 176$ parameters total):
  1. `MLP_SOC` ($1 \to 4 \to 1$, 13 weights): Re-scales Coulomb charge to chemical state of charge.
  2. `MLP_OCV` ($2 \to 8 \to 8 \to 1$, 105 weights): Computes open-circuit voltage incorporating current direction $\tanh(I / I_{\text{ref}})$.
  3. `MLP_cond` ($1 \to 8 \to 4 \to 1$, 57 weights): Evaluates state-dependent dynamic polarization conductance.
- **Inputs:** Normalized state vectors ($q_b / Q_{\text{max}}$, $\text{SOC}$, $\tanh(I / 2)$).
- **Outputs:** $V_{\text{ocv}}$, $g_{\text{cond}}$, $\text{SOC}_{\text{neural}}$.
- **State Ownership:** Owns neural weight matrices and bias vectors.
- **Error Handling:** Clamps neural outputs within physical cell voltage boundaries $[V_{\text{EOD}}, V_0]$.
- **Test Requirements:** Parameter count verification ($P = 176$ assertion test); gradient flow test.

### 2.5 Component 5: RG-SPA Adaptation Controller (`adaptation_engine`)
- **Responsibility:** Perform parameter-efficient cross-domain adaptation by accumulating first-order loss gradients on calibration data $D_{\text{cal}}$, extracting binary Top-$k$ sensitivity mask ($k \le 25$), and updating only active weights under an $L_2$ anchor penalty to source pre-trained weights.
- **Inputs:** Pre-trained model checkpoint $\theta_s$, calibration trajectory $D_{\text{cal}}$, update budget $k$, regularization coefficient $\lambda_{\text{anchor}}$.
- **Outputs:** Adapted model checkpoint $\theta_t^*$, sensitivity score vector $s \in \mathbb{R}^P$, binary mask $M \in \{0, 1\}^P$.
- **State Ownership:** Owns source weight snapshot $\theta_s$ and active mask $M$.
- **Error Handling:** Asserts $\sum M_j = k$; raises `OptimizationDivergenceError` if adapted loss diverges.
- **Test Requirements:** Gradient masking verification test (confirms non-selected weights receive $\nabla \theta = 0$).

### 2.6 Component 6: Telemetry & Benchmark Audit Sink (`telemetry_sink`)
- **Responsibility:** Stream point-wise simulation telemetry to console and write standardized CSV logs without invoking GUI figure renderers.
- **Inputs:** Predicted arrays, ground truth arrays, state trajectories.
- **Outputs:** Standardized CSV logs (`Telemetry_Simulation_*.csv`, `Custom_Models_Simulation_Summary.csv`).
- **State Ownership:** Output file handler.
- **Error Handling:** Handles filesystem I/O exceptions gracefully.
- **Test Requirements:** Automated schema check on exported CSV files.

---

## 3. Supported Operating Modes

| Mode ID | Mode Name | Purpose | Primary Inputs | Primary Outputs | Implementation Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **M-01** | Offline Research Simulation | Full numerical simulation of arbitrary current load on a parameterized cell | Current profile CSV, Battery config | Voltage & state telemetry CSV | **IMPLEMENTED** |
| **M-02** | Reference Benchmark Reproduction | Zero-cache evaluation of base paper baseline models (BattNN, LSTM, CNN) | NASA / LISHEN raw datasets | Audited benchmark comparison table | **IMPLEMENTED** |
| **M-03** | Battery-Cell Pre-Training | Base pre-training of 2-RC PINN on source domain data (e.g. NASA RW profiles) | Source dataset $D_s$, learning rate | Pre-trained source checkpoint $\theta_s^*$ | **IMPLEMENTED** |
| **M-04** | Sparse Parameter Adaptation (RG-SPA) | Parameter-efficient transfer to target battery using sequestered calibration split | Calibration data $D_{\text{cal}}$, source checkpoint $\theta_s^*$, $k=25$ | Adapted checkpoint $\theta_t^*$, active mask $M$ | **IMPLEMENTED** (Enhanced in Stage 1) |
| **M-05** | Streaming / Near-Real-Time Inference | Step-by-step point-wise state update and voltage prediction | Instantaneous $I[k], \Delta t$ | $V_{\text{pred}}[k], \text{SOC}[k]$ | **PLANNED** (Stage 2) |
| **M-06** | MATLAB Cross-Validation | Dual-platform verification of circuit and neural inference | Shared CSV telemetry | MATLAB parity audit table | **IMPLEMENTED** |

