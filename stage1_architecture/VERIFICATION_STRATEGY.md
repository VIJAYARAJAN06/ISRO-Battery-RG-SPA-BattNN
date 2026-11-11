# Verification Strategy & Quality Assurance Matrix

**Document ID:** `VERIF-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Quality Assurance & Test Engineering Standard

---

## 1. Test Categorization & Verification Strategy

```mermaid
flowchart LR
    A["Unit Tests (Component Logic)"] --> B["Mathematical & Physics Tests (ODE Precision)"]
    B --> C["Data Leakage & Split Tests (D_cal vs D_test)"]
    C --> D["RG-SPA Adaptation Tests (k<=25, Masking)"]
    D --> E["Cross-Platform Parity Tests (Python vs MATLAB)"]
    E --> F["Full Benchmark Regression Suite"]
```

---

## 2. Test Execution Protocols

### 2.1 Category 1: Equation-Level Numerical Tests (`test_math_contracts.py`)
- **Test 1.1 (Analytical vs Exact Step Response):**  
  Apply a constant current pulse $I_0 = 2.0\,\text{A}$ for $100\,\text{s}$ into a standalone 2-RC branch ($R_1 = 0.012\,\Omega, C_1 = 120\,\text{F}$).  
  *Acceptance Criterion:* Discretized numerical voltage $V_1[k]$ must match closed-form analytical response $V_1(t) = I_0 R_1 (1 - e^{-t / \tau_1})$ with maximum absolute error $< 10^{-6}\,\text{V}$.
- **Test 1.2 (Unconditional Stability Test):**  
  Inject large discrete time step $\Delta t = 10.0\,\text{s}$ under alternating current $\pm 10.0\,\text{A}$.  
  *Acceptance Criterion:* State variables $V_1, V_2$ must remain strictly bounded without overflow or oscillation.

### 2.2 Category 2: Data Leakage Prevention Tests (`test_leakage_prevention.py`)
- **Test 2.1 (Calibration/Test Cell Isolation):**  
  Verify that when calibrating on Cell B1 (Cycle 1), test cycles (Cycles 2–20) are completely excluded from the forward autograd graph and sensitivity calculations.  
  *Acceptance Criterion:* Zero gradient flow ($\nabla_{\theta} = 0$) from test indices during adaptation.
- **Test 2.2 (Provenance Metadata Assertion):**  
  Inspect all ingested dataset objects.  
  *Acceptance Criterion:* `dataset.provenance` must strictly match either `MEASURED_LAB` or `SYNTHETIC_SIMULATED`.

### 2.3 Category 3: RG-SPA Sensitivity & Masking Tests (`test_rg_spa_mask.py`)
- **Test 3.1 (Parameter Counting & Mask Cardinality):**  
  Instantiate `Battery2RC_PINN`.  
  *Acceptance Criterion:* Total trainable parameters must equal exactly $P = 176$. Computed Top-$k$ mask with $k=25$ must have $\sum M_j = 25$ ($14.2\%$).
- **Test 3.2 (Inactive Parameter Freezing):**  
  Run 50 epochs of sparse adaptation.  
  *Acceptance Criterion:* For all parameters where $M_j = 0$, maximum weight change must be exactly zero: $\max |\theta_{t, j} - \theta_{s, j}| = 0.0$.

### 2.4 Category 4: Cross-Platform Parity Tests (`test_matlab_parity.py`)
- **Test 4.1 (Python vs. MATLAB Output Agreement):**  
  Run identical current input vector $I \in \mathbb{R}^{300}$ through Python `Battery2RC_PINN` and MATLAB `run_custom_simulation_matlab.m`.  
  *Acceptance Criterion:* Peak absolute voltage discrepancy across the entire trajectory must be $< 1.0\,\text{mV}$.

### 2.5 Category 5: End-to-End Performance Benchmarks (`test_benchmarks.py`)
- **Test 5.1 (Out-of-Sample MAE Target):**  
  Evaluate adapted model on independent test cycles of Lab1.  
  *Acceptance Criterion:* Mean Absolute Error (MAE) $< 45.0\,\text{mV}$.
- **Test 5.2 (Throughput Test):**  
  Run 10,000 steps of batch forward simulation on CPU.  
  *Acceptance Criterion:* Total wall-clock runtime $< 0.20\,\text{s}$ ($> 50,000$ steps/sec).

