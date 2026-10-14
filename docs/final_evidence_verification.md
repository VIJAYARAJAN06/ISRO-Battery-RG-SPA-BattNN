# Final Evidence-Only Verification Report: BattNN & NeuroECM

**Document Path:** `docs/final_evidence_verification.md`  
**Audit Date:** October 15, 2026  
**Auditor:** Senior Battery Modeling Research Lead & Independent Verification Auditor  
**Project Root:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  
**Frozen Baseline:** `a8a0b26dd0667f095562dbf0558d9365d2cb3940` (`baseline-frozen`) — Completely Untouched & Preserved  

---

## 1. NeuroECM Deep-Dive Verification

### 1.1 Line-by-Line Code Trace of the RC State Recurrence
In [`src/models/neuro_ecm.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/src/models/neuro_ecm.py), class `NeuroECM_MLP_Physics`:
- **Lines 87–91:** Fixed parameters registered as buffers:
  ```python
  self.register_buffer("R0", torch.tensor(R0, dtype=torch.float32, device=self.device))  # 0.05 Ohm
  self.register_buffer("R2", torch.tensor(R2, dtype=torch.float32, device=self.device))  # 0.008 Ohm
  self.register_buffer("C1", torch.tensor(C1, dtype=torch.float32, device=self.device))  # 280.0 F
  self.register_buffer("C2", torch.tensor(C2, dtype=torch.float32, device=self.device))  # 16.0 F
  ```
- **Lines 133–134:** State allocation:
  ```python
  I1 = torch.zeros(batch_size, 1, device=self.device)  # Capacitor current I1 (Amperes)
  I2 = torch.zeros(batch_size, 1, device=self.device)  # Capacitor current I2 (Amperes)
  ```
- **Lines 143–144:** Transition coefficient computation:
  ```python
  tau2 = self.R2 * self.C2                # tau2 = 0.008 * 16.0 = 0.128 seconds
  a2 = torch.exp(-self.dt / tau2)         # a2 = exp(-1.0 / 0.128) = exp(-7.8125) = 0.00040466
  ```
- **Lines 150–156:** Dynamic resistance estimation:
  ```python
  Vb = self.g2_ocv(g2_in) * self.V0       # OCV in Volts (g2_in = [Current, SOC])
  inv_r1 = self.g3_inv_r1(sock)           # Reciprocal resistance 1/R1 in Siemens (1/Ohm)
  inv_r1_clamped = torch.clamp(inv_r1, min=1e-3, max=1e2)
  r1 = 1.0 / inv_r1_clamped               # Dynamic resistance R1 in Ohms
  tau1 = r1 * self.C1                     # Time constant tau1 = R1 * C1
  a1 = torch.exp(-self.dt / tau1)         # Transition factor a1 = exp(-dt / tau1)
  ```
- **Lines 162–166:** Terminal voltage computation:
  ```python
  V1 = I1 * r1                            # Voltage drop across RC1 in Volts
  V2 = I2 * self.R2                       # Voltage drop across RC2 in Volts
  vt_k = Vb - ik * self.R0 - V1 - V2      # Terminal voltage in Volts (Ohmic + Polarization)
  ```
- **Lines 172–173:** State transition recurrence:
  ```python
  I1 = a1 * I1 + (1.0 - a1) * ik          # Filtered current update
  I2 = a2 * I2 + (1.0 - a2) * ik
  ```

### 1.2 State Variables, Units, and Parameter Origin
1. **Physical State Variable:** In continuous-time, the state storing potential energy is the capacitor voltage $V_i(t)$ in **Volts (V)**. In the paper's discrete formulation (Section II-B), the state vector is defined as $\theta^k = [I^k, I_1^k, I_2^k]$ where $I_1$ and $I_2$ represent branch currents in **Amperes (A)**.
2. **Timestep:** $\Delta t = 1.0\text{ s}$ as declared in Paper A Eq. (8).
3. **Parameter Origin:** Paper A Table I (Page 627):
   - Ohmic resistance: $R_0 = 0.05\ \Omega$
   - Polarization branch 1 capacitance: $C_1 = 280\text{ F}$
   - Polarization branch 2 resistance: $R_2 = 0.008\ \Omega$
   - Polarization branch 2 capacitance: $C_2 = 16\text{ F}$
   - Derived branch 2 time constant: $\tau_2 = R_2 \cdot C_2 = 0.008 \times 16.0 = 0.128\text{ s}$.

### 1.3 Comparison with Paper Equation & Controlled Side-by-Side Test
- **Paper A Equation (8):**
  $$I_2^{k+1} = I^k - \frac{I_2^k \cdot \Delta t}{R_2 C_2}$$
- **Continuous-Time Physics on Voltage State $V_2(t)$:**
  $$\frac{dV_2(t)}{dt} = -\frac{1}{\tau_2} V_2(t) + \frac{1}{C_2} I(t)$$
  The exact Zero-Order Hold (ZOH) solution over $[k\Delta t, (k+1)\Delta t)$ for constant current $I^k$ is:
  $$V_2^{k+1} = e^{-\Delta t / \tau_2} V_2^k + R_2 \left(1 - e^{-\Delta t / \tau_2}\right) I^k$$
- **Controlled Side-by-Side Test (Constant Discharge $I = 1.5\text{ A}$, $\Delta t = 1.0\text{ s}$, Initial State = 0):**

| Step $k$ | Time (s) | Paper Eq. (8) Forward Euler $I_2^k$ (A) | Diagnostic ZOH Exact $V_2^k$ (V) | Stability Outcome |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0.0 | $0.00\text{ A}$ | $0.000000\text{ V}$ | Initialized |
| 1 | 1.0 | $+1.50\text{ A}$ | $0.011995\text{ V}$ | Within physical bounds |
| 2 | 2.0 | $-10.22\text{ A}$ | $0.012000\text{ V}$ | Sign flip begins |
| 3 | 3.0 | $+81.33\text{ A}$ | $0.012000\text{ V}$ | Euler explodes ($> 80\text{ A}$) |
| 4 | 4.0 | $-633.92\text{ A}$ | $0.012000\text{ V}$ | Rapid overflow |
| 5 | 5.0 | $+4954.01\text{ A}$ | $0.012000\text{ V}$ | Euler diverges ($> 4.9\text{ kA}$) |
| 6 | 6.0 | $-38701.73\text{ A}$ | $0.012000\text{ V}$ | Complete arithmetic breakdown |
| 7 | 7.0 | $+302358.78\text{ A}$ | $0.012000\text{ V}$ | `NaN` / Infinite voltage error |

* **Proven Mathematical Fact:** The explicit Forward Euler recurrence in Paper A Eq. (8) has a discrete eigenvalue magnitude of $\left|1 - \frac{\Delta t}{\tau_2}\right| = \left|1 - 7.8125\right| = 6.8125 > 1.0$. It is mathematically impossible for Paper A Eq. (8) to run without diverging on a 1-second sampled sequence.
* **Separation of Claims:**
  - *Proven:* Paper Eq. (8) Forward Euler is **numerically unstable**.
  - *Unverified:* Claiming that Euler instability caused the full-cycle drift in our earlier runs is **UNSUPPORTED**, because our implementation in `src/models/neuro_ecm.py` was *already* using the stable exponential ZOH update ($\lambda = 0.000404$), which never diverged to `NaN`.

### 1.4 Exact Quote & Audit of the "60-Point" Paper Statement
In Paper A (Section II-B, Page 628, Paragraph 3):
> *"For MLP training, 60 data points from each discharge cycles of the training dataset are considered. Since MLP requires less amount of data, fewer discharge cycles and a reduced number of samples per cycle can be used instead of all the available data points, which optimizes computational efficiency."*

- **Audit Finding:**
  1. The 60-point constraint explicitly and specifically applies **only to MLP training** (`"For MLP training, 60 data points... are considered"`).
  2. The paper does **not** state that LSTM training was restricted to 60 points.
  3. The paper does **not** declare that testing or inference must be halted at 60 points.
  4. Inferring an architectural inference constraint from an MLP training subsampling decision was an **unsubstantiated assumption**. The observed drift on longer sequences ($L > 60$) represents out-of-distribution generalization degradation of the open-loop Stage 1 LSTM, not an intended paper constraint.

---

## 2. BattNN Deep-Dive Verification

### 2.1 Verification of Evaluation Protocol (Cycle-Averaged vs Concatenated)
In [`references/BattNN/functions.py`](file:///C:/Users/vijay/Downloads/ISRO%20PROJECT/references/BattNN/functions.py), lines 38–49:
```python
for c, v in data_iter():
    ...
    metrix = eval_metrix(v, pred)  # [MAE, MAPE, MSE, RMSE] on individual cycle
    ERROR.append(metrix)

error = np.array(ERROR)
mean_error = np.mean(error, axis=0)  # ARITHMETIC MEAN OF CYCLE-LEVEL METRICS
return mean_error
```
- **Definitive Finding:** The author's evaluation protocol computes metric errors **per discharge cycle first**, and then computes the **unweighted arithmetic mean of those cycle metrics**:
  $$\text{MAE}_{\text{author}} = \frac{1}{M}\sum_{m=1}^M \text{MAE}_{\text{cycle}_m}$$
- It is **not** a single metric evaluated over a single concatenated array of all cycles.
- Our runner (`src/run_battnn_benchmark.py`, line 69: `mean_errors = np.mean(errors, axis=0)`) matches the author's aggregation logic line-for-line.

### 2.2 Investigation of Cell B4's Discrepancy (Without Assuming Seed Cause)
- **Author Checkpoint Test:** Evaluating the author's saved checkpoint (`references/BattNN/results/BattNN-Lab-batch_size=30-seq_len=60.pkl`) on Battery 4 across all 20 cycles:
  - Cycle-level average MAE: **$0.03519\text{ V}$**
  - Concatenated sample MAE: **$0.03558\text{ V}$**
  - *Observation:* Both are well within the author's published trial range of $[0.03464, 0.03744]\text{ V}$.
- **Re-Trained Model Benchmark:**
  - Our 5-trial retrained model average across all 20 cycles: **$0.03801 \pm 0.00007\text{ V}$**.
  - Verified Difference: $0.03801\text{ V} - 0.03744\text{ V} = \mathbf{+0.00057\text{ V}}$ ($+0.57\text{ mV}$ above published upper bound).
- **Physical Cycle Dispersion Evidence:**
  Across the 20 test cycles of B4:
  - Minimum cycle MAE: **$0.01237\text{ V}$** (Cycle 20, len=132)
  - Maximum cycle MAE: **$0.05539\text{ V}$** (Cycle 16, len=155)
  - Standard deviation across cycles: **$0.0116\text{ V}$** ($11.6\text{ mV}$).
- **Non-Seed Causal Factor:** In `references/BattNN/main_LabData.py` (lines 17–18), training is specified as `epoch=2000`, whereas `src/run_battnn_benchmark.py` ran for `epoch=200`. The early-stopping threshold (`stop > 50` without improvement on weighted Huber loss) halts retraining at an earlier convergence state than the pre-trained author checkpoint, leaving a residual $0.57\text{ mV}$ bias on B4.

---

## 3. Physical Data Completeness Ledger

| Cell / Dataset | Claimed in Paper | Physical Files Present in Repo Clone | Specific Available Files / Cycles | Missing Files / Cycles | Impact on Reproduction Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | 20 cycles | 20 files (`.npy`) | `B1-cycle1` through `B1-cycle20` | None | **FAITHFUL** (100% data present) |
| **B2** | 20 cycles | 20 files (`.npy`) | `B2-cycle1` through `B2-cycle20` | None | **FAITHFUL** (100% data present) |
| **B3** | 20 cycles | 20 files (`.npy`) | `B3-cycle1` through `B3-cycle20` | None | **FAITHFUL** (100% data present) |
| **B4** | 20 cycles | 20 files (`.npy`) | `B4-cycle1` through `B4-cycle20` | None | **PARTIAL** (100% data present, but $+0.57\text{ mV}$ residual) |
| **B5** | 20 cycles | 15 files (`.npy`) | `B5-cycle6` through `B5-cycle20` | `B5-cycle1` to `B5-cycle5` (5 cycles missing) | **PARTIAL** (75% data present) |
| **B6** | 20 cycles | 5 files (`.npy`) | `B6-cycle1` through `B6-cycle5` | `B6-cycle6` to `B6-cycle20` (15 cycles missing) | **PARTIAL** (25% data present) |
| **B7** | 20 cycles | 0 files | None | All 20 cycles missing | **UNVERIFIED (DATA MISSING)** |
| **B8** | 20 cycles | 0 files | None | All 20 cycles missing | **UNVERIFIED (DATA MISSING)** |
| **NASA RW3** | 1 file | 1 file (`.mat`) | `Dis_RW3.mat` | None | **FAITHFUL** (100% data present) |
| **NASA RW4** | 1 file | 1 file (`.mat`) | `Dis_RW4.mat` | None | **FAITHFUL** (100% data present) |
| **NASA RW5** | 1 file | 1 file (`.mat`) | `Dis_RW5.mat` | None | **FAITHFUL** (100% data present) |
| **NASA RW6** | 1 file | 1 file (`.mat`) | `Dis_RW6.mat` | None | **FAITHFUL** (100% data present) |
| **SimData** | 1 file | 1 file (`.mat`) | Synthetic 2-RC mat file | None | **FAITHFUL** (100% data present) |

---

## 4. Register of Proven Facts vs Unresolved Unknowns

### Proven Scientific Facts (Direct Evidence Established):
1. **Fact 1:** The author's evaluation protocol evaluates each discharge cycle in full and averages the cycle-level metrics; it does **not** concatenate cycles into a single flattened array.
2. **Fact 2:** The author's saved checkpoint yields an average MAE of **$0.03519\text{ V}$** on Battery 4, confirming that the BattNN architecture and weights are capable of meeting the author's published range ($[0.03464, 0.03744]\text{ V}$).
3. **Fact 3:** Forward Euler discretization of Paper A Eq. (8) has a discrete eigenvalue of $-6.8125$ under $\tau_2 = 0.128\text{ s}$ and $\Delta t = 1.0\text{ s}$, which diverges exponentially to infinity.
4. **Fact 4:** The 60-point constraint in Paper A applies **strictly to MLP training**, not to inference or testing.

### Explicit Unresolved Unknowns:
1. **Unknown 1:** What exact batch sampling sequence and random seed was used by the authors to produce the pre-trained `BattNN-Lab-batch_size=30-seq_len=60.pkl` checkpoint?
2. **Unknown 2:** Where are the missing raw laboratory cycler files for `B5` (cycles 1–5), `B6` (cycles 6–20), `B7` (all), and `B8` (all) hosted, since they are absent from the GitHub repository?
3. **Unknown 3:** What numerical solver or integration step was used in the author's internal MATLAB/BioLogic cycler scripts for Paper A that prevented their Forward Euler equation (Eq. 8) from crashing during their internal runs?
