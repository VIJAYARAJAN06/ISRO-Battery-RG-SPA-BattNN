# Technical Risk Register & Mitigation Matrix

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** Stage 0 Technical Audit  
**Classification:** Scientific & Software Engineering Risks

---

## 1. Risk Register

| Risk ID | Category | Description | Severity | Probability | Impact on Mission / Research | Recommended Mitigation |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **RSK-01** | Data Integrity | **In-Sample Calibration Leakage:** In `run_custom_simulation.py`, model adapts and evaluates on the exact same 300-point slice. | **HIGH** | **HIGH** | Overstates model generalization; vulnerable to peer-review rejection. | Implement explicit cell/cycle partitioning ($D_{\text{cal}} =$ Cycle 1, $D_{\text{test}} =$ Cycles 2–20). |
| **RSK-02** | Physical Modeling | **Capacity Scale Inconsistency:** `Lab1` configured with $Q_{\text{max}} = 650\,\text{C}$ ($\approx 0.18\,\text{Ah}$ window) instead of full cell capacity ($2.2\,\text{Ah} \approx 8000\,\text{C}$). | **HIGH** | **HIGH** | Prevents evaluating long multi-cycle discharge profiles beyond 300 seconds. | Use full $Q_{\text{max}} = 8000\,\text{C}$ with accurate initial $\text{SOC}_0$ tracking instead of scaling down $Q_{\text{max}}$. |
| **RSK-03** | Claims & Classification | **Simulated vs. Measured Telemetry Ambiguity:** Calling synthetic LEO data "ISRO satellite telemetry" without explicit simulation disclaimer. | **MEDIUM** | **HIGH** | Misleads stakeholders regarding actual flight test qualification. | Explicitly label synthetic datasets as "Simulated Orbit Profile" in all tables and reports. |
| **RSK-04** | Optimization | **First-Order Sensitivity Metric Stagnation:** Using absolute gradient mean $s_j = \frac{1}{N} \sum |\partial l / \partial \theta_j|$ without Fisher Information or Hessian curvature. | **LOW** | **MEDIUM** | Top-$k$ selection may overlook coupled weight interactions. | Retain first-order for Stage 1 baseline, investigate diagonal Fisher approximation in future work. |
| **RSK-05** | Numerical Stability | **Euler vs. Analytical Discrete-Time RC Update:** Some MATLAB scripts still implement Forward Euler for circuit states. | **MEDIUM** | **LOW** | Potential divergence if time step $\Delta t$ increases beyond $2\tau_1$. | Enforce exact matrix exponential update $V_{k+1} = \alpha V_k + R(1-\alpha)I_k$ across both Python and MATLAB. |

---

## 2. Priority Ranking for Action

1. **Priority 1 (Blocker for Publication / Qualification):**  
   Resolve **RSK-01** (Data Leakage) by enforcing clean cell-level and cycle-level data splitting across all evaluation scripts.
2. **Priority 2 (Physical Integrity):**  
   Resolve **RSK-02** (Capacity Scaling) by decoupling total cell nominal capacity from partial cycle sequence window length.
3. **Priority 3 (Scientific Precision):**  
   Standardize terminology (RSK-03) to clearly distinguish between **Measured Lab Benchmarks** and **Synthesized Orbital Trajectories**.

