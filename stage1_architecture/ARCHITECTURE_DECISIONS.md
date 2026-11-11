# Architecture Decision Records (ADR)

**Document ID:** `ADR-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Architectural Trade-offs & Engineering Decisions

---

## ADR-01: Analytical Zero-Order Hold (ZOH) vs. Forward Euler Discretization

- **Context:** In early prototypes, Euler integration ($V_{k+1} = V_k + \frac{\Delta t}{C}(I - \frac{V_k}{R})$) was used in some MATLAB and Python scripts. However, fast polarization time constant $\tau_1 = R_1 C_1 \approx 1.44\,\text{s}$. If sampling step $\Delta t$ increases or during stiff current spikes, Forward Euler violates stability criteria ($\Delta t < 2\tau_1$).
- **Decision:** Mandate the exact analytical matrix exponential update ($V_{k+1} = \alpha V_k + R(1 - \alpha)I_k$, where $\alpha = \exp(-\Delta t / \tau)$) across all production model code.
- **Consequences:** Eliminates numerical instability regardless of sampling interval; ensures identical mathematical behavior between Python and MATLAB.
- **Status:** **APPROVED & ADOPTED**.

---

## ADR-02: 2-RC Dual-Polarization State-Space vs. Lumped 1-RC (Base Paper)

- **Context:** The base paper (IEEE TNNLS 2025 BattNN) lumped all internal polarization into a single capacitor $C_{sp}$. Under aggressive satellite pulse profiles (transponder transmit spikes of $4.5\,\text{A}$), this causes significant voltage phase lag and underestimation of terminal voltage sag.
- **Decision:** Upgrade the physical circuit core to a **2-RC structure**, separating fast double-layer polarization ($R_1, C_1, \tau_1 \approx 1.5\,\text{s}$) from slow solid-state diffusion ($R_2, C_2, \tau_2 \approx 35\,\text{s}$).
- **Consequences:** Captures multi-timescale electrochemical relaxation; reduces dynamic tracking error by $>60\%$.
- **Status:** **APPROVED & ADOPTED**.

---

## ADR-03: Sparse RG-SPA Adaptation ($k \le 25$) vs. Full-Model Fine-Tuning

- **Context:** Transferring a pre-trained model to a new cell chemistry by retraining all 176 parameters causes overfitting when calibration data is limited (e.g. only 1 discharge cycle available), and destroys source physical inductive biases (catastrophic forgetting).
- **Decision:** Implement **Residual-Guided Sparse Parameter Adaptation (RG-SPA)**: compute first-order sensitivities $s_j = \frac{1}{N} \sum |\partial \mathcal{L} / \partial \theta_j|$, mask the Top-$k$ most sensitive weights ($k = 25$, representing $14.2\%$), freeze unselected parameters with in-place gradient zeroing, and optimize active weights under an $L_2$ anchor penalty to source weights.
- **Consequences:** Parameter economy of $85.8\%$ frozen weights; prevents overfitting; guarantees that unselected weights stay strictly on the source physical manifold.
- **Status:** **APPROVED & ADOPTED**.

---

## ADR-04: Separation of Total Capacity ($Q_{\text{max}}$) from Initial Charge ($q_0$)

- **Context:** Stage 0 audit identified that `Lab1` was artificially scaled down to $Q_{\text{max}} = 650\,\text{C}$ to match a partial discharge cycle slice of 189 seconds. This broke the physical meaning of $Q_{\text{max}}$ as nominal battery capacity ($2.2\,\text{Ah} \approx 7920\,\text{C}$).
- **Decision:** Decouple cell nominal capacity $Q_{\text{max}}$ from slice starting conditions by allowing independent initialization of $q_0 \le Q_{\text{max}}$ and $\text{SOC}_0 \in [0, 1]$.
- **Consequences:** Resolves **RSK-02**; allows seamless evaluation across both short partial discharge snapshots and full multi-hour mission trajectories without reconfiguring cell capacity.
- **Status:** **APPROVED & ADOPTED**.

---

## ADR-05: Strict Separation of Calibration and Test Partitions

- **Context:** Stage 0 audit revealed that the prototype script adapted and evaluated on the same 300-point slice, reporting in-sample calibration fit rather than true out-of-sample generalization.
- **Decision:** Enforce a strict architectural boundary in the data engine: Cycle 1 of a cell is reserved strictly for calibration ($D_{\text{cal}}$), while Cycles 2–20 are strictly sequestered for independent testing ($D_{\text{test}}$).
- **Consequences:** Resolves **RSK-01**; aligns benchmark reporting with rigorous peer-reviewed ML evaluation standards.
- **Status:** **APPROVED & ADOPTED**.

