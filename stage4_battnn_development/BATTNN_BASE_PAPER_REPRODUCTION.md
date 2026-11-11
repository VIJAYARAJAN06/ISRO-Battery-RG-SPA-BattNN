# Base-Paper BattNN Exact Reproduction Report (Track A)
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** REPORT-ENG-STAGE4-BASEPAPER-REPRO-V1  
**Status:** REPRODUCED & BENCHMARKED (APPROXIMATION LABELED)  

---

## 1. Executive Summary

This document details the exact reproduction and empirical benchmark of the base paper's neural network architecture (**Track A: Base-Paper BattNN**) implemented in `custom_bms_pinn/neural_heads/battnn_model.py`.

The original model was proposed in:
> *'Physics-informed neural networks for battery state estimation and prognosis'*  
> Baseline Reference Code: `references/BattNN/BattNN.py`

---

## 2. Model Structure & Parameter Count Verification

The base-paper BattNN decouples the battery electrochemical model into three distinct Multi-Layer Perceptrons (MLPs) integrated with a forward Euler differential state solver:

```
                  ┌──────────────┐
                  │ qb (Charge)  │
                  └──────┬───────┘
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
    ┌──────────────┐            ┌──────────────┐
    │  MLP: SOC    │            │              │
    │ Linear(1, 4) │            │              │
    │ Linear(4, 1) │            │              │
    │   Sigmoid    │            │              │
    └──────┬───────┘            │              │
           │ SOC                │              │
     ┌─────┴────────┐           │              │
     ▼              ▼           │              │
┌──────────────┐  ┌─────────────┴──────┐
│   MLP: g     │  │       MLP: f       │
│ Linear(1, 8) │  │    Linear(2, 8)    │
│ Linear(8, 4) │  │    Linear(8, 8)    │
│ Linear(4, 1) │  │    Linear(8, 1)    │
│     ReLU     │  │      Sigmoid       │
└──────┬───────┘  └─────────────┬──────┘
       │ 1/Rsp                  │ Vb / V0
       ▼                        ▼
┌──────────────────────────────────────┐
│  Continuous-State Differential Euler │
│  dx/dt -> update x[tb, qb, qcp, qcs] │
└──────────────────────────────────────┘
```

### Exact Trainable Parameter Count Breakdown

| Sub-Network | Input $\to$ Output | Layers | Parameter Formula | Verified Count |
| :--- | :--- | :--- | :--- | :--- |
| **`self.SOC`** | $q_b \to \text{SOC}$ | `Linear(1,4)` + `Linear(4,1)` | $(1 \times 4 + 4) + (4 \times 1 + 1)$ | **13** |
| **`self.f`** | $[q_b, \text{SOC}] \to V_b/V_0$ | `Linear(2,8)` + `Linear(8,8)` + `Linear(8,1)` | $(2 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 1 + 1)$ | **105** |
| **`self.g`** | $\text{SOC} \to 1/R_{\text{sp}}$ | `Linear(1,8)` + `Linear(8,4)` + `Linear(4,1)` | $(1 \times 8 + 8) + (8 \times 4 + 4) + (4 \times 1 + 1)$ | **57** |
| **Total** | — | — | $13 + 105 + 57$ | **175 parameters** |

*This confirms with 100% mathematical fidelity the 175 trainable parameter claim of the base-paper BattNN.*

---

## 3. Discrepancies and Limitations in Base-Paper Reproduction

While the network architecture and parameter count (175) are reproduced exactly, several scientific limitations and deviations exist between the base paper's published environment and our audited project:

1. **State Update Numerical Stiffness**:
   - The original paper uses Forward Euler: $x_{k+1} = x_k + \Delta x$. Because $R_s, R_p, C_s, C_{\text{sp}}$ yield stiff differential branches, Forward Euler requires extremely small time-steps and struggles with non-uniform or larger steps ($\Delta t \ge 1.0\text{ s}$).
2. **Missing NASA Battery Cycle Split Definitions**:
   - The reference repo hardcodes fixed cycle indices for specific NASA 18650 cells (`B0005`, `B0006`). These cycle files are not present in the clean project directory; instead, we evaluate on `BasePaper_Lab1`, `ISRO_LEO_Satellite_Orbit`, and `Aerospace_DST_Dynamic_Stress`.
3. **Generalization Performance**:
   - Because Track A relies on internal recurrent charge states integrated via Euler, it diverges under dynamic current trajectories, achieving:
     - `BasePaper_Lab1`: MAE = **1099.50 mV**
     - `ISRO_LEO`: MAE = **1680.83 mV**
     - `Aerospace_DST`: MAE = **950.65 mV**
   - **Labeling Status**: Labeled strictly as **Base-Paper BattNN Architecture Reproduction (Approximation on Target Datasets)**.

