# Sparse Optimizer Controller & Invariance Verification
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** REPORT-ENG-STAGE5-SPARSE-OPT-V1  
**Status:** BITWISE INVARIANCE VERIFIED  

---

## 1. Executive Summary

This report documents the implementation and verification of `SparseOptimizerController` in `custom_bms_pinn/adaptation_engine/sparse_optimizer.py`.

A central failure mode in naive sparse neural optimization is **leakage into unselected weights**:
- Even if gradients of unselected parameters are masked to $0.0$, standard optimizers with non-zero weight decay ($L_2$ regularization) will still update the weights:
  $$\theta \leftarrow \theta - \eta (\nabla \mathcal{L} + \lambda_{\text{wd}} \theta) = \theta (1 - \eta \lambda_{\text{wd}}) \neq \theta$$
- Internal momentum buffers (such as in Adam or SGD with momentum) can cause residual numerical drift.

---

## 2. Dual-Layer Isolation Mechanism

`SparseOptimizerController` implements a fail-safe, dual-layer parameter isolation protocol:

```
[Backpropagation]
       │
       ▼
[Layer 1: In-Place Gradient Masking]
       p.grad.data.mul_(mask)
       (Unselected gradients forced to exactly 0.0)
       │
       ▼
[Optimizer Update Step]
       optimizer.step() (configured with weight_decay = 0.0)
       │
       ▼
[Layer 2: Post-Step Parameter Snapping]
       p.data.copy_(mask * p.data + (1.0 - mask) * source_p.data)
       (Unselected weights bitwise restored to source snapshot)
```

---

## 3. Mathematical & Empirical Invariance Verification

Automated regression test `test_11_12_13_sparse_optimizer_invariance` executes 10 intensive adaptation update steps on a reference model with non-zero losses and verifies parameter values against the source snapshot:

- **Unselected Parameter Max Absolute Deviation:** $\mathbf{0.00000000 \times 10^0}$
- **Violated Parameters Count:** $\mathbf{0}$
- **Selected Parameter Update:** Confirmed non-zero update ($\Delta \theta_j \neq 0$).
- **Status:** **BITWISE INVARIANCE VERIFIED (100% PASS)**.

In every Stage 5 benchmark experiment across `BasePaper_Lab1`, `ISRO_LEO`, and `Aerospace_DST`, programmatic verification confirmed:
`unselected_invariant == True` and `max_deviation == 0.0` across all $P - K$ frozen parameters.

