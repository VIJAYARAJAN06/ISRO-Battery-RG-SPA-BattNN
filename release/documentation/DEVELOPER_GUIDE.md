# Unified 2-RC RG-SPA-BattNN: Developer Guide

## 1. Architectural Foundations & Modularity

The codebase is organized into strict functional packages with zero circular dependencies:

```
custom_bms_pinn/
├── data_engine/        # Telemetry ingestion, schema validation, splitters
├── physics_core/       # Pure 2-RC equivalent circuit, SOC, and OCV models
├── neural_heads/       # PyTorch hybrid model architectures and feature scalers
├── adaptation_engine/  # RG-SPA sensitivities, Top-k masking, and sparse AdamW
└── product/            # Streaming runtime, FastAPI endpoints, SQLite storage
```

---

## 2. Mathematical Contracts

### 2.1 Sign Convention
- **Discharge**: $I > 0$ (Terminal voltage drops, bulk charge decrements).
- **Charge**: $I < 0$ (Terminal voltage rises, bulk charge increments).

### 2.2 Analytical Zero-Order Hold (ZOH)
The linear continuous ODE for each RC polarization branch is:
$$\frac{d V_i}{dt} = -\frac{1}{R_i C_i} V_i + \frac{1}{C_i} I$$
Under piecewise-constant current across $\Delta t$, the exact discrete mapping is:
$$V_{i, k+1} = e^{-\frac{\Delta t}{\tau_i}} V_{i, k} + R_i \left(1 - e^{-\frac{\Delta t}{\tau_i}}\right) I_k$$

### 2.3 RG-SPA First-Order Sensitivity Ranking
Per-sample absolute gradient sensitivities are evaluated over calibration split $\mathcal{D}_{\mathrm{cal}}$:
$$s_j = \frac{1}{N_c} \sum_{i=1}^{N_c} \left| \frac{\partial \ell_i}{\partial \theta_j} \right|$$
Deterministic Top-k masking selects the $K$ largest $s_j$ with lexical index tie-breaking.

### 2.4 Sparse Update Invariance Contract
All parameters $j \notin \mathcal{M}_K$ must maintain exact bitwise invariance:
$$\theta_{\mathrm{adapted}, j} \equiv \theta_{\mathrm{base}, j} \quad \forall j \notin \mathcal{M}_K$$
Enforced via `SparseOptimizerController` in `sparse_optimizer.py`.

---

## 3. Extending the Platform

### Adding a New Cell Chemistry
1. Create a new `BatteryConfig` entry specifying nominal capacity, Ohmic resistance, and RC parameters.
2. Provide a 21-point monotonic OCV lookup table in `OCVModel`.
3. Pretrain or adapt Track B weights using `custom_bms_pinn/training/trainer.py`.

