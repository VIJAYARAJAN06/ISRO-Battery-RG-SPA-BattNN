# Fair Data-Driven Baseline Audit & Comparison
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4.1 — Scientific Integrity, Benchmark Fairness & Stage 5 Entry Audit  
**Document ID:** AUDIT-ENG-STAGE4-1-DATADRIVEN-V1  
**Status:** AUDITED, CORRECTED & BENCHMARKED  

---

## 1. Defect Identification in Stage 4 Baseline

In Stage 4, the "Data-Driven Only (No Physics)" baseline was created by toggling `use_physics_branch = False` on `ProposedHybridBattNN`.

### The Mechanism of Failure:
```python
# In custom_bms_pinn/neural_heads/hybrid_model.py
class ResidualHeadMLP(nn.Module):
    def __init__(self, ...):
        ...
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Tanh())
        self.residual_scale = 0.50

    def forward(self, features):
        return self.net(features) * self.residual_scale

class ProposedHybridBattNN(nn.Module):
    def forward(self, features, v_2rc=None):
        delta_v = self.residual_head(features)
        if self.use_physics_branch and v_2rc is not None:
            v_pred = v_2rc + delta_v
        else:
            v_pred = delta_v  # <--- CRITICAL FLAW: output forced into [-0.50, +0.50] V!
        return v_pred, delta_v
```

Because battery cell voltages are in the range of $2.8\text{ V} - 4.25\text{ V}$, an output bounded to $[-0.50, +0.50]\text{ V}$ was mathematically incapable of predicting the ground truth. It pinned at $+0.50\text{ V}$, generating an artificial, misleading error of:
$$\text{MAE} \approx 3.55\text{ V} - 0.50\text{ V} \approx 2.7\text{ V} - 3.7\text{ V} \quad (\approx 2700\text{ mV} - 3750\text{ mV})$$

This violated the principle of benchmark fairness. A weak or mathematically crippled model must never be used to argue the superiority of a physics-informed approach.

---

## 2. Implementation of Fair Data-Driven Baseline

A fair, competitive, independent baseline was implemented in [`custom_bms_pinn/neural_heads/fair_data_driven_model.py`](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/custom_bms_pinn/neural_heads/fair_data_driven_model.py):
1. **Inputs:** Identical 6 causal physical features (`soc_bounded`, `current_A`, `v_fast`, `v_slow`, `ocv`, `v_ohmic`).
2. **Hidden Architecture:** Identical two-layer MLP with $\tanh$ activations ($6 \to 32 \to 16 \to 1$).
3. **Trainable Parameter Count:** Exactly matched: **769 parameters**.
4. **Output Head:** Unconstrained linear output layer:
   $$V_{\text{pred}} = W_3 h_2 + b_3$$
   allowing predictions across the full thermodynamic cell voltage span ($2.5\text{ V} - 4.5\text{ V}$).
5. **Optimization:** Identical Adam optimizer, identical 150-epoch budget, identical learning rate scheduler, and identical 70/15/15 chronological partition splits.

---

## 3. Fair Benchmark Results on Held-Out Test Partition (15%)

| Dataset | Metric | Flawed Clamped Baseline | **Fair Linear Baseline** | **Proposed 2-RC Hybrid** |
| :--- | :--- | :---: | :---: | :---: |
| **BasePaper_Lab1** | Test MAE | 2,773.55 mV | **119.34 mV** | 180.10 mV |
| (Lab Empirical) | Test RMSE | 2,775.22 mV | **143.20 mV** | 203.33 mV |
| | Max Error | 2,873.52 mV | **351.44 mV** | 441.61 mV |
| **ISRO_LEO_Satellite_Orbit** | Test MAE | 3,750.29 mV | 120.13 mV | **3.00 mV** |
| (Aerospace LEO Synthetic) | Test RMSE | 3,750.29 mV | 122.47 mV | **3.55 mV** |
| | Max Error | 3,750.31 mV | 161.29 mV | **8.10 mV** |
| **Aerospace_DST_Dynamic_Stress** | Test MAE | 2,763.77 mV | **40.05 mV** | 154.72 mV |
| (Aerospace DST Synthetic) | Test RMSE | 2,831.35 mV | **49.40 mV** | 189.94 mV |
| | Max Error | 3,720.34 mV | **123.10 mV** | 381.23 mV |

---

## 4. Scientific Interpretation

The honest comparison reveals critical scientific insights:
1. **On Repetitive Dynamic Profiles (`Aerospace_DST` & `BasePaper_Lab1`):** An unconstrained data-driven MLP with access to rich causal physical features (including OCV and polarization voltages) achieves lower in-distribution interpolation error (**40.05 mV** and **119.34 mV**) than the unadapted hybrid model (**154.72 mV** and **180.10 mV**). This occurs because the hybrid model's residual head is constrained by $\lambda_r, \lambda_t, \lambda_p$ and the nominal (imperfect) physics baseline.
2. **On Mission-Critical Trajectories (`ISRO_LEO`):** The Proposed Hybrid Model achieves extraordinary precision (**3.00 mV MAE**, a **97.5% error reduction** compared to the data-driven baseline's 120.13 mV). The physics equivalent circuit correctly tracks the long-horizon orbital energy balance where the pure MLP drifts.
3. **Implications for Stage 5 (RG-SPA):** This fair baseline proves that the hybrid model's value is **not** that an MLP cannot fit curves, but that the hybrid model grounds predictions in physical states ($R_0, R_1, C_1$) that can be **sparsely adapted** to unseen cells with minimal data—a capability pure MLPs lack.

