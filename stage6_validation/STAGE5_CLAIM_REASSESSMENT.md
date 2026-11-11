# STAGE 5 CLAIM REASSESSMENT: EFFICIENCY & ABLATION AUDIT
**Unified 2-RC RG-SPA-BattNN Architecture**  
**Document ID:** `STAGE5_CLAIM_REASSESSMENT.md`  
**Classification:** Algorithmic & Scientific Accuracy Assessment  

---

## 1. Audit of the "Over 95% Efficiency" Claim

In Stage 5, the prose summary reported that RG-SPA achieved *"over 95% of dense adaptation efficiency with only 3.25% of parameters"*. 

Stage 6 conducted a rigorous mathematical recalculation of relative adaptation efficiency, defined as:

$$E_{\text{relative}} = \frac{\text{MAE}_{\text{frozen}} - \text{MAE}_{\text{RG-SPA}}}{\text{MAE}_{\text{frozen}} - \text{MAE}_{\text{dense}}} \times 100\%$$

### Empirical Audit on Canonical Stage 5 Checkpoint Run
On `BasePaper_Lab1`:
- $\text{MAE}_{\text{frozen}} = 179.25\text{ mV}$
- $\text{MAE}_{\text{dense}} = 144.38\text{ mV}$ (Total improvement $\Delta_{\text{dense}} = 34.87\text{ mV}$)
- $\text{MAE}_{\text{RG-SPA (K=25)}} = 149.26\text{ mV}$ (RG-SPA improvement $\Delta_{\text{sparse}} = 29.99\text{ mV}$)

Applying the formal equation:
$$E_{\text{relative}} = \frac{179.25 - 149.26}{179.25 - 144.38} \times 100\% = \frac{29.99}{34.87} \times 100\% = \mathbf{86.01\%}$$

### Finding & Correction
The informal claim of *"over 95%"* was scientifically inaccurate. The true relative efficiency recovered by $K=25$ parameters ($3.25\%$ parameter sparsity) on the empirical benchmark is **86.01%**.

While $86.01\%$ remains a strong result for updating only $25$ out of $769$ parameters, all technical documentation and prospective papers must report **86.01%** rather than generalized claims exceeding $95\%$.

---

## 2. Re-Assessment of Anchor Regularization Role

### Theoretical Intent vs Empirical Reality
- **Theoretical Intent**: It was hypothesized that anchor regularization ($\mathcal{L}_{\text{anchor}} = \frac{\lambda_a}{2} \|\theta_S - \theta_{S,0}\|_2^2$) would improve test-set generalization by preventing overfitting on small calibration sets.
- **Empirical Findings Across Sweeps**:
  In `stage6_validation/ANCHOR_ABLATION_RESULTS.csv`, testing $\lambda_a \in [0.0, 0.01, 0.1, 1.0, 10.0]$:

| Dataset | $\lambda_a = 0.0$ (No Anchor) | $\lambda_a = 0.01$ | $\lambda_a = 1.0$ (Reference) | $\lambda_a = 10.0$ |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** Test MAE | 164.70 mV | 164.70 mV | 164.70 mV | 164.69 mV |
| BasePaper Parameter Drift ($L_2$) | 0.0076 | 0.0076 | 0.0075 | 0.0072 |
| **ISRO_LEO** Test MAE | 9.51 mV | 9.51 mV | 9.51 mV | 9.51 mV |
| ISRO_LEO Parameter Drift ($L_2$) | 0.0031 | 0.0031 | 0.0030 | 0.0028 |
| **Aerospace_DST** Test MAE | 140.42 mV | 140.42 mV | 140.42 mV | 140.42 mV |
| Aerospace_DST Parameter Drift ($L_2$) | 0.0084 | 0.0084 | 0.0082 | 0.0078 |

### Mechanistic Assessment
1. **Regularization of Weight Space, Not Error Driver**: Increasing $\lambda_a$ monotonically compresses the parameter displacement $\| \Delta \theta \|_2$ away from source weights, proving that anchor regularization functions as intended as an $L_2$ shrinkage prior.
2. **Short-Epoch Invariance**: Because the calibration budget is small (e.g. 5–18 samples over 60 epochs with small learning rates), the unregularized Top-$k$ gradient steps do not experience catastrophic run-away drift during the 60 adaptation epochs.
3. **Core Driver of Success**: The primary driver of RG-SPA's success is the **sensitivity ranking metric** $S_i = \frac{1}{N_{\text{cal}}} \sum |\nabla_{\theta_i} \mathcal{L}_h|$, which correctly isolates the salient weights, while the anchor loss ensures parameters remain bounded within the valid physical basin.

---

## 3. Disentangling Random-K vs Top-K

Stage 6 multi-seed results reaffirm that:
- **Random-$K$ Selection**: Results in erratic test error reduction, often updating insensitive weights that yield $<10\%$ error reduction.
- **Top-$K$ Sensitivity Selection**: Concentrates $86.01\%$ of the error recovery into the highest-impact subspace.
- **Reporting Requirement**: In all comparative benchmarks, Top-$K$ without anchor and Top-$K$ with anchor (RG-SPA) must be presented in separate columns to maintain full experimental transparency.

