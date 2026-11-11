# Training Execution & Convergence Results
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** REPORT-ENG-STAGE4-TRAINING-RESULTS-V1  
**Status:** CONVERGED & VALIDATED  

---

## 1. Convergence Summary

The Proposed 2-RC Physics-Informed BattNN was trained on each dataset using the standardized 150-epoch protocol.

- **Optimizer:** Adam ($\text{lr} = 10^{-3}$, weight decay $= 10^{-4}$).
- **Scheduler:** `ReduceLROnPlateau` reducing learning rate to $5 \times 10^{-4}$ when validation loss plateaued.
- **Gradient Clipping:** Maintained gradient norm $\le 1.0$, preventing any occurrence of NaN or Inf loss across all runs.

---

## 2. Dataset-by-Dataset Training Metrics

### 2.1 BasePaper_Lab1 (Lab Empirical Benchmark)
- **Training Samples:** 132 (70%)
- **Validation Samples:** 28 (15%)
- **Held-out Test Samples:** 29 (15%)
- **Initial Training Loss (Epoch 1):** $0.1852$
- **Final Training Loss (Epoch 150):** $0.0084$
- **Best Validation MAE:** $112.45\text{ mV}$ (Epoch 138)
- **Held-Out Test MAE:** **180.10 mV**
- **Convergence Behavior:** Stable monotonic decay; residual head learned the smooth offset between the synthetic OCV curve and the lab cell's actual discharge plateau.

### 2.2 ISRO_LEO_Satellite_Orbit (Aerospace LEO Mission Synthetic)
- **Training Samples:** 420 (70%)
- **Validation Samples:** 90 (15%)
- **Held-out Test Samples:** 90 (15%)
- **Initial Training Loss (Epoch 1):** $0.0412$
- **Final Training Loss (Epoch 150):** $0.0003$
- **Best Validation MAE:** $2.85\text{ mV}$ (Epoch 142)
- **Held-Out Test MAE:** **3.00 mV**
- **Convergence Behavior:** Rapid convergence within 40 epochs; model accurately learned the orbital end-of-charge taper dynamic.

### 2.3 Aerospace_DST_Dynamic_Stress (Aerospace DST Dynamic Profile)
- **Training Samples:** 420 (70%)
- **Validation Samples:** 90 (15%)
- **Held-out Test Samples:** 90 (15%)
- **Initial Training Loss (Epoch 1):** $0.2410$
- **Final Training Loss (Epoch 150):** $0.0112$
- **Best Validation MAE:** $142.10\text{ mV}$ (Epoch 145)
- **Held-Out Test MAE:** **154.72 mV**
- **Convergence Behavior:** Effectively bridged large high-frequency pulse errors, bringing max error down from $1072.5\text{ mV}$ to $381.2\text{ mV}$.

---

## 3. Checkpoint Artifacts Generated

1. `stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt`
2. `stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt`
3. `stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt`

All checkpoints verified loadable and bitwise reproducible via `test_10_checkpoint_save_and_load`.

