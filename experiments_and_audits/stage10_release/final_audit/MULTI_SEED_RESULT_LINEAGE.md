# Stage 10.1 Audit: Multi-Seed vs. Single-Seed Result Lineage

## 1. Audit Objective & Discrepancy Overview

The Stage 10.1 audit requires reconciling the single-seed benchmark results reported in Stage 5 and Stage 10 against the multi-seed evaluation results generated in Stage 6:

| Benchmark Dataset | Stage 5 Nominal Single Run (Seed 42) | Stage 6 Multi-Seed Mean $\pm$ Std ($S \in \{42, 123, 999\}$) | Stage 10 Summary Table |
| :--- | :---: | :---: | :---: |
| **BasePaper_Lab1** | **$149.26\text{ mV}$** | **$164.78 \pm 1.29\text{ mV}$** | **$149.26\text{ mV}$** |
| **ISRO_LEO_Satellite_Orbit** | **$5.95\text{ mV}$** | **$8.15 \pm 8.53\text{ mV}$** | **$5.95\text{ mV}$** |
| **Aerospace_DST_Dynamic_Stress** | **$140.68\text{ mV}$** | **$140.47 \pm 1.52\text{ mV}$** | **$140.68\text{ mV}$** |

---

## 2. In-Depth Lineage Investigation

### 2.1 The Stage 5 Nominal Benchmark Experiment
- **Manifest**: `stage5_rg_spa/MODEL_ADAPTATION_COMPARISON.csv`.
- **Pretrained Checkpoint Origin**:
  - `BasePaper_Lab1`: `stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt` (Epoch 145, pretraining MAE = $180.10\text{ mV}$).
  - `ISRO_LEO`: `stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt` (Epoch 53, pretraining MAE = $3.00\text{ mV}$).
  - `Aerospace_DST`: `stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt` (Epoch 148, pretraining MAE = $154.72\text{ mV}$).
- **Adaptation Configuration**: Seed = 42, $K=25$, $\lambda_a = 1.0$, Optimizer = Adam ($lr=0.001$, 80 epochs), Hub loss $\beta=0.02$.
- **Calibration Split**: Full $15\%$ validation partition ($N_c = 28$ samples for `BasePaper_Lab1`, $N_c = 90$ samples for `ISRO_LEO` and `Aerospace_DST`).
- **Achieved Test MAE**:
  - `BasePaper_Lab1`: **$149.26\text{ mV}$**
  - `ISRO_LEO`: **$5.95\text{ mV}$**
  - `Aerospace_DST`: **$140.68\text{ mV}$**

### 2.2 The Stage 6 Multi-Seed Replication Experiment
- **Manifest**: `stage6_validation/MULTI_SEED_RESULTS.csv` and `STATISTICAL_COMPARISONS.csv`.
- **Methodology**: In Stage 6, to test robustness against initialization and training stochasticity, models were re-trained from scratch and then adapted across three distinct seeds $S \in \{42, 123, 999\}$ using a restricted $20\%$ calibration pool subset ($N_{\mathrm{sub}} = 5$ samples for `BasePaper_Lab1`, $N_{\mathrm{sub}} = 18$ samples for `ISRO_LEO` and `Aerospace_DST`).
- **Individual Seed Results (Test MAE in mV)**:

| Dataset | Seed 42 | Seed 123 | Seed 999 | Multi-Seed Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $163.81\text{ mV}$ | $164.28\text{ mV}$ | $166.24\text{ mV}$ | **$164.78 \pm 1.29\text{ mV}$** |
| **ISRO_LEO_Satellite_Orbit** | $3.01\text{ mV}$ | $3.44\text{ mV}$ | $17.99\text{ mV}$ | **$8.15 \pm 8.53\text{ mV}$** |
| **Aerospace_DST_Dynamic_Stress** | $141.44\text{ mV}$ | $141.26\text{ mV}$ | $138.72\text{ mV}$ | **$140.47 \pm 1.52\text{ mV}$** |

---

## 3. Key Distinctions & Reconciled Explanation

1. **Why `BasePaper_Lab1` is $149.26\text{ mV}$ vs $164.78\text{ mV}$**:
   - The Stage 5 nominal result ($149.26\text{ mV}$) utilized the full 28-sample calibration partition ($100\%$ of $D_{\text{cal}}$) on the optimal Stage 4 checkpoint.
   - The Stage 6 multi-seed benchmark ($164.78\text{ mV}$) utilized an ultra-sparse budget of only 5 calibration samples ($20\%$ of $D_{\text{cal}}$) across freshly initialized models.
   - Both numbers are scientifically valid and experimentally verified; they represent different calibration data regimes.
2. **Why `ISRO_LEO` is $5.95\text{ mV}$ vs $8.15\text{ mV}$**:
   - On the nominal checkpoint with full 90 calibration samples, RG-SPA achieved $5.95\text{ mV}$.
   - Under multi-seed training with 18 samples, seeds 42 and 123 achieved $3.01\text{ mV}$ and $3.44\text{ mV}$, while seed 999 converged to a higher local optimum ($17.99\text{ mV}$), yielding an average of $8.15 \pm 8.53\text{ mV}$.
3. **Why `Aerospace_DST` is $140.68\text{ mV}$ vs $140.47\text{ mV}$**:
   - On `Aerospace_DST`, the nominal 90-sample calibration achieved $140.68\text{ mV}$, while the multi-seed 18-sample average achieved $140.47\text{ mV}$—a difference of less than $0.21\text{ mV}$ ($< 0.15\%$), demonstrating remarkable stability across calibration regimes.

---

## 4. Audit Verdict & Editorial Requirement
- Both sets of metrics must be clearly delineated:
  - Table 1 should report the **Nominal Canonical Benchmark** (Full $D_{\text{cal}}$, nominal checkpoint).
  - Table 2 should report the **Multi-Seed Robustness & Restricted Budget Sweep** (3 seeds, mean $\pm$ std).
- Conflating the two without identifying sample counts and seed configurations created ambiguity and is now fully clarified.

