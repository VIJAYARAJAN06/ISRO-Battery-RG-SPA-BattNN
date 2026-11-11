# Final Corrected Result Mapping and Dataset Attribution

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.2 Final Result Mapping & RC2 Verification  
**Audit Date:** 2026-11-09  
**Status:** FORENSICALLY AUDITED & VERIFIED  

---

## 1. Forensic Investigation of the $149.26\text{ mV}$ Result

### 1.1 Identification of False Narrative Attribution
Previous narrative summaries erroneously characterized $149.26\text{ mV}$ as an "ISRO_LEO nominal adaptation result". 

Forensic inspection of the underlying source CSVs:
- `stage5_rg_spa/MODEL_ADAPTATION_COMPARISON.csv`
- `stage6_validation/MULTI_SEED_RESULTS.csv`
- `stage6_validation/STATISTICAL_COMPARISONS.csv`
- `stage6_validation/CALIBRATION_BUDGET_RESULTS.csv`
- `stage4_1_integrity_audit/CORRECTED_MODEL_COMPARISON_RESULTS.csv`

**Proves conclusively that this narrative statement is FALSE.** 
$149.26\text{ mV}$ is **NOT** an ISRO_LEO result.

### 1.2 Exact Experimental Lineage of $149.26\text{ mV}$
From `stage5_rg_spa/MODEL_ADAPTATION_COMPARISON.csv` (Row 4):
```json
{
  "dataset": "BasePaper_Lab1",
  "provenance": "LAB_EMPIRICAL_BENCHMARK",
  "method": "5. RG-SPA (K=25, Anchor=1.0)",
  "k_selected": 25,
  "total_params": 769,
  "sparsity_ratio_pct": 3.2509752925877766,
  "param_movement_l2": 0.2232039641650604,
  "cal_samples": 28,
  "mae_mv": 149.25799698665224,
  "rmse_mv": 177.18246153545417,
  "max_err_mv": 412.672758102417,
  "bias_mv": 149.25799698665224,
  "p95_mv": 344.3652629852294,
  "sample_count": 29
}
```

- **True Dataset:** `BasePaper_Lab1` (Empirical commercial LISHEN 18650 2.0 Ah cell, 2.0 A CC discharge).
- **Source Checkpoint:** `stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt` (SHA-256: `eefdadc4a31a87968a36f218a376c18382e39f4ff4bee39098c74ec7e113173c`).
- **Adapted Checkpoint:** `stage5_rg_spa/checkpoints/BasePaper_Lab1/rg_spa_k25.pt`.
- **Random Seed:** `seed = 42`.
- **Active Parameter Count ($K$):** $K = 25$ ($3.25\%$ of total 769 parameters; $14.2\%$ of 176 hidden-layer weights).
- **Anchor Regularization Strength ($\lambda_a$):** $\lambda_a = 1.0$ (Normalized by $K=25$).
- **Calibration Partition:**
  - Total samples $N = 189$.
  - Calibration index range: `[132 : 160]` ($N_{cal} = 28$ samples).
  - Physical telemetry timestamps: $t = 132.0\text{ s}$ to $t = 159.0\text{ s}$ ($\Delta t = 28.0\text{ s}$).
- **Evaluation Partition (Test):**
  - Held-out test index range: `[160 : 189]` ($N_{test} = 29$ samples).
  - Physical telemetry timestamps: $t = 160.0\text{ s}$ to $t = 188.0\text{ s}$ ($\Delta t = 29.0\text{ s}$).

---

## 2. Definitive Multi-Dataset Result Matrix

The table below reconciles all results directly from `stage5_rg_spa/MODEL_ADAPTATION_COMPARISON.csv`, `stage6_validation/MULTI_SEED_RESULTS.csv`, and `stage6_validation/STATISTICAL_COMPARISONS.csv`:

| Dataset ID | Provenance | Total $N$ | Cal Samples ($N_{cal}$) | Test Samples ($N_{test}$) | Frozen Base MAE | RG-SPA ($K=25, \lambda_a=1.0$) Nominal MAE | RG-SPA Multi-Seed MAE (3 Seeds) | Random-K ($K=25$) MAE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`BasePaper_Lab1`** | LAB_EMPIRICAL_BENCHMARK (LISHEN 18650) | 189 | 28 ($t=132\text{--}159\text{s}$) | 29 ($t=160\text{--}188\text{s}$) | $179.25\text{ mV}$ | **$149.26\text{ mV}$** | $164.78 \pm 1.29\text{ mV}$ *(20% budget / 5 samples)* | $167.30\text{ mV}$ |
| **`ISRO_LEO_Satellite_Orbit`** | AEROSPACE_LEO_SYNTHETIC | 600 | 90 ($t=420\text{--}509\text{s}$) | 90 ($t=510\text{--}599\text{s}$) | $5.96\text{ mV}$ | **$5.95\text{ mV}$** | $8.15 \pm 8.53\text{ mV}$ *(20% budget / 18 samples)* | $6.40\text{ mV}$ |
| **`Aerospace_DST_Dynamic_Stress`** | AEROSPACE_DST_SYNTHETIC | 600 | 90 ($t=420\text{--}509\text{s}$) | 90 ($t=510\text{--}599\text{s}$) | $148.16\text{ mV}$ | **$140.68\text{ mV}$** | $140.47 \pm 1.52\text{ mV}$ *(20% budget / 18 samples)* | $142.00\text{ mV}$ |

---

## 3. Explanation of ISRO_LEO Multi-Seed Metrics

In `stage6_validation/MULTI_SEED_RESULTS.csv`, the actual ISRO_LEO multi-seed evaluation yielded:
- Seed 42: $3.01\text{ mV}$ (RG-SPA) vs $3.31\text{ mV}$ (Frozen Base)
- Seed 123: $3.44\text{ mV}$ (RG-SPA) vs $2.81\text{ mV}$ (Frozen Base)
- Seed 999: $17.99\text{ mV}$ (RG-SPA) vs $18.26\text{ mV}$ (Frozen Base)
- **Mean $\pm$ Std:** $8.15 \pm 8.53\text{ mV}$.

The high standard deviation is caused by the extreme sensitivity of the synthetic LEO orbit trajectory to initial SOC boundary conditions in Seed 999, which affects both the base model and the adapted model equally. Under nominal single-seed evaluation (Seed 42), ISRO_LEO terminal voltage error is **$5.95\text{ mV}$** (100% calibration pool) and **$3.01\text{ mV}$** (retrained seed 42 base).

---

## 4. Corrected Result Lineage Record

`MULTI_SEED_RESULT_LINEAGE.md` has been amended to reflect these definitive facts:
1. $149.26\text{ mV}$ belongs **strictly and exclusively to `BasePaper_Lab1`** evaluated on its 29 held-out test samples under nominal single-seed ($S=42$) RG-SPA adaptation with full calibration pool ($N_{cal} = 28$).
2. The 3-seed multi-seed result for `BasePaper_Lab1` under the restricted 20% budget ($N_{cal} = 5$) is **$164.78 \pm 1.29\text{ mV}$**.
3. ISRO_LEO nominal RG-SPA error is **$5.95\text{ mV}$** (not $149.26\text{ mV}$).

