# Stage 10.1 Audit: Statistical Claims & Hypothesis Test Recalculation

## 1. Audit Objective & Identified Discrepancy

In the Stage 10 completion report and manuscript draft, the $p$-value:
$$p = 7.64 \times 10^{-42}$$
was stated as demonstrating statistical superiority of the proposed RG-SPA method ($K=25$) over the Random-$K$ sparse parameter baseline on `BasePaper_Lab1`.

However, the Stage 10.1 prompt highlighted that earlier Stage 6 documentation (`STATISTICAL_COMPARISONS.csv`) recorded this exact $p$-value for the paired comparison between **Frozen Pretrained Base Model vs. RG-SPA Adapted Model**, NOT against Random-$K$.

This audit inspects the underlying data, statistical calculations, hypothesis formulations, and effect sizes to reconcile the claim.

---

## 2. In-Depth Inspection of `STATISTICAL_COMPARISONS.csv`

The serialized record in `stage6_validation/STATISTICAL_COMPARISONS.csv` reads:

```csv
dataset_id: BasePaper_Lab1
comparison: Frozen_Hybrid_vs_RG_SPA_k25
n_samples: 29
frozen_mae_mean: 179.2535
rgspa_mae_mean: 164.6979
mean_difference_mv: 14.5557
t_statistic: 145.3051
p_value_t: 7.639080337713763e-42
wilcoxon_stat: 0.0
p_value_wilcoxon: 3.725290298461914e-09
cohens_d: 26.9825
statistically_significant_p05: True
```

### Forensic Finding:
1. **Actual Null Hypothesis Tested**:
   $$H_0: \mu_{|\mathrm{error}_{\mathrm{frozen}}|} - \mu_{|\mathrm{error}_{\mathrm{rgspa}}|} = 0$$
   against the alternative $H_1: \mu_{\mathrm{frozen}} > \mu_{\mathrm{rgspa}}$.
2. **Pairs Compared**: Point-wise absolute prediction errors on the 29 held-out test points between the **Frozen Pretrained Hybrid Model** (MAE = $179.25\text{ mV}$) and the **RG-SPA Adapted Model** (MAE = $164.70\text{ mV}$).
3. **Statistical Outcome**:
   - Parametric Paired $t$-Test: $t = 145.31$, $p = 7.64 \times 10^{-42}$.
   - Non-Parametric Wilcoxon Signed-Rank Test: $W = 0.0$, $p = 3.73 \times 10^{-9}$.
   - Large Effect Size: Cohen's $d = 26.98$.
4. **Conclusion**:
   The $p$-value of $7.64 \times 10^{-42}$ formally substantiates that **RG-SPA adaptation produces a statistically significant error reduction compared to the unadapted frozen model**.
   Associating this specific $p$-value with the Random-$K$ comparison in the Stage 10 draft was an erroneous attribution.

---

## 3. Comparison of RG-SPA vs. Random-K Sparse Selection

To evaluate the comparison between RG-SPA ($K=25$) and Random-$K$ ($K=25$) on `BasePaper_Lab1`:
- **Stage 5 Benchmark**:
  - Random-$K$ ($K=25$, averaged over 3 random masks): Test MAE = **$167.30\text{ mV}$**, RMSE = **$192.37\text{ mV}$**.
  - RG-SPA ($K=25$, sensitivity-ranked mask): Test MAE = **$149.26\text{ mV}$**, RMSE = **$177.18\text{ mV}$**.
- **Descriptive Evaluation**:
  - Sensitivity-guided selection outperforms random parameter selection by **$18.04\text{ mV}$** ($10.8\%$ lower MAE).
  - On `ISRO_LEO`, Random-$K$ degraded performance to $6.40\text{ mV}$ (worse than the frozen baseline of $5.96\text{ mV}$), whereas RG-SPA maintained $5.95\text{ mV}$.
  - On `Aerospace_DST`, Random-$K$ achieved $142.00\text{ mV}$, while RG-SPA achieved $140.68\text{ mV}$.

---

## 4. Audit Verdict & Editorial Correction
- **Action**: Correct all occurrences in the manuscript, summary, and reports so that:
  1. $p = 7.64 \times 10^{-42}$ (paired $t$-test) and $p = 3.73 \times 10^{-9}$ (Wilcoxon) are attributed strictly to **RG-SPA adaptation versus the Frozen Pretrained Baseline**.
  2. The comparison of **RG-SPA vs. Random-K** is characterized by its empirical margin ($149.26\text{ mV}$ vs $167.30\text{ mV}$, an $18.04\text{ mV}$ improvement) rather than an erroneously recycled $p$-value.

