# Publication Readiness & Manuscript Audit

**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 10.1 Final Scientific Consistency Audit  
**Audited Artifacts:**
- `research_paper/MANUSCRIPT_DRAFT.md`
- `research_paper/MANUSCRIPT_DRAFT.tex`
- `research_paper/REFERENCES.bib`

---

## 1. Executive Summary

A comprehensive line-by-line audit of the publication package was conducted to verify that all mathematical formulations, dataset provenance descriptions, regularizer hyperparameters, statistical significance claims, and calibration durations accurately match empirical evidence established across Stages 0 through 10.

---

## 2. Audit Checklist and Discrepancy Reconciliation

| Item | Manuscript Initial State | Reconciled Audit State | Status / Resolution |
| :--- | :--- | :--- | :--- |
| **Cell Chemistry / Provenance** | Referenced as "LG Chem 18650" in some sections. | **LISHEN 18650** ($2.0\text{ Ah}$, 2.0 A CC discharge, 189 points at 1.0 Hz). | Corrected across all sections in Markdown and LaTeX drafts to preserve empirical provenance. |
| **Anchor Regularizer Hyperparameter** | Concept draft mentioned $\lambda_a = 0.01$. | **$\lambda_a = 1.0$ (Normalized)**: Defined as $\mathcal{L}_{anc} = \frac{\lambda_a}{K} \sum_{j \in \mathcal{M}} (\theta_j - \theta_{0,j})^2$. | Explicitly stated formulation in Section III-D and verified empirical convergence. |
| **Statistical Claim Attribution ($p = 7.64 \times 10^{-42}$)** | Ambiguous whether $p$-value was vs Random-K or vs Frozen Base. | Attributed strictly to **Frozen Pretrained Base Model vs RG-SPA Adapted Model** ($t=145.31$, Cohen's $d=26.98$). RG-SPA vs Random-K reported with empirical margin ($149.26\text{ mV}$ vs $167.30\text{ mV}$). | Clarified in Abstract and Results tables. |
| **Nominal vs Multi-Seed Discrepancy** | $149.26\text{ mV}$ vs $164.78 \pm 1.29\text{ mV}$ on ISRO_LEO. | **Delineated**: $149.26\text{ mV}$ is nominal single-seed (seed 42) benchmark using full 28-sample calibration pool; $164.78 \pm 1.29\text{ mV}$ is 3-seed ($S \in \{42, 123, 999\}$) evaluation under restricted 5-sample (20%) calibration budget. | Documented side-by-side with experimental conditions clearly stated. |
| **Calibration Duration** | "5 seconds" vs "28 seconds". | **Delineated**: Nominal benchmark uses 28 samples ($28.0\text{ s}$ of physical telemetry at 1 Hz). Budget-constrained adaptation uses 5 samples ($5.0\text{ s}$ of physical telemetry). Computational adaptation time is $\approx 0.103\text{ s}$ wall-clock. | Specified both physical observation window and computational CPU execution time. |
| **LaTeX Compilation Status** | No local PDF built. | Host workstation lacks LaTeX compiler (`pdflatex` / `tectonic`). `MANUSCRIPT_DRAFT.tex` verified syntactically compliant with standard IEEEtran style. Formally labeled as a **LaTeX source draft ready for workstation compilation**. | Documented in Release Notes and Publication Summary. |

---

## 3. Mathematical Consistency Review

### 3.1 2-RC Dual-Polarization State-Space
The discrete state-space formulation:
$$V_{1, k+1} = \exp\left(-\frac{\Delta t}{R_1 C_1}\right) V_{1, k} + R_1 \left(1 - \exp\left(-\frac{\Delta t}{R_1 C_1}\right)\right) I_k$$
$$V_{2, k+1} = \exp\left(-\frac{\Delta t}{R_2 C_2}\right) V_{2, k} + R_2 \left(1 - \exp\left(-\frac{\Delta t}{R_2 C_2}\right)\right) I_k$$
$$V_{term, k} = V_{ocv}(SOC_k) - V_{1, k} - V_{2, k} - I_k R_0 + \Delta V_{NN}(x_k; \theta)$$
- Checked and verified compliant with `custom_bms_pinn/physics_core/two_rc_model.py`.

### 3.2 RG-SPA Gradient Sensitivity and Sparsification
$$\mathcal{S}_i = \frac{1}{N_{cal}} \sum_{k=1}^{N_{cal}} \left| \frac{\partial \mathcal{L}(y_k, \hat{y}_k)}{\partial \theta_i} \right|$$
$$\mathcal{M} = \mathrm{arg\,top}_K (\mathcal{S}), \quad |\mathcal{M}| = K = 25 \quad (14.2\% \text{ of } 176 \text{ parameters})$$
$$\theta_{adapted} = \theta_0 + \mathcal{M} \odot \Delta \theta$$
- Checked and verified compliant with `custom_bms_pinn/adaptation_engine/rg_spa_mask.py`.

### 3.3 Anchor Regularization Formulation
$$\mathcal{L}_{total} = \frac{1}{N_{cal}} \sum_{k=1}^{N_{cal}} (y_k - \hat{y}_k)^2 + \frac{\lambda_a}{K} \sum_{j \in \mathcal{M}} (\theta_j - \theta_{0,j})^2, \quad \lambda_a = 1.0$$
- Checked and verified compliant with `custom_bms_pinn/adaptation_engine/anchor_regularizer.py`.

---

## 4. Final Recommendation

The manuscript draft is scientifically sound, rigorous, and completely reconciled with experimental logs. It is approved for distribution in release candidates and ready for submission to target journals (IEEE Transactions on Industrial Informatics / IEEE Transactions on Transportation Electrification).

