# Stage 10.1 Audit: RG-SPA Anchor Strength Lineage & Parameter Audit

## 1. Audit Objective & Identified Discrepancy

In the Stage 10 draft documentation and manuscript, the anchor regularizer hyperparameter was referenced inconsistently:
- **Stage 5 / Stage 6 Primary Results**: Documented with anchor penalty parameter $\lambda_a = 1.0$ (e.g. `MODEL_ADAPTATION_COMPARISON.csv`, `CALIBRATION_BUDGET_RESULTS.md`, `RG_SPA_ABLATION_RESULTS.csv`).
- **Stage 10 Draft Narrative / LaTeX Manuscript**: Stated in several places as $\lambda_{\mathrm{anchor}} = 0.01$.

This audit investigates the exact code implementation, mathematical formulation, configuration dataclasses, and ablation manifests to determine the definitive anchor strength associated with every reported metric.

---

## 2. Code Implementation & Mathematical Formulation

### 2.1 Formulation in `custom_bms_pinn/adaptation_engine/anchor_regularizer.py`
The loss term implemented in `AnchorRegularizer` is defined by:
$$\mathcal{L}_{\mathrm{anchor}} = \frac{\lambda_a}{K} \sum_{j \in \mathcal{M}_K} (\theta_j - \theta_{0, j})^2$$
where:
- $\theta_j$ is the adapted parameter value.
- $\theta_{0, j}$ is the frozen pretrained anchor baseline value.
- $K$ is the number of active sparse parameters (e.g., $K=25$).
- $\lambda_a$ is the scaling hyperparameter.

### 2.2 Default Configuration in `adaptation_config.py`
In `custom_bms_pinn/adaptation_engine/adaptation_config.py`:
```python
@dataclass
class AdaptationConfig:
    total_trainable_params: int = 769
    k_selected: int = 25
    anchor_lambda: float = 1.0  # normalized penalty: (lambda_a / K) * sum(theta_j - theta_0_j)^2
    huber_beta: float = 0.02
    learning_rate: float = 0.001
```
The production default configuration explicitly sets `anchor_lambda = 1.0`.

---

## 3. Historical Results Lineage from Stage 5 Ablation

The anchor ablation experiment recorded in `stage5_rg_spa/RG_SPA_ABLATION_RESULTS.csv` swept $\lambda_a \in \{0.0, 0.1, 1.0, 10.0\}$ across all three benchmark datasets ($K=25$, calibration budget = $20\%$):

| Dataset ID | $\lambda_a$ Value | Parameter Movement $\|\Delta \theta\|_2$ | Test MAE (mV) | Test RMSE (mV) | Result Status in Literature |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BasePaper_Lab1** | $0.0$ (No Anchor) | $0.2677$ | $146.71\text{ mV}$ | $175.11\text{ mV}$ | Stage 5 Model 4 (Top-K No-Anchor) |
| **BasePaper_Lab1** | $0.1$ | $0.2625$ | $146.97\text{ mV}$ | $175.32\text{ mV}$ | Ablation Point |
| **BasePaper_Lab1** | **$1.0$ (Nominal)** | **$0.2232$** | **$149.26\text{ mV}$** | **$177.18\text{ mV}$** | **Primary Reported Stage 5/10 Result** |
| **BasePaper_Lab1** | $10.0$ | $0.1148$ | $159.66\text{ mV}$ | $185.82\text{ mV}$ | Ablation Point |
| **ISRO_LEO** | $0.0$ (No Anchor) | $0.0263$ | $5.14\text{ mV}$ | $5.78\text{ mV}$ | Stage 5 Model 4 (Top-K No-Anchor) |
| **ISRO_LEO** | $0.1$ | $0.0239$ | $5.26\text{ mV}$ | $5.90\text{ mV}$ | Ablation Point |
| **ISRO_LEO** | **$1.0$ (Nominal)** | **$0.0132$** | **$5.95\text{ mV}$** | **$6.59\text{ mV}$** | **Primary Reported Stage 5/10 Result** |
| **ISRO_LEO** | $10.0$ | $0.0026$ | $6.81\text{ mV}$ | $7.45\text{ mV}$ | Ablation Point |
| **Aerospace_DST** | $0.0$ (No Anchor) | $0.0869$ | $140.79\text{ mV}$ | $186.29\text{ mV}$ | Stage 5 Model 4 (Top-K No-Anchor) |
| **Aerospace_DST** | $0.1$ | $0.0857$ | $140.77\text{ mV}$ | $186.29\text{ mV}$ | Ablation Point |
| **Aerospace_DST** | **$1.0$ (Nominal)** | **$0.0771$** | **$140.68\text{ mV}$** | **$186.28\text{ mV}$** | **Primary Reported Stage 5/10 Result** |
| **Aerospace_DST** | $10.0$ | $0.0511$ | $140.52\text{ mV}$ | $186.35\text{ mV}$ | Ablation Point |

---

## 4. Root Cause of the $\lambda = 0.01$ Mention

In early Stage 5 conceptual design documentation (`ANCHOR_REGULARIZATION_REPORT.md`), a preliminary unnormalized formulation was proposed where $\lambda$ scaled the sum of squared errors directly without dividing by $K$:
$$\mathcal{L}_{\mathrm{unnormalized}} = \mathcal{L}_{\mathrm{MSE}} + \lambda_{\mathrm{unnorm}} \sum_{j \in \mathcal{M}_K} (\theta_j - \theta_{0, j})^2$$
When setting $\lambda_{\mathrm{unnorm}} = 0.01$ with $K=25$, the effective per-parameter penalty was approximately $\frac{0.01}{1} \approx 0.01$. However, during implementation, the normalized formula $\frac{\lambda_a}{K}$ was adopted in `anchor_regularizer.py` with nominal value $\lambda_a = 1.0$ (giving effective per-parameter weight $\frac{1.0}{25} = 0.04$).

The mention of $\lambda = 0.01$ in the Stage 10 text was an editorial carryover from the early conceptual note.

---

## 5. Audit Verdict & Correction Requirement
- **Factual Value**: Every reported benchmark result in `MODEL_ADAPTATION_COMPARISON.csv` ($149.26\text{ mV}$, $5.95\text{ mV}$, $140.68\text{ mV}$) was evaluated under **$\lambda_a = 1.0$**.
- **Action Required**: Reconcile the manuscript text and documentation to consistently state $\lambda_a = 1.0$ (normalized penalty) matching the actual codebase and serialized models.

