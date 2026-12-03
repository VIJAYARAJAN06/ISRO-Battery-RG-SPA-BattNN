# Preprocessing Specification & Statistical Isolation

**Document ID:** `PPS-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Preprocessing Engineering Standard

---

## 1. Preprocessing Philosophy

In the Unified 2-RC RG-SPA-BattNN pipeline, data preprocessing operations are **explicit, stateless, and mathematically deterministic**. Raw data files on disk are immutable and are never modified in-place.

```
[Raw Immutable File] ──> [DatasetLoader] ──> [Quality Validator] ──> [DatasetSplitter] 
                                                                             │
                    ┌────────────────────────────────────────────────────────┴─────────────────┐
                    ▼                                                                          ▼
         [Calibration Partition]                                                       [Test Partition]
                    │                                                                          │
                    ▼                                                                          ▼
     [NormalizationScaler.fit()]                                                    [Frozen Transform]
                    │                                                                          │
                    ▼                                                                          ▼
       Normalized Calibration                                                         Normalized Test
```

---

## 2. Stateless Transformations

### 2.1 Timestamp Normalization:
- **Operation:** $t_{\text{norm}}[k] = (t[k] - t[0]) + t_{\text{start}}$
- **Purpose:** Aligns multi-cycle snapshots to common reference start times ($t_{\text{start}} = 0.0\,\text{s}$).

### 2.2 Current Polarity Enforcement:
- **Operation:** Asserts that discharge is positive ($I > 0$) and charge is negative ($I < 0$). If raw data inverted this convention, explicit signed multiplication by $-1.0$ is documented and logged in metadata.

---

## 3. Statistical Normalization Contract (Zero Test Leakage)

When neural feature scalers (`NormalizationScaler`) are engaged:
1. **Fit Step:**
   $$\mu_I = \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} I_{\text{cal}}[i], \quad \sigma_I = \sqrt{\frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} (I_{\text{cal}}[i] - \mu_I)^2} + \epsilon$$
   $$\mu_V = \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} V_{\text{cal}}[i], \quad \sigma_V = \sqrt{\frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} (V_{\text{cal}}[i] - \mu_V)^2} + \epsilon$$
2. **Transform Step:**
   $$\tilde{I}[k] = \frac{I[k] - \mu_I}{\sigma_I}, \quad \tilde{V}[k] = \frac{V[k] - \mu_V}{\sigma_V}$$
3. **Strict Invariant:**  
   The scaler parameters $\mu_I, \sigma_I, \mu_V, \sigma_V$ are **frozen** after fitting on $D_{\text{cal}}$. Under no circumstances may $D_{\text{test}}$ samples update or influence these values.

