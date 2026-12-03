# Data Split Manifest & Checksum Registry

**Document ID:** `DSM-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Split Integrity & Checksum Specification  
**Status:** VALIDATED FOR STAGE 3 EXPERIMENTS

---

## 1. Partitioning Strategy

To resolve **RSK-01** (In-Sample Calibration Leakage), all datasets are partitioned using strict **Chronological Head-Split Partitioning**:
- **Calibration Split ($D_{\text{cal}}$):** The initial segment ($20\% - 25\%$) of the trajectory is used strictly for evaluating residuals $r(i, t)$, computing parameter sensitivity scores $s_j$, and adapting the active Top-$k$ weights under the $L_2$ anchor.
- **Sequestered Test Split ($D_{\text{test}}$):** The remaining segment ($75\% - 80\%$) is strictly sequestered during all sensitivity calculations and adaptation iterations, and is evaluated **only once** to produce out-of-sample benchmark metrics.

---

## 2. Checksum Registry of Validated Partitions

| Dataset | Total Samples | Split Strategy | Calibration Range | Test Range | Cal SHA-256 Checksum | Test SHA-256 Checksum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BasePaper_Lab1`** | 189 | Chronological 20% | `0 .. 37` (37 pts) | `37 .. 189` (152 pts) | `70cb7f7b195c90e4` | `f6e897341bb09ae7` |
| **`ISRO_LEO_Satellite_Orbit`** | 600 | Chronological 25% | `0 .. 150` (150 pts)| `150 .. 600` (450 pts) | `02a7824812d4f7d6` | `8466f0325751f81e` |
| **`Aerospace_DST_Dynamic_Stress`** | 600 | Chronological 25% | `0 .. 150` (150 pts)| `150 .. 600` (450 pts) | `32796c83a7720aa0` | `73c9e7d720ae67e5` |

*Verification:*  
- Zero timestamp overlap: $\max(t_{\text{cal}}) < \min(t_{\text{test}})$.
- Checksum uniqueness confirms non-identical array slices.

