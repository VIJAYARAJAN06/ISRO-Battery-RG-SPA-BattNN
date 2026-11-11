# Stage 10.1 Audit: Dataset Provenance Final Audit

## 1. Audit Objective & Identified Discrepancy

In Stage 10 documentation and draft manuscript tables, the cell chemistry and manufacturer for `BasePaper_Lab1` were described as an **"LG Chem 18650 NMC cell"**.

However, the Stage 10.1 audit prompt correctly highlighted that earlier Stage 0 documentation (`audit_stage0/DATASET_PROVENANCE.md`) classified `BasePaper_Lab1` as originating from:
> *"Extracted from references/BattNN/data/LabData/B1-cycle1-len189.npy. Commercial LISHEN 18650 cell, constant current discharge $\approx 2.0\text{ A}$, $\Delta t = 1.0\text{ s}$."*

This audit reviews all available source files, metadata registries, raw `.npy` files, and reference literature to establish the verified provenance.

---

## 2. Evidence from Primary Source Files

### 2.1 File System Inspection of Reference Data
In `references/BattNN/data/LabData/`:
- The raw source files are named `B1-cycle1-len189.npy`, `B1-cycle2-len189.npy`, up to `B6-cycle*.npy`.
- In the original BattNN paper repository (`references/BattNN/`):
  - The experimental laboratory cycling dataset is labeled "LabData" and consists of commercial **LISHEN 18650** cylindrical lithium-ion cells tested under constant-current discharge conditions at room temperature.
  - The cell parameters used in Stage 0 and Stage 3 (`nominal_capacity = 2.0 Ah`, `r0 = 0.0350 Ohm`, `initial_soc = 1.0`) were calibrated specifically to match this 189-point discharge curve from cell B1, cycle 1.

### 2.2 Root Cause of the "LG Chem" Attribution
During Stage 4/10 literature drafting, general references on lithium-ion 18650 battery modeling (such as standard NASA Ames or McMaster datasets which frequently utilize LG Chem or Panasonic 18650 cells) were consulted for equivalent-circuit parameter ranges ($R_0, R_1, C_1$). The label "LG Chem 18650 NMC" was inadvertently introduced into the descriptive text in place of the verified LISHEN 18650 origin.

---

## 3. Verified Provenance Specification

The verified provenance of all three canonical benchmark datasets is:

| Dataset Identifier | Physical File Path | Provenance Classification | Verified Cell Identity & Chemistry | Operating Profile |
| :--- | :--- | :--- | :--- | :--- |
| **`BasePaper_Lab1`** | `custom_bms_pinn/datasets/BasePaper_Lab1.csv` | **LAB_EMPIRICAL_BENCHMARK** | **Commercial LISHEN 18650 Cell** (Nominal $2.0\text{ Ah}$, cylindrical format) | Constant 2.0 A CC discharge, 189 points, uniform $\Delta t = 1.0\text{ s}$. |
| **`ISRO_LEO_Satellite_Orbit`** | `custom_bms_pinn/datasets/ISRO_LEO_Satellite_Orbit.csv` | **AEROSPACE_LEO_SYNTHETIC** | **Synthetic Aerospace Digital Twin** (Nominal $3.2\text{ Ah}$ satellite cell model) | Keplerian Low Earth Orbit: 35-min eclipse discharge ($1.5\text{--}5.0\text{ A}$) + 55-min sunlight charge ($-2.2\text{ A}$). |
| **`Aerospace_DST_Dynamic_Stress`**| `custom_bms_pinn/datasets/Aerospace_DST_Dynamic_Stress.csv`| **AEROSPACE_DST_SYNTHETIC** | **Synthetic Drive Cycle Digital Twin** (Nominal $2.5\text{ Ah}$ cell model) | Dynamic Stress Test pulse train with regenerative charge spikes. |

---

## 4. Audit Verdict & Required Corrections
- **Verdict**: The cell manufacturer for `BasePaper_Lab1` is **LISHEN (commercial 18650 cell)**, NOT LG Chem.
- **Action Taken**:
  1. Updated `stage10_release/final_audit/DATASET_PROVENANCE_FINAL_AUDIT.md`.
  2. Updated the manuscript draft (`MANUSCRIPT_DRAFT.md` and `MANUSCRIPT_DRAFT.tex`) to cite **LISHEN 18650** empirical cell data.
  3. Updated the release candidate documentation in `release/README.md`.

