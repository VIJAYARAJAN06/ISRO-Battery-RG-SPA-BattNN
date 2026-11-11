# DATA SPLIT AND LEAKAGE VERIFICATION AUDIT
**Unified 2-RC RG-SPA-BattNN Architecture**  
**Document ID:** `DATA_SPLIT_AND_LEAKAGE_VERIFICATION.md`  
**Classification:** Data Engineering & Integrity Verification  

---

## 1. Split Definition & Boundary Integrity

Data leakage is the most prevalent failure mode in machine-learning battery prognosis. Stage 6 audits the chronological separation of all data splits to confirm strict temporal isolation:

### Chronological Indices & Partition Bounds

| Dataset ID | Total Points | Train Partition ($[0, 0.70)$) | Calibration Partition ($[0.70, 0.85)$) | Sequestered Test Partition ($[0.85, 1.00]$) |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | 189 | Indices $0 \dots 131$ ($t=0\dots131\text{s}$) | Indices $132 \dots 159$ ($t=132\dots159\text{s}$) | Indices $160 \dots 188$ ($t=160\dots188\text{s}$) |
| **ISRO_LEO** | 600 | Indices $0 \dots 419$ ($t=0\dots419\text{s}$) | Indices $420 \dots 509$ ($t=420\dots509\text{s}$) | Indices $510 \dots 599$ ($t=510\dots599\text{s}$) |
| **Aerospace_DST** | 600 | Indices $0 \dots 419$ ($t=0\dots419\text{s}$) | Indices $420 \dots 509$ ($t=420\dots509\text{s}$) | Indices $510 \dots 599$ ($t=510\dots599\text{s}$) |

---

## 2. Leakage Audit Checklist

| Audit Check | Verification Mechanism | Status | Notes |
| :--- | :--- | :---: | :--- |
| **Chronological Monotonicity** | Verified timestamps strictly increase ($t_{i+1} > t_i$). | **PASS** | Automated check in `test_data_engine.py`. |
| **Non-Overlapping Partitions** | Index sets $\mathcal{I}_{\text{train}} \cap \mathcal{I}_{\text{cal}} = \emptyset$ and $(\mathcal{I}_{\text{train}} \cup \mathcal{I}_{\text{cal}}) \cap \mathcal{I}_{\text{test}} = \emptyset$. | **PASS** | Contiguous disjoint array slices. |
| **Normalization Isolation** | Feature scalers ($z$-score / min-max) fit exclusively on $\mathcal{I}_{\text{train}}$. | **PASS** | `scaler.fit(X_train)` executed; test transform uses frozen parameters. |
| **Physics State Continuity** | Coulomb counting and RC states simulated sequentially from $t=0$. | **PASS** | Internal physical states ($V_{\text{RC1}}, V_{\text{RC2}}, \text{SOC}$) respect causal dynamics. |
| **Sequestered Test Protection** | Test partition never accessed during sensitivity calculation or gradient updates. | **PASS** | Verified by inspecting dataloader tensors in runner. |

---

## 3. Findings

All datasets and validation scripts comply strictly with Stage 1 and Stage 2 Data Contracts. There is zero evidence of look-ahead bias, test partition contamination, or normalization leakage.

