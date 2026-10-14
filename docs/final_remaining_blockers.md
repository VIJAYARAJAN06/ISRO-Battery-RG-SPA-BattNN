# Final Remaining Blockers and Scientific Limitations Register

**Audit Date:** October 15, 2026  
**Auditor:** Senior Battery Modeling Research Scientist & Independent Auditor  
**Project Workspace:** `C:\Users\vijay\Downloads\ISRO PROJECT`  
**Git Branch:** `reproduction-audit`  

---

| Blocker ID | Affected Component | Exact Unresolved Limitation | Why It Remains Unresolved | Impact on Reproduction Scope | Evidence Required to Close Blocker |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BLK-01** | BattNN LabData B7 & B8 | 0 raw cycle data files present in local or remote repository. | Authors of Wang et al. omitted B7 and B8 raw cycle `.npy` files from their public GitHub repository release (`https://github.com/wang-fujin/BattNN`). | Prevents exact verification of Table III / IV rows for B7 and B8. Labeled **UNVERIFIED / NOT REPRODUCIBLE WITH AVAILABLE MATERIALS**. | Public release or direct acquisition of raw cycle `.npy` files for Cells B7 and B8 from authors. |
| **BLK-02** | BattNN LabData B5 & B6 | Incomplete cycle coverage in public repository clone: B5 has 15 cycles (missing cycles 1–5); B6 has 5 cycles (missing cycles 6–20). | The cloned repository contains truncated cycle directories (`references/BattNN/data/LabData/`). | 20-cycle multi-trial averages cannot be computed identically. Labeled **PARTIALLY VERIFIED**. | Full 20-cycle `.npy` files for B5 and B6. |
| **BLK-03** | NeuroECM (Paper A) | Original experimental battery cycler dataset is proprietary and unpublished. | Sahu et al. (IEEE NEWCAS 2025) conducted tests on an internal BioLogic BCS815 cycler at IIT Hyderabad and did not release the raw data or code publicly. | Direct reproduction of Table III numbers ($0.04592\text{ V}$) is impossible. Formally labeled **ALTERNATIVE-DATASET EVALUATION**. | Access to original BioLogic BCS815 LG 18650 raw experimental cycle files. |
| **BLK-04** | BattNN Cell B4 | Retrained models plateau at $\text{MAE} \approx 0.03801\text{ V}$, which is $+0.57\text{ mV}$ above published upper bound ($0.03744\text{ V}$), while the author's saved checkpoint achieves $0.03519\text{ V}$. | Loss landscape plateaus early (loss fails to improve for 50 epochs, triggering early stopping at epoch 224 under Adam optimizer). | Minor $+0.57\text{ mV}$ residual tolerance in retraining. Labeled **PARTIALLY VERIFIED**. | Exact random seed sequence and cycle drawing order used by authors to train the pre-saved checkpoint. |
