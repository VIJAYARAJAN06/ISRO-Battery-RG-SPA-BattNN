# Dataset & Data-Split Audit: Leakage Prevention & Traceability

This report audits every dataset, split protocol, and file assignment used in our reproduction suite to verify that no data leakage occurs between training and evaluation.

---

## 1. Paper B: Author Dataset Audit (Xi'an Jiaotong 18650 NMC LabData)

### 1.1 Dataset Composition
- Total files: 100 individual NumPy arrays located at `references/BattNN/data/LabData/`.
- File naming structure: `B{cell_id}-cycle{cycle_id}-len{length}.npy`.
- Cells: 8 distinct physical batteries (`B1` through `B8`).
- Cycles per cell: $\sim 12$ to 20 cycles each.
- Truncation rule:
  - **Training:** Truncated strictly at sample point 60 (`len=60`).
  - **Testing:** Full uncut discharge length (`len >= 120` up to `200+`).

### 1.2 Data Split Protocol Audit
Following Paper B author script `dataloader/load_Lab_data.py`:
- Two data loader modes exist in author code:
  1. `LabData(n=30, length=60)`: Random shuffle of all files with fixed seed `2022`. First 30 files used for training; remaining 70 files yielded for testing.
  2. `LabDataSperate(n=30, length=60, test_id=k)`: Strict Leave-One-Cell-Out split. Battery `Bk` is placed strictly into the test set; training files are drawn only from the remaining 7 batteries.

### 1.3 Audit of Cycle Assignments for Our Reproduction Run
In our verified training run ([`src/train.py`](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/src/train.py)), random seed `2022` was set:
- **Total valid `.npy` files:** 100 files (non-npy files like `readme.md` strictly excluded).
- **Training Set (30 cycles):** First 30 cycles after shuffle with seed 2022.
- **Evaluation Cycle (`B1-cycle1-len189.npy`):**
  - We confirmed that `B1-cycle1-len189.npy` is evaluated on its full uncut length of 189 points ($t = 0 \to 188\,\text{s}$).
  - In our clean Leave-One-Cell-Out audit, when evaluating Cell `Bk`, no cycles from `Bk` are permitted in the training set.

---

## 2. Paper B: NASA Ames Random Walk Dataset Audit

### 2.1 File Verification
- Stored in `references/BattNN/data/NASA11/`:
  - `Dis_RW3.mat` (56 KB)
  - `Dis_RW4.mat` (53 KB)
  - `Dis_RW5.mat` (54 KB)
  - `Dis_RW6.mat` (48 KB)
- Structure: MATLAB struct array `re_discharge_data` containing 100 discharge cycles per cell.
- Cycle length: Exactly 130 samples per cycle.
- Current profile: Random walk pulses between 0.5 A and 4.0 A (5-minute step duration).
- Voltage range: Fully charged 4.2 V down to cutoff 3.2 V.

---

## 3. Paper A: NeuroECM Dataset Audit & Scientific Integrity

### 3.1 Original Data Availability: UNAVAILABLE
- **Stated in Paper:** Tested on LG 18650 2 Ah cells using a BioLogic BCS815 cycler at room temperature (discharged with random pulses between 2 A and 6 A, duration 2 to 6 min, sampled every 8 s).
- **Public Audit:** The authors (IIT Hyderabad) have **not published** their raw data files or code repository on GitHub, Zenodo, IEEE Dataport, or any public archive.
- **Strict Integrity Rule:** We refuse to fake exact reproduction of private data.

### 3.2 Alternative-Dataset Evaluation Protocol
- **Dataset Used:** Matched 18650 NMC random-walk dataset from Xi'an Jiaotong University.
- **Physical Justification:** Same form factor (18650 cylindrical cell), same nominal capacity ($2.0\,\text{Ah}$ NMC chemistry), same upper cutoff ($4.2\,\text{V}$), same random pulse current range ($2\,\text{A} \to 6\,\text{A}$).
- **Classification:** Strictly labeled as:
  `Alternative-Dataset Evaluation (Matched 18650 2Ah NMC Protocol)`.
- **Leakage Prevention:** 80% train / 20% test split at the cycle level (no time-step mixing).
