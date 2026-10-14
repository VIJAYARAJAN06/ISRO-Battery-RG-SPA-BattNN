# Dataset Sources and Validation Protocol

This document audits all datasets used in Paper A (NeuroECM) and Paper B (BattNN), establishes their origins, storage formats, and describes the validation protocol.

---

## 1. Paper B Datasets (BattNN)

All three datasets from Paper B are verified and located directly in our workspace under `references/BattNN/data/`.

### 1.1 Lab Dataset (Cells B1 to B8)
- **Origin:** State Key Laboratory for Manufacturing Systems Engineering, Xi'an Jiaotong University.
- **Battery Specifications:**
  - Type: 18650 Cylindrical Li-ion Cell
  - Chemistry: $\text{LiNi}_{0.5}\text{Co}_{0.2}\text{Mn}_{0.3}\text{O}_2$ (NMC-532)
  - Nominal Capacity: $2000\,\text{mAh}$ ($2.0\,\text{Ah}$)
  - Nominal Voltage: $3.6\,\text{V}$
  - Upper Cut-off Voltage: $4.2\,\text{V}$
  - Lower Cut-off Voltage: $2.5\,\text{V}$ (Test cut-off stopped at $3.0\,\text{V}$)
- **Cycling Protocol:**
  - Charge: CC at $1\,\text{A}$ to $4.2\,\text{V}$, then CV until current drops to $0.04\,\text{A}$. Wait $5\,\text{min}$.
  - Discharge: Random walk load profile. Current is an integer chosen randomly from $[2, 8]\,\text{A}$. Duration for each current step is randomly chosen from $[2, 6]\,\text{min}$.
  - Cycle termination: When cell voltage reaches $3.0\,\text{V}$, discharge halts and cell rests for $20\,\text{min}$.
- **Files:** `references/BattNN/data/LabData/` contains 100 individual files named `B{cell}-cycle{k}-len{L}.npy`.
- **Data Structure:** NumPy 2D array of shape `(L, 2)`:
  - Column 0: Discharge Current $I$ [A]
  - Column 1: Terminal Voltage $V$ [V]

### 1.2 NASA Ames Prognostics Random Walk Dataset (RW3, RW4, RW5, RW6)
- **Origin:** NASA Ames Prognostics Data Repository (Saxena et al., 2014, B. Bole et al.).
- **Battery Specifications:** 18650 Li-ion cells, charged to $4.2\,\text{V}$, discharged to $3.2\,\text{V}$.
- **Profile:** Randomized load profiles between $0.5\,\text{A}$ and $4.0\,\text{A}$, each step lasting $5\,\text{min}$.
- **Files:** `references/BattNN/data/NASA11/` (`Dis_RW3.mat`, `Dis_RW4.mat`, `Dis_RW5.mat`, `Dis_RW6.mat`).
- **Data Format:** MATLAB MAT format (`.mat`) containing arrays of sampled current and voltage sequences.

### 1.3 Synthetic Simulation Dataset (SimData)
- **Origin:** Generated using NASA Prognostics Model Library `BatteryCircuit` Python model.
- **Files:** `references/BattNN/data/SimData/current=[2, 8] len=[60, 200] train` and `... test`.
- **Purpose:** Ideal benchmark with zero measurement noise to verify theoretical PINN convergence.

---

## 2. Paper A Dataset (NeuroECM)

### 2.1 Original Laboratory Dataset
- **Origin:** AESICD Laboratory, IIT Hyderabad (BioLogic BCS815 battery cycler).
- **Battery Specifications:** LG 18650 Li-ion cells, nominal capacity $2\,\text{Ah}$.
- **Protocol:** CC charging at $1\,\text{A}$ to $4.2\,\text{V}$, CV until $20\,\text{mA}$. Random discharge currents $2$ to $6\,\text{A}$, durations $2$ to $6\,\text{min}$, sampled every $8\,\text{s}$ down to $3.0\,\text{V}$.
- **Availability Status:** **Private / Non-public**. The authors have not published an open download link, Zenodo repository, or GitHub codebase for their experimental data.

### 2.2 Strict Scientific Distinction: Exact Reproduction vs. Alternative-Dataset Evaluation
As per research integrity rules:
1. **Never conflate datasets:** The Xi'an Jiaotong 18650 Lab dataset (`references/BattNN/data/LabData`) and NASA random walk datasets belong strictly to Paper B (Wang et al.). They are **not** the private LG 18650 dataset collected at IIT Hyderabad for Paper A.
2. **Paper B:** Constitutes an **Exact Reproduction** because the original author code and original experimental cycling datasets are directly available and verified.
3. **Paper A:** Because the original BioLogic BCS815 raw cycle data is private, our implementation of NeuroECM on the 18650 random-walk dataset is explicitly classified as:
   `Alternative-Dataset Evaluation (Matched 18650 2Ah NMC Random-Walk Protocol)`.
   All metrics calculated will be labeled as *Alternative-Dataset Experimental Results* and will NOT be claimed as an exact reproduction of the private author data.
