# Physics-Informed Neural Network (BattNN) Empirical Reproduction

Exact reproduction and validation of the IEEE TNNLS 2025 research paper:
> **"Inherently Interpretable Physics-Informed Neural Network for Battery Modeling and Prognosis"**  
> *Fujin Wang, Mengxuan Li, et al., IEEE Transactions on Neural Networks and Learning Systems, Vol. 36, Jan 2025.*

---

## 1. Ground-Truth Compliance & Reproducibility Protocol
- **Zero-Cache / 100% Fresh Execution**: Every table, figure, and metric is generated dynamically from real training on the local machine CPU at runtime.
- **Base Paper Ground Truth**: Published paper values are isolated in [`paper_reference.py`](file:///c:/Users/vijay/Downloads/ISRO%20PROJECT/paper_reference.py) solely for audit comparison.
- **Zero Pre-Saved Images**: Every plot is rendered directly from memory arrays computed during that specific execution, stamped with the host machine's name and live execution timestamp.

---

## 2. Directory Structure
```text
ISRO PROJECT/
├── matlab/                  # MATLAB & Simulink simulation suite
│   ├── run_fresh_benchmark.m# Fresh MATLAB simulation & paper comparison
│   ├── run_all.m            # Single-command runner
│   ├── RUN_ME.m             # Interactive numbered menu simulator
│   ├── BattNN_Simulink_Architecture.slx # Simulink block diagram
│   └── *.m / *.mat          # Neural models, trained weights, figure renderers
├── references/BattNN/       # Official reference repository & raw datasets
│   ├── data/                # LabData (B1-B6), NASA11 (RW3-RW6), SimData
│   └── BattNN.py, RNN.py, CNN.py, functions.py
├── fresh_benchmark_results/ # Timestamped live outputs (generated fresh each run)
│   ├── figures/             # Voltage tracking, Paper vs Live bar chart, Model benchmark
│   └── tables/              # Fresh Table III, Base Paper Audit CSV, Run Manifest
├── paper_reference.py       # Ground truth published metrics from Base Paper (IEEE TNNLS 2025)
├── run_fresh_benchmark.py   # Single-command zero-cache fresh runner for ANY new PC / laptop
└── requirements.txt         # Clean dependencies (torch, numpy, scipy, pandas, matplotlib)
```

---

## 3. How to Run

### In Python (Zero-Cache Fresh Benchmark on ANY New Laptop / PC):
Run this on ANY machine to train fresh models, audit directly against the base paper, and plot fresh images with the live timestamp and hardware specs:
```bash
# 1. Quick validation mode (Lab1, RW3, Sim - ~1 minute):
python run_fresh_benchmark.py --fast

# 2. Target a single battery on demand:
python run_fresh_benchmark.py --dataset Lab1

# 3. Full comprehensive run across all datasets:
python run_fresh_benchmark.py --full
```
*Outputs: Automatically saved into `fresh_benchmark_results/` with live audit tables (`fresh_Base_Paper_Comparison_Audit.csv`), live figures, and `live_run_manifest.json`.*

### In MATLAB (Single Command):
1. Open MATLAB and set current folder to `c:\Users\vijay\Downloads\ISRO PROJECT\matlab`.
2. For Zero-Cache Fresh Base Paper Audit:
   ```matlab
   run_fresh_benchmark
   ```
3. For Full Simulation Suite & Simulink:
   ```matlab
   run_all
   ```
   Or run the interactive menu:
   ```matlab
   RUN_ME
   ```
