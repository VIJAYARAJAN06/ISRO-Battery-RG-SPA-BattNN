# Unified 2-RC RG-SPA-BattNN

**Full Research Title:** Lightweight Residual-Guided Sparse Adaptation of Dual-Polarization (2-RC) Physics-Informed Neural Networks for High-Reliability Battery Voltage Modeling and Prognosis  
**Release Identifier:** `v1.0.0-rc1`  
**License:** MIT  

---

## 1. Project Overview

The **Unified 2-RC RG-SPA-BattNN** platform is an open-source scientific software prototype designed for high-fidelity battery voltage modeling, telemetry reconstruction, and rapid sparse parameter adaptation.

It unifies:
1. **Electrochemical Dual-Polarization (2-RC) Physics Core**: State-of-charge integration via strict Coulomb counting and analytical Zero-Order Hold (ZOH) exponential integration of dual RC branches ($R_1 C_1$ fast charge-transfer, $R_2 C_2$ slow diffusion).
2. **Track B Hybrid BattNN Architecture**: A 769-parameter neural residual head predicting voltage corrections $\Delta V_\theta \in [-0.50, +0.50]\text{ V}$, guaranteeing that data-driven updates cannot overpower physical laws.
3. **Residual-Guided Sparse Adaptation (RG-SPA)**: A parameter-efficient fine-tuning method ranking parameters by per-sample absolute gradient sensitivities and adapting only the Top-k ($K=25$, $3.25\%$ parameter budget) with quadratic anchor regularization ($\lambda = 0.01$).
4. **Independent Cross-Language Parity**: Full native MATLAB equivalent-circuit functions and discrete 16-decimal Simulink models (`battery_2rc_exact.slx`) verified to within machine epsilon ($\le 2.08 \times 10^{-17}\text{ V}$).
5. **Real-Time Streaming Runtime**: Localhost REST API (`127.0.0.1:8000`), SQLite telemetry persistence, and real-time HTML5 browser monitoring dashboard.

---

## 2. Directory Structure

```text
release/
├── README.md                          # Main project guide
├── CHANGELOG.md                       # Release notes and history
├── LICENSE                            # MIT Open Source License
├── CITATION.cff                       # Citation metadata
├── VERSION                            # Version string (1.0.0-rc1)
├── requirements.txt                   # Exact Python dependencies
├── pyproject.toml                     # Python build specification
├── configs/                           # Battery parameters and OCV tables
├── custom_bms_pinn/                   # Core Python library
│   ├── data_engine/                   # Schema validation and splitters
│   ├── physics_core/                  # 2-RC analytical engine & OCV
│   ├── neural_heads/                  # HybridBattNN (769p) & baseline
│   ├── adaptation_engine/             # RG-SPA sensitivity & sparse optimizer
│   └── product/                       # Real-time runtime, API & dashboard
├── matlab/                            # Independent native MATLAB functions
├── simulink/                          # battery_2rc_exact.slx discrete model
├── checkpoints/                       # Pretrained and adapted checkpoints
├── documentation/                     # User, Developer, and API manuals
├── scripts/                           # Verification and execution entry points
├── tests/                             # 102 automated regression tests
└── manifests/                         # SHA-256 checksums and registries
```

---

## 3. Quick Start & Installation

### Step 1: Environment Setup
```powershell
# Clone or navigate to the release package
cd release

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Environment & Checkpoints
```powershell
python scripts/verify_environment.py
python scripts/verify_checkpoints.py
```

### Step 3: Run Full Automated Test Suite
```powershell
python -m pytest tests/ -v
```

### Step 4: Launch Real-Time Monitoring Product
```powershell
python -m uvicorn custom_bms_pinn.product.api:app --host 127.0.0.1 --port 8000
```
Open your browser at `http://127.0.0.1:8000/dashboard` to observe real-time telemetry streaming, overpotential tracking, and adaptation controls.

---

## 4. Key Verified Research Results

| Evaluation Metric | Stage 3 Pure 2-RC | Pretrained Hybrid (Track B) | Fair Data-Driven (769p) | Adapted RG-SPA ($K=25$) |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1 MAE** | $632.9\text{ mV}$ | $180.1\text{ mV}$ ($179.3\text{ mV}$ opt) | $119.3\text{ mV}$ | **$149.3\text{ mV}$** ($86.0\%$ dense eff) |
| **ISRO_LEO MAE** | $48.6\text{ mV}$ | $3.0\text{ mV}$ ($5.96\text{ mV}$ opt) | $120.1\text{ mV}$ | **$5.95\text{ mV}$** ($8.15 \pm 8.53\text{ mV}$) |
| **Aerospace_DST MAE** | $564.0\text{ mV}$ | $154.7\text{ mV}$ ($148.2\text{ mV}$ opt) | $40.0\text{ mV}$ | **$140.7\text{ mV}$** |
| **Unselected Drift** | - | - | - | **$0.0000\text{e}+00$ (Bitwise Exact)** |

---

## 5. Mandatory Scientific & Safety Boundaries

**Classification:** Research and modeling software prototype.  
- **NOT Certified BMS Software**: Does not certify electrochemical safety against thermal runaway or internal short circuits.
- **NOT Flight Qualified**: Has not undergone DO-178C or NASA NPR 7150.2 certification.
- **Single-Cell Evaluations**: Benchmark results reflect single-cell operational trajectories; cross-cell generalization across different manufacturers is not established.

