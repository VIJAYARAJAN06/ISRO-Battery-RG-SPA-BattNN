# Unified 2-RC RG-SPA-BattNN

**Physics-Informed Dual-Polarization Battery Voltage Modeling & Residual-Guided Sparse Adaptation (`v1.0.0-rc2`)**

## Repository Structure

```text
ISRO PROJECT/
├── src/
│   └── custom_bms_pinn/          # Core Python package (2-RC physics, Track A/B, RG-SPA, FastAPI product)
├── checkpoints/
│   ├── pretrained/               # Stage 4 pretrained Track B models (769 params)
│   └── adapted/                  # Stage 5 RG-SPA sparse adapted models (K=25, 3.25% updated)
├── matlab_simulink/
│   ├── track_a_battnn/           # Base-paper MATLAB/Simulink reproduction
│   └── track_b_2rc_validation/   # Independent 2-RC MATLAB & discrete Simulink (battery_2rc_exact.slx)
├── tests/                        # 102 automated pytest tests
├── experiments_and_audits/       # Stage 0–10 experiment logs, CSVs, and forensic audit reports
├── paper_and_releases/           # IEEE manuscript draft, release package, and frozen v1.0.0-rc2 zip
├── references/
│   └── BattNN/                   # Official base-paper reference repo & NASA/LISHEN datasets
├── run_product.py                # Launch FastAPI REST server & real-time browser dashboard
├── run_product.bat               # Windows one-click launcher for run_product.py
├── run_fresh_benchmark.py        # Zero-cache base-paper benchmark runner
├── run_verified_fresh.py         # Full multi-seed base-paper verification suite
├── pytest.ini                    # Configures pythonpath = src and testpaths = tests
└── requirements.txt              # Python dependencies
```

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all 102 automated tests
pytest -q

# 3. Verify all 6 pretrained & adapted checkpoints
python paper_and_releases/release/scripts/verify_checkpoints.py

# 4. Launch real-time product dashboard (http://127.0.0.1:8000/dashboard)
python run_product.py
```
