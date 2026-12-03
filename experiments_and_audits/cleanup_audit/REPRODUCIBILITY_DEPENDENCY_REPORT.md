# Reproducibility & Dependency Reference Report

**Project:** Unified 2-RC RG-SPA-BattNN  
**Release:** `v1.0.0-rc2` (Frozen)  
**Audit Directory:** `cleanup_audit/`  
**Date:** 2026-11-11  

---

## 1. Executive Summary

A comprehensive dependency and reproducibility scan of the repository was conducted across all 1,010 tracked project files. 

This audit guarantees that:
1. Operational Python imports are fully satisfied by retained packages and modules.
2. Scientific reproducibility of all 10 completed engineering stages is preserved through retained CSV manifests, telemetry records, and technical reports.
3. Checkpoint lineages for all six canonical model checkpoints remain unbroken.
4. Independent MATLAB/Simulink cross-validation models remain standalone and self-sufficient.
5. No file necessary for daily runtime, testing, or research evidence is removed during repository cleanup.

---

## 2. Dependency Subsystem Mapping

### 2.1 Core Python Architecture (`custom_bms_pinn/`)
The primary operational package is self-contained under `custom_bms_pinn/`:
- **`data_engine/`:** Implements `DatasetLoader`, `TelemetryValidator`, `TelemetryPreprocessor`, `DatasetSplitter`, and `CanonicalTelemetry`. Referenced by all physics simulation, training, adaptation, and runtime modules.
- **`physics_core/`:** Implements `BatteryConfig`, `BatteryPhysicsEngine`, `TwoRCNetwork`, `SOCEstimator`, and `OCVModel`. Tested by 18 analytical unit tests in `tests/physics_core/`.
- **`neural_heads/`:** Implements `ProposedHybridBattNN`, `BasePaperBattNN`, `FairDataDrivenBaseline`, `CausalFeatureBuilder`, and `FeatureScaler`. Provides the hybrid physics-informed neural network combining 2-RC state-space dynamics with bounded residual learning ($\pm 0.50\text{ V}$).
- **`adaptation_engine/`:** Implements `SensitivityEstimator`, `TopKMaskSelector`, `AnchorRegularizer`, `SparseOptimizerController`, `AdaptationCheckpointManager`, and `RGSPAAdaptationRunner`. Enables high-efficiency adaptation ($K=25$ out of 769 parameters, $3.25\%$ sparsity).
- **`product/`:** Implements real-time telemetry streaming, FastAPI service (`api.py`), Streamlit monitoring console (`dashboard.py`), and optional SQLite telemetry auditing (`storage.py`).

### 2.2 Model Checkpoints & Lineage
Six canonical checkpoints form the empirical foundation of the research project:
1. **Pretrained Checkpoints (Stage 4 Base):**
   - `release/checkpoints/pretrained/BasePaper_Lab1/best_model.pt` (SHA-256: `eefdadc4a31a87968a36f218a376c18382e39f4ff4bee39098c74ec7e113173c`)
   - `release/checkpoints/pretrained/ISRO_LEO_Satellite_Orbit/best_model.pt` (SHA-256: `f9fa3d0dca1917f6920f3a61c5a9fc27ea5102fc2374e5088eb4e34e9e0fa95a`)
   - `release/checkpoints/pretrained/Aerospace_DST_Dynamic_Stress/best_model.pt` (SHA-256: `18608e70eb6d05dc2039ba943a4da4d5fa8121fa2143ea98782ee9eeb6f15712`)
2. **Adapted Checkpoints (Stage 5 RG-SPA $K=25, \lambda_a=1.0$):**
   - `release/checkpoints/adapted/BasePaper_Lab1/rg_spa_k25.pt` (SHA-256: `b67cff62f270632d43e5be156d9539d06b52c00d4aa697e0ebc5c56c8021c33c`)
   - `release/checkpoints/adapted/ISRO_LEO_Satellite_Orbit/rg_spa_k25.pt` (SHA-256: `c8d197300cbe9f4e5ee50920a0684f1816f15ddbe6d987627429624599fbdbbc`)
   - `release/checkpoints/adapted/Aerospace_DST_Dynamic_Stress/rg_spa_k25.pt` (SHA-256: `be6d11f879ffc909c25e83ec656cf574eb99577977a469796ffdb40ca46b3f94`)

*Integrity Verification:* Checkpoints exist in both stage-specific directories (`stage4_battnn_development/`, `stage5_rg_spa/`) and release staging (`release/checkpoints/`). Checkpoint verification script `scripts/verify_checkpoints.py` confirms 100% parameter loading and forward inference.

### 2.3 Independent MATLAB and Simulink Ecosystem (`matlab/`)
Contains fully autonomous, cross-language reproduction files independent of the Python interpreter:
- Pure MATLAB physics simulation (`simulate_2rc.m`, `rc_zoh_step.m`, `ocv_lookup.m`).
- Neural weight loaders and inference functions (`load_battnn_weights.m`, `hybrid_battnn_inference.m`).
- Headless Simulink model compilation and execution (`build_simulink_headless.m`, `battery_2rc_exact.slx`).
- Validation harnesses and numerical comparison outputs.

### 2.4 Research Evidence & Audit Trail
Retains all primary experiment records:
- **`stage6_validation/`:** Contains `STATISTICAL_COMPARISONS.csv`, `MULTI_SEED_RESULTS.csv`, `CALIBRATION_BUDGET_RESULTS.csv`, and `EFFICIENCY_BENCHMARKS.csv`.
- **`stage9_reliability_safety/`:** Contains `FMEA_MASTER.csv`, `FAULT_INJECTION_RESULTS.csv`, `NUMERICAL_STABILITY_RESULTS.csv`, and `PARAMETER_UNCERTAINTY_RESULTS.csv`.
- **`stage10_release/final_audit/`:** Contains all 12 frozen forensic audit reports, mathematical errata, and evidence matrices.
- **`research_paper/`:** Contains `MANUSCRIPT_DRAFT.tex`, `MANUSCRIPT_DRAFT.md`, and `REFERENCES.bib`.

---

## 3. Dependency Cross-Reference Verification

A reverse search confirmed that no Category C file (bytecode cache, temporary test DBs, or intermediate adaptation candidate weights) is imported or required by any Category A or Category B file. Removing Category C files will have zero impact on software execution, automated testing, or research reproducibility.

