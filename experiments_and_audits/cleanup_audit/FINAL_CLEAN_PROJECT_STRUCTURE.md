# Final Clean Project Structure Proposal

**Project:** Unified 2-RC RG-SPA-BattNN  
**Release:** `v1.0.0-rc2` (Frozen)  
**Document ID:** FINAL_CLEAN_PROJECT_STRUCTURE.md  
**Status:** PHASE A ARCHITECTURAL PROPOSAL  
**Date:** 2026-11-11  

---

## 1. Architectural Design Principles

The proposed target structure optimizes repository cleanliness and professional software packaging while preserving **100% backward import compatibility** and **unbroken scientific traceability**:

1. **Zero Breaking Import Changes:** The core functional Python package remains at `custom_bms_pinn/`, allowing existing entry points (`custom_bms_pinn.physics_core`, `custom_bms_pinn.neural_heads`, `custom_bms_pinn.adaptation_engine`, `custom_bms_pinn.product`) to function without altering PYTHONPATH or package paths.
2. **Preservation of the Frozen Release:** `release/` and `Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip` remain completely untouched and frozen as the self-contained distributable artifact.
3. **Dedicated Checkpoint Hierarchy:** All 6 verified model checkpoints remain organized in dataset-specific hierarchies under `release/checkpoints/` (with historical training states preserved in `stage4_battnn_development/checkpoints/` and `stage5_rg_spa/checkpoints/`).
4. **Autonomous MATLAB & Simulink Ecosystem:** Kept under `matlab/` and `stage8_matlab_validation/` for independent verification without Python runtime dependencies.
5. **Traceable Scientific Stage Evidence:** The 10 historical stage folders (`audit_stage0/` through `stage10_release/`) are preserved as audited research evidence (Category B), containing raw datasets, full experiment CSVs, and technical reports.
6. **Elimination of Transients:** All Python bytecode (`*.pyc`), test caches (`.pytest_cache/`), and temporary test databases are quarantined and safely removed.

---

## 2. Target Clean Directory Layout

```text
Unified_2RC_RG_SPA_BattNN/
│
├── README.md                                    # Project overview, installation, and usage instructions
├── pyproject.toml                               # Build system, package metadata, and pytest configuration
├── requirements.txt                             # Pinned Python package dependencies
├── .gitignore                                   # Standard Python, MATLAB, and IDE exclusion patterns
├── .gitmodules                                  # Submodule tracking for references/BattNN
│
├── Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip     # Frozen release candidate distribution archive
│
├── custom_bms_pinn/                             # Primary Python Software Package
│   ├── __init__.py                              # Top-level package exports
│   ├── data_engine/                             # Telemetry ingestion, schemas, validation, splitting
│   │   ├── __init__.py
│   │   ├── schemas.py
│   │   ├── loader.py
│   │   ├── validator.py
│   │   ├── preprocessor.py
│   │   ├── splitter.py
│   │   └── exporter.py
│   ├── physics_core/                            # Dual-Polarization (2-RC) Physics Engine
│   │   ├── __init__.py
│   │   ├── battery_config.py
│   │   ├── rc_network.py
│   │   ├── soc_estimator.py
│   │   ├── ocv_model.py
│   │   ├── diagnostics.py
│   │   └── physics_engine.py
│   ├── neural_heads/                            # Physics-Informed Neural Network (PINN) Heads
│   │   ├── __init__.py
│   │   ├── model_config.py
│   │   ├── hybrid_model.py                      # Proposed 2-RC PI-BattNN
│   │   ├── battnn_model.py                      # Literature BattNN reproduction
│   │   ├── fair_data_driven_model.py            # Linear-head data-driven baseline
│   │   ├── feature_builder.py                   # Causal physical feature extraction
│   │   └── loss_functions.py                    # Multi-objective physics losses
│   ├── training/                                # Training Pipelines & Checkpointing
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── trainer.py
│   │   ├── evaluation.py
│   │   ├── checkpoint.py
│   │   └── reproducibility.py
│   ├── adaptation_engine/                       # Residual-Guided Sparse Adaptation (RG-SPA)
│   │   ├── __init__.py
│   │   ├── adaptation_config.py
│   │   ├── sensitivity.py                       # Absolute per-sample gradient sensitivity
│   │   ├── mask_selector.py                     # Top-k sparse parameter mask selector (K=25)
│   │   ├── anchor_regularizer.py                # Normalized parameter anchor regularizer
│   │   ├── sparse_optimizer.py                  # Bitwise unselected weight invariance controller
│   │   ├── adaptation_checkpoint.py             # Adaptation checkpoint serialization
│   │   └── adaptation_runner.py                 # End-to-end adaptation execution runner
│   ├── product/                                 # Real-Time Product Engine
│   │   ├── __init__.py
│   │   ├── schemas.py                           # Pydantic telemetry models
│   │   ├── ingestion.py                         # Streaming validation & preprocessing pipeline
│   │   ├── runtime.py                           # Real-time hybrid modeling runtime
│   │   ├── storage.py                           # Telemetry persistence & auditing
│   │   ├── api.py                               # FastAPI REST interface
│   │   └── dashboard.py                         # Interactive Streamlit monitoring dashboard
│   ├── datasets/                                # Master Telemetry Datasets
│   │   ├── BasePaper_Lab1.csv                   # Empirical LISHEN 18650 CC discharge benchmark
│   │   ├── ISRO_LEO_Satellite_Orbit.csv         # Synthetic low-Earth-orbit mission profile
│   │   └── Aerospace_DST_Dynamic_Stress.csv     # Dynamic stress test pulse profile
│   └── simulation/                              # Simulation & Demo Scripts
│       └── run_custom_simulation.py             # End-to-end simulation demonstration
│
├── tests/                                       # Complete PyTest Automated Test Suite (71 tests)
│   ├── data_engine/                             # Ingestion and schema validation tests
│   ├── physics_core/                            # 2-RC state-space and analytical physics tests
│   ├── neural_heads/                            # Model forward pass, gradient, and bound tests
│   ├── adaptation_engine/                       # Sensitivity, mask selection, and anchor tests
│   ├── validation/                              # Bootstrap, statistical, and regime tests
│   ├── product/                                 # Product runtime & MATLAB cross-validation tests
│   └── reliability_safety/                      # FMEA fault injection and stress tests
│
├── matlab/                                      # Autonomous MATLAB & Simulink Ecosystem
│   ├── battery_2rc_exact.slx                    # High-fidelity Simulink 2-RC physical model
│   ├── build_simulink_2rc_model.m               # Simulink model builder
│   ├── build_simulink_headless.m                # Headless command-line compilation
│   ├── simulate_2rc.m                           # Discrete ZOH state-space simulator
│   ├── load_battery_config.m                    # Battery configuration loader
│   ├── validate_battery_config.m                # Parameter physical bounds validator
│   ├── rc_zoh_step.m                            # Analytical discrete RC step
│   ├── soc_step.m                               # Exact Coulomb counting integration
│   ├── ocv_lookup.m                             # OCV interpolation engine
│   ├── terminal_voltage.m                       # Physical terminal voltage equation
│   ├── load_battnn_weights.m                    # PyTorch weight dict parser
│   ├── hybrid_battnn_inference.m                # Pure MATLAB hybrid neural forward pass
│   ├── run_matlab_tests.m                       # Pure MATLAB unit test runner
│   └── run_simulink_cross_validation.m          # Simulink-to-Python numerical comparison
│
├── research_paper/                              # IEEE Transactions Publication Package
│   ├── MANUSCRIPT_DRAFT.tex                     # Complete IEEEtran LaTeX manuscript
│   ├── MANUSCRIPT_DRAFT.md                      # Markdown draft with reconciled figures
│   └── REFERENCES.bib                           # 17 verified bibtex citations
│
├── release/                                     # Standalone Distribution Source Staging
│   ├── README.md
│   ├── requirements.txt
│   ├── pyproject.toml
│   ├── custom_bms_pinn/                         # Self-contained core package
│   ├── checkpoints/                             # Canonical Model Checkpoints
│   │   ├── pretrained/                          # 3 Stage 4 Pretrained Checkpoints
│   │   │   ├── BasePaper_Lab1/best_model.pt
│   │   │   ├── ISRO_LEO_Satellite_Orbit/best_model.pt
│   │   │   └── Aerospace_DST_Dynamic_Stress/best_model.pt
│   │   └── adapted/                             # 3 Stage 5 RG-SPA Adapted Checkpoints
│   │       ├── BasePaper_Lab1/rg_spa_k25.pt
│   │       ├── ISRO_LEO_Satellite_Orbit/rg_spa_k25.pt
│   │       └── Aerospace_DST_Dynamic_Stress/rg_spa_k25.pt
│   ├── manifests/
│   │   └── SHA256SUMS.csv                       # Checksum manifest for all release files
│   ├── scripts/
│   │   ├── verify_environment.py                # Dependency check script
│   │   └── verify_checkpoints.py                # Standalone checkpoint loading verifier
│   └── tests/                                   # Standalone verification test suite
│
├── cleanup_audit/                               # Cleanup Audit Trail & File Manifests
│   ├── COMPLETE_FILE_INVENTORY.csv              # Full pre-cleanup file inventory (1,010 files)
│   ├── DEPENDENCY_REFERENCE_MAP.csv             # Import and reference cross-reference map
│   ├── REPRODUCIBILITY_DEPENDENCY_REPORT.md     # Narrative dependency verification report
│   ├── KEEP_REQUIRED.csv                        # 200 required runtime & testing files
│   ├── KEEP_RESEARCH_EVIDENCE.csv               # 643 research evidence & stage files
│   ├── SAFE_TO_REMOVE.csv                       # 162 safe removal candidate files
│   ├── MANUAL_REVIEW_REQUIRED.csv               # 5 files flagged for explicit user decision
│   ├── PRE_CLEANUP_SHA256SUMS.csv               # Pre-cleanup cryptographic hashes
│   ├── CLEANUP_PLAN.md                          # Phase A plan & Phase B/C execution procedure
│   └── FINAL_CLEAN_PROJECT_STRUCTURE.md         # This architectural organization document
│
├── audit_stage0/ ... stage10_release/           # Historical Research Evidence (Category B)
│   └── [Preserved Technical Reports, Verification CSVs, and Audit Deliverables from Stages 0-10]
│
├── run_product.py                               # Product runtime entry point
└── run_product.bat                              # One-click Windows product launcher
```

---

## 3. Preservation Guarantees

1. **No Checkpoint Loss:** Checkpoints remain intact across both stage directories and release distributions.
2. **No Data Loss:** All raw and synthetic CSVs in `custom_bms_pinn/datasets/` and `references/` are permanently kept.
3. **No Loss of Research Integrity:** Every table, report, and calculation from Stages 0 through 10.3 remains available for academic defense and journal submission.
4. **Clean Operational Workspace:** All 162 bytecode, pytest cache, and temporary test DB files will be removed once user approval is granted, leaving a pristine and professional workspace.

