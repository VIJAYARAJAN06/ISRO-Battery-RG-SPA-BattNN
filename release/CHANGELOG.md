# Changelog - Unified 2-RC RG-SPA-BattNN

All notable changes to this project across stages are documented in this file.

## [1.0.0-rc1] - 2026-11-07
### Added
- Modular 2-RC battery physics engine with exact Zero-Order Hold (ZOH) discretization.
- Track B Proposed Hybrid BattNN model (769 trainable parameters) with bounded $\pm 0.50\text{ V}$ residual head.
- First-order Residual-Guided Sparse Adaptation (RG-SPA) engine with deterministic Top-k masking ($K=25$, $3.25\%$) and anchor regularization.
- Independent third-party cross-validation suite in native MATLAB and 16-decimal double precision Simulink model (`battery_2rc_exact.slx`).
- Multi-seed circular block bootstrap statistical validation suite ($B=2000$).
- Real-time streaming modeling runtime with REST API (`app.py`), SQLite telemetry logging, and browser dashboard.
- Controlled fault injection test suite verifying state integrity and graceful degradation across 21 fault scenarios.

### Changed
- Reconciled Stage 4 data-driven baseline by removing erroneous $\pm 0.5\text{ V}$ residual bounds on absolute voltage predictions.
- Corrected Stage 8 Simulink cross-validation timing alignment, closing the SOC offset from $2.78 \times 10^{-4}$ to $0.0000\text{e}+00$.
- Refined adaptation efficiency claims to reflect audited $86.01\%$ dense efficiency on `BasePaper_Lab1`.

