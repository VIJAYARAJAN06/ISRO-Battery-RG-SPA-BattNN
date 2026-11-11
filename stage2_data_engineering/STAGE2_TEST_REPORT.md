# Stage 2 Automated Test Execution Report

**Document ID:** `STR-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Test Suite:** `tests/data_engine/test_data_engine.py`  
**Execution Timestamp:** 2026-11-04T17:16:51+05:30  
**Test Framework:** pytest-9.1.1, Python 3.11.15

---

## 1. Test Execution Summary

```
============================= test session starts =============================
platform win32 -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\vijay\Downloads\ISRO PROJECT
collected 8 items

tests/data_engine/test_data_engine.py::test_canonical_csv_loading PASSED          [ 12%]
tests/data_engine/test_data_engine.py::test_schema_missing_column_rejection PASSED [ 25%]
tests/data_engine/test_data_engine.py::test_nan_and_inf_detection PASSED          [ 37%]
tests/data_engine/test_data_engine.py::test_non_monotonic_timestamps_rejection PASSED [ 50%]
tests/data_engine/test_data_engine.py::test_voltage_out_of_bounds_rejection PASSED [ 62%]
tests/data_engine/test_data_engine.py::test_leakage_free_chronological_splitting PASSED [ 75%]
tests/data_engine/test_data_engine.py::test_normalization_no_test_leakage PASSED  [ 87%]
tests/data_engine/test_data_engine.py::test_existing_raw_datasets_exist_and_immutable PASSED [100%]

============================== 8 passed in 0.44s ==============================
```

---

## 2. Detailed Test Outcomes

| Test Name | Feature Verified | Verification Outcome |
| :--- | :--- | :---: |
| `test_canonical_csv_loading` | Ingestion of CSV into `CanonicalTelemetry` dataclass | **PASSED** |
| `test_schema_missing_column_rejection` | Raises `ValueError` when required columns are absent | **PASSED** |
| `test_nan_and_inf_detection` | Validator detects and flags NaNs and Infs as `ERROR` | **PASSED** |
| `test_non_monotonic_timestamps_rejection`| Rejects backwards time jumps as `ERROR` | **PASSED** |
| `test_voltage_out_of_bounds_rejection` | Rejects voltage below physical minimum ($< 1.5\,\text{V}$) | **PASSED** |
| `test_leakage_free_chronological_splitting`| Enforces $\max(t_{\text{cal}}) < \min(t_{\text{test}})$ & SHA-256 separation | **PASSED** |
| `test_normalization_no_test_leakage` | Scaler statistics computed strictly on calibration partition | **PASSED** |
| `test_existing_raw_datasets_exist_and_immutable`| Verifies `BasePaper_Lab1.csv`, `ISRO_LEO.csv`, and `DST.csv` | **PASSED** |

**Pass Rate:** **100% (8/8 Passed, 0 Failed, 0 Skipped)**

