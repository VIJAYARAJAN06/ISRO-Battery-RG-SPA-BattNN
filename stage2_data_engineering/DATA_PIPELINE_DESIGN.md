# Data Pipeline Design & Architecture

**Document ID:** `DPD-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Stage 2 Data Engineering Design

---

## 1. Data Pipeline Overview

The Data Engineering package (`custom_bms_pinn/data_engine/`) establishes a production-grade, modular boundary between raw disk storage and downstream scientific modeling components. It strictly enforces the canonical schema contracts, flags physical data anomalies, and prevents train/test data leakage.

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion & Schema Mapping"]
        A["Raw CSV / NPY on Disk"] --> B["DatasetLoader (Explicit Column Alias Resolution)"]
        B --> C["CanonicalTelemetry (Immutable Data Structure)"]
    end

    subgraph Quality ["Quality & Boundary Validation"]
        C --> D["DataQualityValidator"]
        D --> E{"Validation Check"}
        E -->|Errors Found| F["Diagnostic Report (Execution Halted)"]
        E -->|Valid| G["Validated Canonical Telemetry"]
    end

    subgraph Partitioning ["Leakage-Free Partitioning"]
        G --> H["DatasetSplitter (Chronological / Cell Split)"]
        H --> I["Calibration Partition (D_cal)"]
        H --> J["Test Partition (D_test)"]
        H --> K["SplitManifest (SHA-256 Checksums)"]
    end

    subgraph Preprocessing ["Stateless Preprocessing"]
        I --> L["NormalizationScaler.fit(D_cal)"]
        L --> M["NormalizationScaler.transform(D_cal)"]
        L -.-> |Frozen Parameters| N["NormalizationScaler.transform(D_test)"]
    end
```

---

## 2. Core Modules & Responsibilities

| Module | File Path | Primary Class | Key Responsibilities |
| :--- | :--- | :--- | :--- |
| **Schemas** | `custom_bms_pinn/data_engine/schemas.py` | `CanonicalTelemetry`, `BatteryMetadata`, `ProvenanceClassification` | Strongly typed immutable structures, physical unit definitions, provenance enums. |
| **Loader** | `custom_bms_pinn/data_engine/loader.py` | `DatasetLoader` | Multi-format loading (CSV, NPY), case-insensitive alias mapping, extra metadata preservation. |
| **Validator** | `custom_bms_pinn/data_engine/validator.py` | `DataQualityValidator`, `ValidationReport` | NaN/Inf scanning, monotonic timestamp checks, sampling interval deviation detection, voltage/current plausibility enclosures. |
| **Preprocessor** | `custom_bms_pinn/data_engine/preprocessor.py` | `TelemetryPreprocessor`, `NormalizationScaler` | Timestamp normalization, sampling estimation, strict training-only statistical scaling. |
| **Splitter** | `custom_bms_pinn/data_engine/splitter.py` | `DatasetSplitter`, `SplitManifest` | Cryptographically hashed ($SHA-256$), leakage-resistant chronological and cross-cell dataset partitioning. |
| **Exporter** | `custom_bms_pinn/data_engine/exporter.py` | `DataExporter` | Standardized export to canonical CSV. |

---

## 3. Data Leakage Prevention Guarantees

1. **Zero Sample Overlap:** `cal_slice.time_s[-1] < test_slice.time_s[0]` is mathematically enforced.
2. **Frozen Scaler Statistics:** Normalization parameters (mean, standard deviation) are strictly calculated on the calibration slice ($D_{\text{cal}}$) and applied downstream without updating on test samples ($D_{\text{test}}$).
3. **Partition Immutability:** Partitions are assigned unique SHA-256 checksums in the manifest to detect any silent alteration of test datasets.

