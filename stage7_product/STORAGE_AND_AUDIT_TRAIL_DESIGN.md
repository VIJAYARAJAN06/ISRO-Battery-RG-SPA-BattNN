# STORAGE AND AUDIT TRAIL ARCHITECTURE
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `STORAGE_AND_AUDIT_TRAIL_DESIGN.md`  
**Stage:** 7 of 10  

---

## 1. Storage Architecture Overview

The platform uses an embedded, zero-configuration SQLite relational database:
- **Default Database Location**: `stage7_product/telemetry_audit.db`
- **Concurrency Mode**: Multi-threaded read-write access protected with SQLite busy timeouts and transaction locks.

---

## 2. Database Schema

### Table 1: `predictions`
Records every forward inference execution:
- `session_id` (TEXT): Unique session identifier.
- `sample_id` (INTEGER): Monotonic sequence counter.
- `timestamp_s` (REAL): Measurement timestamp.
- `current_a` (REAL): Ingested load current.
- `measured_voltage_v` (REAL): Target measured voltage, if provided.
- `soc_bounded` (REAL): Estimated State of Charge.
- `v_fast_v` (REAL): Fast RC polarization voltage.
- `v_slow_v` (REAL): Slow RC polarization voltage.
- `v_ohmic_v` (REAL): Ohmic IR drop.
- `v_physics_2rc_v` (REAL): Pure 2-RC baseline prediction.
- `neural_delta_v` (REAL): Physics-informed neural residual.
- `v_predicted_v` (REAL): Terminal voltage prediction.
- `voltage_error_mv` (REAL): Instantaneous absolute error in mV.
- `model_version` (TEXT): Active model identifier.
- `checkpoint_hash` (TEXT): SHA-256 model checkpoint hash.
- `inference_duration_us` (REAL): Compute execution time in microseconds.
- `diagnostic_flags` (TEXT): JSON array of diagnostic flags.

### Table 2: `adaptation_events`
Maintains an immutable audit log of model transitions:
- `event_id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `session_id` (TEXT)
- `timestamp_s` (REAL)
- `event_type` (TEXT): `CANDIDATE_READY`, `CANDIDATE_PROMOTED`, `CHECKPOINT_ROLLBACK`.
- `source_checkpoint_hash` (TEXT)
- `candidate_checkpoint_hash` (TEXT)
- `k_selected` (INTEGER)
- `anchor_lambda` (REAL)
- `calibration_samples` (INTEGER)
- `validation_mae_mv` (REAL)
- `status` (TEXT): `SUCCESS`, `PROMOTED`, `ROLLED_BACK`.
- `details_json` (TEXT)

