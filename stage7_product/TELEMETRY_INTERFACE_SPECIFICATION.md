# TELEMETRY INTERFACE SPECIFICATION
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `TELEMETRY_INTERFACE_SPECIFICATION.md`  
**Stage:** 7 of 10  

---

## 1. Input Telemetry Schema

The platform ingests discrete battery telemetry packets matching the `TelemetrySample` schema:

```json
{
  "timestamp_s": 124.0,
  "current_a": 2.50,
  "voltage_v": 3.824,
  "sample_id": 124,
  "dataset_id": "BasePaper_Lab1",
  "cell_id": "CELL_01"
}
```

- `timestamp_s` (float, required): Physical clock timestamp in seconds.
- `current_a` (float, required): Cell load current in Amperes. Convention: **Positive = Discharge, Negative = Charge**.
- `voltage_v` (float, optional): Measured terminal voltage in Volts. If omitted (e.g. blind operational streaming), the model generates predictions without computing error metrics.
- `sample_id` (int, default 0): Monotonic sequence counter.
- `dataset_id` (str, default "DEFAULT_STREAM"): Telemetry source identifier.
- `cell_id` (str, default "GENERIC_CELL"): Battery cell identifier.

---

## 2. Ingestion Modes

1. **Mode A: CSV Replay (`CSVReplaySource`)**:
   - Replays historical validation trajectories sequentially.
   - Preserves original physical timestamps for accurate RC integration ($\Delta t$).
   - Replay speed parameter configures pacing delay without modifying measurement timestamps.

2. **Mode B: Synthetic Simulation (`SyntheticTelemetryGenerator`)**:
   - Generates deterministic multi-regime load profiles (constant discharge, rest, pulse dynamic, charge).
   - Provenance explicitly tagged as `SYNTHETIC_GENERATED`.

3. **Mode C: Live Streaming Ingestion**:
   - Accepts telemetry via REST API endpoint `POST /telemetry/sample` or `POST /telemetry/batch`.

