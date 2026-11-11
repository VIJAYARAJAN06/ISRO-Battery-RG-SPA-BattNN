# Stage 9: Software Safety Controls & Failure State Machine Report

## 1. Safety Classification & Architectural Boundaries

**Mandatory Boundary Disclaimer:**  
The Unified 2-RC RG-SPA-BattNN software platform is a **predictive telemetry estimation and monitoring research prototype**. It is **NOT** a flight-certified safety-critical embedded Battery Management System (BMS), does not control physical contactors, and does not perform emergency cutoff or fire suppression actuation.

Within this defined scope, software safety controls ensure predictable, transparent, and non-catastrophic failure behavior.

---

## 2. Runtime State Machine Architecture

The runtime lifecycle is governed by a formal finite-state machine (FSM):

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING
    INITIALIZING --> READY : Configuration & Checkpoint Loaded
    INITIALIZING --> ERROR : Corrupt Checkpoint / Invalid Config
    READY --> RUNNING : First Telemetry Sample Ingested
    RUNNING --> PAUSED : Operator Pause Command
    PAUSED --> RUNNING : Resume Command
    RUNNING --> ADAPTING : RG-SPA Adaptation Triggered
    ADAPTING --> VALIDATING : Candidate Model Trained
    VALIDATING --> RUNNING : Candidate Promoted / Rejected
    RUNNING --> ERROR : Unhandled Exception / Divergence
    ERROR --> READY : Safe System Reset
    READY --> STOPPED : Shutdown Command
    RUNNING --> STOPPED : Shutdown Command
```

---

## 3. Mandatory Safety Rules & Invariant Enforcement

1. **Rejection of Invalid Telemetry**: Ingestion schema strictly rejects non-finite values (NaN, Inf), negative sampling intervals ($\Delta t \le 0$), and negative timestamps.
2. **State Preservation Under Faults**: When an invalid sample arrives, the state estimator holds the last known valid state rather than resetting to default conditions.
3. **No Silent State Resets**: State resets require an explicit API call or operator command with audit logging.
4. **Pretrained Checkpoint Immutability**: Base model checkpoints are opened read-only; weights are cloned in-memory, ensuring source files on disk remain bitwise immutable.
5. **Candidate Model Isolation**: Adapted checkpoints are saved to separate staging paths (`candidate_model.pt`) and evaluated on holdout data. Direct overwrite of active checkpoints is prohibited.
6. **Thread-Safe Model Updates**: Model updates are protected by mutual exclusion locks (`threading.RLock`) to prevent race conditions during concurrent inference steps.
7. **Bounded Queue Telemetry Buffering**: Ring buffers enforce an upper capacity limit of $10,000$ packets to prevent out-of-memory crashes during downstream processing pauses.

