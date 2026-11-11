# PRODUCT SYSTEM ARCHITECTURE SPECIFICATION
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `PRODUCT_SYSTEM_ARCHITECTURE.md`  
**Stage:** 7 of 10  

---

## 1. System Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                        OPERATOR INTERFACE & REST API                              |
|  +------------------------------+       +--------------------------------------+  |
|  |   HTML5 Web Dashboard        | <---> |   FastAPI Local REST Server          |  |
|  |   (KPIs, Charts, Diagnostics)|       |   (Endpoints: /health, /status, etc.)|  |
|  +------------------------------+       +--------------------------------------+  |
+---------------------------------------------------|-------------------------------+
                                                    |
                                                    v
+-----------------------------------------------------------------------------------+
|                  COORDINATING REAL-TIME RUNTIME ENGINE                            |
|             (custom_bms_pinn/product/runtime.py: RealTimeModelingRuntime)         |
|                                                                                   |
|  1. Ingestion & Validation  2. 2-RC Physics Runtime   3. BattNN Residual Inference|
|  +-----------------------+  +----------------------+  +-------------------------+ |
|  | CSVReplaySource       |  | Exact ZOH 2-RC Step  |  | 6 Causal Features       | |
|  | SyntheticGenerator    |  | SOC Coulomb Counting |  | Saved Scaler Transform  | |
|  | TelemetrySample       |  | OCV Interpolation    |  | Bounded Residual +/-0.5V| |
|  +-----------------------+  +----------------------+  +-------------------------+ |
|                                                                                   |
|  4. Controlled Adaptation   5. Diagnostics Engine     6. Persistence Layer      |
|  +-----------------------+  +----------------------+  +-------------------------+ |
|  | RG-SPA Top-k Selector |  | Voltage Bounds Check |  | SQLite Audit Trail      | |
|  | Candidate Model Clone |  | Saturation Detection |  | Session Exporter        | |
|  | Atomic Promotion/Undo |  | Non-Monotonic Flags  |  | Checkpoint Registry     | |
|  +-----------------------+  +----------------------+  +-------------------------+ |
+-----------------------------------------------------------------------------------+
```

---

## 2. Six Core Software Components

1. **Ingestion Component (`custom_bms_pinn/product/ingestion.py`)**:
   - Manages input streaming via `CSVReplaySource` and `SyntheticTelemetryGenerator`.
   - Preserves original physical timestamps while allowing configurable replay speed.

2. **Validation Component (`custom_bms_pinn/product/schemas.py`)**:
   - Pydantic models enforcing schema contracts on incoming samples and outgoing inference results.
   - Detects timestamp inversions, large gaps, and NaN values.

3. **Physics Runtime (`custom_bms_pinn/physics_core/physics_engine.py`)**:
   - Stateful dual-polarization equivalent circuit updating $V_{\text{fast}}$, $V_{\text{slow}}$, $\text{SOC}$, and $V_{\text{ohmic}}$ each step.

4. **Neural Inference Runtime (`custom_bms_pinn/product/runtime.py`)**:
   - Evaluates the 769-parameter `ProposedHybridBattNN` model.
   - Computes $V_{\text{pred}} = V_{\text{2RC}} + \Delta V_\theta$.

5. **Adaptation Manager (`custom_bms_pinn/adaptation_engine/`)**:
   - Executes offline/online RG-SPA sensitivity calculations and top-$k$ sparse updates on candidate models without mutating the active model.

6. **Storage & Monitoring Component (`custom_bms_pinn/product/storage.py`)**:
   - SQLite relational storage indexing predictions and adaptation events by session ID and checkpoint hash.

