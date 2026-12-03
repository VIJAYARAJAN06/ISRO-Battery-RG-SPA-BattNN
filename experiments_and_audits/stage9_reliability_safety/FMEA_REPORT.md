# Stage 9: Software Failure Mode and Effects Analysis (FMEA / FMECA) Report

## 1. Executive Summary & Methodology

This report documents the structured Failure Mode and Effects Analysis (FMEA) conducted for the **Unified 2-RC RG-SPA-BattNN** integrated software platform.

The analysis evaluates 25 distinct failure modes across five primary functional subsystems:
1. **Telemetry Ingestion & Sensor Faults (TEL)**
2. **Physics Engine & State Estimation Faults (PHY)**
3. **Neural Model & Inference Faults (NN)**
4. **RG-SPA Adaptation Faults (SPA)**
5. **Product Runtime & Storage Faults (RUN)**

### Qualitative Risk Classification Scheme
In compliance with scientific rigor guidelines, because quantitative operational field failure rates are unavailable for laboratory battery prototypes, risk levels are evaluated using standard qualitative engineering categories:
- **Severity**: Low, Medium, High, Critical
- **Occurrence**: Low (rare/exceptional), Medium (occasional sensor/network glitch), High (frequent operating scenario)
- **Detectability**: Low (difficult to observe silently), Medium (observable via residual trends), High (instantly trapped by automated validation/assertions)
- **Residual Risk Level**: Low, Medium, High

---

## 2. Subsystem FMEA Synthesis

### 2.1 Telemetry Ingestion (FMEA-TEL-01 to 08)
- **Primary Hazards**: Missing packets, duplicate timestamps, inverted current polarity, and persistent sensor biases.
- **Key Prevention**: Strict validation on data packets in `TelemetryPipeline` and `DataEngine`. Non-monotonic timestamps ($dt \le 0$) are immediately intercepted.
- **Highest Residual Risk**: **FMEA-TEL-05 (Inverted Current Sign)** and **FMEA-TEL-06 (Sensor Bias)**. An inverted current sign directly inverts Coulomb counting and produces severe prediction divergence. Automated correlation checking between $dI/dt$ and $dV/dt$ provides secondary detection.

### 2.2 Physics Engine & Equivalent Circuit (FMEA-PHY-01 to 05)
- **Primary Hazards**: Non-physical parameters ($R \le 0, C \le 0$), state-of-charge divergence ($SOC < 0$ or $SOC > 1$), and non-monotonic OCV curves.
- **Key Prevention**: Strongly typed `BatteryConfig` and `OCVModel` constructors assert physical bounds ($R > 0, C > 0, Q_n > 0$) at instantiation time.
- **Controlled Degradation**: If Coulomb counting drifts outside $[0.0, 1.0]$, the engine clamps the OCV lookup state while preserving raw physical charge $SOC_{\mathrm{phys}}$ and emits diagnostic alerts (`DiagnosticFlag.SOC_SATURATION_LOWER` / `UPPER`).

### 2.3 Neural Inference & Residual Head (FMEA-NN-01 to 04)
- **Primary Hazards**: Checkpoint corruption, unnormalized features, residual saturation, and out-of-distribution (OOD) operating conditions.
- **Key Prevention**: Architectural signatures and SHA-256 integrity verification prevent loading corrupted weights. Hyperbolic tangent residual output bounding ($\pm 0.50\text{ V}$) mathematically prevents neural output explosion from destabilizing the terminal voltage.
- **Monitoring**: An explicit OOD monitoring layer evaluates normalized feature magnitudes and residual error persistence.

### 2.4 RG-SPA Sparse Adaptation Engine (FMEA-SPA-01 to 03)
- **Primary Hazards**: Gradient sign cancellation during ranking, unselected weight modification (leakage), and candidate model performance regression.
- **Key Prevention**: Sensitivity is computed strictly as the mean of absolute per-sample gradients ($\sum |\nabla_\theta|$). An explicit boolean parameter mask and anchor regularizer ($\lambda = 0.01$) prevent drift.
- **Promotion Safety Gate**: Candidate models are never promoted to the active inference engine without passing an automated validation benchmark on a holdout trajectory. If error exceeds the base model, the candidate is rejected and rolled back.

### 2.5 Product Runtime & Database Storage (FMEA-RUN-01 to 04)
- **Primary Hazards**: Telemetry buffer overflow, SQLite disk lock exceptions, and race conditions during online model adaptation.
- **Key Prevention**: Telemetry buffers are strictly bounded (`max_size = 10000`) with circular drop-oldest flow control. Thread-safe synchronization locks (`threading.RLock`) guarantee atomic model swaps during active streaming.

