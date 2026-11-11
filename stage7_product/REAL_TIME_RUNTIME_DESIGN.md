# REAL-TIME RUNTIME DESIGN SPECIFICATION
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `REAL_TIME_RUNTIME_DESIGN.md`  
**Stage:** 7 of 10  

---

## 1. Execution Lifecycle & State Machine

The coordinating class `RealTimeModelingRuntime` governs execution according to a finite state machine:

```
[INITIALIZING] ---> [READY] <---> [RUNNING] <---> [PAUSED]
                       |              |
                       v              v
                   [STOPPED]       [ERROR]
```

- **INITIALIZING**: Loads checkpoint, instantiates physics engine, restores feature scaler, opens SQLite audit log.
- **READY**: Ready to accept telemetry packets or start streaming.
- **RUNNING**: Processing incoming packets sequentially.
- **PAUSED**: Replay or streaming paused; incoming packets rejected with `RuntimeError`.
- **STOPPED**: Session finalized; storage flushed.
- **ERROR**: An unrecoverable exception occurred; runtime halts to protect state.

---

## 2. Sequential Step Processing Sequence

When `process_sample(sample: TelemetrySample)` is invoked:

1. **Timestamp Check**: Calculate $\Delta t = t_k - t_{k-1}$. If $\Delta t \le 0$, flag `NON_MONOTONIC_TIMESTAMP`. If $\Delta t > 10.0\text{ s}$, flag `LARGE_TIMESTAMP_GAP`.
2. **Physics State Update**:
   Invoke `self.engine.step(i_load=sample.current_a, dt=dt, measured_voltage=sample.voltage_v)`.
   Computes analytical ZOH polarization decay and Coulomb integration.
3. **Causal Feature Assembly**:
   Construct vector:
   $$\mathbf{x}_k = [\text{SOC}_{\text{bounded}}, I_k, V_{\text{fast}}, V_{\text{slow}}, \text{OCV}, V_{\text{ohmic}}]$$
4. **Scaler Normalization**:
   Transform $\mathbf{x}_{\text{norm}} = \text{scaler.transform}(\mathbf{x}_k)$.
5. **Neural Evaluation**:
   Forward pass in `torch.no_grad()`:
   $$\hat{V}_{\text{pred}} = V_{\text{2RC}} + 0.50 \cdot \tanh(\text{MLP}(\mathbf{x}_{\text{norm}}))$$
6. **Physical Diagnostics**:
   Check if $|\Delta V_\theta| \ge 0.495\text{ V}$ (`RESIDUAL_HEAD_SATURATION`) or if $\hat{V}_{\text{pred}}$ violates cutoff bounds.
7. **Audit Logging**:
   Record full inference record into SQLite database (`predictions` table).

