# Unified 2-RC RG-SPA-BattNN: User Manual

## 1. Introduction

The **Unified 2-RC RG-SPA-BattNN** platform provides researchers and battery engineers with an integrated environment for battery state estimation, voltage simulation, and telemetry prognosis.

---

## 2. Configuration & Parameter Setup

The physical parameters of the target battery cell are configured via CSV or `BatteryConfig` dataclasses. Default configuration for a 2.0 Ah 18650 NMC cell is located at `configs/BATTERY_CONFIG.csv`:

```csv
dataset_id,cell_id,nominal_capacity_ah,nominal_capacity_coulombs,r0_ohmic,r1_fast,c1_fast,r2_slow,c2_slow,v0_upper_cutoff,veod_lower_cutoff,initial_soc
BasePaper_Lab1,CELL_BASEPAPER_01,2.0,7200.0,0.035,0.015,120.0,0.025,1500.0,4.2,2.8,1.0
```

---

## 3. Running Batch Physics Simulations

To simulate 2-RC equivalent-circuit terminal voltage for a custom current profile in Python:

```python
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine

cfg = BatteryConfig(nominal_capacity_ah=2.0, r0_ohmic=0.035, r1_fast=0.015, c1_fast=120.0, r2_slow=0.025, c2_slow=1500.0)
engine = BatteryPhysicsEngine(cfg)

# Run 1000-second 2A discharge
currents = [2.0] * 1000
results_df = engine.simulate(current_series=currents, dt_default=1.0)
print(results_df[["time", "soc_physical", "v_fast_V", "v_slow_V", "v_terminal_model_V"]].tail())
```

---

## 4. Real-Time Streaming & Monitoring Dashboard

### Launching the REST Service
```powershell
python -m uvicorn custom_bms_pinn.product.api:app --host 127.0.0.1 --port 8000
```

### Ingesting Telemetry Packets
Post sequential telemetry packets to `/step`:
```json
POST http://127.0.0.1:8000/step
{
  "sample_id": 1,
  "timestamp_s": 1.0,
  "current_a": 2.0,
  "voltage_v": 4.088
}
```

### Dashboard Visualization
Navigate to `http://127.0.0.1:8000/dashboard` in any modern web browser to view:
- **Terminal Voltage Chart**: Real-time overlay of measured voltage, pure 2-RC physics, and BattNN hybrid prediction.
- **Polarization Tracking**: Real-time display of $V_{\mathrm{fast}}$ and $V_{\mathrm{slow}}$ overpotentials.
- **State-of-Charge Progress**: Continuous Coulomb counting gauge.
- **Health Indicators**: OOD warnings, residual bounds, and diagnostic alerts.

---

## 5. Safe System Shutdown
To terminate the streaming runtime and flush the SQLite database:
1. Issue `POST http://127.0.0.1:8000/stop` via API or click **Stop Session** in the dashboard.
2. Stop the uvicorn process via `Ctrl+C`.

