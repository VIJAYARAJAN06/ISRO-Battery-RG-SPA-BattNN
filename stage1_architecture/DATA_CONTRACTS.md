# Data Contracts & Schema Specification

**Document ID:** `DATA-BATT-2026-V1`  
**Project:** Unified 2-RC RG-SPA-BattNN  
**Classification:** Data Exchange & API Schema Standard

---

## 1. Input Telemetry Schema (`InputTelemetryRecord`)

Every time series input file (CSV) and runtime batch must conform to the following column specification:

| Field Name | Type | Unit | Physical Range | Required | Description |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `Time_s` | `float64` | Seconds ($s$) | $\ge 0.0$ | **YES** | Monotonically increasing mission elapsed time. |
| `Current_A` | `float64` | Amperes ($A$) | $[-50.0, +50.0]$ | **YES** | Load current (+ discharge, - charge). |
| `Terminal_Voltage_V` | `float64`| Volts ($V$) | $[1.5, 5.0]$ | **YES** | Measured terminal cell potential. |
| `Temperature_C` | `float64` | Celsius ($^\circ\text{C}$)| $[-40.0, +85.0]$ | NO | Cell surface temperature (defaults to $25.0^\circ\text{C}$). |
| `Mission_Phase` | `string` | Categorical | N/A | NO | Operational phase (e.g. `Eclipse_Discharge`, `Sunlit_Charge`). |
| `Cell_ID` | `string` | Identifier | N/A | NO | Cell serial or test bench ID (e.g. `B1`, `NASA_RW3`). |

### Python Typed Representation (`pydantic` / `dataclass`):
```python
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass(frozen=True)
class TelemetrySeries:
    time_s: np.ndarray          # 1D float64, monotonically increasing
    current_a: np.ndarray       # 1D float32
    voltage_v: np.ndarray       # 1D float32
    temperature_c: Optional[np.ndarray] = None
    cell_id: Optional[str] = "Cell_001"
```

---

## 2. Battery Configuration Schema (`BatteryConfig`)

| Field Name | Type | Default | Unit | Enclosure Range | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cell_name` | `string` | `"LISHEN_18650"` | N/A | String | Cell identifier name. |
| `q_nominal_coulombs` | `float` | `7920.0` | $C$ | $[500.0, 50000.0]$ | Total nominal cell capacity ($2.2\,\text{Ah} = 7920\,\text{C}$). |
| `v0_upper_cutoff` | `float` | `4.20` | $V$ | $[3.5, 4.5]$ | Upper open-circuit potential. |
| `veod_lower_cutoff` | `float` | `2.80` | $V$ | $[2.0, 3.2]$ | End-of-Discharge cutoff potential. |
| `r0_ohmic` | `float` | `0.035` | $\Omega$ | $[0.001, 0.5]$ | Internal high-frequency Ohmic resistance. |
| `r1_fast` | `float` | `0.012` | $\Omega$ | $[0.001, 0.2]$ | Charge-transfer resistance. |
| `c1_fast` | `float` | `120.0` | $F$ | $[10.0, 2000.0]$ | Double-layer capacitance. |
| `r2_slow` | `float` | `0.028` | $\Omega$ | $[0.001, 0.5]$ | Concentration diffusion resistance. |
| `c2_slow` | `float` | `1200.0` | $F$ | $[100.0, 20000.0]$ | Solid-state diffusion capacitance. |
| `soc_initial` | `float` | `1.0` | Ratio | $[0.0, 1.0]$ | Initial chemical state of charge. |
| `provenance_type` | `string` | `"MEASURED"` | Categorical | `["MEASURED", "SYNTHETIC"]` | Dataset lineage tag. |

---

## 3. Output Telemetry Schema (`OutputTelemetryRecord`)

Every simulation run must output pure numerical tables containing the following exact fields:

```csv
Time_s,Current_A,True_Voltage_V,Battery2RC_Voltage_V,Error_mV,V_Fast_Polarization_V,V_Slow_Diffusion_V,SOC_Pct
```

| Field Name | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `Time_s` | `float` | $s$ | Timestamp from input sequence. |
| `Current_A` | `float` | $A$ | Load current. |
| `True_Voltage_V` | `float` | $V$ | Measured target voltage. |
| `Battery2RC_Voltage_V` | `float` | $V$ | Model predicted terminal potential. |
| `Error_mV` | `float` | $mV$ | Point-wise absolute prediction error: $|V_{\text{true}} - V_{\text{pred}}| \times 1000$. |
| `V_Fast_Polarization_V`| `float` | $V$ | Internal $V_1$ charge-transfer drop. |
| `V_Slow_Diffusion_V` | `float` | $V$ | Internal $V_2$ solid-state diffusion overpotential. |
| `SOC_Pct` | `float` | $\%$ | Estimated chemical state of charge in percent ($0\% - 100\%$). |

---

## 4. Benchmark Summary Matrix Schema (`AuditSummaryRecord`)

Output file: `custom_bms_pinn/output/Custom_Models_Simulation_Summary.csv`

```csv
Mission_Dataset,Steps,Model_Accuracy_R2,MAE_mV,RMSE_mV,Active_Weights_Updated,Status
```

| Field Name | Formatting Rule | Example |
| :--- | :--- | :--- |
| `Mission_Dataset` | String | `"ISRO_LEO"` |
| `Steps` | Integer | `300` |
| `Model_Accuracy_R2` | Percentage string with 2 decimals | `"86.99%"` |
| `MAE_mV` | Float with 2 decimals | `"58.77"` |
| `RMSE_mV` | Float with 2 decimals | `"73.74"` |
| `Active_Weights_Updated`| Exact count and ratio | `"25 / 176 (14.2%)"` |
| `Status` | Verification string | `"CERTIFIED RIGOROUS"` |

