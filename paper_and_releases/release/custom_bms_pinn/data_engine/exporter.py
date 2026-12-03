"""
========================================================================================
     STANDARDIZED CANONICAL CSV EXPORTER
========================================================================================
Exports canonical telemetry, validation reports, and partition manifests.
Enforces pure numerical formatting without figure/image invocation.
========================================================================================
"""

import os
import pandas as pd
from custom_bms_pinn.data_engine.schemas import CanonicalTelemetry


class DataExporter:
    @staticmethod
    def export_canonical_csv(telemetry: CanonicalTelemetry, out_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        data = {
            "Time_s": telemetry.time_s,
            "Current_A": telemetry.current_a,
            "Measured_Voltage_V": telemetry.measured_voltage_v
        }
        if telemetry.temperature_c is not None:
            data["Temperature_C"] = telemetry.temperature_c

        df = pd.DataFrame(data)
        df.to_csv(out_path, index=False)
        return out_path

