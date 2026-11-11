"""
Dataset Integration Runner for 2-RC Physics Engine
Unified 2-RC RG-SPA-BattNN Architecture - Stage 3

Runs the pure mathematical 2-RC physics engine against the three Stage 2 datasets:
1. BasePaper_Lab1
2. ISRO_LEO_Satellite_Orbit
3. Aerospace_DST_Dynamic_Stress

Calculates physical baseline RMSE, MAE, Max Error, and diagnostic telemetry.
Does NOT train or evaluate any neural network in this stage.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

from custom_bms_pinn.data_engine.loader import DatasetLoader
from custom_bms_pinn.physics_core import BatteryConfig, BatteryPhysicsEngine, OCVModel


def run_dataset_integration():
    data_dir = Path("custom_bms_pinn/datasets")
    
    # Define battery parameter configurations matching physical profiles
    # (Provenance explicitly marked as SYNTHETIC_STAGE3_BASELINE)
    configs = {
        "BasePaper_Lab1": BatteryConfig.from_ah(
            cell_id="CELL_BASEPAPER_01",
            capacity_ah=2.0,
            r0=0.035,
            r1=0.015,
            c1=120.0,
            r2=0.025,
            c2=1500.0,
            initial_soc=1.0,
            provenance="STAGE3_PHYSICS_BASELINE_ESTIMATE"
        ),
        "ISRO_LEO_Satellite_Orbit": BatteryConfig.from_ah(
            cell_id="CELL_ISRO_LEO_01",
            capacity_ah=3.2,
            r0=0.028,
            r1=0.012,
            c1=150.0,
            r2=0.020,
            c2=1800.0,
            initial_soc=0.95,
            provenance="STAGE3_PHYSICS_BASELINE_ESTIMATE"
        ),
        "Aerospace_DST_Dynamic_Stress": BatteryConfig.from_ah(
            cell_id="CELL_AERO_DST_01",
            capacity_ah=2.5,
            r0=0.030,
            r1=0.018,
            c1=100.0,
            r2=0.032,
            c2=1200.0,
            initial_soc=0.90,
            provenance="STAGE3_PHYSICS_BASELINE_ESTIMATE"
        )
    }

    datasets = [
        ("BasePaper_Lab1", data_dir / "BasePaper_Lab1.csv"),
        ("ISRO_LEO_Satellite_Orbit", data_dir / "ISRO_LEO_Satellite_Orbit.csv"),
        ("Aerospace_DST_Dynamic_Stress", data_dir / "Aerospace_DST_Dynamic_Stress.csv")
    ]

    metrics_summary = []

    print("================================================================================")
    print("STAGE 3: 2-RC BATTERY PHYSICS ENGINE DATASET INTEGRATION")
    print("================================================================================")

    for name, path in datasets:
        print(f"\nProcessing Dataset: {name}")
        telemetry = DatasetLoader.load_csv(path, dataset_id=name)
        
        cfg = configs[name]
        engine = BatteryPhysicsEngine(config=cfg)
        
        # Run simulation with exact time-series
        sim_df = engine.simulate(
            current_series=telemetry.current_a,
            time_series=telemetry.time_s,
            measured_voltage_series=telemetry.measured_voltage_v
        )

        # Calculate metrics against raw measurements
        errors = sim_df["voltage_error_V"].dropna().values
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mae = float(np.mean(np.abs(errors)))
        max_err = float(np.max(np.abs(errors)))
        
        flags_detected = [f for sublist in sim_df["flags"] for f in sublist]
        unique_flags = set(flags_detected)

        metrics_summary.append({
            "dataset_name": name,
            "sample_count": len(sim_df),
            "sim_duration_s": float(telemetry.time_s[-1] - telemetry.time_s[0]),
            "final_soc": float(sim_df["soc_physical"].iloc[-1]),
            "rmse_V": rmse,
            "mae_V": mae,
            "max_error_V": max_err,
            "flag_count": len(flags_detected),
            "unique_flags": list(unique_flags)
        })

        print(f"  Samples: {len(sim_df)}")
        print(f"  Physics Baseline RMSE: {rmse*1000:.2f} mV")
        print(f"  Physics Baseline MAE:  {mae*1000:.2f} mV")
        print(f"  Max Absolute Error:    {max_err*1000:.2f} mV")
        print(f"  Final State of Charge: {sim_df['soc_physical'].iloc[-1]*100:.2f}%")
        print(f"  Diagnostic Flags:      {unique_flags if unique_flags else 'None (Nominal)'}")

    summary_df = pd.DataFrame(metrics_summary)
    summary_path = Path("stage3_physics_engine/DATASET_SIMULATION_METRICS.csv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[OK] Integration summary metrics exported to: {summary_path}")


if __name__ == "__main__":
    run_dataset_integration()
