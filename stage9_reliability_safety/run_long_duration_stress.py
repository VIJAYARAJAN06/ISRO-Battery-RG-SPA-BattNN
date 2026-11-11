"""
Long-Duration Runtime Stress & Latency Profiling Harness
Unified 2-RC RG-SPA-BattNN Platform - Stage 9
Simulates 10,000 sustained real-time sequential telemetry steps.
"""

import os
import time
import numpy as np
import pandas as pd

from custom_bms_pinn.physics_core.battery_config import BatteryConfig
from custom_bms_pinn.product.schemas import TelemetrySample
from custom_bms_pinn.product.runtime import RealTimeModelingRuntime


def run_long_duration_stress_test(n_steps=10000):
    print(f"Running Long-Duration Stress Test ({n_steps} steps)...")
    db_test = "stage9_reliability_safety/long_stress_test.db"
    if os.path.exists(db_test):
        try:
            os.remove(db_test)
        except Exception:
            pass
            
    cfg = BatteryConfig(
        cell_id="CELL_STRESS_01",
        nominal_capacity_ah=2.0,
        r0_ohmic=0.035,
        r1_fast=0.015,
        c1_fast=120.0,
        r2_slow=0.025,
        c2_slow=1500.0,
        v0_upper_cutoff=4.20,
        veod_lower_cutoff=2.80,
        initial_soc=1.0
    )
    
    rt = RealTimeModelingRuntime(
        battery_config=cfg,
        checkpoint_path="stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt",
        db_path=db_test
    )
    
    latencies_us = []
    t_start = time.perf_counter()
    
    for i in range(n_steps):
        t_sample = float(i)
        curr = 2.0 + 0.5 * np.sin(i / 100.0)
        volt = 4.10 - 0.00005 * i
        
        sample = TelemetrySample(
            sample_id=i,
            timestamp_s=t_sample,
            current_a=curr,
            voltage_v=volt
        )
        
        t0 = time.perf_counter()
        res = rt.process_sample(sample)
        t_elapsed_us = (time.perf_counter() - t0) * 1e6
        latencies_us.append(t_elapsed_us)
        
    total_time_s = time.perf_counter() - t_start
    
    throughput_sps = n_steps / total_time_s
    lat_median = float(np.median(latencies_us))
    lat_p95 = float(np.percentile(latencies_us, 95))
    lat_p99 = float(np.percentile(latencies_us, 99))
    
    print(f"Completed {n_steps} steps in {total_time_s:.2f} s")
    print(f"  Throughput: {throughput_sps:.1f} steps/second")
    print(f"  Median Latency: {lat_median:.1f} us")
    print(f"  P95 Latency: {lat_p95:.1f} us")
    print(f"  P99 Latency: {lat_p99:.1f} us")
    
    metrics = {
        "steps_executed": [n_steps],
        "total_time_s": [total_time_s],
        "throughput_sps": [throughput_sps],
        "latency_median_us": [lat_median],
        "latency_p95_us": [lat_p95],
        "latency_p99_us": [lat_p99]
    }
    pd.DataFrame(metrics).to_csv("stage9_reliability_safety/LONG_DURATION_METRICS.csv", index=False)
    
    if os.path.exists(db_test):
        try:
            os.remove(db_test)
        except Exception:
            pass


if __name__ == "__main__":
    run_long_duration_stress_test(10000)
