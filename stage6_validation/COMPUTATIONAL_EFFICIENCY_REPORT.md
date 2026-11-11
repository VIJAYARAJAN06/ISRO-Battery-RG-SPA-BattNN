# COMPUTATIONAL EFFICIENCY & EDGE DEPLOYABILITY BENCHMARK
**Unified 2-RC RG-SPA-BattNN Architecture**  
**Document ID:** `COMPUTATIONAL_EFFICIENCY_REPORT.md`  
**Classification:** Embedded Computing & Latency Profiling  

---

## 1. Executive Summary

A core design objective of the Unified 2-RC RG-SPA-BattNN architecture is edge viability on satellite onboard computers (e.g. ARM Cortex-M7, RISC-V, or rad-hard processors like RAD750 / GR740) and automotive electronic control units (ECUs).

This benchmark measures the exact parameter foot-print, floating-point operations (FLOPs), serialized checkpoint storage, single-sample forward inference latency distribution, and adaptation wall-clock time.

Full profiling data is logged in `stage6_validation/EFFICIENCY_BENCHMARKS.csv`.

---

## 2. Resource & Complexity Footprint

| Metric | Hybrid Residual Head MLP | Physics Engine (2-RC) | Total System |
| :--- | :---: | :---: | :---: |
| **Total Parameter Count** | **769 parameters** | 10 constants | **779 parameters** |
| **Trainable Adaptation Parameters ($K=25$)** | **25 parameters** | 0 | **25 parameters** |
| **Parameter Sparsity ($K / P$)** | **3.25%** | 0% | **3.21%** |
| **Forward Pass FLOPs** | **820 FLOPs** | ~25 FLOPs | **~845 FLOPs** |
| **Serialized Checkpoint Size** | **19.6 – 22.1 KB** | < 1 KB | **~22 KB** |
| **Memory Footprint (FP32 RAM)** | **~3.1 KB** | < 0.5 KB | **< 4 KB** |

---

## 3. Forward Inference Latency Distribution (Single-Sample, CPU)

Measured over $N = 1000$ consecutive single-sample forward passes on CPU:

| Dataset Configuration | Mean Latency | Median Latency ($p_{50}$) | 95th Percentile ($p_{95}$) | 99th Percentile ($p_{99}$) | Inference Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $35.8\text{ }\mu\text{s}$ | **$32.9\text{ }\mu\text{s}$** | $40.9\text{ }\mu\text{s}$ | $109.5\text{ }\mu\text{s}$ | **~30,000 steps/sec** |
| **ISRO_LEO_Satellite_Orbit** | $33.1\text{ }\mu\text{s}$ | **$32.5\text{ }\mu\text{s}$** | $34.6\text{ }\mu\text{s}$ | $54.0\text{ }\mu\text{s}$ | **~30,000 steps/sec** |
| **Aerospace_DST_Dynamic_Stress**| $35.5\text{ }\mu\text{s}$ | **$32.4\text{ }\mu\text{s}$** | $43.3\text{ }\mu\text{s}$ | $50.0\text{ }\mu\text{s}$ | **~30,000 steps/sec** |

### Latency Assessment:
Single-sample forward execution requires **$32.5\text{ }\mu\text{s}$** median on standard CPU. Even on a resource-constrained $100\text{ MHz}$ embedded microcontroller executing without hardware vector acceleration, single-sample inference is estimated at **$\le 1.5\text{ ms}$**, which easily satisfies the $1.0\text{ Hz}$ ($1000\text{ ms}$) sampling period of aerospace BMS hardware.

---

## 4. Online Adaptation Execution Wall-Clock Time

Measured for complete RG-SPA calibration pass (sensitivity backpropagation over calibration batch + 60 sparse optimization epochs):

| Dataset Configuration | Calibration Batch Size | Sensitivity Calculation Time | 60 Optimization Epochs Time | Total Adaptation Time |
| :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | 5 samples | 0.008 s | 0.042 s | **0.050 s (50 ms)** |
| **ISRO_LEO_Satellite_Orbit** | 18 samples | 0.012 s | 0.078 s | **0.090 s (90 ms)** |
| **Aerospace_DST_Dynamic_Stress**| 18 samples | 0.015 s | 0.097 s | **0.112 s (112 ms)** |

### Adaptation Assessment:
Full online parameter calibration completes in **$50\text{ to }112\text{ milliseconds}$** on standard host CPU. This confirms that sparse adaptation can be executed online during background housekeeping slots without interrupting high-frequency telemetry logging.

