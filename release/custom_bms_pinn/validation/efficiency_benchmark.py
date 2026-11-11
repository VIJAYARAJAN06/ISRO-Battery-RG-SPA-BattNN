"""
Computational efficiency benchmarking module for Stage 6.
Measures:
- Parameter count and breakdown (trainable vs frozen).
- Checkpoint storage footprint (bytes).
- FLOPs estimate for forward pass.
- Single-sample inference latency distribution (median, p95, p99) over 1000 trials.
"""

import os
import time
from typing import Dict, Any, List
import numpy as np
import torch
from custom_bms_pinn.neural_heads import ProposedHybridBattNN

def benchmark_inference_latency(
    model: ProposedHybridBattNN,
    device: torch.device,
    n_warmup: int = 50,
    n_iterations: int = 1000
) -> Dict[str, float]:
    """
    Measures CPU single-sample forward inference latency in microseconds.
    """
    model.eval()
    dummy_x = torch.randn(1, 6, device=device)
    dummy_v = torch.randn(1, 1, device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy_x, dummy_v)
            
    latencies_us = []
    with torch.no_grad():
        for _ in range(n_iterations):
            t0 = time.perf_counter()
            _ = model(dummy_x, dummy_v)
            t1 = time.perf_counter()
            latencies_us.append((t1 - t0) * 1e6)
            
    latencies_us = np.array(latencies_us)
    return {
        "mean_us": float(np.mean(latencies_us)),
        "std_us": float(np.std(latencies_us)),
        "median_us": float(np.median(latencies_us)),
        "p95_us": float(np.percentile(latencies_us, 95)),
        "p99_us": float(np.percentile(latencies_us, 99)),
        "min_us": float(np.min(latencies_us)),
        "max_us": float(np.max(latencies_us)),
        "n_iterations": n_iterations
    }


def compute_model_complexity(model: torch.nn.Module, checkpoint_path: str = None) -> Dict[str, Any]:
    """
    Counts total, trainable, and frozen parameters, plus file size and FLOPs estimate.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    # 6 -> 32 -> 16 -> 1 MLP:
    # Layer 1: 6*32 muls + 32 adds = 192 + 32 = 224 FLOPs + ELU (32) = 256
    # Layer 2: 32*16 muls + 16 adds = 512 + 16 = 528 FLOPs + ELU (16) = 544
    # Layer 3: 16*1 muls + 1 add = 16 + 1 = 17 FLOPs + Tanh & scale (2) = 19
    # Add V_phys: 1 FLOP
    # Total ~ 820 FLOPs
    approx_flops = 6 * 32 * 2 + 32 * 16 * 2 + 16 * 1 * 2 + 2
    
    checkpoint_size_bytes = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint_size_bytes = os.path.getsize(checkpoint_path)
        
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "approx_forward_flops": approx_flops,
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "checkpoint_size_kb": float(checkpoint_size_bytes / 1024.0)
    }
