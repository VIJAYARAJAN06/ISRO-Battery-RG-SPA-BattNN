"""
Statistical validator module for Stage 6 validation.
Provides:
- Block bootstrap for temporal time series confidence intervals (stationary/circular block bootstrap).
- Paired statistical tests (Student's paired t-test and Wilcoxon signed-rank test).
- Effect size calculation (Cohen's d for paired samples).
- Deterministic random seeding.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from scipy import stats

def block_bootstrap_confidence_interval(
    errors: np.ndarray,
    block_length: int = 10,
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    seed: int = 42
) -> Dict[str, float]:
    """
    Computes (1 - alpha) confidence interval for the mean metric (e.g. MAE or RMSE)
    using circular block bootstrap to preserve temporal autocorrelation.
    """
    errors = np.asarray(errors, dtype=np.float64)
    n = len(errors)
    if n == 0:
        raise ValueError("Cannot bootstrap empty array")
    if block_length > n:
        block_length = max(1, n // 2)

    rng = np.random.RandomState(seed)
    n_blocks = int(np.ceil(n / block_length))
    
    # Extended array for circular wrap-around
    extended_errors = np.concatenate([errors, errors[:block_length]])
    
    boot_means = np.empty(n_bootstraps, dtype=np.float64)
    for b in range(n_bootstraps):
        start_indices = rng.randint(0, n, size=n_blocks)
        sampled_indices = []
        for idx in start_indices:
            sampled_indices.extend(range(idx, idx + block_length))
        sample = extended_errors[sampled_indices[:n]]
        boot_means[b] = np.mean(sample)
        
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    
    ci_lower = float(np.percentile(boot_means, lower_pct))
    ci_upper = float(np.percentile(boot_means, upper_pct))
    mean_val = float(np.mean(errors))
    std_boot = float(np.std(boot_means, ddof=1))
    
    return {
        "mean": mean_val,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std_boot": std_boot,
        "block_length": block_length,
        "n_bootstraps": n_bootstraps
    }


def paired_statistical_comparison(
    errors_a: np.ndarray,
    errors_b: np.ndarray
) -> Dict[str, Any]:
    """
    Performs paired statistical testing between model A and model B errors:
    - Paired t-test (parametric)
    - Wilcoxon signed-rank test (non-parametric)
    - Cohen's d effect size
    """
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    
    if len(a) != len(b):
        raise ValueError(f"Length mismatch for paired test: {len(a)} vs {len(b)}")
    if len(a) < 2:
        raise ValueError("Sample size must be at least 2 for paired test")
        
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    
    # Paired t-test
    t_stat, p_val_t = stats.ttest_rel(a, b)
    
    # Wilcoxon signed-rank test
    # If all differences are zero or tiny, wilcoxon can raise ValueError
    if np.allclose(diff, 0.0):
        w_stat, p_val_w = 0.0, 1.0
    else:
        try:
            res_w = stats.wilcoxon(a, b, zero_method='pratt')
            w_stat, p_val_w = float(res_w.statistic), float(res_w.pvalue)
        except Exception:
            w_stat, p_val_w = float('nan'), float('nan')
            
    # Cohen's d for paired samples: mean(diff) / std(diff)
    cohen_d = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0
    
    return {
        "n_samples": len(a),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "t_statistic": float(t_stat),
        "p_value_t": float(p_val_t),
        "wilcoxon_stat": float(w_stat),
        "p_value_wilcoxon": float(p_val_w),
        "cohens_d": cohen_d,
        "is_significant_p05": bool(p_val_t < 0.05) if not np.isnan(p_val_t) else False
    }

