"""
Robustness evaluator for Stage 6 validation.
Stress tests the model against:
- Sensor voltage Gaussian noise (+-5mV, +-10mV, +-20mV)
- Current sensor offset (+-20mA, +-50mA)
- Initial SOC perturbation (+-2%, +-5%)
Measures metric degradation and stability.
"""

from typing import Dict, Any, Tuple
import numpy as np
import torch
from custom_bms_pinn.neural_heads import ProposedHybridBattNN, CausalFeatureBuilder, FeatureScaler
from custom_bms_pinn.physics_core import BatteryPhysicsEngine, BatteryConfig

def evaluate_voltage_sensor_noise(
    model: ProposedHybridBattNN,
    x_test: torch.Tensor,
    v_phys_test: torch.Tensor,
    y_test: np.ndarray,
    noise_stds_mv: Tuple[float, ...] = (5.0, 10.0, 20.0),
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    results = {}
    rng = np.random.RandomState(seed)
    model.eval()
    
    with torch.no_grad():
        v_hybrid_clean = model(x_test, v_phys_test)[0].squeeze().cpu().numpy()
    clean_mae = float(np.mean(np.abs(y_test - v_hybrid_clean)) * 1000.0)
    results["clean"] = {"mae_mv": clean_mae, "std_noise_mv": 0.0}
    
    for std_mv in noise_stds_mv:
        std_v = std_mv / 1000.0
        noisy_true = y_test + rng.normal(0, std_v, size=len(y_test))
        mae_noisy = float(np.mean(np.abs(noisy_true - v_hybrid_clean)) * 1000.0)
        results[f"noise_{int(std_mv)}mv"] = {
            "mae_mv": mae_noisy,
            "std_noise_mv": std_mv,
            "degradation_mv": mae_noisy - clean_mae
        }
    return results


def evaluate_soc_initialization_perturbation(
    engine: BatteryPhysicsEngine,
    current_series: np.ndarray,
    time_series: np.ndarray,
    y_test: np.ndarray,
    model: ProposedHybridBattNN,
    scaler: FeatureScaler,
    device: torch.device,
    nominal_soc0: float = 1.0,
    perturbations: Tuple[float, ...] = (-0.05, -0.02, 0.02, 0.05)
) -> Dict[str, Dict[str, float]]:
    results = {}
    
    # Baseline nominal
    sim_clean = engine.simulate(current_series=current_series, time_series=time_series)
    feats_clean_raw, v2rc_clean, _ = CausalFeatureBuilder.extract_features_from_df(sim_clean)
    feats_clean_norm = scaler.transform(feats_clean_raw)
    x_clean_t = torch.tensor(feats_clean_norm, dtype=torch.float32, device=device)
    v_phys_clean_t = torch.tensor(v2rc_clean, dtype=torch.float32, device=device)
    
    model.eval()
    with torch.no_grad():
        v_clean_pred = model(x_clean_t, v_phys_clean_t)[0].squeeze().cpu().numpy()
    mae_nom = float(np.mean(np.abs(y_test - v_clean_pred)) * 1000.0)
    results["nominal"] = {"mae_mv": mae_nom, "soc_error": 0.0}
    
    orig_cfg = engine.config
    for delta_soc in perturbations:
        perturbed_soc0 = float(np.clip(nominal_soc0 + delta_soc, 0.0, 1.0))
        pert_cfg = BatteryConfig(
            cell_id=orig_cfg.cell_id,
            nominal_capacity_coulombs=orig_cfg.nominal_capacity_coulombs,
            r0_ohmic=orig_cfg.r0_ohmic,
            r1_fast=orig_cfg.r1_fast,
            c1_fast=orig_cfg.c1_fast,
            r2_slow=orig_cfg.r2_slow,
            c2_slow=orig_cfg.c2_slow,
            v0_upper_cutoff=orig_cfg.v0_upper_cutoff,
            veod_lower_cutoff=orig_cfg.veod_lower_cutoff,
            initial_soc=perturbed_soc0,
            coulombic_efficiency=orig_cfg.coulombic_efficiency,
            provenance_note=orig_cfg.provenance_note,
            version=orig_cfg.version
        )
        pert_engine = BatteryPhysicsEngine(config=pert_cfg)
        sim_pert = pert_engine.simulate(current_series=current_series, time_series=time_series)
        
        feats_pert_raw, v2rc_pert, _ = CausalFeatureBuilder.extract_features_from_df(sim_pert)
        feats_pert_norm = scaler.transform(feats_pert_raw)
        x_pert_t = torch.tensor(feats_pert_norm, dtype=torch.float32, device=device)
        v_phys_pert_t = torch.tensor(v2rc_pert, dtype=torch.float32, device=device)
        
        with torch.no_grad():
            v_pert_pred = model(x_pert_t, v_phys_pert_t)[0].squeeze().cpu().numpy()
        mae_pert = float(np.mean(np.abs(y_test - v_pert_pred)) * 1000.0)
        
        results[f"delta_soc_{delta_soc:+.2f}"] = {
            "mae_mv": mae_pert,
            "soc_error": delta_soc,
            "degradation_mv": mae_pert - mae_nom
        }
    return results


def evaluate_current_offset(
    engine: BatteryPhysicsEngine,
    current_series: np.ndarray,
    time_series: np.ndarray,
    y_test: np.ndarray,
    model: ProposedHybridBattNN,
    scaler: FeatureScaler,
    device: torch.device,
    initial_soc: float = 1.0,
    offsets_a: Tuple[float, ...] = (-0.05, -0.02, 0.02, 0.05)
) -> Dict[str, Dict[str, float]]:
    results = {}
    
    sim_clean = engine.simulate(current_series=current_series, time_series=time_series)
    feats_clean_raw, v2rc_clean, _ = CausalFeatureBuilder.extract_features_from_df(sim_clean)
    feats_clean_norm = scaler.transform(feats_clean_raw)
    x_clean_t = torch.tensor(feats_clean_norm, dtype=torch.float32, device=device)
    v_phys_clean_t = torch.tensor(v2rc_clean, dtype=torch.float32, device=device)
    
    model.eval()
    with torch.no_grad():
        v_clean_pred = model(x_clean_t, v_phys_clean_t)[0].squeeze().cpu().numpy()
    mae_nom = float(np.mean(np.abs(y_test - v_clean_pred)) * 1000.0)
    results["nominal"] = {"mae_mv": mae_nom, "current_offset_a": 0.0}
    
    for offset in offsets_a:
        pert_current = current_series + offset
        sim_pert = engine.simulate(current_series=pert_current, time_series=time_series)
        feats_pert_raw, v2rc_pert, _ = CausalFeatureBuilder.extract_features_from_df(sim_pert)
        feats_pert_norm = scaler.transform(feats_pert_raw)
        x_pert_t = torch.tensor(feats_pert_norm, dtype=torch.float32, device=device)
        v_phys_pert_t = torch.tensor(v2rc_pert, dtype=torch.float32, device=device)
        
        with torch.no_grad():
            v_pert_pred = model(x_pert_t, v_phys_pert_t)[0].squeeze().cpu().numpy()
        mae_pert = float(np.mean(np.abs(y_test - v_pert_pred)) * 1000.0)
        
        results[f"offset_{offset:+.3f}A"] = {
            "mae_mv": mae_pert,
            "current_offset_a": offset,
            "degradation_mv": mae_pert - mae_nom
        }
    return results
