"""
Training Pipeline for Paper A: NeuroECM.

Paper A Methodology:
    Stage 1: Train LSTM to estimate State-of-Charge (SOC).
             Coulomb counting is used to compute true SOC from current:
                 SOC(t) = SOC(0) - (1 / Q_nominal) * integral(I dt)
             Trained with Adam (lr=0.00015, MSE loss) for 100 epochs.

    Stage 2: Train MLP networks (g2 for OCV, g3 for 1/R1) with physical boundary loss:
             Trained with Adam (lr=0.02) using Weighted Smooth MAE (wMAE) + boundary loss.
             Uses 60 data points per discharge cycle.
"""

import os
import random
from pathlib import Path
from typing import Tuple, Dict, List, Any
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR

from src.models.neuro_ecm import NeuroECM, NeuroECM_LSTM_SOC, NeuroECM_MLP_Physics
from src.loss import TotalPINNLoss
from src.train import compute_metrics, set_seed

def compute_coulomb_counting_soc(current: np.ndarray, dt: float = 1.0, q_nominal_ah: float = 2.0) -> np.ndarray:
    """
    Computes true reference SOC from discharge current using Coulomb counting.
    SOC(t) = 1.0 - (1 / Q_nominal) * sum(I * dt)
    Q_nominal in Ampere-seconds = Q_nominal_ah * 3600.
    """
    q_max = q_nominal_ah * 3600.0  # e.g., 2 Ah = 7200 As
    accumulated_charge = np.cumsum(current * dt)
    soc = 1.0 - (accumulated_charge / q_max)
    return np.clip(soc, 0.0, 1.0)

def train_neuro_ecm_pipeline(
    data_dir: str = "references/BattNN/data/LabData",
    batch_size: int = 30,
    seq_len: int = 60,
    lstm_epochs: int = 100,
    mlp_epochs: int = 150,
    device: str = "cpu"
) -> Tuple[NeuroECM, Dict[str, Any]]:
    """
    Two-stage training of NeuroECM adhering to Paper A specification.
    """
    set_seed(2022)
    device = torch.device(device)
    
    # 1. Prepare data
    all_files = [f for f in sorted(os.listdir(data_dir)) if f.endswith(".npy")]
    random.seed(2022)
    random.shuffle(all_files)
    train_files = all_files[:batch_size]
    
    I_list, V_list, SOC_list = [], [], []
    for f in train_files:
        arr = np.load(os.path.join(data_dir, f))
        i_seq = arr[0, :seq_len]
        v_seq = arr[1, :seq_len]
        soc_seq = compute_coulomb_counting_soc(i_seq, dt=1.0, q_nominal_ah=2.0)
        
        I_list.append(i_seq)
        V_list.append(v_seq)
        SOC_list.append(soc_seq)
        
    train_i = np.array(I_list, dtype=np.float32)
    train_v = np.array(V_list, dtype=np.float32)
    train_soc = np.array(SOC_list, dtype=np.float32)
    time_seq = np.tile(np.arange(seq_len, dtype=np.float32), (batch_size, 1))
    
    i_tensor = torch.tensor(train_i, device=device)
    v_tensor = torch.tensor(train_v, device=device)
    soc_tensor = torch.tensor(train_soc, device=device)
    time_tensor = torch.tensor(time_seq, device=device)
    
    # -------------------------------------------------------------
    # STAGE 1: Train LSTM for SOC Estimation
    # -------------------------------------------------------------
    print("=====================================================")
    print("STAGE 1: Training NeuroECM LSTM for SOC Estimation...")
    print("=====================================================")
    lstm_model = NeuroECM_LSTM_SOC(input_size=2, hidden_size=128, num_layers=4).to(device)
    lstm_optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.00015)
    mse_loss_fn = nn.MSELoss()
    
    lstm_input = torch.stack([i_tensor, time_tensor], dim=-1) # (B, seq_len, 2)
    
    for ep in range(1, lstm_epochs + 1):
        lstm_optimizer.zero_grad()
        pred_soc = lstm_model(lstm_input)
        l_mse = mse_loss_fn(pred_soc, soc_tensor)
        l_mse.backward()
        lstm_optimizer.step()
        if ep % 25 == 0 or ep == 1:
            print(f"LSTM Epoch {ep:3d}/{lstm_epochs} | MSE Loss: {l_mse.item():.6f}")
            
    # Generate estimated SOC from trained LSTM to feed into Stage 2
    with torch.no_grad():
        estimated_soc = lstm_model(lstm_input)
        lstm_soc_mae = float(torch.mean(torch.abs(estimated_soc - soc_tensor)).item())
        lstm_soc_rmse = float(torch.sqrt(torch.mean((estimated_soc - soc_tensor)**2)).item())
    print(f"Stage 1 Training Complete! Training SOC MAE: {lstm_soc_mae:.5f}, RMSE: {lstm_soc_rmse:.5f}")
    
    # -------------------------------------------------------------
    # STAGE 2: Train MLP Networks with Physical Boundary Constraints
    # -------------------------------------------------------------
    print("\n=====================================================")
    print("STAGE 2: Training NeuroECM MLPs for Voltage & Parameters...")
    print("=====================================================")
    mlp_model = NeuroECM_MLP_Physics(V0=4.2, device=str(device)).to(device)
    mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.02)
    mlp_scheduler = MultiStepLR(mlp_optimizer, milestones=[50, 100], gamma=0.5)
    loss_fn = TotalPINNLoss(beta=0.1, V0=4.2, VEOD=3.0)
    
    for ep in range(1, mlp_epochs + 1):
        mlp_optimizer.zero_grad()
        pred_vt, _, _ = mlp_model(i_tensor, estimated_soc)
        tot_loss, l_wmae, l_b = loss_fn(pred_vt, v_tensor)
        tot_loss.backward()
        mlp_optimizer.step()
        mlp_scheduler.step()
        
        if ep % 30 == 0 or ep == 1:
            print(f"MLP Epoch {ep:3d}/{mlp_epochs} | Total Loss: {tot_loss.item():.5f} | wMAE: {l_wmae.item():.5f} | Boundary: {l_b.item():.5f}")
            
    # Combine into full fusion model
    fusion_model = NeuroECM(V0=4.2, device=str(device))
    fusion_model.stage1_lstm = lstm_model
    fusion_model.stage2_mlp = mlp_model
    
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(fusion_model.state_dict(), "checkpoints/neuro_ecm_model.pth")
    print("NeuroECM model checkpoint saved to checkpoints/neuro_ecm_model.pth")
    
    return fusion_model, {
        "stage1_soc_mae": lstm_soc_mae,
        "stage1_soc_rmse": lstm_soc_rmse
    }

def evaluate_neuro_ecm_on_cycle(model: NeuroECM, npy_path: str) -> Dict[str, Any]:
    """Evaluates NeuroECM on an entire uncut battery discharge cycle."""
    model.eval()
    data = np.load(npy_path)
    current = data[0, :]
    voltage_true = data[1, :]
    seq_len = len(current)
    time = np.arange(seq_len, dtype=np.float32)
    soc_true = compute_coulomb_counting_soc(current, dt=1.0, q_nominal_ah=2.0)
    
    i_tensor = torch.tensor(current, dtype=torch.float32, device=model.device).unsqueeze(0)
    t_tensor = torch.tensor(time, dtype=torch.float32, device=model.device).unsqueeze(0)
    
    with torch.no_grad():
        pred_vt, pred_soc = model(i_tensor, t_tensor)
        
    v_pred_np = pred_vt.squeeze(0).cpu().numpy()
    soc_pred_np = pred_soc.squeeze(0).cpu().numpy()
    
    v_metrics = compute_metrics(voltage_true, v_pred_np)
    soc_metrics = compute_metrics(soc_true, soc_pred_np)
    
    return {
        "current": current,
        "time": time,
        "true_voltage": voltage_true,
        "pred_voltage": v_pred_np,
        "true_soc": soc_true,
        "pred_soc": soc_pred_np,
        "voltage_metrics": v_metrics,
        "soc_metrics": soc_metrics
    }

if __name__ == "__main__":
    model, stats = train_neuro_ecm_pipeline(lstm_epochs=100, mlp_epochs=120)
    res = evaluate_neuro_ecm_on_cycle(model, "references/BattNN/data/LabData/B1-cycle1-len189.npy")
    print("\nNeuroECM Evaluation on B1-cycle1:")
    print(f"  SOC MAE     : {res['soc_metrics']['MAE']:.5f}")
    print(f"  Voltage MAE : {res['voltage_metrics']['MAE']:.5f} V")
    print(f"  Voltage RMSE: {res['voltage_metrics']['RMSE']:.5f} V")
