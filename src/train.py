"""
Modular Training & Evaluation Pipeline for BattNN (Paper B).

Features:
- Fixed random seeds for strict scientific reproducibility.
- Clean Adam optimizer with MultiStepLR scheduler as specified in Paper B.
- Evaluates MAE, MAPE, RMSE metrics.
- Saves checkpoints and loss history logs.
"""

import os
import sys
import random
from pathlib import Path
from typing import Tuple, Dict, List, Any
import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR

# Ensure references/BattNN is on path for dataloaders
_ref_path = str(Path(__file__).resolve().parent.parent / "references" / "BattNN")
if _ref_path not in sys.path:
    sys.path.append(_ref_path)

from src.models.batt_nn import BattNN
from src.loss import TotalPINNLoss
from dataloader.load_Lab_data import LabData, LabDataSperate

def set_seed(seed: int = 2022):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MAE, MAPE, RMSE between ground truth and predicted voltage sequences."""
    diff = y_true - y_pred
    mae = float(np.mean(np.abs(diff)))
    mape = float(np.mean(np.abs(diff / y_true)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return {"MAE": mae, "MAPE": mape, "RMSE": rmse}

def train_batt_nn(
    data_dir: str = "references/BattNN/data/LabData",
    batch_size: int = 30,
    seq_len: int = 60,
    epochs: int = 300,
    lr: float = 0.02,
    weight_decay: float = 5e-4,
    device: str = "cpu",
    save_path: str = "checkpoints/batt_nn_lab.pth"
) -> Tuple[BattNN, List[float]]:
    """
    Trains BattNN on LabData as documented in Paper B (Section IV-A).
    """
    set_seed(2022)
    device = torch.device(device)
    
    # Load dataset ensuring non-npy files like readme.md are excluded
    all_files = [f for f in sorted(os.listdir(data_dir)) if f.endswith(".npy")]
    random.seed(2022)
    random.shuffle(all_files)
    train_files = all_files[:batch_size]
    
    I_list, V_list = [], []
    for f in train_files:
        arr = np.load(os.path.join(data_dir, f))
        I_list.append(arr[0, :seq_len])
        V_list.append(arr[1, :seq_len])
        
    train_i = np.array(I_list, dtype=np.float32)
    train_v = np.array(V_list, dtype=np.float32)
    
    i_tensor = torch.tensor(train_i, dtype=torch.float32, device=device)
    v_tensor = torch.tensor(train_v, dtype=torch.float32, device=device)
    
    # Initialize model
    model = BattNN(
        V0=4.2,
        VEOD=3.2,
        Rp=6000.0,
        Rs=1.0,
        Csp=40.0,
        Cs=800.0,
        x0=(8000.0, 0.0, 0.0),
        device=str(device)
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = MultiStepLR(optimizer, milestones=[100, 500], gamma=0.5)
    loss_fn = TotalPINNLoss(beta=0.1, V0=4.2, VEOD=3.2)
    
    loss_history = []
    print(f"Starting BattNN training ({epochs} epochs, batch_size={batch_size}, seq_len={seq_len})...")
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        pred_v, _ = model(i_tensor)
        total_loss, l_wmae, l_b = loss_fn(pred_v, v_tensor)
        
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        
        loss_history.append(float(total_loss.item()))
        
        if epoch % 50 == 0 or epoch == 1:
            curr_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:4d}/{epochs} | Total Loss: {total_loss.item():.5f} | wMAE: {l_wmae.item():.5f} | Boundary: {l_b.item():.5f} | LR: {curr_lr:.4f}")
            
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    return model, loss_history

def evaluate_on_cycle(model: BattNN, npy_path: str) -> Dict[str, Any]:
    """
    Evaluates trained model on an entire uncut discharge cycle.
    """
    model.eval()
    data = np.load(npy_path)
    current = data[0, :]
    voltage_true = data[1, :]
    
    i_tensor = torch.tensor(current, dtype=torch.float32, device=model.device).unsqueeze(0)
    
    with torch.no_grad():
        pred_v, states = model(i_tensor)
        
    voltage_pred = pred_v.squeeze(0).cpu().numpy()
    states_np = states.squeeze(0).cpu().numpy()
    
    metrics = compute_metrics(voltage_true, voltage_pred)
    return {
        "current": current,
        "true_voltage": voltage_true,
        "pred_voltage": voltage_pred,
        "states": states_np,
        "metrics": metrics
    }

if __name__ == "__main__":
    import sys
    sys.path.append(r"references/BattNN")
    trained_model, history = train_batt_nn(epochs=200, batch_size=30, seq_len=60)
    
    test_file = r"references/BattNN/data/LabData/B1-cycle1-len189.npy"
    res = evaluate_on_cycle(trained_model, test_file)
    print(f"\nEvaluation on {Path(test_file).name}:")
    print(f"  MAE  : {res['metrics']['MAE']:.4f} V")
    print(f"  MAPE : {res['metrics']['MAPE']:.4f}")
    print(f"  RMSE : {res['metrics']['RMSE']:.4f} V")
