# Training Protocol and Optimization Specification
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4 — Physics-Informed BattNN Development & Pre-Training  
**Document ID:** PROTO-ENG-STAGE4-TRAINING-V1  
**Status:** SPECIFIED & EXECUTED  

---

## 1. Optimization Environment

- **Deep Learning Framework:** PyTorch 2.14.1+cpu
- **Hardware Target:** CPU (Portable, cross-platform deterministic execution)
- **Optimizer:** Adam ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$)
- **Base Learning Rate:** $\eta = 1.0 \times 10^{-3}$
- **Weight Decay ($L_2$ Regularization):** $1.0 \times 10^{-4}$
- **Gradient Clipping:** Max norm $= 1.0$ (prevents exploding gradients during steep load steps)
- **Learning Rate Scheduler:** `ReduceLROnPlateau(mode='min', factor=0.5, patience=20, min_lr=1e-5)`
- **Epoch Budget:** 150 epochs
- **Batch Size:** 32 samples (shuffled during training, sequential for validation/test)

---

## 2. Partition Strategy

For every dataset trajectory of length $N$:
1. **Training Partition (70%):** Indices $[0, \lfloor 0.70 N \rfloor)$. Used for optimizer weight updates.
2. **Validation Partition (15%):** Indices $[\lfloor 0.70 N \rfloor, \lfloor 0.85 N \rfloor)$. Used for early stopping and model checkpoint selection.
3. **Held-Out Test Partition (15%):** Indices $[\lfloor 0.85 N \rfloor, N)$. Strictly quarantined until final benchmarking.

---

## 3. Checkpoint Saving Policy

The best model is saved based strictly on minimum **Validation MAE**:
```
stage4_battnn_development/checkpoints/
├── BasePaper_Lab1/best_model.pt
├── ISRO_LEO_Satellite_Orbit/best_model.pt
└── Aerospace_DST_Dynamic_Stress/best_model.pt
```

Each checkpoint bundle contains:
- `model_state_dict`: Trainable tensor weights.
- `config`: Complete `HybridBattNNConfig` dictionary.
- `scaler`: Fitted `FeatureScaler` mean and standard deviation vectors.
- `optimizer_state_dict`: Adam optimizer state.
- `epoch`: Epoch index of best checkpoint.
- `history`: Epoch-by-epoch training loss and validation MAE/RMSE logs.

