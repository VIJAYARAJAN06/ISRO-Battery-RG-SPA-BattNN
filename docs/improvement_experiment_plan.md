# Improvement Experiment Plan (Post-Baseline Freeze)

> **Important Note:** This document outlines controlled research experiments designed strictly for post-baseline exploration. These improvements will be executed on a dedicated research branch (`improvement-experiments`) and will NEVER be attributed to the original authors.

---

## 1. Identified Baseline Limitations to Address

1. **NeuroECM Long-Sequence Extrapolation Drift:**
   - *Problem:* NeuroECM trained on 60 samples drifts severely when predicting full cycles (>180 steps) because the Stage 1 LSTM operates open-loop without terminal voltage feedback.
   - *Hypothesis:* Introducing closed-loop state correction (such as an Extended Kalman Filter or residual feedback from measured voltage) will stabilize long-term predictions.
2. **BattNN Parameter Generalization under Noise:**
   - *Problem:* Sensor noise in practical EV/BMS setups ($\pm 10\,\text{mV}$ voltage noise, $\pm 50\,\text{mA}$ current ripple) can degrade numerical integration.
   - *Hypothesis:* Adding noise-augmented training will make BattNN more robust for real BMS deployment.
3. **Temperature Sensitivity:**
   - *Problem:* Both papers treat ECM parameters ($R_s, R_{sp}, C_s, C_{sp}$) as temperature-invariant constants.
   - *Hypothesis:* Arrhenius temperature-dependent scaling of resistance $R(T) = R_{\text{ref}} \exp\left(\frac{E_a}{R_g}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right)$ will enable multi-temperature operation.

---

## 2. Controlled Experiment Execution Plan

| Experiment ID | Factor Changed | Baseline Control | Measurement Metric | Held-Out Test Data |
| :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | Full-length training for NeuroECM (120 steps vs. 60 steps) | Frozen 60-step NeuroECM baseline | Full-cycle Voltage MAE & RMSE | Held-out cycle `B1-cycle2` |
| **EXP-02** | Sensor noise augmentation ($\sigma_v = 10\,\text{mV}, \sigma_i = 50\,\text{mA}$) | Clean BattNN baseline | Robustness MAE degradation | Noise-injected `B1-cycle1` |
| **EXP-03** | Loss function ablation: Smooth L1 vs. pure MSE vs. pure MAE | wMAE + Boundary loss | Convergence speed (epochs) & MAE | LabData 30-cycle benchmark |
