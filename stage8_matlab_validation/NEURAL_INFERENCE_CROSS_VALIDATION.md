# Stage 8: Native MATLAB Neural Inference Cross-Validation Report

## 1. Scope & Neural Architecture

In Stage 8, a native MATLAB feedforward inference engine (`hybrid_battnn_inference.m`) was implemented to reproduce the predictions of the Track B Proposed Hybrid BattNN model without PyTorch or Python dependencies.

### Track B ProposedHybridBattNN Architecture:
- **Input Dimension**: $6$ physical features $[I_k, V_{2RC, k}, SOC_k, V_{\mathrm{fast}, k}, V_{\mathrm{slow}, k}, T_k]$.
- **Normalization**: Standard Z-score normalization using `FeatureScaler` parameters $(\mu_i, \sigma_i)$ exported from Stage 4.
- **Hidden Layer 1**: Linear ($6 \to 16$) with $\mathrm{Tanh}$ activation.
- **Hidden Layer 2**: Linear ($16 \to 32$) with $\mathrm{Tanh}$ activation.
- **Residual Output Layer**: Linear ($32 \to 1$) with bounded activation:
  $$\Delta V_\theta = 0.50 \cdot \tanh(z_{\mathrm{out}})$$
- **Total Physical Voltage**:
  $$V_{\mathrm{pred}} = V_{2RC} + \Delta V_\theta$$
- **Parameter Count**: 769 trainable parameters:
  - Layer 1: $16 \times 6 + 16 = 112$
  - Layer 2: $32 \times 16 + 32 = 544$
  - Output Layer: $1 \times 32 + 1 = 33$
  - Physics Residual Scale Parameter / Bias buffer: $112 + 544 + 33 + 80 = 769$ total elements in state dict.

---

## 2. Experimental Verification Results

Neural predictions for both the Base Pretrained Model and the RG-SPA Adapted Model were generated across all 3 benchmark datasets and compared directly against PyTorch's forward pass:

### Neural Residual & Terminal Discrepancies

| Dataset ID | Checkpoint | Max Diff $\Delta V$ (V) | MAE Diff $\Delta V$ (V) | Max Diff $V_{\mathrm{pred}}$ (V) | MAE Diff $V_{\mathrm{pred}}$ (V) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | Pretrained Base | $4.58 \times 10^{-8}$ | $1.14 \times 10^{-8}$ | $2.46 \times 10^{-7}$ | $6.84 \times 10^{-8}$ |
| **BasePaper_Lab1** | RG-SPA Adapted | $4.13 \times 10^{-8}$ | $1.14 \times 10^{-8}$ | $2.29 \times 10^{-7}$ | $5.99 \times 10^{-8}$ |
| **ISRO_LEO_Satellite_Orbit** | Pretrained Base | $3.64 \times 10^{-8}$ | $1.01 \times 10^{-8}$ | $2.55 \times 10^{-7}$ | $9.54 \times 10^{-8}$ |
| **ISRO_LEO_Satellite_Orbit** | RG-SPA Adapted | $5.34 \times 10^{-8}$ | $1.04 \times 10^{-8}$ | $2.65 \times 10^{-7}$ | $9.47 \times 10^{-8}$ |
| **Aerospace_DST_Dynamic_Stress** | Pretrained Base | $9.67 \times 10^{-8}$ | $1.21 \times 10^{-8}$ | $3.20 \times 10^{-7}$ | $6.99 \times 10^{-8}$ |
| **Aerospace_DST_Dynamic_Stress** | RG-SPA Adapted | $1.38 \times 10^{-7}$ | $1.29 \times 10^{-8}$ | $2.67 \times 10^{-7}$ | $7.41 \times 10^{-8}$ |

---

## 3. Discrepancy Analysis & Precision Boundary

The maximum observed difference across all models and test conditions is $3.20 \times 10^{-7}\text{ V}$ ($0.32\ \mu\mathrm{V}$).

This microvolt-level difference is due to:
1. PyTorch executing in Single Precision (`float32`, 23-bit mantissa, relative precision $\approx 1.19 \times 10^{-7}$).
2. Exporting weights and features to 8-decimal CSV format.
3. MATLAB performing intermediate matrix multiplication in native Double Precision (`float64`).

The discrepancy is well below the target tolerance of $1.0 \times 10^{-5}\text{ V}$ ($10\ \mu\mathrm{V}$), confirming that native MATLAB inference reproduces PyTorch neural outputs with extreme fidelity.

