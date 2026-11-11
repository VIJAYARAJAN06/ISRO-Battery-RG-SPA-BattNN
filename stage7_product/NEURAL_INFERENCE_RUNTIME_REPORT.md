# NEURAL INFERENCE RUNTIME VERIFICATION REPORT
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `NEURAL_INFERENCE_RUNTIME_REPORT.md`  
**Stage:** 7 of 10  

---

## 1. Feature Order & Pretrained Checkpoint Loading

The runtime reconstructs and feeds the exact 6 causal physical features defined in Stage 4:

| Feature Index | Symbol | Physical Meaning | Unit |
| :---: | :---: | :--- | :---: |
| 0 | $\text{SOC}_{\text{bounded}}$ | Bounded State of Charge in $[0.0, 1.0]$ | Dimensionless |
| 1 | $I_k$ | Current ($>0$ discharge, $<0$ charge) | Amperes (A) |
| 2 | $V_{\text{fast}, k}$ | Fast RC polarization voltage | Volts (V) |
| 3 | $V_{\text{slow}, k}$ | Slow RC polarization voltage | Volts (V) |
| 4 | $\text{OCV}_k$ | Open-circuit voltage at current SOC | Volts (V) |
| 5 | $V_{\text{ohmic}, k}$ | Ohmic IR drop ($I_k \cdot R_0$) | Volts (V) |

### Frozen Scaler Verification:
The saved `scaler` dictionary is loaded directly from the checkpoint payload. The transform strictly applies:
$$x_{\text{norm}, j} = \frac{x_j - \mu_j}{\sigma_j}$$
using the immutable training partition statistics.

---

## 2. Residual Bounding Invariant

The residual head is formulated as:
$$\Delta V_\theta = 0.50 \cdot \tanh(\mathbf{W}_{\text{out}} \mathbf{h}_2 + b_{\text{out}})$$
- Physical safety check: Regardless of input feature perturbations, $|\Delta V_\theta| \le 0.500\text{ V}$.
- Saturation flag: If $|\Delta V_\theta| \ge 0.495\text{ V}$, the runtime automatically appends `RESIDUAL_HEAD_SATURATION` to the sample diagnostics.
- Terminal output:
  $$V_{\text{predicted}} = V_{\text{2RC}} + \Delta V_\theta$$
  Target measurement $V_{\text{meas}}$ is strictly withheld from features, preventing data leakage.

