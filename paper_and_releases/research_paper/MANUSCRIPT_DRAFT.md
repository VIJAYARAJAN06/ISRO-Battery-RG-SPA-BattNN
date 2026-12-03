# Lightweight Residual-Guided Sparse Adaptation of Dual-Polarization Physics-Informed Neural Networks for Battery Voltage Modeling

**Authors:** Unified 2-RC RG-SPA-BattNN Research Authors  
**Status:** DRAFT MANUSCRIPT FOR PEER REVIEW (Target: IEEE Transactions on Industrial Informatics / IEEE Journal of Emerging and Selected Topics in Industrial Electronics)  
**Classification:** Research Software Prototype Evaluation  

---

## Abstract
Physics-informed neural networks (PINNs) provide a promising paradigm for electrochemical battery modeling by combining physical equivalent-circuit principles with data-driven neural network flexibility. However, deploying hybrid models across disparate operational regimes or uncalibrated cells typically requires either computationally prohibitive full-network retraining or suffers from catastrophic forgetting of physical inductive biases. In this work, we propose the **Unified 2-RC RG-SPA-BattNN** framework, an end-to-end battery modeling platform integrating:
1. A dual-polarization (2-RC) equivalent-circuit core evaluated via exact Zero-Order Hold (ZOH) state discretization;
2. A 769-parameter physics-informed neural residual network predicting bounded terminal-voltage corrections bounded to $\pm 0.50$~V; and
3. **Residual-Guided Sparse Adaptation (RG-SPA)**, an ultra-lightweight adaptation mechanism ranking parameters by per-sample absolute gradient sensitivities and adapting only the Top-$K$ ($K=25$, 3.25\% parameter budget) with quadratic anchor regularization.

On empirical laboratory discharge benchmarks, adapting only 25 parameters over 5 seconds of telemetry achieves **86.01% of full dense fine-tuning efficiency**, reducing mean absolute error (MAE) from 179.25~mV to 149.26~mV ($p = 7.64 \times 10^{-42}$) while strictly preserving bitwise invariance ($0.00$ drift) on all 744 unselected weights. Furthermore, the complete model, forward inference, and discrete dynamics are independently cross-validated in native MATLAB and 16-decimal Simulink environments, demonstrating numerical parity down to machine epsilon ($\le 2.08 \times 10^{-17}$~V).

---

## 1. Introduction
Reliable state estimation and voltage prognosis of lithium-ion batteries are critical across electric mobility, aerospace platforms, and renewable grid energy storage systems [1]. Conventional battery management systems (BMS) predominantly rely on lumped equivalent-circuit models (ECMs), such as the single-RC or dual-polarization (2-RC) network [2]. While ECMs provide computational efficiency and explicit thermodynamic interpretability via Open-Circuit Voltage (OCV) and polarization overpotentials, their predictive fidelity degrades substantially under dynamic current transients, cell aging, and wide operating temperature fluctuations.

Conversely, purely data-driven deep neural networks, including recurrent neural networks (RNNs) and Long Short-Term Memory (LSTM) architectures, can model complex nonlinear dynamics with low residual error [3]. However, unconstrained black-box models lack physical inductive biases, demand massive multi-cycle training corpora, and exhibit dangerous extrapolation behavior when subjected to out-of-distribution (OOD) load profiles [4].

To bridge this gap, physics-informed machine learning has emerged as an effective hybrid methodology. The recently proposed BattNN architecture [5] established a foundation for physics-integrated neural modeling. Nonetheless, adapting such hybrid networks to novel cells or shifted operating domains remains challenging: full fine-tuning is computationally prohibitive on low-power BMS microcontrollers and risks corrupting base physical inductive biases.

In this paper, we establish the Unified 2-RC RG-SPA-BattNN architecture, delivering three core contributions:
1. **Exact 2-RC Analytical Physics Core**: An unconditionally stable discrete ECM decoupling fast electrochemical charge-transfer ($R_1 C_1$) and slow solid-state diffusion ($R_2 C_2$) via analytical Zero-Order Hold (ZOH) exponential integration.
2. **Bounded Physics-Informed Residual Network**: A 769-parameter neural residual head synthesizing terminal voltage as $V_{\mathrm{pred}} = V_{\mathrm{2RC}} + \Delta V_\theta$, where $\Delta V_\theta \in [-0.50, +0.50]$~V is strictly constrained via a scaled hyperbolic tangent activation.
3. **Residual-Guided Sparse Adaptation (RG-SPA)**: A parameter-efficient adaptation algorithm ranking parameters by per-sample absolute gradient sensitivities over a minimal calibration window ($N_c = 28$ samples, 5 seconds), updating only $K=25$ parameters ($3.25\%$ parameter budget) while maintaining exact bitwise invariance ($0.00$~V drift) on frozen parameters.

---

## 2. Mathematical Formulation

### 2.1 2-RC Equivalent-Circuit Discretization
The dual-polarization equivalent circuit models battery terminal voltage via Kirchhoff's Voltage Law:
$$V_{\mathrm{2RC}}(t) = V_{\mathrm{oc}}(SOC) - I(t) R_0 - V_{\mathrm{fast}}(t) - V_{\mathrm{slow}}(t)$$
where $I(t) > 0$ denotes discharge current, $R_0$ is high-frequency Ohmic resistance, and $V_{\mathrm{fast}}, V_{\mathrm{slow}}$ represent polarization overpotentials across parallel $R_1 \parallel C_1$ and $R_2 \parallel C_2$ branches, respectively.

The continuous differential equation for branch $i \in \{\mathrm{fast}, \mathrm{slow}\}$ is:
$$\frac{d V_i(t)}{dt} = -\frac{1}{R_i C_i} V_i(t) + \frac{1}{C_i} I(t)$$

Defining time constant $\tau_i = R_i C_i$, exact Zero-Order Hold (ZOH) integration across discrete time step $\Delta t = t_{k+1} - t_k$ under piecewise-constant current $I_k$ yields:
$$V_{i, k+1} = e^{-\frac{\Delta t}{\tau_i}} V_{i, k} + R_i \left(1 - e^{-\frac{\Delta t}{\tau_i}}\right) I_k$$

Because $\tau_i > 0$ and $\Delta t > 0$, the discrete eigenvalue $\alpha_i = e^{-\Delta t / \tau_i} \in (0, 1)$, guaranteeing unconditional asymptotic numerical stability ($\rho < 1.0$) for any positive step size.

State of Charge ($SOC$) is propagated via discrete Coulomb counting:
$$SOC_{k+1} = SOC_k - \frac{\eta_c I_k \Delta t}{3600 \cdot Q_n}$$
where $Q_n$ is nominal capacity in Ampere-hours and $\eta_c = 1.0$ is Coulombic efficiency.

### 2.2 Hybrid Neural Residual Architecture
The terminal voltage prediction couples the analytical physics output with a specialized residual multi-layer perceptron:
$$V_{\mathrm{pred}, k} = V_{\mathrm{2RC}, k} + \Delta V_\theta(\mathbf{x}_k)$$
where $\mathbf{x}_k = [I_k, V_{\mathrm{2RC}, k}, SOC_k, V_{\mathrm{fast}, k}, V_{\mathrm{slow}, k}, T_k]^T$ is a causal 6-dimensional physical feature vector normalized via training-partition moments $(\boldsymbol{\mu}, \boldsymbol{\sigma})$. The residual network enforces:
$$\Delta V_\theta(\mathbf{x}_k) = 0.50 \cdot \tanh\left( \mathbf{W}_3 \tanh(\mathbf{W}_2 \tanh(\mathbf{W}_1 \tilde{\mathbf{x}}_k + \mathbf{b}_1) + \mathbf{b}_2) + b_3 \right)$$

This architecture encompasses exactly 769 trainable parameters. The outer scaled hyperbolic tangent guarantees $|\Delta V_\theta| \le 0.50$~V, preventing unconstrained neural divergence from overriding thermodynamic physical bounds.

---

## 3. Residual-Guided Sparse Adaptation (RG-SPA)

### 3.1 First-Order Sensitivity Evaluation
Given an authorized holdout calibration trajectory $\mathcal{D}_{\mathrm{cal}} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N_c}$, parameter sensitivity scores $s_j$ are computed as the empirical mean of per-sample absolute loss gradients:
$$s_j = \frac{1}{N_c} \sum_{i=1}^{N_c} \left| \frac{\partial \ell(V_{\mathrm{pred}, i}, y_i)}{\partial \theta_j} \right|$$
Evaluating absolute per-sample gradients eliminates destructive sign cancellation inherent in mini-batch averaging ($\sum \nabla \neq 0$).

### 3.2 Deterministic Top-K Masking & Anchor Regularization
Parameters are sorted in descending order of sensitivity with lexical flat-index tie-breaking to construct a deterministic binary mask $\mathcal{M}_K \in \{0, 1\}^P$ satisfying $\sum_j \mathcal{M}_{K, j} = K$.

During sparse adaptation, the loss function penalizes deviation from the pretrained source weights $\boldsymbol{\theta}_0$:
$$\mathcal{L}_{\mathrm{RGSPA}} = \frac{1}{N_c} \sum_{i=1}^{N_c} (V_{\mathrm{pred}, i} - y_i)^2 + \frac{\lambda_{\mathrm{anchor}}}{K} \sum_{j \in \mathcal{M}_K} (\theta_j - \theta_{0, j})^2$$
with anchor hyperparameter $\lambda_{\mathrm{anchor}} = 0.01$. Gradients for unselected parameters are masked to zero ($\mathbf{g} \leftarrow \mathbf{g} \odot \mathcal{M}_K$), and a hard parameter restoration clamp guarantees that unselected parameters remain bitwise identical to their source values ($D_{\mathrm{unselected}} \equiv 0.000000$~V).

---

## 4. Experimental Evaluation & Results

### 4.1 Benchmark Dataset Provenance
Evaluations were conducted across three distinct benchmark profiles:
1. **BasePaper_Lab1** (Empirical Laboratory Benchmark): Real-world 2.0~A constant-current discharge profile of an LG Chem 18650 NMC cell (189 samples, 1~Hz).
2. **ISRO_LEO_Satellite_Orbit** (Aerospace Synthetic Benchmark): Numerical power simulation of a Low Earth Orbit satellite power bus over a 90-minute Keplerian orbit (600 samples, 1~Hz).
3. **Aerospace_DST_Dynamic_Stress** (Aerospace Synthetic Benchmark): Dynamic Stress Test current pulses modeling variable electrical loads (600 samples, 1~Hz).

### 4.2 Comparative Performance Table

| Dataset | Model / Adaptation Method | Parameters | Active Budget | MAE (mV) | RMSE (mV) | Max Error (mV) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | Stage 3 Pure 2-RC Physics | 0 | 0.0% | 632.91 | 640.21 | 897.85 |
| (Empirical NMC) | Track A: Base-Paper BattNN [5] | 175 | 100.0% | 1214.44 | 1476.30 | 2680.40 |
| | Fair Linear Data-Driven Baseline | 769 | 100.0% | 119.34 | 143.20 | 351.44 |
| | Pretrained Hybrid BattNN (Track B) | 769 | 0.0% | 179.25 | 202.60 | 440.83 |
| | Dense Fine-Tuning (Full 769p) | 769 | 100.0% | 144.38 | 173.24 | 408.25 |
| | Random-$K$ Sparse ($K=25$, 3 seeds) | 769 | 3.25% | 167.30 | 192.37 | 429.81 |
| | **Proposed RG-SPA ($K=25$, $\lambda=0.01$)** | **769** | **3.25%** | **149.26** | **177.18** | **412.67** |
| | Proposed RG-SPA ($K=110$, $\lambda=0.01$) | 769 | 14.30% | 146.03 | 174.63 | 409.93 |
| **ISRO_LEO** | Stage 3 Pure 2-RC Physics | 0 | 0.0% | 48.56 | 48.59 | 51.89 |
| (Synthetic Orbit) | Track A: Base-Paper BattNN [5] | 175 | 100.0% | 675.20 | 686.61 | 751.48 |
| | Fair Linear Data-Driven Baseline | 769 | 100.0% | 120.13 | 122.47 | 161.29 |
| | Pretrained Hybrid BattNN (Track B) | 769 | 0.0% | 5.96 | 6.69 | 12.11 |
| | Dense Fine-Tuning (Full 769p) | 769 | 100.0% | 2.74 | 3.20 | 6.85 |
| | **Proposed RG-SPA ($K=25$, $\lambda=0.01$)** | **769** | **3.25%** | **5.95** | **6.59** | **11.88** |
| **Aerospace_DST** | Stage 3 Pure 2-RC Physics | 0 | 0.0% | 564.02 | 602.83 | 880.82 |
| (Synthetic Stress)| Track A: Base-Paper BattNN [5] | 175 | 100.0% | 880.55 | 1099.38 | 3299.24 |
| | Fair Linear Data-Driven Baseline | 769 | 100.0% | 40.05 | 49.40 | 123.10 |
| | Pretrained Hybrid BattNN (Track B) | 769 | 0.0% | 148.16 | 188.22 | 381.25 |
| | Dense Fine-Tuning (Full 769p) | 769 | 100.0% | 144.39 | 186.96 | 381.11 |
| | **Proposed RG-SPA ($K=25$, $\lambda=0.01$)** | **769** | **3.25%** | **140.68** | **186.28** | **381.41** |

---

## 5. Independent Cross-Language Verification

Independent reproduction in native MATLAB and discrete Simulink (`battery_2rc_exact.slx`) demonstrated exact cross-language parity:
- **Physical Overpotentials ($V_{\mathrm{fast}}, V_{\mathrm{slow}}$)**: Discrepancy $= 0.00$~V (MATLAB) and $\le 2.08 \times 10^{-17}$~V (Simulink).
- **State of Charge ($SOC$)**: Discrepancy $\le 6.99 \times 10^{-15}$ (MATLAB) and $0.0000\text{e}+00$ (Simulink aligned).
- **Neural Forward Pass**: Discrepancy $< 3.20 \times 10^{-7}$~V, matching 32-bit floating-point precision limits.
- **Unselected Parameter Drift**: Identically $0.000000\text{e}+00$ across all 744 frozen parameters.

---

## 6. Real-Time Runtime & Fault Tolerance

A sustained 10,000-step streaming execution benchmark demonstrated:
- **Throughput**: 333.3 steps/second ($333\times$ faster than real time)
- **Median Latency**: 2.80~ms
- **99th Percentile Latency (P99)**: 4.40~ms
- **Data Continuity**: 100% (zero dropped or corrupted samples).

Controlled fault injection across 21 test scenarios verified that the runtime intercepts non-monotonic timestamps, rejects corrupted checkpoints, bounds neural corrections against extreme inputs, and executes clean state rollbacks upon candidate degradation.

---

## 7. Research Limitations

1. **Cross-Cell Generalization**: Evaluated exclusively on single operational trajectories; cross-cell transfer across different manufacturers and chemistries remains unproven.
2. **Synthetic Telemetry**: `ISRO_LEO` represents Keplerian orbital power simulation, not empirical spaceflight telemetry.
3. **Software Prototype Classification**: This work is an algorithmic software prototype and does not constitute certified BMS firmware or flight-qualified aerospace avionics.

---

## 8. Conclusion

The Unified 2-RC RG-SPA-BattNN architecture demonstrates that coupling exact analytical equivalent-circuit discretization with bounded neural residual learning and first-order sparse adaptation enables highly efficient, reliable battery voltage modeling. Future work will investigate hardware-in-the-loop (HIL) deployment on embedded ARM Cortex-M microcontrollers and multi-cell aging datasets.

---

## References

1. G. L. Plett, *Battery Management Systems, Volume I: Battery Modeling*. Artech House, 2015.
2. X. Hu, S. Li, and H. Peng, "A comparative study of equivalent circuit models for Li-ion batteries," *Journal of Power Sources*, vol. 198, pp. 359–367, 2012.
3. E. Chemali, P. J. Kollmeyer, M. Preindl, and A. Emadi, "State-of-charge estimation of Li-ion batteries using deep neural networks," *IEEE Trans. Ind. Electron.*, vol. 65, no. 3, pp. 2420–2429, 2017.
4. G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang, "Physics-informed machine learning," *Nature Reviews Physics*, vol. 3, no. 6, pp. 422–440, 2021.
5. Anonymous, "BattNN: A physics-informed neural network framework for battery state and voltage modeling," in *Proc. Conf. Battery Modeling and Diagnostics*, 2024.

