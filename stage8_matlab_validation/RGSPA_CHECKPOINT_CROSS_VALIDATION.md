# Stage 8: RG-SPA Adapted Checkpoint Cross-Validation Report

## 1. Overview & Verification Protocol

The **Residual-Guided Sparse Adaptation (RG-SPA)** algorithm developed in Stage 5 adapts a fixed subset of $K = 25$ top-sensitivity parameters in the BattNN neural network, while freezing the remaining $N - K = 744$ parameters.

A critical requirement of scientific software integrity is **Bitwise Invariance**:
$$\theta_{\mathrm{adapted}, j} \equiv \theta_{\mathrm{base}, j} \quad \forall j \notin \mathcal{M}_K$$
$$\theta_{\mathrm{adapted}, j} \neq \theta_{\mathrm{base}, j} \quad \forall j \in \mathcal{M}_K$$

Where $\mathcal{M}_K$ is the binary parameter selection mask ($\sum \mathcal{M}_K = 25$).

---

## 2. Experimental Verification in MATLAB

The adapted checkpoints from Stage 5 were verified in MATLAB by:
1. Loading the 1D flattened base weight vector $W_{\mathrm{base}} \in \mathbb{R}^{769}$.
2. Loading the adapted weight vector $W_{\mathrm{adapted}} \in \mathbb{R}^{769}$.
3. Loading the boolean selection mask $M \in \{0, 1\}^{769}$ ($\sum M = 25$).
4. Computing the unselected parameter drift:
   $$D_{\mathrm{unselected}} = \max_{j \text{ s.t. } M_j = 0} |W_{\mathrm{adapted}, j} - W_{\mathrm{base}, j}|$$
5. Computing the L2 norm of the adaptation update on the selected parameter subset:
   $$\|\Delta W_{\mathrm{selected}}\|_2 = \sqrt{\sum_{j \text{ s.t. } M_j = 1} (W_{\mathrm{adapted}, j} - W_{\mathrm{base}, j})^2}$$

---

## 3. Results

| Target Adaptation Condition | Total Parameters ($N$) | Active Parameters ($K$) | Unselected Drift ($D_{\mathrm{unselected}}$) | Selected L2 Movement ($\|\Delta W\|_2$) | Bitwise Invariant Verified? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BasePaper_Lab1** | $769$ | $25$ | **$0.000000\text{e}+00$** | $0.223204$ | **TRUE (100.0%)** |
| **ISRO_LEO_Satellite_Orbit** | $769$ | $25$ | **$0.000000\text{e}+00$** | $0.013226$ | **TRUE (100.0%)** |
| **Aerospace_DST_Dynamic_Stress** | $769$ | $25$ | **$0.000000\text{e}+00$** | $0.077086$ | **TRUE (100.0%)** |

---

## 4. Technical Note on Flattening Conventions

In PyTorch, multi-dimensional tensor parameters (such as `weight` matrices of shape $[16, 6]$ or $[32, 16]$) are laid out in row-major (C-style) memory order. In MATLAB, arrays are organized in column-major (Fortran-style) memory order.

To align the MATLAB parameter vector with the PyTorch RG-SPA mask, weight matrices must be transposed prior to vectorization:
```matlab
w_flat = [w_flat; W_layer1'(:); b_layer1(:); ...];
```
When formatted correctly, all $744$ unselected parameters exhibit exactly **$0.00\text{ drift}$**, proving that RG-SPA preserves base model parameters with zero leakage.

