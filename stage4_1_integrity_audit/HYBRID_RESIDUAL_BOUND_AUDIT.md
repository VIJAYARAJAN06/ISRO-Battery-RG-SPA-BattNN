# Hybrid Residual Saturation Bound Audit
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 4.1 — Scientific Integrity, Benchmark Fairness & Stage 5 Entry Audit  
**Document ID:** AUDIT-ENG-STAGE4-1-BOUND-V1  
**Status:** AUDITED, VERIFIED & FORMALIZED  

---

## 1. Architectural Implementation

The neural residual compensator $\Delta V_{\theta}(X)$ in `ProposedHybridBattNN` enforces a hard saturation boundary using a scaled hyperbolic tangent:
$$\Delta V_{\theta}(X) = S_{\text{max}} \cdot \tanh(z(X))$$
Where $z(X) \in \mathbb{R}$ is the unconstrained scalar output of the final linear layer, and $S_{\text{max}} = 0.50\text{ V}$.

---

## 2. Mathematical Properties & Verification

### 2.1 Bounded Output Property
Because $|\tanh(z)| < 1.0$ for all finite $z \in \mathbb{R}$:
$$\boxed{-S_{\text{max}} < \Delta V_{\theta}(X) < S_{\text{max}}}$$
Automated regression tests (`test_02_hybrid_residual_bound`) verified that over 500 extreme, out-of-distribution feature vectors ($X \sim \mathcal{N}(0, 100^2)$), the output remains strictly within $[-0.500000, +0.500000]\text{ V}$.

### 2.2 Gradient Behavior & Saturation Risk
The derivative of the scaled output with respect to $z$ is:
$$\frac{d \Delta V}{dz} = S_{\text{max}} \cdot \left(1 - \tanh^2(z)\right)$$
- When $|z| \approx 0$ (near zero correction): $\frac{d \Delta V}{dz} \approx S_{\text{max}} = 0.50$. Gradients flow with maximum sensitivity.
- When $|z| \gg 1$ (near boundary): $\frac{d \Delta V}{dz} \to 0$. Gradients vanish, naturally decelerating weight updates that attempt to push the neural correction beyond the configured physical window.
- Regression test `test_03_gradient_behavior_near_bound` verified that even when $z$ is driven large ($z = 10.0$), the backward pass executes with strictly finite, non-NaN gradients without numerical instability.

---

## 3. Engineering Rationale vs "Thermodynamic Safety"

> [!CAUTION]
> **Clarification of Scientific Claims:**  
> In early Stage 4 documentation, this saturation bound was loosely referred to as a "Thermodynamic Safety Guarantee."  
> This terminology is **scientifically imprecise**. A scaled $\tanh$ activation is an **architectural saturation constraint**, not physical proof of electrochemical consistency.

### Engineering Rationale for $S_{\text{max}} = \pm 0.50\text{ V}$:
1. **Lumped Parameter Discrepancy Scale:** For lithium-ion chemistries (NMC, LCO, LFP), the maximum voltage difference between a nominal low-order equivalent circuit and true experimental polarization (including phase transitions and hysteresis) rarely exceeds $300\text{ mV} - 450\text{ mV}$ under operational $C$-rates ($< 3C$).
2. **Parsimony Enforcement:** Setting $S_{\text{max}} = 0.50\text{ V}$ provides adequate headroom for the neural network to correct OCV curve shifts and diffusion overpotentials while mathematically preventing the network from hallucinating negative cell voltages or exceeding maximum cell limits.

