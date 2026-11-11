# Stage 9: Numerical Stability & Long-Duration State Analysis Report

## 1. Scope & Mathematical Contracts

Numerical stability of the discrete 2-RC equivalent-circuit model is governed by the state transition eigenvalues under Zero-Order Hold (ZOH):
$$\alpha_i = \exp\left(-\frac{\Delta t}{\tau_i}\right), \quad \tau_i = R_i C_i > 0$$

Since $\tau_i > 0$ and $\Delta t > 0$, the eigenvalues strictly satisfy:
$$0 < \alpha_i < 1.0 \quad \forall \Delta t \in (0, \infty)$$
This guarantees that the discrete system matrix $A_d = \mathrm{diag}(\alpha_1, \alpha_2)$ has a spectral radius $\rho(A_d) < 1.0$, ensuring **unconditional asymptotic stability** without numerical oscillations, regardless of step size $\Delta t$.

---

## 2. Experimental Stability Evaluations

The stability was evaluated under three extreme regimes (`NUMERICAL_STABILITY_RESULTS.csv`):

### 2.1 10,000-Step Zero-Current Polarization Decay
- **Setup**: Initial fast polarization $V_{\mathrm{fast}, 0} = 50\text{ mV}$, slow polarization $V_{\mathrm{slow}, 0} = 100\text{ mV}$. Current held at $0.0\text{ A}$ for 10,000 consecutive 1-second steps.
- **Results**:
  - $V_{\mathrm{fast}}$ decayed from $50\text{ mV}$ to identically **$0.0000\text{ V}$** within $\approx 150\text{ s}$ ($\approx 7 \tau_1$).
  - $V_{\mathrm{slow}}$ decayed from $100\text{ mV}$ to identically **$0.0000\text{ V}$** within $\approx 2500\text{ s}$ ($\approx 7 \tau_2$).
  - Terminal voltage returned smoothly to equilibrium OCV ($4.2000\text{ V}$) without limit cycles or underdamping.

### 2.2 Micro-Step Integration ($\Delta t = 1.0 \times 10^{-4}\text{ s}$)
- **Setup**: High-frequency stepping under $2.0\text{ A}$ pulse.
- **Results**: State updates evaluated stably: $V_{\mathrm{fast}} = 1.6666 \times 10^{-6}\text{ V}$, $V_{\mathrm{slow}} = 1.3333 \times 10^{-7}\text{ V}$.
- **Verdict**: Taylor expansion limit of $1 - e^{-\Delta t/\tau} \approx \frac{\Delta t}{\tau}$ behaves smoothly without floating-point cancellation.

### 2.3 Macro-Step Integration ($\Delta t = 1000.0\text{ s}$)
- **Setup**: Long sampling hiatus.
- **Results**: States saturate smoothly to asymptotic DC steady-state $I R_i$ ($0.030\text{ V}$ and $0.050\text{ V}$) without overshoot or divergence.

