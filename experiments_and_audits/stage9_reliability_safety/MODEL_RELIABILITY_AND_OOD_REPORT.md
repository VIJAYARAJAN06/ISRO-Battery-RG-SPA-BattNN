# Stage 9: Model Reliability & Out-of-Distribution (OOD) Detection Report

## 1. Scope & Objective

Data-driven neural networks are susceptible to silent extrapolation errors when presented with inputs outside their training domain.

This report specifies the multi-tier Out-of-Distribution (OOD) monitoring framework integrated into the runtime architecture to detect abnormal telemetry and classify model reliability without claiming false predictive certainty.

---

## 2. Multi-Tier OOD Detection Hierarchy

The monitoring layer assigns one of five discrete operational states to each telemetry step:
1. **NORMAL**: Telemetry and state vectors lie well within the training convex hull.
2. **WARNING**: Sensor values or features approach boundary envelopes ($\pm 3.0\sigma$ in normalized space).
3. **OUT_OF_DISTRIBUTION (OOD)**: Operating conditions deviate significantly from the calibration domain.
4. **INVALID_INPUT**: Physical sensor violations trapped prior to inference (NaN, negative dt, inverted scale).
5. **MODEL_UNRELIABLE**: Persistent residual error exceeding tracking thresholds for $> 10$ consecutive steps.

### Quantitative Trigger Metrics:
- **Feature Normalization Z-Score**:
  $$z_{\max} = \max_{j} \left| \frac{x_j - \mu_j}{\sigma_j} \right|$$
  - If $z_{\max} > 4.5$, flag `OUT_OF_DISTRIBUTION`.
  - If $3.0 < z_{\max} \le 4.5$, flag `WARNING`.
- **Residual Saturation Index**:
  If $|\Delta V_\theta| \ge 0.48\text{ V}$ ($96\%$ of the $\pm 0.50\text{ V}$ bound), the neural head is saturating against its tanh limit, indicating that the 2-RC physics baseline is severely mismatched. Flag `MODEL_UNRELIABLE`.
- **Persistent Tracking Error**:
  $$\mathrm{Rolling\ MAE}_{10} = \frac{1}{10} \sum_{k=0}^9 |V_{\mathrm{pred}, k} - V_{\mathrm{meas}, k}| > 100.0\text{ mV}$$
  Triggers `MODEL_UNRELIABLE` alert and prompts operator adaptation review.

---

## 3. Safe Failure & Uncertainty Communication

The runtime system:
- **Never fabricates synthetic confidence probabilities**: Uncalibrated softmax or heuristic confidence scores are explicitly prohibited.
- **Maintains Physics Fallback**: If `MODEL_UNRELIABLE` or `OUT_OF_DISTRIBUTION` is triggered, the dashboard informs the operator and offers seamless fallback to the pure physics baseline ($V_{\mathrm{pred}} = V_{\mathrm{2RC}}$) with $\Delta V_\theta = 0.0$.

