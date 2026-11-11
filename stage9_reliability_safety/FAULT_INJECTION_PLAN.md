# Stage 9: Controlled Fault Injection Plan

## 1. Safety & Isolation Protocol

All fault injection experiments must adhere strictly to software isolation principles:
1. **Zero Production Mutation**: Fault injection operates exclusively on synthetic fixtures, temporary mock objects, and isolated temporary files.
2. **Immutability of Pretrained Checkpoints**: Pretrained reference checkpoints (`ProposedHybridBattNN_BasePaper_Lab1.pt`, etc.) and canonical benchmark CSV files must never be modified or overwritten.
3. **Automated Assertion Verification**: Each test must assert that the expected exception is raised, the expected diagnostic flag is emitted, or state integrity is preserved without silent corruption.

---

## 2. Injected Fault Matrix (45 Test Scenarios)

### Group 1: Telemetry & Ingestion Faults (Faults 1–12)
1. **FI-TEL-01**: Current is NaN (`np.nan`).
2. **FI-TEL-02**: Terminal voltage is Infinite (`np.inf`).
3. **FI-TEL-03**: Negative time step ($\Delta t = -1.0\text{ s}$).
4. **FI-TEL-04**: Zero time step ($\Delta t = 0.0\text{ s}$).
5. **FI-TEL-05**: Duplicate timestamp ($t_k = t_{k-1}$).
6. **FI-TEL-06**: Out-of-order timestamp sequence ($t_k < t_{k-1}$).
7. **FI-TEL-07**: Large sampling gap ($\Delta t = 3600.0\text{ s}$).
8. **FI-TEL-08**: Missing required column (`current_A`).
9. **FI-TEL-09**: Persistent current sensor bias ($+0.5\text{ A}$ offset).
10. **FI-TEL-10**: Persistent voltage sensor bias ($-50\text{ mV}$ offset).
11. **FI-TEL-11**: Incorrect voltage unit scale ($1000\times$ scale, $4000\text{ V}$).
12. **FI-TEL-12**: Inverted current sign convention ($I < 0$ during discharge).

### Group 2: Physics Core Faults (Faults 13–20)
13. **FI-PHY-13**: Negative Ohmic resistance ($R_0 = -0.035\ \Omega$).
14. **FI-PHY-14**: Zero capacitance ($C_1 = 0.0\text{ F}$).
15. **FI-PHY-15**: Negative nominal capacity ($Q_n = -2.0\text{ Ah}$).
16. **FI-PHY-16**: Initial State of Charge out of range ($SOC_0 = 1.5$).
17. **FI-PHY-17**: Non-monotonic Open-Circuit Voltage table ($OCV(0.8) < OCV(0.7)$).
18. **FI-PHY-18**: Extreme discharge driving $SOC < -0.20$.
19. **FI-PHY-19**: Extreme charge driving $SOC > 1.20$.
20. **FI-PHY-20**: Non-finite terminal voltage output.

### Group 3: Neural Model & Inference Faults (Faults 21–28)
21. **FI-NN-21**: Checkpoint file missing / path non-existent.
22. **FI-NN-22**: Corrupted checkpoint file (random byte mutation).
23. **FI-NN-23**: Incompatible model layer dimensions ($16 \to 64$ hidden units).
24. **FI-NN-24**: Incorrect scaler dimension ($5$ features instead of $6$).
25. **FI-NN-25**: Reversed feature column ordering.
26. **FI-NN-26**: Neural network forward pass returns NaN.
27. **FI-NN-27**: Raw residual exceeds $\pm 0.50\text{ V}$ bound (verifies tanh saturation).
28. **FI-NN-28**: Checkpoint parameter count mismatch (750 vs 769).

### Group 4: RG-SPA Adaptation Faults (Faults 29–38)
29. **FI-SPA-29**: Non-finite loss/gradient during sensitivity evaluation.
30. **FI-SPA-30**: Invalid selection count $K = 0$ or $K > 769$.
31. **FI-SPA-31**: Empty calibration dataset provided to adaptation runner.
32. **FI-SPA-32**: Missing or incompatible anchor checkpoint.
33. **FI-SPA-33**: Corrupted binary selection mask (all zeros or all ones).
34. **FI-SPA-34**: Attempted optimizer modification of unselected parameters.
35. **FI-SPA-35**: Failed checkpoint save due to read-only target folder.
36. **FI-SPA-36**: Candidate model exhibits higher error than base model.
37. **FI-SPA-37**: Promotion request for unvalidated candidate model.
38. **FI-SPA-38**: Rollback request after failed candidate promotion.

### Group 5: Product Runtime & Storage Faults (Faults 39–45)
39. **FI-RUN-39**: SQLite database path non-writable / storage failure.
40. **FI-RUN-40**: REST API request with malformed / invalid JSON payload.
41. **FI-RUN-41**: Telemetry burst exceeding configured buffer size ($> 10,000$ samples).
42. **FI-RUN-42**: Interrupted file replay stream.
43. **FI-RUN-43**: Unhandled exception raised during streaming step.
44. **FI-RUN-44**: Model swap interrupted midway during inference.
45. **FI-RUN-45**: Sudden process restart / recovery from saved state.

