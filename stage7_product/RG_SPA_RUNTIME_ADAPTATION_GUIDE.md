# RG-SPA RUNTIME ADAPTATION & PROMOTION GUIDE
**Product:** RG-SPA BattNN Real-Time Battery Modeling Platform  
**Document ID:** `RG_SPA_RUNTIME_ADAPTATION_GUIDE.md`  
**Stage:** 7 of 10  

---

## 1. Controlled Adaptation Lifecycle

To protect operational safety, the platform forbids autonomous or unconstrained model adaptation. The adaptation lifecycle follows a strict 5-stage promotion pipeline:

```
[Inference Only] ---> [Calibration Collection] ---> [Candidate Adaptation] ---> [Candidate Validation] ---> [Promotion or Rollback]
```

### Stage 1: Inference Only (Default)
- Model predictions active. Checkpoint immutable.

### Stage 2: Calibration Collection
- Operator specifies `k_selected` (default 25) and `max_calibration_samples` (default 90).
- Incoming streaming packets with measured voltage are buffered in memory with timestamps and sample IDs.

### Stage 3: Candidate Adaptation
- The runtime creates an isolated deep copy (`self.candidate_model = copy.deepcopy(self.active_model)`).
- The active model continues serving real-time predictions without interruption.
- RG-SPA sensitivity autograd and sparse optimization run exclusively on the candidate copy.
- The adapted candidate is serialized to disk (`stage7_product/candidates/candidate_<timestamp>.pt`).

### Stage 4: Candidate Validation
- The candidate model is evaluated on an authorized validation partition.
- Validation MAE must not exceed the configurable safety threshold `max_permitted_mae_mv` (default $200.0\text{ mV}$).

### Stage 5: Atomic Promotion or Rollback
- **Promotion**: If validation passes and `confirm_promotion = True`, the runtime atomically swaps `self.active_model = self.candidate_model` and updates the active checkpoint hash.
- **Rollback**: At any time, the operator can invoke `POST /adaptation/rollback` to restore the original baseline checkpoint.

