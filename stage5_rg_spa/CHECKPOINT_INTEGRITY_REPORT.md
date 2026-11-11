# Checkpoint Integrity & Lineage Report
**Project:** Unified 2-RC RG-SPA-BattNN  
**Stage:** 5 — Residual-Guided Sparse Adaptation (RG-SPA) Algorithm Development  
**Document ID:** REPORT-ENG-STAGE5-CHECKPOINTS-V1  
**Status:** VALIDATED & CRYPTOGRAPHICALLY HASHED  

---

## 1. Lineage & Checkpoint Hygiene

To prevent data corruption, Stage 5 enforces a strict non-destructive checkpoint policy:
1. **Pretrained Checkpoint Preservation:** Stage 4 source checkpoints in `stage4_battnn_development/checkpoints/` are opened read-only and remain bitwise untouched.
2. **Dedicated Checkpoint Storage:** Adapted checkpoints are saved exclusively in `stage5_rg_spa/checkpoints/{dataset_name}/`.
3. **Cryptographic Provenance:** Every adapted checkpoint contains the SHA-256 hash and relative path of its exact parent source checkpoint.

---

## 2. Source Checkpoint Hash Registry

| Dataset Pretrained Model | Source Checkpoint Relative Path | Pretrained Checkpoint SHA-256 Hash |
| :--- | :--- | :--- |
| **`BasePaper_Lab1`** | `stage4_battnn_development/checkpoints/BasePaper_Lab1/best_model.pt` | `d9e03f191b7d87bc4ba51aa5aa67018c1fae48b81561f3630f946095ec47b596` |
| **`ISRO_LEO_Satellite_Orbit`** | `stage4_battnn_development/checkpoints/ISRO_LEO_Satellite_Orbit/best_model.pt` | `2e4e040c5fce068d30e377f3e823f5b722d0577889bc7e89e02c63ef2690ea81` |
| **`Aerospace_DST_Dynamic_Stress`** | `stage4_battnn_development/checkpoints/Aerospace_DST_Dynamic_Stress/best_model.pt` | `d12be4259b659c0ca1555546e01a8f6be44d9f78328148b11166ea370e796e62` |

---

## 3. Adapted Checkpoints Produced

The following adapted model checkpoints were generated and verified loadable via `AdaptationCheckpointManager.load_adapted_checkpoint`:
- `stage5_rg_spa/checkpoints/BasePaper_Lab1/rg_spa_k25.pt`
- `stage5_rg_spa/checkpoints/ISRO_LEO_Satellite_Orbit/rg_spa_k25.pt`
- `stage5_rg_spa/checkpoints/Aerospace_DST_Dynamic_Stress/rg_spa_k25.pt`

Each file bundles:
- `source_checkpoint_sha256`: Hash linking to parent model.
- `model_state_dict`: Adapted weights ($K$ updated, $P - K$ identical to parent).
- `mask_flat`: Exact binary selection mask.
- `selected_param_names`: List of ranked active parameters.
- `sensitivities_flat`: Full 769-element sensitivity vector.
- `config`: RG-SPA configuration dictionary.
- `history`: Epoch-by-epoch loss trajectories.

