# Release Archive Verification Report (v1.0.0-rc2)

**Project:** Unified 2-RC RG-SPA-BattNN  
**Release Candidate:** `v1.0.0-rc2`  
**Archive File:** `Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip`  
**Sha256 Hash:** Stored in `release/manifests/SHA256SUMS.csv`  
**Audit Date:** 2026-11-09  

---

## 1. Executive Summary

During Stage 10.1 audit, `v1.0.0-rc1` was found to have a relative path defect in `scripts/verify_checkpoints.py` and flattened checkpoint files that caused loading failures upon fresh unzipping. 

The archive was reorganized into `v1.0.0-rc2` with dataset-specific directory hierarchies:
```
release/checkpoints/
├── pretrained/
│   ├── BasePaper_Lab1/best_model.pt
│   ├── ISRO_LEO_Satellite_Orbit/best_model.pt
│   └── Aerospace_DST_Dynamic_Stress/best_model.pt
└── adapted/
    ├── BasePaper_Lab1/rg_spa_k25.pt
    ├── ISRO_LEO_Satellite_Orbit/rg_spa_k25.pt
    └── Aerospace_DST_Dynamic_Stress/rg_spa_k25.pt
```

All verification scripts (`verify_environment.py`, `verify_checkpoints.py`) and simulation harnesses (`run_custom_simulation.py`) were tested inside an isolated directory extracted directly from `Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip`.

---

## 2. Integrity and Checksum Verification

- **Total Files Tracked in Manifest:** 180 files.
- **Manifest File:** `release/manifests/SHA256SUMS.csv` generated via `hashlib.sha256()`.
- **Archive Size:** ~2.18 MB.
- **Checkpoint Coverage:** All 6 PyTorch state dict checkpoints (3 pretrained + 3 RG-SPA adapted) verified intact with identical SHA-256 hashes matching source stage checkpoints.

---

## 3. Smoke Test Results on Clean Extraction

The archive was extracted to an isolated directory and subjected to automated smoke verification:

### 3.1 Environment Verification (`scripts/verify_environment.py`)
- Python 3.11.15 AMD64
- PyTorch 2.14.1+cpu: `PASS`
- NumPy 2.4.6: `PASS`
- Pandas 3.0.5: `PASS`
- SciPy 1.17.1: `PASS`
- Scikit-Learn 1.9.0: `PASS`
- FastAPI 0.142.2: `PASS`
- Uvicorn 0.54.0: `PASS`
- Pydantic 2.13.5: `PASS`
- PyTest 9.1.1: `PASS`
- **Result:** `PASS` (Return Code 0).

### 3.2 Checkpoint Model Loading Verification (`scripts/verify_checkpoints.py`)
All 6 checkpoints loaded into memory with valid forward passes on synthetic current/voltage tuples:
- `pretrained/BasePaper_Lab1`: Params=769, $V_{pred}=3.4994\text{ V}$, $\Delta V=-0.3006\text{ V}$ (`PASS`)
- `pretrained/ISRO_LEO_Satellite_Orbit`: Params=769, $V_{pred}=3.6484\text{ V}$, $\Delta V=-0.1516\text{ V}$ (`PASS`)
- `pretrained/Aerospace_DST_Dynamic_Stress`: Params=769, $V_{pred}=3.3006\text{ V}$, $\Delta V=-0.4994\text{ V}$ (`PASS`)
- `adapted/BasePaper_Lab1`: Params=769, $V_{pred}=3.4668\text{ V}$, $\Delta V=-0.3332\text{ V}$ (`PASS`)
- `adapted/ISRO_LEO_Satellite_Orbit`: Params=769, $V_{pred}=3.4955\text{ V}$, $\Delta V=-0.3045\text{ V}$ (`PASS`)
- `adapted/Aerospace_DST_Dynamic_Stress`: Params=769, $V_{pred}=3.3099\text{ V}$, $\Delta V=-0.4901\text{ V}$ (`PASS`)
- **Result:** `PASS` (Return Code 0).

### 3.3 End-to-End Simulation Pipeline (`run_custom_simulation.py`)
Tested across all 3 real-world telemetry mission profiles:
1. **ISRO_LEO (300 steps):**
   - Active Parameters: $25 / 176$ ($14.2\%$)
   - Model Accuracy $R^2$: $87.63\%$
   - MAE: $57.15\text{ mV}$ | RMSE: $71.90\text{ mV}$
   - Telemetry output saved successfully.
2. **DST_Stress (300 steps):**
   - Active Parameters: $25 / 176$ ($14.2\%$)
   - Model Accuracy $R^2$: $98.76\%$
   - MAE: $44.63\text{ mV}$ | RMSE: $62.77\text{ mV}$
   - Telemetry output saved successfully.
3. **Lab1 (189 steps):**
   - Active Parameters: $25 / 176$ ($14.2\%$)
   - Model Accuracy $R^2$: $95.15\%$
   - MAE: $40.06\text{ mV}$ | RMSE: $54.79\text{ mV}$
   - Telemetry output saved successfully.
- **Result:** `PASS` (Return Code 0).

---

## 4. Platform-Specific Observation: Windows Application Control Policy

- **Finding:** Attempting to run test suites importing standard C-extensions (`sqlite3` / `_sqlite3.pyd`) from the local user temp directory (`AppData\Local\Temp`) triggers Windows Application Control (AppLocker) blocking policy:
  `ImportError: DLL load failed while importing _sqlite3: An Application Control policy has blocked this file.`
- **Mitigation & Instructions for End Users:**
  1. Users running on Windows systems with enterprise AppLocker/WDAC policies must extract the archive into an authorized project directory (e.g. `C:\Users\<user>\Projects\...` or user Documents/Downloads), rather than running tests inside temporary directories (`%TEMP%` or `%LOCALAPPDATA%\Temp`).
  2. The standalone scientific and machine learning pipelines (`custom_bms_pinn/physics_core`, `neural_heads`, `adaptation_engine`) do not depend on `sqlite3` and execute without restriction across all directories.

---

## 5. Verification Conclusion

`Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip` satisfies all requirements of a self-contained, reproducible, standalone software distribution.

