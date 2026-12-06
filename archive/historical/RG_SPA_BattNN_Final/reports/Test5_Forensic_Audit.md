# Test-5 Forensic Audit & Physical Configuration Resolution

## 1. Confirmed Working Components
- **Canonical 175p `BattNN`:** `MLP_SOC` (13p) + `MLP_f` (105p) + `MLP_g` (57p) = **175 parameters** (`references/BattNN/BattNN.py`).
- **Standalone Parity (`rg_spa_v2/rg_spa_standalone_v2.py`):** Post-update `output(x)` matches `BattNN.py` bit-for-bit (`max_diff = 0.000e+00 V`).
- **Leakage-Free 9/6 Calibration Split (`rg_spa_v2/SPLIT_MANIFEST_V2.csv`):** `cal_train = 9` (`B1-B3 c1-3`), `cal_val = 6` (`B1-B3 c4-5`), `target_test = 75` (`B1-B5 c6-20`).
- **MATLAB Self-Verification (`matlab_simulink/track_a_battnn/verify_vs_pytorch.m`):** `max_diff = 5.253e-07 V, PASS=1`.

## 2. Physical Configuration & `q_b` Units Resolution
- `theta_s_star_175p.pt` and `theta_t_star_v2.pt` were trained with `x0 = [1.0, 0.0, 0.0]`, `V0 = 4.20 V`, `VEOD = 2.80 V`, `Rp = 10000.0`, `Rs = 0.0538926`, `Csp = 14.8223`, `Cs = 234.387`, `dt = 1.0 s`.
- Legacy MATLAB scripts previously used `x0 = [8000; 0; 0]` (Coulombs for a ~2.1 Ah cell); this was reconciled by standardizing `OfficialConfig` across Python and MATLAB.
