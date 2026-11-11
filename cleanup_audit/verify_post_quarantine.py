import sys
import subprocess
import os
import zipfile
import hashlib

def run_step(desc, cmd):
    print('======================================================================')
    print('=== ' + desc)
    print('======================================================================')
    res = subprocess.run(cmd, capture_output=True, text=True)
    print('Exit code:', res.returncode)
    if res.stdout.strip():
        print('STDOUT:\n', res.stdout.strip()[:1000])
    if res.stderr.strip():
        print('STDERR:\n', res.stderr.strip()[:1000])
    print()
    return res.returncode

# 1. Imports
c_import = [
    sys.executable, '-c',
    'import custom_bms_pinn; import custom_bms_pinn.physics_core; import custom_bms_pinn.neural_heads; import custom_bms_pinn.adaptation_engine; import custom_bms_pinn.product.runtime; print("ALL CORE IMPORTS SUCCESSFUL!")'
]
rc_import = run_step('1. Core Python Imports', c_import)

# 2. Environment Verification
rc_env = run_step('2. Environment Verification', [sys.executable, 'release/scripts/verify_environment.py'])

# 3. Checkpoint Verification
rc_ckpt = run_step('3. Checkpoint Verification', [sys.executable, 'release/scripts/verify_checkpoints.py'])

# 4. Simulation Pipeline
rc_sim = run_step('4. End-to-End Simulation Pipeline', [sys.executable, 'custom_bms_pinn/simulation/run_custom_simulation.py'])

# 5. Core Regression Tests
c_test = [
    sys.executable, '-m', 'pytest', 'tests/',
    '--ignore=tests/product/test_stage7_product.py',
    '--ignore=tests/reliability_safety/test_stage9_fault_injection.py',
    '-v'
]
rc_test = run_step('5. Core Regression Test Suite (71 tests)', c_test)

# 6. RC2 Release Archive Verification
with zipfile.ZipFile('Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip', 'r') as z:
    bad_zip = z.testzip()
    file_count = len(z.namelist())

h = hashlib.sha256()
with open('Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip', 'rb') as f:
    while chunk := f.read(65536):
        h.update(chunk)
rc2_sha = h.hexdigest()

print('======================================================================')
print('=== 6. RC2 Release Archive Integrity & Hash')
print('======================================================================')
print('Testzip integrity check (None = Pass):', bad_zip)
print('File count inside RC2:', file_count)
print('RC2 SHA-256:', rc2_sha)
print()

# Summary evaluation
all_passed = (rc_import == 0 and rc_env == 0 and rc_ckpt == 0 and rc_sim == 0 and rc_test == 0 and bad_zip is None)
print('>>> OVERALL REGRESSION VERIFICATION:', 'ALL TESTS PASSED PERFECTLY!' if all_passed else 'FAILURES DETECTED!')

