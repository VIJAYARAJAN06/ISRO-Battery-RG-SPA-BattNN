import os
import csv
import hashlib

def get_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# Load COMPLETE_FILE_INVENTORY
inv_path = 'cleanup_audit/COMPLETE_FILE_INVENTORY.csv'
rows = []
with open(inv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)

cat_a = [] # KEEP_REQUIRED
cat_b = [] # KEEP_RESEARCH_EVIDENCE
cat_c = [] # SAFE_TO_REMOVE
cat_d = [] # MANUAL_REVIEW_REQUIRED

for r in rows:
    p = r['relative_path']
    norm_p = p.replace('\\', '/')
    filename = r['filename']
    ext = r['extension']
    cat = r['file_category']
    size = int(r['size_bytes'])

    # Category C: SAFE_TO_REMOVE
    # 1. Bytecode caches (__pycache__, *.pyc)
    # 2. Pytest cache (.pytest_cache/)
    # 3. Scratch scripts created purely for cleanup inspection (cleanup_audit/*.py)
    # 4. Ephemeral DB files created during test runs (test_fi_stream.db, test_telemetry.db)
    if '__pycache__' in norm_p or ext == '.pyc' or norm_p.startswith('.pytest_cache/'):
        cat_c.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Regeneratable Python bytecode or pytest test cache'
        })
    elif norm_p in ['stage7_product/test_telemetry.db', 'stage9_reliability_safety/test_fi_stream.db']:
        cat_c.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Ephemeral temporary SQLite database created during automated test execution'
        })
    elif norm_p.startswith('cleanup_audit/') and ext == '.py':
        cat_c.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Temporary audit execution script used to build cleanup manifests'
        })
    elif norm_p.startswith('stage7_product/candidates/'):
        cat_c.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Intermediate adaptation candidate snapshots produced during Stage 7 runtime testing (best checkpoints are finalized in stage5_rg_spa and release)'
        })

    # Category D: MANUAL_REVIEW_REQUIRED
    # 1. Historical release archive rc1 (rc2 is current frozen candidate)
    # 2. Standalone root scripts (paper_reference.py, run_fresh_benchmark.py, run_verified_fresh.py)
    # 3. Stage 7 product telemetry_audit.db (review if contains user session data or test data)
    elif norm_p == 'Unified_2RC_RG_SPA_BattNN_v1.0.0-rc1.zip':
        cat_d.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Historical v1.0.0-rc1 release archive; superseded by frozen v1.0.0-rc2'
        })
    elif norm_p in ['paper_reference.py', 'run_fresh_benchmark.py', 'run_verified_fresh.py']:
        cat_d.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Standalone research benchmarking harness in project root; review whether to preserve in scripts/ or keep in root'
        })
    elif norm_p == 'stage7_product/telemetry_audit.db':
        cat_d.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Telemetry database file from Stage 7 audit; review whether to retain as sample audit data or remove'
        })

    # Category A: KEEP_REQUIRED (Operational software, tests, release staging, frozen RC2 archive)
    elif (
        norm_p.startswith('custom_bms_pinn/') or
        norm_p.startswith('tests/') or
        norm_p.startswith('release/') or
        norm_p in ['run_product.py', 'run_product.bat', 'requirements.txt', 'pyproject.toml', 'README.md', '.gitignore', '.gitmodules', 'Unified_2RC_RG_SPA_BattNN_v1.0.0-rc2.zip']
    ):
        cat_a.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Core functional Python package, automated test suites, product runtime, dependencies, or frozen RC2 distribution'
        })

    # Category B: KEEP_RESEARCH_EVIDENCE (Scientific traceability, stage documentation, datasets, MATLAB/Simulink)
    else:
        cat_b.append({
            'relative_path': p,
            'size_bytes': size,
            'sha256': r['sha256'],
            'reason': 'Essential technical evidence, stage reports, empirical datasets, research paper draft, or MATLAB/Simulink cross-validation files'
        })

def write_csv(path, data, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    print(f"Wrote {len(data)} entries to {path}")

write_csv('cleanup_audit/KEEP_REQUIRED.csv', cat_a, ['relative_path', 'size_bytes', 'sha256', 'reason'])
write_csv('cleanup_audit/KEEP_RESEARCH_EVIDENCE.csv', cat_b, ['relative_path', 'size_bytes', 'sha256', 'reason'])
write_csv('cleanup_audit/SAFE_TO_REMOVE.csv', cat_c, ['relative_path', 'size_bytes', 'sha256', 'reason'])
write_csv('cleanup_audit/MANUAL_REVIEW_REQUIRED.csv', cat_d, ['relative_path', 'size_bytes', 'sha256', 'reason'])

print("\n=== CLASSIFICATION SUMMARY ===")
print(f"Category A (KEEP REQUIRED)         : {len(cat_a)} files ({sum(x['size_bytes'] for x in cat_a)/(1024*1024):.2f} MB)")
print(f"Category B (KEEP RESEARCH EVIDENCE): {len(cat_b)} files ({sum(x['size_bytes'] for x in cat_b)/(1024*1024):.2f} MB)")
print(f"Category C (SAFE TO REMOVE)        : {len(cat_c)} files ({sum(x['size_bytes'] for x in cat_c)/(1024*1024):.2f} MB)")
print(f"Category D (MANUAL REVIEW REQUIRED): {len(cat_d)} files ({sum(x['size_bytes'] for x in cat_d)/(1024*1024):.2f} MB)")
print(f"TOTAL TRACKED                      : {len(cat_a) + len(cat_b) + len(cat_c) + len(cat_d)} files")

