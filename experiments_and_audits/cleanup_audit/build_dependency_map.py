import os
import re
import csv
from collections import defaultdict

# 1. Map of Python imports, file references, and links
reference_map = []

# Collect all files
files_to_scan = []
for root, dirs, files in os.walk('.'):
    if '.git' in root.split(os.sep):
        continue
    for f in files:
        files_to_scan.append(os.path.normpath(os.path.join(root, f)))

print(f"Total files to scan for dependencies: {len(files_to_scan)}")

all_basenames = {os.path.basename(p): p for p in files_to_scan}

ref_counts = defaultdict(int)
referenced_by = defaultdict(list)

for filepath in files_to_scan:
    ext = os.path.splitext(filepath)[1].lower()
    if ext in ['.py', '.m', '.md', '.tex', '.bib', '.bat', '.toml', '.txt', '.csv']:
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                for target_base, target_path in all_basenames.items():
                    if target_base in content and target_path != filepath:
                        ref_counts[target_path] += 1
                        if len(referenced_by[target_path]) < 5: # keep sample of references
                            referenced_by[target_path].append(filepath)
        except:
            pass

# Output DEPENDENCY_REFERENCE_MAP.csv
dep_map_file = 'cleanup_audit/DEPENDENCY_REFERENCE_MAP.csv'
with open(dep_map_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['target_file', 'reference_count', 'sample_referencing_files'])
    for p in sorted(files_to_scan):
        cnt = ref_counts[p]
        samples = '; '.join(referenced_by[p])
        writer.writerow([p, cnt, samples])

print(f"Generated dependency reference map: {dep_map_file}")

