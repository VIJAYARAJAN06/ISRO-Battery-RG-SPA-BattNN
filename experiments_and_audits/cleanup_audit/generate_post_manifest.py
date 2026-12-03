import os
import hashlib
import csv

post_manifest = 'cleanup_audit/POST_CLEANUP_SHA256SUMS.csv'
manifest_rows = []

for dirpath, dirnames, filenames in os.walk('.'):
    # Skip .git and .cleanup_quarantine
    parts = dirpath.split(os.sep)
    if '.git' in parts or '.cleanup_quarantine' in parts:
        continue
    for f in filenames:
        rel_p = os.path.normpath(os.path.join(dirpath, f))
        sz = os.path.getsize(rel_p)
        h = hashlib.sha256()
        with open(rel_p, 'rb') as fp:
            while chunk := fp.read(65536):
                h.update(chunk)
        manifest_rows.append({
            'filepath': rel_p,
            'size_bytes': sz,
            'sha256': h.hexdigest()
        })

with open(post_manifest, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['filepath', 'size_bytes', 'sha256'])
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"Generated post-cleanup manifest with {len(manifest_rows)} records: {post_manifest}")

