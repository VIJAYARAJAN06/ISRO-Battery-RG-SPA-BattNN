import os
import shutil
import csv
import hashlib

quarantine_dir = os.path.abspath('.cleanup_quarantine')
os.makedirs(quarantine_dir, exist_ok=True)

# Read SAFE_TO_REMOVE.csv
safe_csv = 'cleanup_audit/SAFE_TO_REMOVE.csv'
quarantine_log = []

with open(safe_csv, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rel_p = row['relative_path']
        src_path = os.path.abspath(rel_p)
        dst_path = os.path.join(quarantine_dir, rel_p)
        
        if os.path.exists(src_path):
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            # Compute SHA-256 before moving
            h = hashlib.sha256()
            with open(src_path, 'rb') as sf:
                while chunk := sf.read(65536):
                    h.update(chunk)
            sha = h.hexdigest()
            sz = os.path.getsize(src_path)
            
            # Move file to quarantine
            shutil.move(src_path, dst_path)
            quarantine_log.append({
                'relative_path': rel_p,
                'quarantine_path': os.path.relpath(dst_path, '.'),
                'size_bytes': sz,
                'sha256': sha,
                'status': 'QUARANTINED'
            })

log_file = 'cleanup_audit/CLEANUP_EXECUTION_LOG.csv'
with open(log_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['relative_path', 'quarantine_path', 'size_bytes', 'sha256', 'status'])
    writer.writeheader()
    writer.writerows(quarantine_log)

print(f"Successfully moved {len(quarantine_log)} files to {quarantine_dir}")
print(f"Quarantine log saved to {log_file}")

