"""
Compute and serialize SHA-256 sums for all release candidate files.
"""

import os
import hashlib
import pandas as pd

def compute_sha256(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def generate_release_checksums():
    root = "release"
    records = []
    
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname == "SHA256SUMS.csv":
                continue
            fpath = os.path.join(dirpath, fname)
            rel_path = os.path.relpath(fpath, root).replace("\\", "/")
            sha = compute_sha256(fpath)
            size_bytes = os.path.getsize(fpath)
            records.append({
                "file_path": rel_path,
                "sha256_hash": sha,
                "size_bytes": size_bytes
            })
            
    df = pd.DataFrame(records).sort_values("file_path")
    out_csv = os.path.join(root, "manifests", "SHA256SUMS.csv")
    df.to_csv(out_csv, index=False)
    print(f"Generated SHA-256 checksums for {len(df)} files in {out_csv}")

if __name__ == "__main__":
    generate_release_checksums()

