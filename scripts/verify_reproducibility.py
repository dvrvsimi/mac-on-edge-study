#!/usr/bin/env python3
"""Verify the public repository manifest without modifying artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "reproducibility"


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    failures = []
    manifest_path = REPRO / "artifact-manifest.json"
    if not manifest_path.exists():
        print("FAIL: artifact-manifest.json is missing; run capture_reproducibility.py")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest.get("artifacts", []):
        path = ROOT / record["path"]
        if record.get("type") == "symlink":
            if not path.is_symlink():
                failures.append(f"missing symlink: {record['path']}")
                continue
            target = os.readlink(path)
            digest = hashlib.sha256(target.encode("utf-8")).hexdigest()
            if target != record.get("target") or digest != record["sha256"]:
                failures.append(f"symlink mismatch: {record['path']}")
        elif not path.is_file():
            failures.append(f"missing artifact: {record['path']}")
        elif path.stat().st_size != record["size_bytes"] or sha256(path) != record["sha256"]:
            failures.append(f"hash mismatch: {record['path']}")

    canonical = ROOT / manifest.get("canonical_pipeline", "")
    if not canonical.is_file():
        failures.append("canonical pipeline is missing")
    elif sha256(canonical) != manifest.get("canonical_pipeline_sha256"):
        failures.append("canonical pipeline hash mismatch")

    print("Reproducibility verification")
    print(f"  manifest records: {len(manifest.get('artifacts', []))}")
    print(f"  canonical file SHA-256: {manifest.get('canonical_pipeline_sha256')}")
    for item in failures:
        print(f"FAIL: {item}")
    if failures:
        return 1
    print("PASS: every recorded artifact exists and matches its SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
