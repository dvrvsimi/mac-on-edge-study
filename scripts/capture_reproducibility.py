#!/usr/bin/env python3
"""Capture a portable manifest for the public study repository.

The script uses only the standard library. Paths stored in the manifest are
relative to the repository root. The recorded experimental environment is left
untouched unless ``--capture-environment`` is explicitly requested.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "reproducibility"
MANIFEST_PATH = REPRO / "artifact-manifest.json"


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def git_state() -> dict:
    try:
        top = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "note": "No Git repository contains mac-on-edge-study; file hashes are the current source identifiers.",
        }
    commit = subprocess.check_output(
        ["git", "-C", top, "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", top, "status", "--porcelain", "--", str(ROOT)],
            text=True,
        ).strip()
    )
    return {"available": True, "repository_root": top, "commit": commit, "dirty": dirty}


def environment_record() -> dict:
    package_names = [
        "tensorflow", "keras", "numpy", "pandas", "matplotlib", "scipy",
        "scikit-learn", "librosa", "soundfile", "pillow", "notebook", "jupyterlab",
        "ipykernel", "nbclient", "nbformat",
    ]
    packages = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "locale": os.environ.get("LANG"),
        "timezone": os.environ.get("TZ"),
        "packages": packages,
        "source_control": git_state(),
    }


def selected_paths() -> Iterable[tuple[str, Path]]:
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path == MANIFEST_PATH:
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if path.is_file() or path.is_symlink():
            yield rel.parts[0], path


def artifact_record(group: str, path: Path) -> dict:
    if path.is_symlink():
        target = os.readlink(path)
        encoded = target.encode("utf-8")
        return {
            "group": group,
            "path": relative(path),
            "type": "symlink",
            "target": target,
            "size_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
    stat = path.stat()
    return {
        "group": group,
        "path": relative(path),
        "type": "file",
        "size_bytes": stat.st_size,
        "sha256": sha256(path),
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--capture-environment",
        action="store_true",
        help="Replace environment.json with a snapshot of the current host.",
    )
    args = parser.parse_args()
    REPRO.mkdir(parents=True, exist_ok=True)

    if args.capture_environment:
        write_json(REPRO / "environment.json", environment_record())
    records = []
    for group, path in selected_paths():
        print(f"hashing {relative(path)}", flush=True)
        records.append(artifact_record(group, path))

    manifest = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_pipeline": "before_hardware_pipeline.ipynb",
        "canonical_pipeline_sha256": sha256(ROOT / "before_hardware_pipeline.ipynb"),
        "artifacts": records,
    }
    write_json(MANIFEST_PATH, manifest)
    if args.capture_environment:
        print(f"wrote {relative(REPRO / 'environment.json')}")
    print(f"wrote {relative(MANIFEST_PATH)} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
