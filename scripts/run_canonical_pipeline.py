#!/usr/bin/env python3
"""Execute the canonical notebook from a clean kernel and preserve the run record."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "before_hardware_pipeline.ipynb"
CORPUS_CONFIG = ROOT / "reproducibility" / "corpus_config.json"


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, base: Path) -> dict:
    return {
        "path": path.resolve().relative_to(base.resolve()).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def directory_tree_record(directory: Path, base: Path) -> dict | None:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        return None
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative_path = path.resolve().relative_to(base.resolve()).as_posix()
        size = path.stat().st_size
        file_hash = sha256(path)
        digest.update(relative_path.encode("utf-8") + b"\0")
        digest.update(str(size).encode("ascii") + b"\0")
        digest.update(file_hash.encode("ascii") + b"\n")
        total_bytes += size
    return {
        "path": directory.resolve().relative_to(base.resolve()).as_posix(),
        "file_count": len(files),
        "total_size_bytes": total_bytes,
        "tree_sha256": digest.hexdigest(),
        "tree_hash_policy": "SHA-256 over sorted relative-path, size, and per-file SHA-256 records",
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        default=None,
        help="Fresh output directory. Defaults to runs/<run-id>/artifacts.",
    )
    parser.add_argument(
        "--raw-root",
        default="data/raw",
        help="Read-only/cache location for source archives, relative to the hardware directory or absolute.",
    )
    parser.add_argument(
        "--allow-existing-artifacts",
        action="store_true",
        help="Permit reuse of an existing non-empty artifact root. This is not a clean canonical run.",
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Optional per-cell timeout in seconds. The default is unlimited because family training cells can be long.",
    )
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / run_id
    artifact_root = Path(args.artifact_root) if args.artifact_root else run_dir / "artifacts"
    if not artifact_root.is_absolute():
        artifact_root = (ROOT / artifact_root).resolve()
    if artifact_root.exists() and any(artifact_root.iterdir()) and not args.allow_existing_artifacts:
        raise RuntimeError(
            f"artifact root is not empty: {artifact_root}. Choose a fresh directory or pass "
            "--allow-existing-artifacts for a noncanonical continuation run."
        )
    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = (ROOT / raw_root).resolve()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_canonical_pipeline.py")],
        cwd=ROOT,
        check=True,
    )

    run_dir.mkdir(parents=True, exist_ok=False)
    artifact_root.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)

    # Register a run-local kernel that points to the interpreter invoking this runner.
    # This avoids dependence on ambiguous global names such as `python3`.
    kernel_name = "edge-energy-runner"
    kernel_root = run_dir / "jupyter"
    kernel_dir = kernel_root / "kernels" / kernel_name
    kernel_dir.mkdir(parents=True)
    write_json(
        kernel_dir / "kernel.json",
        {
            "argv": [sys.executable, "-Xfrozen_modules=off", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python (edge-energy-runner)",
            "language": "python",
        },
    )

    executed_path = run_dir / "executed_notebook.ipynb"
    metadata_path = run_dir / "run.json"
    artifact_manifest_path = run_dir / "artifact-manifest.json"
    input_manifest_path = run_dir / "input-manifest.json"

    notebook = nbformat.read(CANONICAL, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []

    previous_environment = {
        "EDGE_ENERGY_AUTOMATED_RUN": os.environ.get("EDGE_ENERGY_AUTOMATED_RUN"),
        "EDGE_ENERGY_OUT": os.environ.get("EDGE_ENERGY_OUT"),
        "EDGE_ENERGY_RAW_ROOT": os.environ.get("EDGE_ENERGY_RAW_ROOT"),
        "EDGE_ENERGY_PROJECT_ROOT": os.environ.get("EDGE_ENERGY_PROJECT_ROOT"),
        "EDGE_ENERGY_RUN_MODE": os.environ.get("EDGE_ENERGY_RUN_MODE"),
        "EDGE_ENERGY_ALLOW_DOWNLOADS": os.environ.get("EDGE_ENERGY_ALLOW_DOWNLOADS"),
        "JUPYTER_PATH": os.environ.get("JUPYTER_PATH"),
    }
    os.environ["EDGE_ENERGY_AUTOMATED_RUN"] = "1"
    os.environ["EDGE_ENERGY_OUT"] = str(artifact_root)
    os.environ["EDGE_ENERGY_RAW_ROOT"] = str(raw_root)
    os.environ["EDGE_ENERGY_PROJECT_ROOT"] = str(ROOT)
    os.environ["EDGE_ENERGY_RUN_MODE"] = "canonical"
    os.environ["EDGE_ENERGY_ALLOW_DOWNLOADS"] = "1"
    existing_jupyter_path = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = str(kernel_root) + (os.pathsep + existing_jupyter_path if existing_jupyter_path else "")
    started = datetime.now(timezone.utc)
    status = "running"
    error = None
    try:
        client = NotebookClient(
            notebook,
            timeout=args.timeout,
            kernel_name=kernel_name,
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()
        status = "complete"
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        nbformat.write(notebook, executed_path)
        finished = datetime.now(timezone.utc)
        git_commit = None
        try:
            git_commit = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
        metadata = {
            "run_id": run_id,
            "status": status,
            "error": error,
            "started_at_utc": started.isoformat(),
            "finished_at_utc": finished.isoformat(),
            "canonical_notebook": CANONICAL.name,
            "executed_notebook": executed_path.relative_to(ROOT).as_posix(),
            "artifact_root": str(artifact_root),
            "raw_root": str(raw_root),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "git_commit": git_commit,
            "canonical_notebook_sha256": sha256(CANONICAL),
            "corpus_config": CORPUS_CONFIG.relative_to(ROOT).as_posix(),
            "corpus_config_sha256": sha256(CORPUS_CONFIG),
            "clean_artifact_root": not args.allow_existing_artifacts,
            "artifact_manifest": artifact_manifest_path.relative_to(ROOT).as_posix(),
            "input_manifest": input_manifest_path.relative_to(ROOT).as_posix(),
        }
        artifact_files = sorted(path for path in artifact_root.rglob("*") if path.is_file())
        write_json(
            artifact_manifest_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "run_status": status,
                "artifact_root": str(artifact_root),
                "artifacts": [file_record(path, artifact_root) for path in artifact_files],
            },
        )
        source_candidates = [
            raw_root / "speech_commands_v0.02.tar.gz",
            raw_root / "coco2014" / "annotations_trainval2014.zip",
            raw_root / "toyadmos" / "dev_data_ToyCar.zip",
        ]
        source_candidates.extend((raw_root / "keras-cache" / "datasets").glob("*_archive"))
        source_candidates.extend((raw_root / "keras-cache" / "models").glob("*"))
        source_archives = sorted({path.resolve() for path in source_candidates if path.is_file()})
        write_json(
            input_manifest_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "raw_root": str(raw_root),
                "source_archives": [file_record(path, raw_root) for path in source_archives],
                "source_file_collections": [
                    record
                    for record in [
                        directory_tree_record(raw_root / "coco2014" / "selected_images", raw_root)
                    ]
                    if record is not None
                ],
                "corpus_config": file_record(CORPUS_CONFIG, ROOT),
                "canonical_notebook": file_record(CANONICAL, ROOT),
            },
        )
        distributions = sorted(
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name")
        )
        (run_dir / "requirements-lock.txt").write_text("\n".join(distributions) + "\n", encoding="utf-8")
        write_json(metadata_path, metadata)
        for name, previous_value in previous_environment.items():
            if previous_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous_value

    print(f"completed run {run_id}")
    print(f"executed notebook: {executed_path}")
    print(f"run metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
