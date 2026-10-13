#!/usr/bin/env python3
"""Load and invoke every frozen LiteRT artifact on every frozen bank input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import run_inference_trial as trial


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def output_digest(outputs: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    digest.update(b"edge-energy-smoke-output-v1\0")
    for value in outputs:
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def write_report(path: Path, report: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite deployment report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=project_root / "measurement_controls.toml"
    )
    parser.add_argument(
        "--artifact-manifest",
        type=Path,
        default=project_root / "tables/tflite_manifest.json",
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=project_root / "input_banks/input_bank_manifest.json",
    )
    parser.add_argument("--model-directory", type=Path, default=project_root / "models")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "metadata/deployment_smoke_report.json",
    )
    args = parser.parse_args()

    config = trial.load_config(args.config)
    trial.validate_config(config)
    frozen_paths = {
        "artifact manifest": (
            args.artifact_manifest,
            project_root / str(config["artifacts"]["tflite_manifest"]),
        ),
        "input manifest": (
            args.input_manifest,
            project_root / str(config["artifacts"]["input_manifest"]),
        ),
        "model directory": (
            args.model_directory,
            project_root / str(config["artifacts"]["model_directory"]),
        ),
        "deployment report": (
            args.output,
            project_root / str(config["artifacts"]["deployment_report"]),
        ),
    }
    for label, (observed, expected) in frozen_paths.items():
        if observed.resolve() != expected.resolve():
            raise trial.TrialError(
                f"{label.title()} must be the frozen path {expected.resolve()}"
            )
    os.sched_setaffinity(0, set(config["runtime"]["inference_cpu_affinity"]))
    manifest = trial.load_json(args.artifact_manifest)
    if not isinstance(manifest, list) or not manifest:
        raise trial.TrialError("Artifact manifest must be a non-empty JSON list")

    report = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "status": "running",
        "config_sha256": trial.sha256_file(args.config),
        "artifact_manifest_sha256": trial.sha256_file(args.artifact_manifest),
        "input_manifest_sha256": trial.sha256_file(args.input_manifest),
        "runner_sha256": trial.sha256_file(Path(trial.__file__)),
        "smoke_script_sha256": trial.sha256_file(Path(__file__)),
        "runtime": config["runtime"],
        "required_artifact_count": len(manifest) * 2,
        "tested_artifact_count": 0,
        "passed_artifact_count": 0,
        "failed_artifact_count": 0,
        "artifacts": [],
    }

    for record in sorted(manifest, key=lambda value: value["model"]):
        model = record["model"]
        stored_inputs, bank = trial.load_and_verify_bank(args.input_manifest, model)
        for precision in ("fp32", "int8"):
            path = args.model_directory / f"{model}_{precision}.tflite"
            result = {
                "model": model,
                "precision": precision,
                "artifact_path": str(path.resolve()),
                "bank_file_sha256": bank["bank_file_sha256"],
                "input_sequence_sha256": bank["input_sequence_sha256"],
                "status": "failed",
            }
            try:
                identity = trial.verify_artifact(path, record, precision)
                interpreter, runtime_version = trial.load_interpreter(path, config)
                prepared, input_detail, runtime_io = trial.prepare_inputs(
                    stored_inputs, interpreter, record, precision
                )
                output_detail = runtime_io.pop("output_detail")
                outputs = [
                    trial.invoke_once(
                        interpreter, input_detail, output_detail, prepared[index]
                    )
                    for index in range(len(prepared))
                ]
                result.update(
                    {
                        "status": "passed",
                        "artifact_sha256": identity["sha256"],
                        "artifact_size_bytes": identity["size_bytes"],
                        "runtime_version": runtime_version,
                        "runtime_io": runtime_io,
                        "input_count": len(prepared),
                        "finite_output_count": len(outputs),
                        "output_sequence_sha256": output_digest(outputs),
                    }
                )
                report["passed_artifact_count"] += 1
            except Exception as exc:  # retain every deployment failure in one report
                result["error"] = f"{type(exc).__name__}: {exc}"
                report["failed_artifact_count"] += 1
            report["tested_artifact_count"] += 1
            report["artifacts"].append(result)
            print(
                f"{report['tested_artifact_count']:02d}/{report['required_artifact_count']} "
                f"{model} {precision}: {result['status']}",
                flush=True,
            )

    report["status"] = (
        "passed"
        if report["failed_artifact_count"] == 0
        and report["tested_artifact_count"] == report["required_artifact_count"]
        else "failed"
    )
    report["completed_utc"] = utc_now()
    write_report(args.output, report)
    print(f"deployment_report={args.output}")
    print(f"status={report['status']}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (trial.TrialError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
