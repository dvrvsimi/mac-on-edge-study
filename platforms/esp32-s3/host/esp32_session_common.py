#!/usr/bin/env python3
"""Shared schedule and integrity helpers for ESP32 measurement sessions."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path


SCHEDULE_FIELDS = [
    "phase",
    "repeat_index",
    "order_within_repeat",
    "execution_order",
    "model",
    "task",
    "precision",
    "model_sha256",
    "trial_id",
    "randomization_seed",
]
TRIAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class SessionCommonError(RuntimeError):
    """Invalid frozen schedule, manifest, or retained evidence."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionCommonError(f"Cannot read JSON {path}: {exc}") from exc


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def manifest_records(path: Path) -> dict[str, dict]:
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise SessionCommonError("Flash-bundle manifest must contain a models list")
    if int(data.get("model_count", -1)) != len(data["models"]):
        raise SessionCommonError("Flash-bundle manifest model_count is inconsistent")
    records: dict[str, dict] = {}
    for row in data["models"]:
        model = row.get("model")
        task = row.get("task")
        digest = row.get("sha256")
        if not isinstance(model, str) or not model or model in records:
            raise SessionCommonError(f"Duplicate or missing manifest model: {model!r}")
        if not isinstance(task, str) or not task:
            raise SessionCommonError(f"Missing task for manifest model {model!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SessionCommonError(f"Invalid SHA-256 for manifest model {model!r}")
        records[model] = row
    return records


def repeat_seed(master_seed: int, repeat_index: int) -> int:
    payload = f"edge-energy-esp32-schedule-v1:{master_seed}:{repeat_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def create_schedule(
    output: Path,
    manifest_path: Path,
    phase: str,
    repeats: int,
    master_seed: int,
    id_prefix: str,
    selected_models: list[str] | None = None,
) -> list[dict]:
    if output.exists():
        raise SessionCommonError(f"Refusing to overwrite schedule {output}")
    if phase not in {"pilot", "measurement"}:
        raise SessionCommonError(f"Unsupported phase: {phase!r}")
    if repeats <= 0:
        raise SessionCommonError("Schedule repetitions must be positive")
    if not TRIAL_ID_PATTERN.fullmatch(id_prefix):
        raise SessionCommonError("Schedule ID prefix has invalid characters or length")
    records = manifest_records(manifest_path)
    models = selected_models or sorted(records)
    if not models or len(models) != len(set(models)):
        raise SessionCommonError("Selected model list is empty or contains duplicates")
    unknown = sorted(set(models) - set(records))
    if unknown:
        raise SessionCommonError(f"Unknown selected models: {unknown}")
    if phase == "measurement" and (set(models) != set(records) or repeats != 3):
        raise SessionCommonError(
            "Formal measurement schedule must contain all manifest models in three repeats"
        )

    rows: list[dict] = []
    execution_order = 0
    previous_model: str | None = None
    for repeat_index in range(1, repeats + 1):
        seed = repeat_seed(master_seed, repeat_index)
        generator = random.Random(seed)
        order = models.copy()
        for _attempt in range(10_000):
            generator.shuffle(order)
            if previous_model is None or len(order) == 1 or order[0] != previous_model:
                break
        else:
            raise SessionCommonError(
                "Could not avoid an identical model at a repeat boundary"
            )
        for order_within_repeat, model in enumerate(order, 1):
            execution_order += 1
            trial_id = (
                f"{id_prefix}_r{repeat_index:02d}_"
                f"o{order_within_repeat:03d}_{model}_int8"
            )
            if not TRIAL_ID_PATTERN.fullmatch(trial_id):
                raise SessionCommonError(
                    f"Generated invalid or overly long trial ID: {trial_id}"
                )
            record = records[model]
            rows.append(
                {
                    "phase": phase,
                    "repeat_index": repeat_index,
                    "order_within_repeat": order_within_repeat,
                    "execution_order": execution_order,
                    "model": model,
                    "task": record["task"],
                    "precision": "int8",
                    "model_sha256": record["sha256"],
                    "trial_id": trial_id,
                    "randomization_seed": seed,
                }
            )
        previous_model = order[-1]

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    return validate_schedule(output, manifest_path)


def read_schedule(path: Path) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != SCHEDULE_FIELDS:
                raise SessionCommonError(
                    f"Schedule header must be exactly {SCHEDULE_FIELDS}; "
                    f"got {reader.fieldnames}"
                )
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        raise SessionCommonError(f"Cannot read schedule {path}: {exc}") from exc
    if not rows:
        raise SessionCommonError("Schedule is empty")
    return rows


def validate_schedule(path: Path, manifest_path: Path) -> list[dict]:
    rows = read_schedule(path)
    records = manifest_records(manifest_path)
    phases = {row["phase"] for row in rows}
    if len(phases) != 1 or not phases <= {"pilot", "measurement"}:
        raise SessionCommonError(f"Schedule must contain one valid phase; got {phases}")

    seen_ids: set[str] = set()
    by_repeat: dict[int, list[dict]] = {}
    previous_model: str | None = None
    for expected_execution, row in enumerate(rows, 1):
        try:
            repeat_index = int(row["repeat_index"])
            within = int(row["order_within_repeat"])
            execution = int(row["execution_order"])
            int(row["randomization_seed"])
        except ValueError as exc:
            raise SessionCommonError(
                f"Non-integer schedule index in row {expected_execution}"
            ) from exc
        if repeat_index <= 0 or within <= 0 or execution != expected_execution:
            raise SessionCommonError(
                "Schedule indexes must be positive and execution_order contiguous from 1"
            )
        trial_id = row["trial_id"]
        if trial_id in seen_ids or not TRIAL_ID_PATTERN.fullmatch(trial_id):
            raise SessionCommonError(f"Duplicate or invalid trial ID: {trial_id!r}")
        model = row["model"]
        if model not in records:
            raise SessionCommonError(f"Unknown scheduled model: {model!r}")
        record = records[model]
        if row["precision"] != "int8":
            raise SessionCommonError("ESP32 schedule precision must be int8")
        if row["task"] != record["task"] or row["model_sha256"] != record["sha256"]:
            raise SessionCommonError(f"Manifest identity mismatch for {trial_id}")
        if previous_model == model:
            raise SessionCommonError("Schedule contains adjacent trials of the same model")
        previous_model = model
        seen_ids.add(trial_id)
        by_repeat.setdefault(repeat_index, []).append(row)
        if within != len(by_repeat[repeat_index]):
            raise SessionCommonError(
                "order_within_repeat must be contiguous from 1 in each repeat"
            )

    indexes = sorted(by_repeat)
    if indexes != list(range(1, len(indexes) + 1)):
        raise SessionCommonError("repeat_index must be contiguous from 1")
    condition_sets: list[set[str]] = []
    for repeat_index, repeat_rows in sorted(by_repeat.items()):
        models = [row["model"] for row in repeat_rows]
        if len(models) != len(set(models)):
            raise SessionCommonError(f"Repeat {repeat_index} contains duplicate models")
        if len({row["randomization_seed"] for row in repeat_rows}) != 1:
            raise SessionCommonError(
                f"Repeat {repeat_index} has inconsistent randomization seeds"
            )
        condition_sets.append(set(models))
    if any(value != condition_sets[0] for value in condition_sets[1:]):
        raise SessionCommonError("Every repeat must contain exactly the same models")

    if next(iter(phases)) == "measurement":
        if len(by_repeat) != 3 or condition_sets[0] != set(records):
            raise SessionCommonError(
                "Formal measurement schedule must contain all models in three repeats"
            )
    return rows


def verify_schedule_declaration(rows: list[dict], config: dict) -> None:
    """Require a formal schedule to match the controls declared in TOML."""
    if rows[0]["phase"] != "measurement":
        return
    try:
        formal = config["formal_measurement"]
        repetitions = int(formal["repetitions"])
        master_seed = int(formal["master_randomization_seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionCommonError(
            "Configuration lacks a valid formal repetition/seed declaration"
        ) from exc
    observed_repeats = sorted({int(row["repeat_index"]) for row in rows})
    if observed_repeats != list(range(1, repetitions + 1)):
        raise SessionCommonError(
            "Schedule repetitions do not match the formal configuration"
        )
    for repeat_index in observed_repeats:
        expected_seed = repeat_seed(master_seed, repeat_index)
        observed_seeds = {
            int(row["randomization_seed"])
            for row in rows
            if int(row["repeat_index"]) == repeat_index
        }
        if observed_seeds != {expected_seed}:
            raise SessionCommonError(
                f"Repeat {repeat_index} does not match the declared master seed"
            )


def verify_serial_summary(summary: dict, row: dict) -> None:
    plan = summary.get("plan", {})
    expected = {
        "trial_id": row["trial_id"],
        "model": row["model"],
        "precision": "int8",
        "phase": row["phase"],
        "repeat_index": int(row["repeat_index"]),
        "execution_order": int(row["execution_order"]),
    }
    mismatches = {
        key: (plan.get(key), value)
        for key, value in expected.items()
        if plan.get(key) != value
    }
    if (
        mismatches
        or summary.get("status") != "complete"
        or summary.get("valid_serial_trial") is not True
    ):
        raise SessionCommonError(
            "Serial evidence is not a matching complete valid trial: "
            f"mismatches={mismatches} status={summary.get('status')!r} "
            f"valid={summary.get('valid_serial_trial')!r}"
        )


def verify_power_summary(summary: dict, row: dict) -> None:
    mismatches = {}
    for key, expected in (
        ("trial_id", row["trial_id"]),
        ("phase", row["phase"]),
    ):
        if summary.get(key) != expected:
            mismatches[key] = (summary.get(key), expected)
    if (
        mismatches
        or summary.get("status") != "complete"
        or summary.get("valid_power_capture") is not True
    ):
        raise SessionCommonError(
            "Power evidence is not a matching complete valid capture: "
            f"mismatches={mismatches} status={summary.get('status')!r} "
            f"valid={summary.get('valid_power_capture')!r}"
        )


def verify_merged_summary(summary: dict, row: dict) -> None:
    expected = {
        "trial_id": row["trial_id"],
        "model": row["model"],
        "precision": "int8",
        "phase": row["phase"],
        "repeat_index": int(row["repeat_index"]),
        "execution_order": int(row["execution_order"]),
    }
    mismatches = {
        key: (summary.get(key), value)
        for key, value in expected.items()
        if summary.get(key) != value
    }
    if (
        mismatches
        or summary.get("status") != "complete"
        or summary.get("valid_trial") is not True
    ):
        raise SessionCommonError(
            "Merged evidence is not a matching complete valid trial: "
            f"mismatches={mismatches} status={summary.get('status')!r} "
            f"valid={summary.get('valid_trial')!r}"
        )
