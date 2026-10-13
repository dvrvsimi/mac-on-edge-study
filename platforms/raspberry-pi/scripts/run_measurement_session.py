#!/usr/bin/env python3
"""Create and execute reproducible Raspberry Pi energy-measurement schedules.

Run this from a plain Pi terminal after closing Codex, VS Code, browsers and
notebooks.  It prepares the measurement host, waits for a stable cooldown
state, and invokes the existing one-trial runner in a frozen schedule order.
It never retries or replaces a failed, invalid or interrupted trial.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts import run_inference_trial as trial_runner


SCHEDULE_FIELDS = [
    "phase",
    "repeat_index",
    "order_within_repeat",
    "execution_order",
    "model",
    "precision",
    "artifact_path",
    "trial_id",
    "randomization_seed",
]
FORMAL_REGISTER_FIELDS = [
    "trial_id", "model", "precision", "repeat_index", "execution_order",
    "trial_start_utc", "successful_inferences", "failed_inferences",
    "pre_idle_duration_s", "inference_window_duration_s", "post_idle_duration_s",
    "inference_window_energy_uJ", "pre_idle_power_mW", "post_idle_power_mW",
    "idle_power_drift_pct", "net_energy_per_inference_uJ",
    "median_invoke_latency_ms", "p95_invoke_latency_ms", "minimum_bus_voltage_V",
    "temperature_start_C", "temperature_end_C", "cpu_frequency_khz_start",
    "cpu_frequency_khz_end", "throttled_flags_start_hex",
    "throttled_flags_end_hex", "maximum_power_poll_gap_ms",
    "power_poll_gaps_over_monitor_interval", "logger_read_errors", "valid_trial",
    "exclusion_reason", "trial_evidence_directory", "measurement_notes",
]
EVIDENCE_FILENAMES = {
    "power": "raw_power.csv",
    "latency": "invocation_latency.csv",
    "phases": "phase_events.csv",
    "logger_output": "logger_output.txt",
}
TRIAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
BLOCKED_EXECUTABLE_NAMES = {
    "codex",
    "codex-linux-sandbox",
    "code",
    "code-insiders",
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "jupyter",
    "jupyter-lab",
    "jupyter-notebook",
    "ipykernel_launcher.py",
}
BLOCKED_PYTHON_MODULES = {"ipykernel", "jupyter", "jupyterlab", "notebook"}


class SessionError(RuntimeError):
    """A condition that prevents safe unattended measurement."""


def verify_wifi_policy(config: dict) -> dict:
    host = config["host"]
    interface = host["wifi_interface"]
    interface_path = Path("/sys/class/net") / interface
    if not interface_path.is_dir():
        raise SessionError(f"Configured Wi-Fi interface is absent: {interface}")
    try:
        radio = subprocess.run(
            ["nmcli", "radio", "wifi"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip().lower()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SessionError(f"Cannot read NetworkManager Wi-Fi state: {exc}") from exc
    operstate = (interface_path / "operstate").read_text().strip()
    expected_radio = host["required_wifi_radio_state"]
    expected_operstate = host["required_wifi_interface_operstate"]
    if radio != expected_radio or operstate != expected_operstate:
        raise SessionError(
            f"Measurement networking mismatch: Wi-Fi radio={radio!r}, "
            f"{interface} operstate={operstate!r}; expected radio={expected_radio!r}, "
            f"operstate={expected_operstate!r}. Close Codex, run "
            f"'nmcli radio wifi off', and start the session from the local terminal."
        )
    return {
        "wifi_interface": interface,
        "wifi_radio_state": radio,
        "wifi_interface_operstate": operstate,
    }


def utc_now() -> str:
    seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + (
        f".{nanoseconds:09d}Z"
    )


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return number


def finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("value must be finite")
    return number


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def session_software_identity(args) -> dict:
    return {
        "controller_sha256": sha256_file(Path(__file__)),
        "runner_sha256": sha256_file(args.runner),
        "logger_sha256": sha256_file(args.logger),
        "host_preparation_sha256": sha256_file(args.prepare_script),
        "artifact_manifest_sha256": sha256_file(args.artifact_manifest),
        "input_manifest_sha256": sha256_file(args.input_manifest),
        "deployment_report_sha256": sha256_file(args.deployment_report),
    }


def register_row_sha256(row: dict) -> str:
    payload = json.dumps(
        [str(row.get(field, "")) for field in FORMAL_REGISTER_FIELDS],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionError(f"Cannot read JSON {path}: {exc}") from exc


def load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SessionError(f"Cannot read TOML {path}: {exc}") from exc


def validate_measurement_config(config: dict) -> None:
    try:
        trial_runner.validate_config(config)
    except trial_runner.TrialError as exc:
        raise SessionError(f"Invalid measurement configuration: {exc}") from exc


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def artifact_records(path: Path) -> dict[str, dict]:
    data = load_json(path)
    if not isinstance(data, list):
        raise SessionError("Artifact manifest must contain a JSON list")
    records = {}
    for row in data:
        model = row.get("model")
        if not model or model in records:
            raise SessionError(f"Duplicate or missing model in artifact manifest: {model!r}")
        if row.get("status") != "complete":
            raise SessionError(f"Artifact manifest does not mark {model!r} complete")
        records[model] = row
    return records


def repeat_seed(master_seed: int, repeat_index: int) -> int:
    payload = f"edge-energy-schedule-v1:{master_seed}:{repeat_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def has_adjacent_model(rows: list[tuple[str, str]], previous: str | None) -> bool:
    names = ([previous] if previous else []) + [model for model, _ in rows]
    return any(left == right for left, right in zip(names, names[1:]))


def create_schedule(args) -> None:
    records = artifact_records(args.artifact_manifest)
    models = args.models or sorted(records)
    unknown = sorted(set(models) - set(records))
    if unknown:
        raise SessionError(f"Unknown models requested: {unknown}")
    if len(models) != len(set(models)):
        raise SessionError("--models contains duplicates")
    if args.phase == "formal" and (set(models) != set(records) or args.repeats != 3):
        raise SessionError(
            "Formal schedules must contain the complete manifest and exactly three repetitions"
        )
    conditions = [(model, precision) for model in models for precision in args.precisions]
    if not conditions:
        raise SessionError("Schedule has no conditions")
    rows = []
    execution_order = 0
    previous_model = None
    constrain_adjacency = len(set(models)) > 1
    for repeat_index in range(1, args.repeats + 1):
        seed = repeat_seed(args.seed, repeat_index)
        generator = random.Random(seed)
        order = conditions.copy()
        for _attempt in range(10_000):
            generator.shuffle(order)
            if not constrain_adjacency or not has_adjacent_model(order, previous_model):
                break
        else:
            raise SessionError("Could not construct a schedule without adjacent same-model trials")
        for order_within_repeat, (model, precision) in enumerate(order, 1):
            execution_order += 1
            trial_id = (
                f"{args.id_prefix}_r{repeat_index:02d}_"
                f"o{order_within_repeat:03d}_{model}_{precision}"
            )
            if not TRIAL_ID_PATTERN.fullmatch(trial_id):
                raise SessionError(f"Generated invalid or overly long trial ID: {trial_id}")
            rows.append(
                {
                    "phase": args.phase,
                    "repeat_index": repeat_index,
                    "order_within_repeat": order_within_repeat,
                    "execution_order": execution_order,
                    "model": model,
                    "precision": precision,
                    "artifact_path": f"models/{model}_{precision}.tflite",
                    "trial_id": trial_id,
                    "randomization_seed": seed,
                }
            )
        previous_model = order[-1][0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    validate_schedule(args.output, args.artifact_manifest)
    print(f"schedule={args.output}")
    print(f"sha256={sha256_file(args.output)}")
    print(f"conditions_per_repeat={len(conditions)}")
    print(f"repetitions={args.repeats}")
    print(f"trials={len(rows)}")


def read_schedule(path: Path) -> list[dict]:
    try:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != SCHEDULE_FIELDS:
                raise SessionError(
                    f"Schedule header must be exactly {SCHEDULE_FIELDS}; got {reader.fieldnames}"
                )
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        raise SessionError(f"Cannot read schedule {path}: {exc}") from exc
    if not rows:
        raise SessionError("Schedule is empty")
    return rows


def validate_schedule(path: Path, manifest_path: Path) -> list[dict]:
    rows = read_schedule(path)
    records = artifact_records(manifest_path)
    phases = {row["phase"] for row in rows}
    if len(phases) != 1 or not phases <= {"pilot", "formal"}:
        raise SessionError(f"Schedule must contain one valid phase; got {phases}")
    seen_ids = set()
    seen_orders = set()
    by_repeat: dict[int, list[dict]] = {}
    previous_model = None
    constrain_adjacency = len({row["model"] for row in rows}) > 1
    for expected_order, row in enumerate(rows, 1):
        try:
            repeat_index = int(row["repeat_index"])
            within = int(row["order_within_repeat"])
            execution = int(row["execution_order"])
            int(row["randomization_seed"])
        except ValueError as exc:
            raise SessionError(f"Non-integer schedule index in row {expected_order}") from exc
        if execution != expected_order or execution in seen_orders:
            raise SessionError("Schedule execution_order must be unique and contiguous from 1")
        if row["trial_id"] in seen_ids or not TRIAL_ID_PATTERN.fullmatch(row["trial_id"]):
            raise SessionError(f"Duplicate or invalid trial ID: {row['trial_id']!r}")
        if row["precision"] not in {"fp32", "int8"}:
            raise SessionError(f"Invalid precision in schedule: {row['precision']!r}")
        if row["model"] not in records:
            raise SessionError(f"Unknown scheduled model: {row['model']!r}")
        expected_artifact = f"models/{row['model']}_{row['precision']}.tflite"
        if row["artifact_path"] != expected_artifact:
            raise SessionError(
                f"Artifact path for {row['trial_id']} must be {expected_artifact}"
            )
        if constrain_adjacency and previous_model == row["model"]:
            raise SessionError("Schedule contains adjacent trials of the same model")
        previous_model = row["model"]
        seen_orders.add(execution)
        seen_ids.add(row["trial_id"])
        by_repeat.setdefault(repeat_index, []).append(row)
        if within != len(by_repeat[repeat_index]):
            raise SessionError("order_within_repeat must be contiguous from 1")
    repeat_indexes = sorted(by_repeat)
    if repeat_indexes != list(range(1, len(repeat_indexes) + 1)):
        raise SessionError("repeat_index must be contiguous from 1")
    condition_sets = []
    for repeat_index, repeat_rows in sorted(by_repeat.items()):
        conditions = [(row["model"], row["precision"]) for row in repeat_rows]
        if len(conditions) != len(set(conditions)):
            raise SessionError(f"Repeat {repeat_index} contains duplicate conditions")
        if len({row["randomization_seed"] for row in repeat_rows}) != 1:
            raise SessionError(f"Repeat {repeat_index} has inconsistent randomization seeds")
        condition_sets.append(set(conditions))
    if any(value != condition_sets[0] for value in condition_sets[1:]):
        raise SessionError("Every repetition must contain exactly the same conditions")
    phase = next(iter(phases))
    if phase == "formal":
        expected = {(model, precision) for model in records for precision in ("fp32", "int8")}
        if len(by_repeat) != 3 or condition_sets[0] != expected:
            raise SessionError("Formal schedule must contain all 86 conditions in three repeats")
    return rows


def verify_artifact_files(rows: list[dict], project_root: Path, manifest_path: Path) -> None:
    records = artifact_records(manifest_path)
    checked = set()
    for row in rows:
        key = (row["model"], row["precision"])
        if key in checked:
            continue
        checked.add(key)
        artifact = project_root / row["artifact_path"]
        if not artifact.is_file():
            raise SessionError(f"Missing artifact: {artifact}")
        record = records[row["model"]]
        precision = row["precision"]
        expected_hash = record["fp32_sha256" if precision == "fp32" else "int8_sha256"]
        expected_size = int(
            record["fp32_tflite_size_bytes" if precision == "fp32" else "int8_size_bytes"]
        )
        if artifact.stat().st_size != expected_size or sha256_file(artifact) != expected_hash:
            raise SessionError(f"Artifact identity mismatch: {artifact}")


def input_bank_records(path: Path, project_root: Path) -> dict[str, dict]:
    data = load_json(path)
    banks = data.get("banks") if isinstance(data, dict) else None
    if not isinstance(banks, dict) or not banks:
        raise SessionError("Input manifest must contain a non-empty banks mapping")
    records = {}
    for task, bank in banks.items():
        models = bank.get("models")
        if not isinstance(models, list) or not models:
            raise SessionError(f"Input bank {task!r} has no model list")
        bank_path = path.parent / str(bank.get("file", ""))
        if not bank_path.is_file():
            raise SessionError(f"Input bank file is missing: {bank_path}")
        expected_hash = bank.get("bank_file_sha256")
        if not isinstance(expected_hash, str) or sha256_file(bank_path) != expected_hash:
            raise SessionError(f"Input bank identity mismatch: {bank_path}")
        expected_size = bank.get("bank_file_size_bytes")
        if expected_size is not None and bank_path.stat().st_size != int(expected_size):
            raise SessionError(f"Input bank size mismatch: {bank_path}")
        for model in models:
            if model in records:
                raise SessionError(f"Model {model!r} occurs in multiple input banks")
            records[model] = {
                "task": task,
                "path": bank_path.resolve(),
                "bank_file_sha256": expected_hash,
                "input_sequence_id": bank.get("input_sequence_id"),
                "input_sequence_sha256": bank.get("input_sequence_sha256"),
                "input_count": int(bank.get("input_count", 0)),
            }
    return records


def verify_input_banks(rows: list[dict], project_root: Path, manifest_path: Path) -> None:
    records = input_bank_records(manifest_path, project_root)
    missing = sorted({row["model"] for row in rows} - set(records))
    if missing:
        raise SessionError(f"Scheduled models lack frozen input banks: {missing}")


def verify_deployment_report(args, config_hash: str) -> dict:
    path = args.deployment_report
    if not path.is_file():
        raise SessionError(
            "Formal measurement requires a completed all-artifact deployment report: "
            f"{path}"
        )
    report = load_json(path)
    artifacts = artifact_records(args.artifact_manifest)
    project_root = getattr(
        args, "project_root", Path(__file__).resolve().parent.parent
    )
    config = load_toml(args.config)
    validate_measurement_config(config)
    banks = input_bank_records(args.input_manifest, project_root)
    required_count = len(artifacts) * 2
    expected_top_level = {
        "schema_version": 1,
        "status": "passed",
        "config_sha256": config_hash,
        "artifact_manifest_sha256": sha256_file(args.artifact_manifest),
        "input_manifest_sha256": sha256_file(args.input_manifest),
        "runner_sha256": sha256_file(args.runner),
        "smoke_script_sha256": sha256_file(
            project_root / str(config["artifacts"]["smoke_script"])
        ),
        "required_artifact_count": required_count,
        "tested_artifact_count": required_count,
        "passed_artifact_count": required_count,
        "failed_artifact_count": 0,
        "runtime": config["runtime"],
    }
    mismatches = {
        key: (report.get(key), value)
        for key, value in expected_top_level.items()
        if report.get(key) != value
    }
    entries = report.get("artifacts")
    if not isinstance(entries, list):
        mismatches["artifacts"] = (type(entries).__name__, "list")
        entries = []
    indexed = {}
    for entry in entries:
        key = (entry.get("model"), entry.get("precision"))
        if key in indexed:
            mismatches[f"duplicate_artifact.{key}"] = ("duplicate", "unique")
        indexed[key] = entry
    for model, record in artifacts.items():
        for precision in ("fp32", "int8"):
            key = (model, precision)
            entry = indexed.get(key)
            if entry is None:
                mismatches[f"artifact.{model}.{precision}"] = ("missing", "passed")
                continue
            hash_key = "fp32_sha256" if precision == "fp32" else "int8_sha256"
            expected = {
                "status": "passed",
                "artifact_path": str(
                    (
                        project_root / str(config["artifacts"]["model_directory"])
                        / f"{model}_{precision}.tflite"
                    ).resolve()
                ),
                "artifact_sha256": record[hash_key],
                "artifact_size_bytes": int(
                    record[
                        "fp32_tflite_size_bytes"
                        if precision == "fp32" else "int8_size_bytes"
                    ]
                ),
                "bank_file_sha256": banks[model]["bank_file_sha256"],
                "input_sequence_sha256": banks[model]["input_sequence_sha256"],
                "input_count": banks[model]["input_count"],
                "finite_output_count": banks[model]["input_count"],
                "runtime_version": str(config["runtime"]["version"]),
            }
            for field, value in expected.items():
                if entry.get(field) != value:
                    mismatches[f"artifact.{model}.{precision}.{field}"] = (
                        entry.get(field), value
                    )
            output_digest = entry.get("output_sequence_sha256")
            if not isinstance(output_digest, str) or not re.fullmatch(
                r"[0-9a-f]{64}", output_digest
            ):
                mismatches[f"artifact.{model}.{precision}.output_sequence_sha256"] = (
                    output_digest, "64 lowercase hexadecimal characters"
                )
    if len(indexed) != required_count:
        mismatches["artifact_entry_count"] = (len(indexed), required_count)
    if mismatches:
        raise SessionError(f"Deployment smoke report is not current/complete: {mismatches}")
    return report


def formal_register_rows(path: Path, schedule_rows: list[dict]) -> dict[str, dict]:
    if not path.is_file():
        raise SessionError(f"Formal register does not exist: {path}")
    try:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FORMAL_REGISTER_FIELDS:
                raise SessionError(
                    f"Formal register header must be the exact 32-field schema: {path}"
                )
            register_rows = list(reader)
    except (OSError, csv.Error) as exc:
        raise SessionError(f"Cannot read formal register {path}: {exc}") from exc
    schedule_by_id = {row["trial_id"]: row for row in schedule_rows}
    result = {}
    for row in register_rows:
        trial_id = row["trial_id"]
        if not trial_id or trial_id in result:
            raise SessionError(f"Formal register has a missing/duplicate trial ID: {trial_id!r}")
        scheduled = schedule_by_id.get(trial_id)
        if scheduled is None:
            raise SessionError(f"Formal register contains an ID outside the schedule: {trial_id}")
        expected = {
            "model": scheduled["model"],
            "precision": scheduled["precision"],
            "repeat_index": scheduled["repeat_index"],
            "execution_order": scheduled["execution_order"],
        }
        mismatches = {
            key: (row.get(key), value)
            for key, value in expected.items()
            if row.get(key) != value
        }
        if mismatches:
            raise SessionError(f"Formal register row {trial_id} conflicts with schedule: {mismatches}")
        if row.get("valid_trial") not in {"true", "false"}:
            raise SessionError(f"Formal register row {trial_id} has invalid validity status")
        result[trial_id] = row
    return result


def acquire_session_lock(path: Path, session_id: str):
    stream = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.seek(0)
        holder = stream.read().strip() or "holder metadata unavailable"
        stream.close()
        raise SessionError(f"Another measurement session is active ({holder})") from exc
    stream.seek(0)
    stream.truncate()
    json.dump({"pid": os.getpid(), "session_id": session_id, "started_utc": utc_now()}, stream)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
    return stream


def blocked_processes() -> list[dict]:
    blocked = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            raw_arguments = (entry / "cmdline").read_bytes().split(b"\0")
            arguments = [
                value.decode("utf-8", errors="replace")
                for value in raw_arguments
                if value
            ]
            comm = (entry / "comm").read_text().strip()
            executable = os.readlink(entry / "exe")
        except OSError:
            continue
        names = {Path(comm).name.lower(), Path(executable).name.lower()}
        names.update(
            Path(value).name.lower()
            for value in arguments
            if value and not any(character.isspace() for character in value)
        )
        modules = {
            arguments[index + 1].lower()
            for index, value in enumerate(arguments[:-1])
            if value == "-m"
        }
        if names & BLOCKED_EXECUTABLE_NAMES or modules & BLOCKED_PYTHON_MODULES:
            blocked.append(
                {
                    "pid": int(entry.name),
                    "process": comm,
                    "executable": executable,
                }
            )
    return sorted(blocked, key=lambda row: row["pid"])


def read_temperature_c() -> float:
    try:
        return float(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError) as exc:
        raise SessionError(f"Cannot read Raspberry Pi temperature: {exc}") from exc


def read_throttled() -> str:
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SessionError(f"Cannot read throttling state: {exc}") from exc
    if not re.fullmatch(r"throttled=0x[0-9a-fA-F]+", result):
        raise SessionError(f"Unexpected vcgencmd output: {result!r}")
    return result.split("=", 1)[1].lower()


def append_cooldown(path: Path, row: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def wait_for_cooldown(
    args, trial_id: str, log_path: Path, expected_throttled_hex: str
) -> None:
    eligible_since = None
    deadline = time.monotonic() + args.max_cooldown_wait_s
    while True:
        blocked = blocked_processes()
        if blocked:
            raise SessionError(f"Blocked foreground applications are running: {blocked}")
        throttled = read_throttled()
        if throttled != expected_throttled_hex:
            raise SessionError(
                "Throttling/fault flags differ from the frozen value: "
                f"observed {throttled}, expected {expected_throttled_hex}"
            )
        now = time.monotonic()
        temperature = read_temperature_c()
        if temperature <= args.cooldown_max_c:
            eligible_since = eligible_since or now
        else:
            eligible_since = None
        stable_s = 0.0 if eligible_since is None else now - eligible_since
        row = {
            "utc": utc_now(),
            "monotonic_ns": time.monotonic_ns(),
            "next_trial_id": trial_id,
            "temperature_C": f"{temperature:.3f}",
            "throttled_hex": throttled,
            "load_average_1m": f"{os.getloadavg()[0]:.6f}",
            "eligible_duration_s": f"{stable_s:.3f}",
        }
        append_cooldown(log_path, row)
        print(
            f"cooldown trial={trial_id} temp={temperature:.3f}C "
            f"stable={stable_s:.0f}/{args.cooldown_stable_s:.0f}s",
            flush=True,
        )
        if stable_s >= args.cooldown_stable_s:
            return
        if now >= deadline:
            raise SessionError(
                f"Cooldown exceeded {args.max_cooldown_wait_s} seconds before {trial_id}"
            )
        time.sleep(args.temperature_poll_s)


def formal_parameters(config: dict) -> dict:
    unresolved = {
        key: value
        for key, value in config.get("pilot_required", {}).items()
        if "UNRESOLVED" in str(value).upper()
    }
    if unresolved:
        raise SessionError(f"Formal configuration remains unresolved: {unresolved}")
    analysis = config.get("analysis", {})
    if analysis.get("status") != "frozen_before_restarted_formal_measurement":
        raise SessionError("Formal statistical analysis policy is not frozen")
    if (
        analysis.get("primary_pair_count") != 2
        or analysis.get("sensitivity_pair_count") != 8
    ):
        raise SessionError("Frozen matched-pair counts must be two primary plus eight sensitivity")
    try:
        pilot = config["pilot_required"]
        validity = config["validity"]
        start_min = validity.get("temperature_start_min_c")
        return {
            "warmup_count": int(pilot["warmup_count"]),
            "settle_s": float(pilot["settle_duration_s"]),
            "window_s": float(pilot["active_batch_target_s"]),
            "start_temp_min_c": None if start_min is None else float(start_min),
            "start_temp_max_c": float(validity["temperature_start_max_c"]),
            "end_temp_max_c": float(validity["temperature_end_max_c"]),
            "max_abs_idle_drift_pct": float(validity["max_abs_idle_power_drift_pct"]),
            "max_power_gap_ms": float(validity["max_power_poll_gap_ms"]),
            "minimum_bus_voltage_v": float(validity["minimum_bus_voltage_v"]),
            "logger_lead_s": float(config["trial"]["logger_lead_s"]),
            "logger_trail_s": float(config["trial"]["logger_trail_s"]),
            "logger_overrun_margin_s": float(
                config["trial"]["logger_overrun_margin_s"]
            ),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionError(f"Formal configuration lacks a frozen value: {exc}") from exc


def formal_cooling_parameters(config: dict) -> dict:
    try:
        cooling = config["cooling"]
        return {
            "cooldown_max_c": float(cooling["pretrial_max_c"]),
            "cooldown_stable_s": float(cooling["stable_duration_s"]),
            "temperature_poll_s": float(cooling["poll_interval_s"]),
            "max_cooldown_wait_s": float(cooling["maximum_wait_s"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionError(f"Formal configuration lacks frozen cooling control: {exc}") from exc


def verify_formal_cooling(args, config: dict) -> None:
    frozen = formal_cooling_parameters(config)
    mismatches = [
        f"{name}: command={getattr(args, name)!r}, frozen={expected!r}"
        for name, expected in frozen.items()
        if not math.isclose(float(getattr(args, name)), expected, abs_tol=1e-12)
    ]
    if mismatches:
        raise SessionError("Formal cooling command differs from frozen protocol: " + "; ".join(mismatches))


def verify_frozen_paths(args, config: dict) -> None:
    project_root = getattr(
        args, "project_root", Path(__file__).resolve().parent.parent
    )
    checks = {
        "schedule": "formal_schedule",
        "artifact_manifest": "tflite_manifest",
        "input_manifest": "input_manifest",
        "deployment_report": "deployment_report",
        "register": "trial_template",
        "runner": "runner_script",
        "logger": "logger_script",
        "prepare_script": "host_preparation_script",
    }
    for argument, config_key in checks.items():
        observed = getattr(args, argument, None)
        expected = (project_root / str(config["artifacts"][config_key])).resolve()
        if observed is None or observed.resolve() != expected:
            raise SessionError(
                f"Formal {argument.replace('_', ' ')} must be the frozen path {expected}"
            )
    expected_controller = (
        project_root / str(config["artifacts"]["session_controller_script"])
    ).resolve()
    if Path(__file__).resolve() != expected_controller:
        raise SessionError(
            f"Formal session controller must be the frozen path {expected_controller}"
        )


def trial_parameters(args, config: dict, phase: str) -> dict:
    if phase == "formal":
        return formal_parameters(config)
    required = {
        "warmup_count": args.warmup_count,
        "settle_s": args.settle_s,
        "window_s": args.window_s,
        "start_temp_max_c": args.start_temp_max_c,
        "end_temp_max_c": args.end_temp_max_c,
        "max_abs_idle_drift_pct": args.max_abs_idle_drift_pct,
        "max_power_gap_ms": args.max_power_gap_ms,
        "minimum_bus_voltage_v": args.minimum_bus_voltage_v,
        "logger_lead_s": float(config["trial"]["logger_lead_s"]),
        "logger_trail_s": float(config["trial"]["logger_trail_s"]),
        "logger_overrun_margin_s": float(
            config["trial"]["logger_overrun_margin_s"]
        ),
    }
    missing = [key for key, value in required.items() if value is None]
    if missing:
        raise SessionError("Pilot session requires explicit values: " + ", ".join(missing))
    return {**required, "start_temp_min_c": args.start_temp_min_c}


def validate_trial_parameters(parameters: dict) -> None:
    if any(
        value is not None and not math.isfinite(float(value))
        for value in parameters.values()
    ):
        raise SessionError("All trial-control values must be finite")
    if int(parameters["warmup_count"]) < 0:
        raise SessionError("Warm-up count cannot be negative")
    if float(parameters["settle_s"]) < 0:
        raise SessionError("Settling duration cannot be negative")
    for key in (
        "window_s", "start_temp_max_c", "end_temp_max_c",
        "max_power_gap_ms", "minimum_bus_voltage_v", "logger_lead_s",
        "logger_trail_s", "logger_overrun_margin_s",
    ):
        if float(parameters[key]) <= 0:
            raise SessionError(f"{key} must be greater than zero")
    if float(parameters["max_abs_idle_drift_pct"]) < 0:
        raise SessionError("Idle-drift limit cannot be negative")
    if (
        parameters["start_temp_min_c"] is not None
        and parameters["start_temp_min_c"] > parameters["start_temp_max_c"]
    ):
        raise SessionError("Start-temperature minimum exceeds maximum")
    if (
        parameters["start_temp_min_c"] is not None
        and parameters["end_temp_max_c"] < parameters["start_temp_min_c"]
    ):
        raise SessionError("End-temperature maximum is below the start-temperature minimum")


def prepare_host(args, session_dir: Path) -> None:
    authentication = subprocess.run(["sudo", "-v"], check=False)
    if authentication.returncode != 0:
        raise SessionError("sudo authentication failed")
    command = [
        "sudo",
        "-n",
        sys.executable,
        str(args.prepare_script),
        "--config",
        str(args.config),
    ]
    with (session_dir / "host_preparation.txt").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        returncode = process.wait()
    if returncode != 0:
        raise SessionError(f"Host preparation exited with code {returncode}")


def verify_existing_trial(
    path: Path,
    row: dict,
    args,
    parameters: dict,
    schedule_hash: str,
    config_hash: str,
    artifacts: dict[str, dict],
    banks: dict[str, dict],
    schedule_rows: list[dict],
    allow_invalid: bool,
) -> bool:
    summary_path = path / "trial_summary.json"
    if not summary_path.is_file():
        raise SessionError(f"Existing trial is incomplete and cannot be retried: {path}")
    summary = load_json(summary_path)
    expected = {
        "trial_id": row["trial_id"],
        "measurement_phase": row["phase"],
        "model": row["model"],
        "precision": row["precision"],
        "repeat_index": int(row["repeat_index"]),
        "execution_order": int(row["execution_order"]),
    }
    mismatches = {
        key: (summary.get(key), value)
        for key, value in expected.items()
        if summary.get(key) != value
    }
    expected_schedule = {
        "sha256": schedule_hash,
        "order_within_repeat": int(row["order_within_repeat"]),
        "randomization_seed": int(row["randomization_seed"]),
    }
    if summary.get("schedule_identity") != expected_schedule:
        mismatches["schedule_identity"] = (
            summary.get("schedule_identity"), expected_schedule
        )
    configuration = summary.get("configuration", {})
    expected_configuration = {
        "warmup_count": parameters["warmup_count"],
        "settle_s": parameters["settle_s"],
        "window_target_s": parameters["window_s"],
        "logger_lead_s": parameters["logger_lead_s"],
        "logger_trail_s": parameters["logger_trail_s"],
        "logger_overrun_margin_s": parameters["logger_overrun_margin_s"],
        "validity_limits": {
            "start_temp_min_c": parameters["start_temp_min_c"],
            "start_temp_max_c": parameters["start_temp_max_c"],
            "end_temp_max_c": parameters["end_temp_max_c"],
            "max_abs_idle_drift_pct": parameters["max_abs_idle_drift_pct"],
            "max_power_gap_ms": parameters["max_power_gap_ms"],
            "minimum_bus_voltage_v": parameters["minimum_bus_voltage_v"],
        },
    }
    if configuration.get("sha256") != config_hash:
        mismatches["configuration.sha256"] = (configuration.get("sha256"), config_hash)
    for key, value in expected_configuration.items():
        if configuration.get(key) != value:
            mismatches[f"configuration.{key}"] = (configuration.get(key), value)

    manifest_identity = summary.get("manifests", {})
    expected_manifests = {
        "artifact": {
            "path": str(args.artifact_manifest.resolve()),
            "sha256": sha256_file(args.artifact_manifest),
        },
        "input": {
            "path": str(args.input_manifest.resolve()),
            "sha256": sha256_file(args.input_manifest),
        },
    }
    if manifest_identity != expected_manifests:
        mismatches["manifests"] = (manifest_identity, expected_manifests)

    artifact_path = (args.project_root / row["artifact_path"]).resolve()
    artifact_record = artifacts[row["model"]]
    precision = row["precision"]
    expected_artifact = {
        "path": str(artifact_path),
        "sha256": artifact_record[
            "fp32_sha256" if precision == "fp32" else "int8_sha256"
        ],
        "size_bytes": int(
            artifact_record[
                "fp32_tflite_size_bytes" if precision == "fp32" else "int8_size_bytes"
            ]
        ),
    }
    observed_artifact = summary.get("artifact", {})
    for key, value in expected_artifact.items():
        if observed_artifact.get(key) != value:
            mismatches[f"artifact.{key}"] = (observed_artifact.get(key), value)

    bank = banks[row["model"]]
    observed_bank = summary.get("input_bank", {})
    expected_bank = {
        "bank_path": str(bank["path"]),
        "bank_file_sha256": bank["bank_file_sha256"],
        "input_sequence_id": bank["input_sequence_id"],
        "input_sequence_sha256": bank["input_sequence_sha256"],
    }
    for key, value in expected_bank.items():
        if observed_bank.get(key) != value:
            mismatches[f"input_bank.{key}"] = (observed_bank.get(key), value)

    software = summary.get("software", {})
    current_software_hashes = {
        "runner_sha256": sha256_file(args.runner),
        "logger_sha256": sha256_file(args.logger),
    }
    for key, value in current_software_hashes.items():
        if software.get(key) != value:
            mismatches[f"software.{key}"] = (software.get(key), value)

    integrity = summary.get("evidence_integrity", {})
    if set(integrity) != set(EVIDENCE_FILENAMES):
        mismatches["evidence_integrity.keys"] = (
            sorted(integrity), sorted(EVIDENCE_FILENAMES)
        )
    else:
        for name, filename in EVIDENCE_FILENAMES.items():
            evidence_path = path / filename
            observed = integrity[name]
            if not evidence_path.is_file():
                mismatches[f"evidence.{name}"] = ("missing", str(evidence_path))
                continue
            expected_identity = {
                "size_bytes": evidence_path.stat().st_size,
                "sha256": sha256_file(evidence_path),
            }
            if observed != expected_identity:
                mismatches[f"evidence.{name}"] = (observed, expected_identity)

    status = summary.get("status")
    valid = summary.get("valid_trial")
    if status != "complete" or not isinstance(valid, bool):
        mismatches["terminal_status"] = ((status, valid), ("complete", "boolean"))
    if valid is False and not summary.get("exclusion_reasons"):
        mismatches["exclusion_reasons"] = (summary.get("exclusion_reasons"), "non-empty")
    if row["phase"] == "formal":
        register = formal_register_rows(args.register, schedule_rows).get(row["trial_id"])
        if register is None:
            mismatches["formal_register"] = ("missing", row["trial_id"])
        elif register.get("valid_trial") != str(valid).lower():
            mismatches["formal_register.valid_trial"] = (
                register.get("valid_trial"), str(valid).lower()
            )
        elif summary.get("formal_register_row_sha256") != register_row_sha256(register):
            mismatches["formal_register.row_sha256"] = (
                summary.get("formal_register_row_sha256"),
                register_row_sha256(register),
            )

    if mismatches or (valid is False and not allow_invalid):
        raise SessionError(
            f"Existing scheduled trial is not acceptable for this session: "
            f"{path} mismatches={mismatches} status={status!r} valid={valid!r}"
        )
    return valid


def runner_command(
    args, row: dict, parameters: dict, output_root: Path, schedule_hash: str
) -> list[str]:
    command = [
        sys.executable,
        str(args.runner),
        "--phase", row["phase"],
        "--trial-id", row["trial_id"],
        "--model", row["model"],
        "--precision", row["precision"],
        "--model-file", str(args.project_root / row["artifact_path"]),
        "--artifact-manifest", str(args.artifact_manifest),
        "--input-manifest", str(args.input_manifest),
        "--config", str(args.config),
        "--logger", str(args.logger),
        "--output-root", str(output_root),
        "--repeat-index", row["repeat_index"],
        "--execution-order", row["execution_order"],
        "--order-within-repeat", row["order_within_repeat"],
        "--randomization-seed", row["randomization_seed"],
        "--schedule-sha256", schedule_hash,
        "--warmup-count", str(parameters["warmup_count"]),
        "--settle-s", str(parameters["settle_s"]),
        "--window-s", str(parameters["window_s"]),
        "--logger-lead-s", str(parameters["logger_lead_s"]),
        "--logger-trail-s", str(parameters["logger_trail_s"]),
        "--logger-overrun-margin-s", str(parameters["logger_overrun_margin_s"]),
        "--start-temp-max-c", str(parameters["start_temp_max_c"]),
        "--end-temp-max-c", str(parameters["end_temp_max_c"]),
        "--max-abs-idle-drift-pct", str(parameters["max_abs_idle_drift_pct"]),
        "--max-power-gap-ms", str(parameters["max_power_gap_ms"]),
        "--minimum-bus-voltage-v", str(parameters["minimum_bus_voltage_v"]),
        "--notes", f"Scheduled session trial; schedule_sha256={schedule_hash}",
    ]
    if parameters["start_temp_min_c"] is not None:
        command.extend(["--start-temp-min-c", str(parameters["start_temp_min_c"])])
    if row["phase"] == "formal":
        command.extend(["--register", str(args.register)])
    return command


def run_trial(command: list[str], console_path: Path) -> int:
    with console_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def run_session(args) -> None:
    rows = validate_schedule(args.schedule, args.artifact_manifest)
    verify_artifact_files(rows, args.project_root, args.artifact_manifest)
    verify_input_banks(rows, args.project_root, args.input_manifest)
    artifacts = artifact_records(args.artifact_manifest)
    banks = input_bank_records(args.input_manifest, args.project_root)
    phase = rows[0]["phase"]
    config = load_toml(args.config)
    validate_measurement_config(config)
    schedule_hash = sha256_file(args.schedule)
    config_hash = sha256_file(args.config)
    parameters = trial_parameters(args, config, phase)
    if phase == "formal":
        verify_formal_cooling(args, config)
        verify_frozen_paths(args, config)
        verify_deployment_report(args, config_hash)
    validate_trial_parameters(parameters)
    if args.cooldown_max_c > parameters["start_temp_max_c"]:
        raise SessionError(
            "Cooldown maximum cannot exceed the permitted post-warmup start maximum"
        )
    output_root = args.project_root / f"measurements/{'formal' if phase == 'formal' else 'pilots'}"
    output_root.mkdir(parents=True, exist_ok=True)
    if phase == "formal" and args.register is None:
        raise SessionError("Formal sessions require --register")
    if phase == "formal":
        formal_register_rows(args.register, rows)
    inference_cpus = set(config["runtime"]["inference_cpu_affinity"])
    logger_cpus = set(config["runtime"]["logger_cpu_affinity"])
    controller_cpus = sorted(set(os.sched_getaffinity(0)) - inference_cpus - logger_cpus)
    if not controller_cpus:
        raise SessionError("No CPU remains for the session controller")
    os.sched_setaffinity(0, {controller_cpus[0]})
    blocked = blocked_processes()
    if blocked:
        raise SessionError(f"Close blocked foreground applications before running: {blocked}")
    initial_network_state = verify_wifi_policy(config)

    sessions_root = args.project_root / "measurements/sessions"
    sessions_root.mkdir(parents=True, exist_ok=True)
    session_dir = sessions_root / args.session_id
    lock = acquire_session_lock(
        args.project_root / "measurements/.measurement-session.lock", args.session_id
    )
    try:
        session_dir.mkdir(exist_ok=False)
        console_dir = session_dir / "console"
        console_dir.mkdir()
        cooldown_path = session_dir / "cooldown_temperature.csv"
        summary = {
            "schema_version": 1,
            "session_id": args.session_id,
            "status": "running",
            "started_utc": utc_now(),
            "phase": phase,
            "schedule": str(args.schedule.resolve()),
            "schedule_sha256": schedule_hash,
            "config": str(args.config.resolve()),
            "config_sha256": config_hash,
            "software_identity": session_software_identity(args),
            "controller_cpu_affinity": [controller_cpus[0]],
            "host_policy": config["host"],
            "initial_network_state": initial_network_state,
            "parameters": parameters,
            "cooldown": {
                "maximum_C": args.cooldown_max_c,
                "stable_duration_s": args.cooldown_stable_s,
                "poll_interval_s": args.temperature_poll_s,
                "maximum_wait_s": args.max_cooldown_wait_s,
            },
            "completed_trial_ids": [],
            "invalid_trial_ids": [],
            "skipped_existing_trial_ids": [],
            "skipped_existing_invalid_trial_ids": [],
        }
        atomic_json(session_dir / "session_summary.json", summary)
    except BaseException:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        raise
    newly_completed = 0
    try:
        prepare_host(args, session_dir)
        for row in rows:
            trial_dir = output_root / row["trial_id"]
            if trial_dir.exists():
                if not args.resume:
                    raise SessionError(
                        f"Scheduled trial already exists; use --resume only after review: {trial_dir}"
                    )
                valid = verify_existing_trial(
                    trial_dir, row, args, parameters, schedule_hash, config_hash,
                    artifacts, banks, rows, allow_invalid=phase == "formal",
                )
                target = (
                    "skipped_existing_trial_ids"
                    if valid
                    else "skipped_existing_invalid_trial_ids"
                )
                summary[target].append(row["trial_id"])
                atomic_json(session_dir / "session_summary.json", summary)
                continue
            if args.max_trials is not None and newly_completed >= args.max_trials:
                summary["status"] = "planned_stop"
                break
            if sha256_file(args.schedule) != schedule_hash:
                raise SessionError("Schedule changed after the session began")
            if sha256_file(args.config) != config_hash:
                raise SessionError("Measurement configuration changed after the session began")
            if session_software_identity(args) != summary["software_identity"]:
                raise SessionError(
                    "Measurement software or a manifest changed after the session began"
                )
            wait_for_cooldown(
                args,
                row["trial_id"],
                cooldown_path,
                str(config["validity"]["require_throttled_start_hex"]).lower(),
            )
            check = subprocess.run(
                [
                    sys.executable,
                    str(args.prepare_script),
                    "--config", str(args.config),
                    "--check-only",
                ],
                check=False,
            )
            if check.returncode != 0:
                raise SessionError("Host controls changed during the session")
            blocked = blocked_processes()
            if blocked:
                raise SessionError(
                    f"Blocked foreground applications appeared before trial start: {blocked}"
                )
            command = runner_command(args, row, parameters, output_root, schedule_hash)
            returncode = run_trial(command, console_dir / f"{row['trial_id']}.txt")
            if returncode != 0:
                raise SessionError(f"Trial process failed: {row['trial_id']}")
            valid = verify_existing_trial(
                trial_dir, row, args, parameters, schedule_hash, config_hash,
                artifacts, banks, rows, allow_invalid=phase == "formal",
            )
            target = "completed_trial_ids" if valid else "invalid_trial_ids"
            summary[target].append(row["trial_id"])
            newly_completed += 1
            atomic_json(session_dir / "session_summary.json", summary)
        if summary["status"] == "running":
            summary["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["ended_utc"] = utc_now()
        atomic_json(session_dir / "session_summary.json", summary)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    print(f"session={args.session_id}")
    print(f"status={summary['status']}")
    print(f"new_trials={newly_completed}")


def add_common_paths(parser, project_root: Path) -> None:
    parser.add_argument(
        "--artifact-manifest",
        type=Path,
        default=project_root / "tables/tflite_manifest.json",
    )


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate and execute controlled randomized energy-measurement sessions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    schedule = subparsers.add_parser("schedule", help="create a frozen randomized CSV")
    schedule.add_argument("--output", required=True, type=Path)
    schedule.add_argument("--phase", choices=("pilot", "formal"), required=True)
    schedule.add_argument("--repeats", type=positive_int, default=3)
    schedule.add_argument("--seed", type=int, required=True)
    schedule.add_argument("--id-prefix", required=True)
    schedule.add_argument("--models", nargs="*")
    schedule.add_argument(
        "--precisions", nargs="+", choices=("fp32", "int8"), default=["fp32", "int8"]
    )
    add_common_paths(schedule, project_root)

    check = subparsers.add_parser("check", help="validate a schedule and all artifacts")
    check.add_argument("--schedule", required=True, type=Path)
    check.add_argument(
        "--input-manifest",
        type=Path,
        default=project_root / "input_banks/input_bank_manifest.json",
    )
    check.add_argument(
        "--config", type=Path, default=project_root / "measurement_controls.toml"
    )
    check.add_argument(
        "--register",
        type=Path,
        default=project_root / "tables/measurement_trials_formal.csv",
    )
    check.add_argument(
        "--runner",
        type=Path,
        default=project_root / "scripts/run_inference_trial.py",
    )
    check.add_argument(
        "--logger", type=Path, default=project_root / "scripts/measure_power.py"
    )
    check.add_argument(
        "--prepare-script", type=Path,
        default=project_root / "prepare_measurement_host.py",
    )
    check.add_argument(
        "--deployment-report",
        type=Path,
        default=project_root / "metadata/deployment_smoke_report.json",
    )
    add_common_paths(check, project_root)

    run = subparsers.add_parser("run", help="prepare the host and execute a schedule")
    run.add_argument("--schedule", required=True, type=Path)
    run.add_argument("--session-id", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-trials", type=positive_int)
    run.add_argument("--cooldown-max-c", required=True, type=positive_float)
    run.add_argument("--cooldown-stable-s", type=positive_float, default=60.0)
    run.add_argument("--temperature-poll-s", type=positive_float, default=5.0)
    run.add_argument("--max-cooldown-wait-s", type=positive_float, default=1800.0)
    run.add_argument("--warmup-count", type=positive_int)
    run.add_argument("--settle-s", type=nonnegative_float)
    run.add_argument("--window-s", type=positive_float)
    run.add_argument("--start-temp-min-c", type=finite_float)
    run.add_argument("--start-temp-max-c", type=finite_float)
    run.add_argument("--end-temp-max-c", type=finite_float)
    run.add_argument("--max-abs-idle-drift-pct", type=nonnegative_float)
    run.add_argument("--max-power-gap-ms", type=positive_float)
    run.add_argument("--minimum-bus-voltage-v", type=positive_float)
    run.add_argument("--register", type=Path)
    run.add_argument("--config", type=Path, default=project_root / "measurement_controls.toml")
    run.add_argument("--runner", type=Path, default=project_root / "scripts/run_inference_trial.py")
    run.add_argument("--logger", type=Path, default=project_root / "scripts/measure_power.py")
    run.add_argument(
        "--deployment-report",
        type=Path,
        default=project_root / "metadata/deployment_smoke_report.json",
    )
    run.add_argument(
        "--prepare-script", type=Path, default=project_root / "prepare_measurement_host.py"
    )
    run.add_argument(
        "--input-manifest",
        type=Path,
        default=project_root / "input_banks/input_bank_manifest.json",
    )
    add_common_paths(run, project_root)
    run.set_defaults(project_root=project_root)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "schedule":
        if not TRIAL_ID_PATTERN.fullmatch(args.id_prefix):
            raise SessionError("--id-prefix has invalid characters or length")
        create_schedule(args)
    elif args.command == "check":
        rows = validate_schedule(args.schedule, args.artifact_manifest)
        project_root = Path(__file__).resolve().parent.parent
        verify_artifact_files(rows, project_root, args.artifact_manifest)
        verify_input_banks(rows, project_root, args.input_manifest)
        phase = rows[0]["phase"]
        config = load_toml(args.config)
        validate_measurement_config(config)
        if phase == "formal":
            parameters = formal_parameters(config)
            cooling = formal_cooling_parameters(config)
            verify_frozen_paths(args, config)
            validate_trial_parameters(parameters)
            if any(
                not math.isfinite(float(value)) or float(value) <= 0
                for value in cooling.values()
            ):
                raise SessionError("Frozen formal cooling values must be finite and positive")
            formal_register_rows(args.register, rows)
            verify_deployment_report(args, sha256_file(args.config))
        print(f"schedule={args.schedule}")
        print(f"sha256={sha256_file(args.schedule)}")
        print(f"trials={len(rows)}")
        if phase == "formal":
            print(f"config_sha256={sha256_file(args.config)}")
            print(f"register={args.register}")
        print("status=valid")
    else:
        if not TRIAL_ID_PATTERN.fullmatch(args.session_id):
            raise SessionError("--session-id has invalid characters or length")
        run_session(args)


if __name__ == "__main__":
    try:
        main()
    except SessionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
