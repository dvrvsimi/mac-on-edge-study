#!/usr/bin/env python3
"""Create and execute resumable, randomized ESP32 measurement sessions.

This program runs on the Raspberry Pi.  For each frozen schedule row it starts
the proven INA226/GPIO capture, waits for capture readiness, asks the Mac UART
service to run the matching firmware trial, uploads the completed Pi evidence,
and requires a valid merged result before advancing.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from esp32_session_common import (
    SessionCommonError,
    TRIAL_ID_PATTERN,
    atomic_json,
    create_schedule,
    load_json,
    sha256_file,
    validate_schedule,
    verify_schedule_declaration,
    verify_merged_summary,
    verify_power_summary,
)


POWER_EVIDENCE_FILES = (
    "gpio_phase_events.csv",
    "gpiomon_output.txt",
    "logger_output.txt",
    "power_capture_summary.json",
    "raw_power.csv",
)


class SessionError(RuntimeError):
    """A condition that prevents safe unattended ESP32 measurement."""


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
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return number


def load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SessionError(f"Cannot read TOML {path}: {exc}") from exc


def default_runtime_paths(script_path: Path) -> dict[str, Path]:
    directory = script_path.resolve().parent
    if (directory / "measurement_controls.toml").is_file():
        return {
            "project_root": directory,
            "config": directory / "measurement_controls.toml",
            "manifest": directory / "flash_bundle_manifest.json",
            "capture": directory / "capture_esp32_power_gpio.py",
        }
    project_root = directory.parent
    return {
        "project_root": project_root,
        "config": project_root / "measurement_controls.toml",
        "manifest": project_root
        / "edge_energy_tflm/flash_assets/flash_bundle_manifest.json",
        "capture": project_root / "host/capture_esp32_power_gpio.py",
    }


def acquire_lock(path: Path, session_id: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.seek(0)
        holder = stream.read().strip() or "unknown session"
        stream.close()
        raise SessionError(f"Another ESP32 measurement session is active: {holder}") from exc
    stream.seek(0)
    stream.truncate()
    json.dump(
        {"pid": os.getpid(), "session_id": session_id, "started_utc": utc_now()},
        stream,
    )
    stream.flush()
    os.fsync(stream.fileno())
    return stream


def request_json(
    server_url: str,
    endpoint: str,
    timeout_s: float,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    request = Request(
        server_url.rstrip("/") + endpoint,
        data=data,
        headers=headers or {},
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            payload = response.read()
    except HTTPError as exc:
        payload = exc.read()
        try:
            detail = json.loads(payload.decode("utf-8")).get("error", payload.decode())
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = str(exc)
        raise SessionError(f"Mac service rejected {endpoint}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise SessionError(f"Cannot reach Mac service for {endpoint}: {exc}") from exc
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionError(f"Mac service returned invalid JSON for {endpoint}") from exc
    if not isinstance(value, dict):
        raise SessionError(f"Mac service returned a non-object for {endpoint}")
    return value


def verify_service_health(
    health: dict,
    schedule_hash: str,
    config_hash: str,
    config: dict,
    rows: list[dict],
) -> None:
    formal = config["formal_measurement"]
    expected = {
        "status": "ready",
        "schedule_sha256": schedule_hash,
        "configuration_sha256": config_hash,
        "phase": rows[0]["phase"],
        "trials": len(rows),
        "models_per_repeat": len({row["model"] for row in rows}),
        "repetitions": len({row["repeat_index"] for row in rows}),
        "master_randomization_seed": int(formal["master_randomization_seed"]),
        "protocol_version": int(config["firmware"]["protocol_version"]),
        "warmup_count": int(formal["warmup_count"]),
        "settle_s": float(formal["settle_s"]),
        "window_s": float(formal["window_s"]),
    }
    mismatches = {
        key: (health.get(key), value)
        for key, value in expected.items()
        if health.get(key) != value
    }
    if mismatches:
        raise SessionError(f"Mac service does not match this run: {mismatches}")


def trial_status(server_url: str, row: dict, timeout_s: float) -> dict:
    value = request_json(
        server_url,
        "/status/" + quote(row["trial_id"], safe=""),
        timeout_s,
    )
    if value.get("trial_id") != row["trial_id"]:
        raise SessionError("Mac service returned status for the wrong trial")
    return value


def capture_command(args, row: dict, config: dict, output_root: Path) -> list[str]:
    formal = config["formal_measurement"]
    return [
        sys.executable,
        str(args.capture),
        "--trial-id",
        row["trial_id"],
        "--phase",
        row["phase"],
        "--window-s",
        str(formal["window_s"]),
        "--event-timeout-s",
        str(args.event_timeout_s),
        "--config",
        str(args.config),
        "--output-root",
        str(output_root),
    ]


def stop_capture(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run_coordinated_trial(
    args,
    row: dict,
    config: dict,
    output_root: Path,
    console_path: Path,
) -> dict:
    command = capture_command(args, row, config, output_root)
    ready = threading.Event()
    finished = threading.Event()
    reader_failures: list[Exception] = []
    with console_path.open("x", encoding="utf-8") as console:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None

        def read_output() -> None:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    console.write(line)
                    console.flush()
                    if line.strip() == "capture_ready=true":
                        ready.set()
            except Exception as exc:  # pragma: no cover - defensive I/O path
                reader_failures.append(exc)
            finally:
                finished.set()

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        readiness_deadline = time.monotonic() + args.capture_ready_timeout_s
        while not ready.wait(0.1):
            if finished.is_set() or process.poll() is not None:
                reader.join(timeout=2)
                raise SessionError(
                    f"Pi capture exited before readiness for {row['trial_id']}"
                )
            if time.monotonic() >= readiness_deadline:
                stop_capture(process)
                reader.join(timeout=2)
                raise SessionError(
                    f"Pi capture did not become ready for {row['trial_id']}"
                )
        try:
            serial_response = request_json(
                args.server_url,
                "/run/" + quote(row["trial_id"], safe=""),
                args.request_timeout_s,
                method="POST",
                data=b"",
            )
        except Exception:
            stop_capture(process)
            reader.join(timeout=2)
            raise
        capture_timeout = (
            float(config["formal_measurement"]["window_s"])
            + float(config["trial"]["logger_trail_s"])
            + 30.0
        )
        try:
            returncode = process.wait(timeout=capture_timeout)
        except subprocess.TimeoutExpired as exc:
            stop_capture(process)
            raise SessionError(
                f"Pi capture did not finish after the serial trial: {row['trial_id']}"
            ) from exc
        reader.join(timeout=5)
        if reader.is_alive() or reader_failures:
            raise SessionError(f"Could not finish capture console recording: {reader_failures}")
        if returncode != 0:
            raise SessionError(
                f"Pi capture failed for {row['trial_id']} with code {returncode}"
            )
    if serial_response.get("status") not in {"complete", "already_complete"}:
        raise SessionError(f"Unexpected serial response: {serial_response}")
    return serial_response


def build_power_archive(evidence_dir: Path, trial_id: str) -> Path:
    missing = [name for name in POWER_EVIDENCE_FILES if not (evidence_dir / name).is_file()]
    if missing:
        raise SessionError(f"Cannot upload incomplete Pi evidence; missing {missing}")
    temporary = tempfile.NamedTemporaryFile(
        prefix=f"{trial_id}-", suffix=".tar.gz", delete=False
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    try:
        with tarfile.open(temporary_path, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            for name in POWER_EVIDENCE_FILES:
                archive.add(evidence_dir / name, arcname=f"{trial_id}/{name}")
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def upload_and_merge(
    args, row: dict, evidence_dir: Path, timeout_s: float
) -> dict:
    archive_path = build_power_archive(evidence_dir, row["trial_id"])
    try:
        payload = archive_path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        response = request_json(
            args.server_url,
            "/upload/" + quote(row["trial_id"], safe=""),
            timeout_s,
            method="POST",
            data=payload,
            headers={
                "Content-Type": "application/gzip",
                "X-Archive-SHA256": digest,
            },
        )
    finally:
        archive_path.unlink(missing_ok=True)
    if response.get("status") not in {"complete", "already_complete"}:
        raise SessionError(f"Unexpected merge response: {response}")
    merged = response.get("merged_summary")
    if not isinstance(merged, dict):
        raise SessionError("Mac service did not return the merged trial summary")
    verify_merged_summary(merged, row)
    return merged


def verify_local_power(trial_dir: Path, row: dict) -> dict:
    summary_path = trial_dir / "power_capture_summary.json"
    if not summary_path.is_file():
        raise SessionError(f"Existing Pi capture is incomplete: {trial_dir}")
    summary = load_json(summary_path)
    verify_power_summary(summary, row)
    return summary


def handle_existing_or_new_trial(
    args,
    row: dict,
    config: dict,
    output_root: Path,
    console_dir: Path,
) -> str:
    trial_dir = output_root / row["trial_id"]
    remote = trial_status(args.server_url, row, args.health_timeout_s)
    if trial_dir.exists():
        if not args.resume:
            raise SessionError(
                f"Scheduled Pi trial already exists; review it and use --resume: {trial_dir}"
            )
        verify_local_power(trial_dir, row)
        if remote["merged"] == "complete_valid":
            return "skipped_complete"
        if remote["serial"] == "complete_valid" and remote["power"] in {
            "absent",
            "complete_valid",
        }:
            upload_and_merge(args, row, trial_dir, args.request_timeout_s)
            return "completed_upload"
        raise SessionError(
            f"Local Pi evidence cannot be resumed against Mac state {remote}"
        )

    if remote["merged"] == "complete_valid":
        if not args.resume:
            raise SessionError(
                f"Scheduled trial already exists on the Mac; use --resume: {row['trial_id']}"
            )
        return "skipped_complete"
    if any(remote[name] != "absent" for name in ("serial", "power", "merged")):
        raise SessionError(
            "Refusing to reuse a trial ID with partial or invalid retained evidence: "
            f"{remote}"
        )

    run_coordinated_trial(
        args,
        row,
        config,
        output_root,
        console_dir / f"{row['trial_id']}.txt",
    )
    verify_local_power(trial_dir, row)
    upload_and_merge(args, row, trial_dir, args.request_timeout_s)
    return "completed_new"


def run_session(args) -> None:
    if sys.platform != "linux":
        raise SessionError("The ESP32 session controller must run on the Raspberry Pi")
    rows = validate_schedule(args.schedule, args.manifest)
    config = load_toml(args.config)
    verify_schedule_declaration(rows, config)
    formal = config["formal_measurement"]
    schedule_hash = sha256_file(args.schedule)
    config_hash = sha256_file(args.config)
    health = request_json(args.server_url, "/health", args.health_timeout_s)
    verify_service_health(health, schedule_hash, config_hash, config, rows)
    if not args.capture.is_file():
        raise SessionError(f"Pi capture script is missing: {args.capture}")

    output_root = args.pi_output_root / (
        "pilots" if rows[0]["phase"] == "pilot" else "measurements"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    args.session_root.mkdir(parents=True, exist_ok=True)
    session_dir = args.session_root / args.session_id
    session_dir.mkdir(exist_ok=False)
    console_dir = session_dir / "console"
    console_dir.mkdir()
    lock = acquire_lock(args.pi_output_root / ".esp32-session.lock", args.session_id)
    summary = {
        "schema_version": 1,
        "session_id": args.session_id,
        "status": "running",
        "started_at_utc": utc_now(),
        "server_url": args.server_url,
        "schedule": str(args.schedule.resolve()),
        "schedule_sha256": schedule_hash,
        "configuration": str(args.config.resolve()),
        "configuration_sha256": config_hash,
        "parameters": {
            "warmup_count": int(formal["warmup_count"]),
            "settle_s": float(formal["settle_s"]),
            "window_s": float(formal["window_s"]),
            "inter_trial_delay_s": float(formal["inter_trial_delay_s"]),
        },
        "completed_trial_ids": [],
        "uploaded_existing_trial_ids": [],
        "skipped_complete_trial_ids": [],
    }
    atomic_json(session_dir / "session_summary.json", summary)
    newly_completed = 0
    try:
        for row in rows:
            if args.max_trials is not None and newly_completed >= args.max_trials:
                summary["status"] = "planned_stop"
                break
            if sha256_file(args.schedule) != schedule_hash:
                raise SessionError("Schedule changed after the session began")
            if sha256_file(args.config) != config_hash:
                raise SessionError("Measurement configuration changed after session start")
            health = request_json(args.server_url, "/health", args.health_timeout_s)
            verify_service_health(health, schedule_hash, config_hash, config, rows)
            outcome = handle_existing_or_new_trial(
                args, row, config, output_root, console_dir
            )
            if outcome == "completed_new":
                newly_completed += 1
                summary["completed_trial_ids"].append(row["trial_id"])
                atomic_json(session_dir / "session_summary.json", summary)
                if float(formal["inter_trial_delay_s"]) > 0:
                    time.sleep(float(formal["inter_trial_delay_s"]))
            elif outcome == "completed_upload":
                summary["uploaded_existing_trial_ids"].append(row["trial_id"])
                atomic_json(session_dir / "session_summary.json", summary)
            else:
                summary["skipped_complete_trial_ids"].append(row["trial_id"])
                atomic_json(session_dir / "session_summary.json", summary)
        if summary["status"] == "running":
            summary["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["ended_at_utc"] = utc_now()
        atomic_json(session_dir / "session_summary.json", summary)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    print(f"session={args.session_id}")
    print(f"status={summary['status']}")
    print(f"new_trials={newly_completed}")


def build_parser() -> argparse.ArgumentParser:
    defaults = default_runtime_paths(Path(__file__))
    parser = argparse.ArgumentParser(
        description="Generate or execute reproducible ESP32 energy-measurement sessions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    schedule = subparsers.add_parser("schedule", help="create a frozen randomized CSV")
    schedule.add_argument("--output", required=True, type=Path)
    schedule.add_argument("--phase", choices=("pilot", "measurement"), required=True)
    schedule.add_argument("--repeats", type=positive_int, default=3)
    schedule.add_argument("--seed", type=int, required=True)
    schedule.add_argument("--id-prefix", required=True)
    schedule.add_argument("--models", nargs="*")
    schedule.add_argument("--manifest", type=Path, default=defaults["manifest"])

    check = subparsers.add_parser("check", help="validate a frozen schedule")
    check.add_argument("--schedule", required=True, type=Path)
    check.add_argument("--manifest", type=Path, default=defaults["manifest"])

    run = subparsers.add_parser("run", help="execute or resume a frozen schedule")
    run.add_argument("--schedule", required=True, type=Path)
    run.add_argument("--session-id", required=True)
    run.add_argument("--server-url", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-trials", type=positive_int)
    run.add_argument("--health-timeout-s", type=positive_float, default=10.0)
    run.add_argument("--request-timeout-s", type=positive_float, default=1900.0)
    run.add_argument("--capture-ready-timeout-s", type=positive_float, default=30.0)
    run.add_argument("--event-timeout-s", type=positive_float, default=1800.0)
    run.add_argument("--manifest", type=Path, default=defaults["manifest"])
    run.add_argument("--config", type=Path, default=defaults["config"])
    run.add_argument("--capture", type=Path, default=defaults["capture"])
    run.add_argument(
        "--pi-output-root",
        type=Path,
        default=defaults["project_root"] / "results/split_trials/pi",
    )
    run.add_argument(
        "--session-root",
        type=Path,
        default=defaults["project_root"] / "results/split_trials/pi/sessions",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "schedule":
        rows = create_schedule(
            args.output,
            args.manifest,
            args.phase,
            args.repeats,
            args.seed,
            args.id_prefix,
            args.models,
        )
        print(f"schedule={args.output}")
        print(f"sha256={sha256_file(args.output)}")
        print(f"conditions_per_repeat={len(rows) // args.repeats}")
        print(f"repetitions={args.repeats}")
        print(f"trials={len(rows)}")
    elif args.command == "check":
        rows = validate_schedule(args.schedule, args.manifest)
        print(f"schedule={args.schedule}")
        print(f"sha256={sha256_file(args.schedule)}")
        print(f"trials={len(rows)}")
        print("status=valid")
    else:
        if not TRIAL_ID_PATTERN.fullmatch(args.session_id):
            raise SessionError("--session-id has invalid characters or length")
        run_session(args)


if __name__ == "__main__":
    try:
        main()
    except (SessionError, SessionCommonError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
