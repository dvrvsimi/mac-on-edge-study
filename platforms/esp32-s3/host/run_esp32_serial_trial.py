#!/usr/bin/env python3
"""Run one ESP32 trial from the computer that owns the UART connection.

Power and GPIO phase events are captured separately on the Raspberry Pi. This
program deliberately records no host timestamps for energy integration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import serial


TRIAL_BEGIN = "EDGE_ENERGY_ESP32_TRIAL_BEGIN"
TRIAL_END = "EDGE_ENERGY_ESP32_TRIAL_END"
MAXIMUM_UART_SILENCE_S = 120.0


class SerialTrialError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise SerialTrialError("Cannot summarize an empty latency series")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def parse_named_fields(payload: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in payload.split(","):
        key, separator, value = item.partition(":")
        if not separator or not key:
            raise SerialTrialError(f"Malformed firmware record: {payload}")
        fields[key] = value
    return fields


def parse_trial(lines: list[str]) -> dict:
    scalars: dict[str, str] = {}
    phases: dict[str, int] = {}
    latencies: list[dict] = []
    inside = False
    saw_end = False
    for line in lines:
        if line == TRIAL_BEGIN:
            inside = True
            continue
        if not inside:
            continue
        if line == TRIAL_END:
            saw_end = True
            break
        if "task_wdt:" in line:
            raise SerialTrialError(
                "ESP32 task-watchdog warning occurred during the trial"
            )
        if line.startswith("phase_event="):
            name, separator, timestamp = line.removeprefix("phase_event=").partition(
                ",esp_timer_us="
            )
            if not separator or name in phases:
                raise SerialTrialError(f"Malformed or repeated phase event: {line}")
            phases[name] = int(timestamp)
        elif line.startswith("latency_record="):
            fields = parse_named_fields(line.removeprefix("latency_record="))
            latencies.append(
                {
                    "attempt_index": int(fields["attempt"]),
                    "sequence_index": int(fields["sequence"]),
                    "latency_us": int(fields["latency_us"]),
                    "success": fields["success"] == "true",
                }
            )
        else:
            key, separator, value = line.partition("=")
            if separator:
                scalars[key] = value
    if not saw_end:
        raise SerialTrialError("ESP32 trial did not produce its completion marker")
    if scalars.get("trial_status") != "pass":
        raise SerialTrialError(
            "ESP32 trial failed: "
            f"{scalars.get('failure_stage')}:{scalars.get('failure_reason')}"
        )
    if scalars.get("phase_signal_mode") != "active_gate" or scalars.get(
        "phase_signal_edge_sequence"
    ) != "rising,falling":
        raise SerialTrialError("Firmware did not report the required GPIO phase signal")
    expected_phases = {
        "pre_idle_start",
        "pre_idle_end",
        "active_start",
        "active_end",
        "post_idle_start",
        "post_idle_end",
    }
    missing = expected_phases - phases.keys()
    if missing:
        raise SerialTrialError(f"Missing firmware phase events: {sorted(missing)}")
    successful = int(scalars.get("successful_inferences", -1))
    failed = int(scalars.get("failed_inferences", -1))
    if successful <= 0 or failed != 0 or successful != len(latencies):
        raise SerialTrialError("Firmware invocation counts are inconsistent")
    if [row["attempt_index"] for row in latencies] != list(range(successful)):
        raise SerialTrialError("Latency attempt indices are not contiguous")
    if not all(row["success"] for row in latencies):
        raise SerialTrialError("A retained latency record is marked unsuccessful")
    return {"scalars": scalars, "phases_esp_timer_us": phases, "latencies": latencies}


def validate_returned_trial_identity(
    scalars: dict[str, str],
    plan: dict,
    protocol: int,
    expected_runtime: dict | None = None,
) -> None:
    expected = {
        "firmware_version": str(protocol),
        "trial_id": str(plan["trial_id"]),
        "model_name": str(plan["model"]),
        "precision": "int8",
        "warmup_count": str(plan["warmup_count"]),
        "settle_ms": str(round(float(plan["settle_s"]) * 1000)),
        "window_target_ms": str(round(float(plan["window_s"]) * 1000)),
    }
    if expected_runtime is not None:
        expected.update(
            {
                "tflm_component_version": str(
                    expected_runtime["tflm_component_version"]
                ),
                "esp_nn_component_version": str(
                    expected_runtime["esp_nn_component_version"]
                ),
                "kernel_mode": str(expected_runtime["kernel_mode"]),
                "cpu_frequency_mhz": str(expected_runtime["cpu_frequency_mhz"]),
            }
        )
    mismatches = [
        f"{key}={scalars.get(key)!r} expected={value!r}"
        for key, value in expected.items()
        if scalars.get(key) != value
    ]
    if mismatches:
        raise SerialTrialError(
            "Firmware response does not match the requested trial: "
            + "; ".join(mismatches)
        )


def read_line(connection: serial.Serial, deadline: float) -> str | None:
    while time.monotonic() < deadline:
        raw = connection.readline()
        if raw:
            try:
                return raw.decode("utf-8").strip("\r\n")
            except UnicodeDecodeError as exc:
                raise SerialTrialError("UART returned invalid UTF-8 data") from exc
    return None


def establish_protocol(
    connection: serial.Serial, expected_ping: str, timeout_s: float
) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        connection.write(b"PING\n")
        connection.flush()
        attempt_deadline = min(deadline, time.monotonic() + 1.0)
        while time.monotonic() < attempt_deadline:
            line = read_line(connection, attempt_deadline)
            if line == expected_ping:
                return line
    raise SerialTrialError(f"ESP32 did not answer with {expected_ping}")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_config(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SerialTrialError(f"Cannot load configuration {path}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run and record the UART half of one split-host ESP32 trial."
    )
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--warmup-count", required=True, type=nonnegative_int)
    parser.add_argument("--settle-s", required=True, type=nonnegative_float)
    parser.add_argument("--window-s", required=True, type=positive_float)
    parser.add_argument("--port", required=True)
    parser.add_argument("--phase", choices=("pilot", "measurement"), default="pilot")
    parser.add_argument("--repeat-index", type=positive_int, default=1)
    parser.add_argument("--execution-order", type=positive_int, default=1)
    parser.add_argument("--notes", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--config", type=Path, default=project_root / "measurement_controls.toml"
    )
    parser.add_argument("--output-root", type=Path)
    parser.set_defaults(project_root=project_root)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.trial_id or any(character.isspace() for character in args.trial_id):
        raise SerialTrialError("Trial ID must be a non-empty token")
    if not args.model or any(character.isspace() for character in args.model):
        raise SerialTrialError("Model name must be a non-empty token")
    for seconds, label in ((args.settle_s, "settle"), (args.window_s, "window")):
        milliseconds = round(seconds * 1000)
        if abs(milliseconds / 1000.0 - seconds) > 1e-9 or milliseconds > 600000:
            raise SerialTrialError(
                f"{label} duration must be whole milliseconds and at most 600 s"
            )
    config = load_config(args.config)
    protocol = int(config["firmware"]["protocol_version"])
    baud = int(config["serial"]["baud"])
    expected_ping = f"pong=firmware:{protocol},models:43,banks:4"
    command = (
        f"RUN {args.trial_id} {args.model} {args.warmup_count} "
        f"{round(args.settle_s * 1000)} {round(args.window_s * 1000)}"
    )
    output_root = args.output_root or (
        args.project_root
        / "results/split_trials/mac"
        / ("pilots" if args.phase == "pilot" else "measurements")
    )
    plan = {
        "trial_id": args.trial_id,
        "model": args.model,
        "precision": "int8",
        "phase": args.phase,
        "repeat_index": args.repeat_index,
        "execution_order": args.execution_order,
        "warmup_count": args.warmup_count,
        "settle_s": args.settle_s,
        "window_s": args.window_s,
        "serial_port": args.port,
        "serial_baud": baud,
        "firmware_command": command,
        "notes": args.notes,
    }
    if args.dry_run:
        print(json.dumps({"status": "dry_run_complete", "plan": plan}, indent=2))
        return

    evidence_dir = output_root / args.trial_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    uart_path = evidence_dir / "raw_uart.csv"
    latency_path = evidence_dir / "invocation_latency.csv"
    summary_path = evidence_dir / "serial_trial_summary.json"
    summary: dict = {
        "schema_version": 1,
        "status": "running",
        "valid_serial_trial": False,
        "started_at_utc": utc_now(),
        "plan": plan,
    }
    uart_rows: list[dict] = []
    failure: Exception | None = None
    try:
        with serial.Serial(
            args.port,
            baud,
            timeout=0.2,
            write_timeout=2.0,
            exclusive=True,
        ) as connection:
            # Do not change DTR or RTS after opening this board. Toggling both
            # lines resets the ESP32-S3 and produces boot-time GPIO edges.
            time.sleep(0.25)
            summary["protocol_handshake"] = establish_protocol(
                connection, expected_ping, 15.0
            )
            connection.reset_input_buffer()
            connection.write((command + "\n").encode("ascii"))
            connection.flush()
            deadline = time.monotonic() + float(config["serial"]["command_timeout_s"])
            inside = False
            while time.monotonic() < deadline:
                line_deadline = min(
                    deadline, time.monotonic() + MAXIMUM_UART_SILENCE_S
                )
                line = read_line(connection, line_deadline)
                if line is None:
                    raise SerialTrialError(
                        "UART produced no complete line for "
                        f"{MAXIMUM_UART_SILENCE_S:.0f} seconds"
                    )
                row = {
                    "received_at_utc": utc_now(),
                    "line": line,
                }
                uart_rows.append(row)
                print(line, flush=True)
                if line == TRIAL_BEGIN:
                    inside = True
                if inside and line == TRIAL_END:
                    break
        parsed = parse_trial([str(row["line"]) for row in uart_rows])
        validate_returned_trial_identity(
            parsed["scalars"], plan, protocol, config["firmware"]
        )
        latency_ms = [row["latency_us"] / 1000.0 for row in parsed["latencies"]]
        results = {
            "successful_inferences": len(latency_ms),
            "failed_inferences": 0,
            "median_invoke_latency_ms": percentile(latency_ms, 50),
            "p95_invoke_latency_ms": percentile(latency_ms, 95),
        }
        write_csv(
            latency_path,
            ["attempt_index", "sequence_index", "latency_us", "success"],
            parsed["latencies"],
        )
        summary.update(
            {
                "status": "complete",
                "valid_serial_trial": True,
                "firmware": parsed["scalars"],
                "phase_boundaries_esp_timer_us": parsed["phases_esp_timer_us"],
                "results": results,
                "completed_at_utc": utc_now(),
            }
        )
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        summary.update(
            {
                "status": "failed",
                "valid_serial_trial": False,
                "failure": f"{type(exc).__name__}: {exc}",
                "completed_at_utc": utc_now(),
            }
        )
    finally:
        if uart_rows:
            write_csv(uart_path, ["received_at_utc", "line"], uart_rows)
        integrity = {}
        for name, path in (("uart", uart_path), ("latency", latency_path)):
            if path.is_file():
                integrity[name] = {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        summary["evidence_integrity"] = integrity
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    print(f"trial_id={args.trial_id}")
    print(f"status={summary['status']}")
    print(f"evidence_directory={evidence_dir}")
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
