#!/usr/bin/env python3
"""Capture INA226 power and the ESP32 active-inference gate on the Pi."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import esp32_power_analysis as power_analysis


EXPECTED_EDGES = ("rising", "falling")


class CaptureError(RuntimeError):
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


def nonnegative_int(value: str) -> int:
    parsed = int(value, 0)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def load_config(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CaptureError(f"Cannot load configuration {path}: {exc}") from exc


def phase_boundaries_from_events(
    events: list[dict], idle_window_ns: int
) -> dict[str, int]:
    if len(events) != 2:
        raise CaptureError(f"Expected two GPIO events, received {len(events)}")
    if idle_window_ns <= 0:
        raise CaptureError("Idle-window duration must be positive")
    observed_edges = tuple(str(event["edge"]) for event in events)
    if observed_edges != EXPECTED_EDGES:
        raise CaptureError(
            f"Unexpected GPIO edge sequence {observed_edges}; expected {EXPECTED_EDGES}"
        )
    timestamps = [int(event["monotonic_ns"]) for event in events]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise CaptureError("GPIO event timestamps are not strictly increasing")
    return {
        "pre_idle_start_ns": timestamps[0] - idle_window_ns,
        "pre_idle_end_ns": timestamps[0],
        "active_start_ns": timestamps[0],
        "active_end_ns": timestamps[1],
        "post_idle_start_ns": timestamps[1],
        "post_idle_end_ns": timestamps[1] + idle_window_ns,
    }


def parse_gpiomon_output(output: str, expected_line: int) -> list[dict]:
    """Parse exact monotonic edge timestamps emitted by gpiomon.

    The requested format is ``edge,seconds,line``. Decimal arithmetic preserves
    all nine fractional timestamp digits instead of routing them through a
    binary floating-point value.
    """

    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) != 2:
        raise CaptureError(
            f"Expected two gpiomon edge records, received {len(lines)}"
        )
    rows: list[dict] = []
    for index, line in enumerate(lines):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            raise CaptureError(f"Malformed gpiomon edge record: {line!r}")
        edge, timestamp_text, line_text = fields
        if edge not in {"rising", "falling"}:
            raise CaptureError(f"Unsupported gpiomon edge type: {edge!r}")
        try:
            timestamp_seconds = Decimal(timestamp_text)
            timestamp_ns_decimal = timestamp_seconds * Decimal(1_000_000_000)
            line_offset = int(line_text, 10)
        except (InvalidOperation, ValueError) as exc:
            raise CaptureError(f"Malformed gpiomon edge record: {line!r}") from exc
        if (
            not timestamp_seconds.is_finite()
            or timestamp_seconds < 0
            or timestamp_ns_decimal != timestamp_ns_decimal.to_integral_value()
        ):
            raise CaptureError(
                f"gpiomon timestamp is not a non-negative whole nanosecond: "
                f"{timestamp_text!r}"
            )
        if line_offset != expected_line:
            raise CaptureError(
                f"gpiomon reported GPIO line {line_offset}; expected {expected_line}"
            )
        rows.append(
            {
                "event_index": index,
                "edge": edge,
                "monotonic_ns": int(timestamp_ns_decimal),
                "line_offset": line_offset,
                # The command-line format does not expose kernel sequence
                # numbers. Exact raw output is retained separately.
                "global_seqno": "",
                "line_seqno": "",
            }
        )
    return rows


def gpiomon_command(executable: str, gpiochip: Path, gpio_line: int) -> list[str]:
    return [
        executable,
        "--chip",
        str(gpiochip),
        "--bias",
        "pull-down",
        "--edges",
        "both",
        "--event-clock",
        "monotonic",
        "--num-events",
        "2",
        "--format",
        "%E,%S,%o",
        str(gpio_line),
    ]


def collect_gpio_monitor(process: subprocess.Popen, timeout_s: float) -> dict:
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate(timeout=5)
    return {
        "timed_out": timed_out,
        "return_code": process.returncode,
        "stdout": stdout,
        "stderr": stderr,
    }


def stop_gpio_monitor(process) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def write_gpio_monitor_output(path: Path, result: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write("[stdout]\n")
        stream.write(str(result.get("stdout", "")))
        if result.get("stdout") and not str(result["stdout"]).endswith("\n"):
            stream.write("\n")
        stream.write("[stderr]\n")
        stream.write(str(result.get("stderr", "")))
        if result.get("stderr") and not str(result["stderr"]).endswith("\n"):
            stream.write("\n")


def start_logger(args, config: dict, power_path: Path, output_path: Path):
    monitor = config["monitor"]
    command = [
        "taskset",
        "-c",
        str(config["measurement_host"]["logger_cpu_affinity"]),
        sys.executable,
        str(args.logger),
        "--output",
        str(power_path),
        "--poll-ms",
        str(monitor["power_poll_interval_ms"]),
        "--aux-ms",
        str(monitor["auxiliary_poll_interval_ms"]),
        "--i2c-bus",
        str(monitor["i2c_bus"]),
        "--i2c-address",
        hex(int(monitor["i2c_address"])),
    ]
    output_stream = output_path.open("x", buffering=1)
    process = subprocess.Popen(
        command,
        stdout=output_stream,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output_stream.close()
            raise CaptureError(f"Power logger exited early with {process.returncode}")
        if power_path.is_file() and power_path.stat().st_size > 0:
            return process, output_stream, command
        time.sleep(0.05)
    process.terminate()
    process.wait(timeout=5)
    output_stream.close()
    raise CaptureError("Power logger did not create its CSV promptly")


def stop_logger(process, output_stream) -> int | None:
    return_code = None
    if process is not None:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                return_code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                return_code = process.wait(timeout=5)
        else:
            return_code = process.returncode
    if output_stream is not None and not output_stream.closed:
        output_stream.close()
    return return_code


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def default_runtime_paths(script_path: Path) -> tuple[Path, Path, Path]:
    script_directory = script_path.resolve().parent
    bundled_config = script_directory / "measurement_controls.toml"
    bundled_logger = script_directory / "measure_esp32_power.py"
    if bundled_config.is_file() and bundled_logger.is_file():
        return script_directory, bundled_config, bundled_logger

    project_root = script_directory.parent
    return (
        project_root,
        project_root / "measurement_controls.toml",
        project_root / "host/measure_esp32_power.py",
    )


def build_parser() -> argparse.ArgumentParser:
    project_root, default_config, default_logger = default_runtime_paths(Path(__file__))
    parser = argparse.ArgumentParser(
        description="Capture the Pi/INA226 half of one split-host ESP32 trial."
    )
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--phase", choices=("pilot", "measurement"), default="pilot")
    parser.add_argument(
        "--window-s",
        required=True,
        type=positive_float,
        help="Duration of each adjacent idle window; match the Mac trial command.",
    )
    parser.add_argument("--event-timeout-s", type=positive_float, default=1800.0)
    parser.add_argument("--logger-trail-s", type=positive_float)
    parser.add_argument("--gpiochip", type=Path)
    parser.add_argument("--gpio-line", type=nonnegative_int)
    parser.add_argument(
        "--config", type=Path, default=default_config
    )
    parser.add_argument(
        "--logger", type=Path, default=default_logger
    )
    parser.add_argument("--output-root", type=Path)
    parser.set_defaults(project_root=project_root)
    return parser


def main() -> None:
    if sys.platform != "linux":
        raise CaptureError("GPIO/INA226 capture must run on the Raspberry Pi")
    args = build_parser().parse_args()
    config = load_config(args.config)
    phase_config = config["phase_signal"]
    monitor = config["monitor"]
    window_ms = round(args.window_s * 1000)
    if (
        abs(window_ms / 1000.0 - args.window_s) > 1e-9
        or window_ms <= 0
        or window_ms > 600000
    ):
        raise CaptureError(
            "Window duration must be whole milliseconds and at most 600 s"
        )
    idle_window_ns = window_ms * 1_000_000
    gpiochip = args.gpiochip or Path(str(phase_config["raspberry_pi_gpiochip"]))
    gpio_line = (
        args.gpio_line
        if args.gpio_line is not None
        else int(phase_config["raspberry_pi_gpio"])
    )
    trail_s = args.logger_trail_s or float(config["trial"]["logger_trail_s"])
    gpiomon = shutil.which("gpiomon")
    if not args.logger.is_file() or not shutil.which("taskset") or not gpiomon:
        raise CaptureError(
            "Power logger, Linux taskset, or the gpiomon utility is unavailable"
        )
    try:
        version_result = subprocess.run(
            [gpiomon, "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError(f"Cannot identify gpiomon: {exc}") from exc
    gpiomon_version = version_result.stdout.splitlines()[0].strip()
    if not gpiomon_version:
        raise CaptureError("gpiomon returned an empty version string")

    output_root = args.output_root or (
        args.project_root
        / "results/split_trials/pi"
        / ("pilots" if args.phase == "pilot" else "measurements")
    )
    evidence_dir = output_root / args.trial_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "power": evidence_dir / "raw_power.csv",
        "logger_output": evidence_dir / "logger_output.txt",
        "gpio": evidence_dir / "gpio_phase_events.csv",
        "gpio_monitor_output": evidence_dir / "gpiomon_output.txt",
        "summary": evidence_dir / "power_capture_summary.json",
    }
    summary: dict = {
        "schema_version": 1,
        "status": "running",
        "valid_power_capture": False,
        "exclusion_reasons": [],
        "warnings": [],
        "started_at_utc": utc_now(),
        "trial_id": args.trial_id,
        "phase": args.phase,
        "idle_window_s": window_ms / 1000.0,
        "measurement_boundary": "ESP32 USB-C input after INA226 shunt",
        "gpio": {
            "chip": str(gpiochip),
            "line_offset": gpio_line,
            "pi_header_pin": int(phase_config["raspberry_pi_header_pin"]),
            "event_clock": "CLOCK_MONOTONIC",
            "expected_edge_sequence": list(EXPECTED_EDGES),
            "signal_semantics": "HIGH only during repeated inference",
            "capture_backend": "gpiomon_cli",
            "capture_executable": gpiomon,
            "capture_version": gpiomon_version,
            "bias": "pull_down",
            "initial_value_validation": "pending_first_edge",
        },
        "calibration": config["calibration"],
    }
    logger_process = None
    logger_stream = None
    gpio_process = None
    gpio_rows: list[dict] = []
    failure: Exception | None = None
    try:
        hwmon = power_analysis.find_ina226_hwmon(
            int(monitor["i2c_bus"]), int(monitor["i2c_address"])
        )
        monitor_start = power_analysis.read_monitor_state(hwmon)
        power_analysis.validate_monitor_state(monitor_start, monitor)
        summary["monitor_state_start"] = monitor_start

        monitor_command = gpiomon_command(gpiomon, gpiochip, gpio_line)
        gpio_process = subprocess.Popen(
            monitor_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        summary["gpio_monitor_command"] = monitor_command
        # Allow gpiomon to acquire the line before announcing readiness. The
        # actual trial is not started until the operator sees capture_ready.
        time.sleep(0.1)
        if gpio_process.poll() is not None:
            monitor_result = collect_gpio_monitor(gpio_process, 1.0)
            gpio_process = None
            write_gpio_monitor_output(paths["gpio_monitor_output"], monitor_result)
            raise CaptureError(
                "gpiomon exited before capture readiness: "
                + str(monitor_result["stderr"]).strip()
            )
        logger_process, logger_stream, logger_command = start_logger(
            args, config, paths["power"], paths["logger_output"]
        )
        summary["logger_command"] = logger_command
        print("capture_ready=true", flush=True)
        print(
            "next_action=run_the_matching_Mac_serial_trial_now",
            flush=True,
        )
        monitor_result = collect_gpio_monitor(gpio_process, args.event_timeout_s)
        gpio_process = None
        write_gpio_monitor_output(paths["gpio_monitor_output"], monitor_result)
        summary["gpio_monitor_return_code"] = monitor_result["return_code"]
        if monitor_result["timed_out"]:
            raise CaptureError("Timed out waiting for two GPIO active-gate edges")
        if monitor_result["return_code"] != 0:
            raise CaptureError(
                "gpiomon failed: " + str(monitor_result["stderr"]).strip()
            )
        if str(monitor_result["stderr"]).strip():
            raise CaptureError(
                "gpiomon produced unexpected stderr: "
                + str(monitor_result["stderr"]).strip()
            )
        gpio_rows = parse_gpiomon_output(
            str(monitor_result["stdout"]), gpio_line
        )
        # Validate the complete active-gate shape before treating the falling
        # edge as the start of a usable post-idle interval.
        phase_boundaries_from_events(gpio_rows, idle_window_ns)
        summary["gpio"]["initial_value_validation"] = (
            "inferred_inactive_from_required_first_rising_edge"
        )
        # The falling edge marks active end. Keep logging through the complete
        # adjacent post-idle window and a small bracketing trail.
        time.sleep(window_ms / 1000.0 + trail_s)

        logger_return_code = stop_logger(logger_process, logger_stream)
        logger_process = None
        logger_stream = None
        if logger_return_code != 0:
            raise CaptureError(f"Power logger exited with {logger_return_code}")

        boundaries = phase_boundaries_from_events(gpio_rows, idle_window_ns)
        analyzed_power = power_analysis.analyze_power_log(
            paths["power"], boundaries, float(monitor["update_interval_actual_ms"])
        )
        pre = analyzed_power["phases"]["pre_idle"]
        active = analyzed_power["phases"]["active"]
        post = analyzed_power["phases"]["post_idle"]
        matched_idle_power_mw = (pre["mean_power_mW"] + post["mean_power_mW"]) / 2
        idle_drift_pct = (
            100.0
            * (post["mean_power_mW"] - pre["mean_power_mW"])
            / pre["mean_power_mW"]
        )
        matched_idle_energy_uj = (
            matched_idle_power_mw * active["duration_s"] * 1000.0
        )
        net_energy_uj = active["energy_uJ"] - matched_idle_energy_uj
        if analyzed_power["power_read_errors"]:
            summary["exclusion_reasons"].append(
                f"power_read_errors={analyzed_power['power_read_errors']}"
            )
        if analyzed_power["auxiliary_read_errors"]:
            summary["warnings"].append(
                f"auxiliary_read_errors={analyzed_power['auxiliary_read_errors']}"
            )
        results = {
            "pre_idle_power_mW": pre["mean_power_mW"],
            "post_idle_power_mW": post["mean_power_mW"],
            "matched_idle_power_mW": matched_idle_power_mw,
            "idle_power_drift_pct": idle_drift_pct,
            "inference_window_energy_uJ": active["energy_uJ"],
            "matched_idle_energy_for_active_window_uJ": matched_idle_energy_uj,
            "net_inference_window_energy_uJ": net_energy_uj,
        }
        monitor_end = power_analysis.read_monitor_state(hwmon)
        power_analysis.validate_monitor_state(monitor_end, monitor)
        summary.update(
            {
                "status": "complete",
                "valid_power_capture": not summary["exclusion_reasons"],
                "monitor_state_end": monitor_end,
                "phase_boundaries_host_monotonic_ns": boundaries,
                "power_analysis": analyzed_power,
                "results": results,
                "completed_at_utc": utc_now(),
            }
        )
        write_csv(
            paths["gpio"],
            [
                "event_index",
                "edge",
                "monotonic_ns",
                "line_offset",
                "global_seqno",
                "line_seqno",
            ],
            gpio_rows,
        )
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        summary.update(
            {
                "status": "failed",
                "valid_power_capture": False,
                "failure": f"{type(exc).__name__}: {exc}",
                "completed_at_utc": utc_now(),
            }
        )
    finally:
        stop_gpio_monitor(gpio_process)
        stop_logger(logger_process, logger_stream)
        if gpio_rows and not paths["gpio"].exists():
            write_csv(
                paths["gpio"],
                [
                    "event_index",
                    "edge",
                    "monotonic_ns",
                    "line_offset",
                    "global_seqno",
                    "line_seqno",
                ],
                gpio_rows,
            )
        integrity = {}
        for name, path in paths.items():
            if name != "summary" and path.is_file():
                integrity[name] = {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        summary["evidence_integrity"] = integrity
        paths["summary"].write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    print(f"trial_id={args.trial_id}")
    print(f"status={summary['status']}")
    print(f"evidence_directory={evidence_dir}")
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
