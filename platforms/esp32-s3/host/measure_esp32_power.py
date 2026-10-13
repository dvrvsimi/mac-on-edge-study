#!/usr/bin/env python3
"""Record INA226 measurements for an externally powered ESP32 trial."""

from __future__ import annotations

import argparse
import csv
import math
import signal
import time
from pathlib import Path


STOP_REQUESTED = False


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value, 0)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return number


def read_number(path: Path, divisor: float = 1.0) -> float:
    value = float(path.read_text(encoding="utf-8").strip()) / divisor
    if not math.isfinite(value):
        raise ValueError(f"non-finite numeric value read from {path}")
    return value


def error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def request_stop(_signum: int, _frame: object) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Record timestamped INA226 power for an ESP32. The Raspberry Pi "
            "running this logger is the measurement host, not the measured target."
        )
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration", type=positive_float)
    parser.add_argument("--poll-ms", required=True, type=positive_float)
    parser.add_argument("--aux-ms", required=True, type=positive_float)
    parser.add_argument("--i2c-bus", required=True, type=nonnegative_int)
    parser.add_argument("--i2c-address", required=True, type=nonnegative_int)
    args = parser.parse_args()

    device_path = Path(
        f"/sys/bus/i2c/devices/{args.i2c_bus}-{args.i2c_address:04x}/hwmon"
    )
    hwmons = list(device_path.glob("hwmon*"))
    if len(hwmons) != 1 or (hwmons[0] / "name").read_text().strip() != "ina226":
        raise RuntimeError(
            "Expected exactly one INA226 hwmon device at "
            f"I2C {args.i2c_bus}-0x{args.i2c_address:02x}"
        )
    hwmon = hwmons[0]
    paths = {
        "shunt": hwmon / "in0_input",
        "bus": hwmon / "in1_input",
        "current": hwmon / "curr1_input",
        "power": hwmon / "power1_input",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise RuntimeError(f"Missing INA226 {label} input: {path}")

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing log: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    fields = [
        "sample_index",
        "monotonic_ns",
        "utc_ns",
        "power_W",
        "power_read_duration_ns",
        "power_read_error",
        "shunt_voltage_mV",
        "bus_voltage_V",
        "current_A",
        "aux_refreshed",
        "aux_monotonic_ns",
        "aux_read_error",
    ]
    poll_ns = round(args.poll_ms * 1_000_000)
    aux_interval_ns = round(args.aux_ms * 1_000_000)
    duration_ns = (
        round(args.duration * 1_000_000_000) if args.duration is not None else None
    )
    shunt = None
    bus = None
    current = None
    rows: list[dict[str, object]] = []
    valid_power_reads = 0
    power_errors = 0
    aux_errors = 0

    # Create and flush the header before acquisition so the capture controller
    # can detect that the logger is armed. Keep timed samples in RAM until the
    # logger stops: writing CSV rows inside the polling loop can block on the
    # Pi's SD card and introduce artificial gaps between INA226 reads.
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()

    start_ns = time.monotonic_ns()
    stop_ns = start_ns + duration_ns if duration_ns is not None else None
    next_poll_ns = start_ns
    next_aux_read_ns = start_ns

    while not STOP_REQUESTED:
        now_ns = time.monotonic_ns()
        if stop_ns is not None and now_ns >= stop_ns:
            break
        if now_ns < next_poll_ns:
            time.sleep((next_poll_ns - now_ns) / 1_000_000_000)
        if STOP_REQUESTED:
            break
        if stop_ns is not None and time.monotonic_ns() >= stop_ns:
            break

        power_started_ns = time.monotonic_ns()
        power = None
        power_error = ""
        try:
            power = read_number(paths["power"], 1_000_000.0)
            valid_power_reads += 1
        except (OSError, ValueError) as exc:
            power_errors += 1
            power_error = error_text(exc)
        power_timestamp_ns = time.monotonic_ns()
        utc_timestamp_ns = time.time_ns()

        aux_refreshed = 0
        aux_timestamp_ns = None
        aux_error = ""
        if power_timestamp_ns >= next_aux_read_ns:
            try:
                refreshed_shunt = read_number(paths["shunt"])
                refreshed_bus = read_number(paths["bus"], 1000.0)
                refreshed_current = read_number(paths["current"], 1000.0)
                aux_timestamp_ns = time.monotonic_ns()
                shunt = refreshed_shunt
                bus = refreshed_bus
                current = refreshed_current
                aux_refreshed = 1
            except (OSError, ValueError) as exc:
                aux_errors += 1
                aux_error = error_text(exc)
            next_aux_read_ns = time.monotonic_ns() + aux_interval_ns

        rows.append(
            {
                "sample_index": len(rows),
                "monotonic_ns": power_timestamp_ns,
                "utc_ns": utc_timestamp_ns,
                "power_W": power,
                "power_read_duration_ns": power_timestamp_ns - power_started_ns,
                "power_read_error": power_error,
                "shunt_voltage_mV": shunt,
                "bus_voltage_V": bus,
                "current_A": current,
                "aux_refreshed": aux_refreshed,
                "aux_monotonic_ns": aux_timestamp_ns,
                "aux_read_error": aux_error,
            }
        )
        completed_ns = time.monotonic_ns()
        next_poll_ns += poll_ns
        if next_poll_ns <= completed_ns:
            next_poll_ns = completed_ns + poll_ns

    with args.output.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writerows(rows)
        stream.flush()

    print(f"raw_log={args.output}")
    print(f"rows={len(rows)}")
    print(f"valid_power_reads={valid_power_reads}")
    print(f"power_read_errors={power_errors}")
    print(f"aux_read_errors={aux_errors}")
    print(f"stop_reason={'signal' if STOP_REQUESTED else 'duration'}")


if __name__ == "__main__":
    main()
