#!/usr/bin/env python3
"""Record raw INA226 and Raspberry Pi state using monotonic timestamps."""

import argparse
import csv
import math
import time
from pathlib import Path


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return number


def nonnegative_int(value):
    number = int(value, 0)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return number


def read_number(path, divisor=1.0):
    value = float(path.read_text().strip()) / divisor
    if not math.isfinite(value):
        raise ValueError(f"non-finite numeric value read from {path}")
    return value


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser(
        description="Record timestamped INA226 power and Raspberry Pi state."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration", required=True, type=positive_float)
    parser.add_argument("--poll-ms", required=True, type=positive_float)
    parser.add_argument("--aux-ms", required=True, type=positive_float)
    parser.add_argument("--platform-ms", required=True, type=positive_float)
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
        "temperature": Path("/sys/class/thermal/thermal_zone0/temp"),
        "frequency": Path(
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq"
        ),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise RuntimeError(f"Missing {label} input: {path}")

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing log: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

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
        "temperature_C",
        "cpu_frequency_khz",
        "platform_refreshed",
        "platform_monotonic_ns",
        "platform_read_error",
    ]

    poll_ns = round(args.poll_ms * 1_000_000)
    aux_interval_ns = round(args.aux_ms * 1_000_000)
    duration_ns = round(args.duration * 1_000_000_000)
    platform_interval_ns = round(args.platform_ms * 1_000_000)

    shunt = None
    bus = None
    current = None
    temperature = None
    frequency = None

    rows_written = 0
    valid_power_reads = 0
    power_errors = 0
    aux_errors = 0
    platform_errors = 0

    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        start_ns = time.monotonic_ns()
        stop_ns = start_ns + duration_ns
        next_poll_ns = start_ns
        next_aux_read_ns = start_ns
        next_platform_read_ns = start_ns

        while True:
            now_ns = time.monotonic_ns()
            if now_ns >= stop_ns:
                break
            if now_ns < next_poll_ns:
                time.sleep((next_poll_ns - now_ns) / 1_000_000_000)
            if time.monotonic_ns() >= stop_ns:
                break

            # Power is the primary energy channel. Read it before any slower
            # auxiliary/platform inputs, then timestamp it immediately.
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

            platform_refreshed = 0
            platform_timestamp_ns = None
            platform_error = ""
            if power_timestamp_ns >= next_platform_read_ns:
                try:
                    refreshed_temperature = read_number(
                        paths["temperature"], 1000.0
                    )
                    refreshed_frequency = int(read_number(paths["frequency"]))
                    platform_timestamp_ns = time.monotonic_ns()
                    temperature = refreshed_temperature
                    frequency = refreshed_frequency
                    platform_refreshed = 1
                except (OSError, ValueError) as exc:
                    platform_errors += 1
                    platform_error = error_text(exc)
                next_platform_read_ns = time.monotonic_ns() + platform_interval_ns

            writer.writerow(
                {
                    "sample_index": rows_written,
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
                    "temperature_C": temperature,
                    "cpu_frequency_khz": frequency,
                    "platform_refreshed": platform_refreshed,
                    "platform_monotonic_ns": platform_timestamp_ns,
                    "platform_read_error": platform_error,
                }
            )
            rows_written += 1

            completed_ns = time.monotonic_ns()
            next_poll_ns += poll_ns
            if next_poll_ns <= completed_ns:
                next_poll_ns = completed_ns + poll_ns

    print(f"raw_log={args.output}")
    print(f"rows={rows_written}")
    print(f"valid_power_reads={valid_power_reads}")
    print(f"power_read_errors={power_errors}")
    print(f"aux_read_errors={aux_errors}")
    print(f"platform_read_errors={platform_errors}")


if __name__ == "__main__":
    main()
