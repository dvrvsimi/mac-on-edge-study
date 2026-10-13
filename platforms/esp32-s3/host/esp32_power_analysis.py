#!/usr/bin/env python3
"""INA226 discovery, validation, and phase-energy calculations."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


MEASURED_PHASES = ("pre_idle", "active", "post_idle")


class PowerAnalysisError(RuntimeError):
    pass


def find_ina226_hwmon(i2c_bus: int, i2c_address: int) -> Path:
    device = Path(f"/sys/bus/i2c/devices/{i2c_bus}-{i2c_address:04x}")
    hwmons = list((device / "hwmon").glob("hwmon*"))
    if len(hwmons) != 1 or (hwmons[0] / "name").read_text().strip() != "ina226":
        raise PowerAnalysisError(
            f"Expected exactly one INA226 at I2C {i2c_bus}-0x{i2c_address:02x}"
        )
    return hwmons[0]


def read_monitor_state(hwmon: Path) -> dict:
    try:
        return {
            "hwmon_path": str(hwmon.resolve()),
            "name": (hwmon / "name").read_text().strip(),
            "update_interval_ms": int((hwmon / "update_interval").read_text().strip()),
            "shunt_resistor_uohm": int(
                (hwmon / "shunt_resistor").read_text().strip()
            ),
        }
    except (OSError, ValueError) as exc:
        raise PowerAnalysisError(
            f"Cannot read INA226 state from {hwmon}: {exc}"
        ) from exc


def validate_monitor_state(state: dict, config: dict) -> None:
    expected_interval = int(config["update_interval_actual_ms"])
    expected_shunt = int(config["shunt_resistor_uohm"])
    mismatches = []
    if state["name"] != "ina226":
        mismatches.append(f"name={state['name']}")
    if state["update_interval_ms"] != expected_interval:
        mismatches.append(
            f"update_interval_ms={state['update_interval_ms']} "
            f"expected={expected_interval}"
        )
    if state["shunt_resistor_uohm"] != expected_shunt:
        mismatches.append(
            f"shunt_resistor_uohm={state['shunt_resistor_uohm']} "
            f"expected={expected_shunt}"
        )
    if mismatches:
        raise PowerAnalysisError(
            "INA226 configuration mismatch: " + "; ".join(mismatches)
        )


def interpolate_segment(
    timestamps_ns: np.ndarray,
    powers_w: np.ndarray,
    start_ns: int,
    end_ns: int,
) -> tuple[float, int]:
    if end_ns <= start_ns:
        raise PowerAnalysisError("Measured phase has non-positive duration")
    if timestamps_ns[0] > start_ns or timestamps_ns[-1] < end_ns:
        raise PowerAnalysisError("Power log does not bracket a measured phase")
    inside = (timestamps_ns > start_ns) & (timestamps_ns < end_ns)
    segment_times = np.concatenate(
        ([start_ns], timestamps_ns[inside], [end_ns])
    ).astype(np.float64)
    segment_powers = np.concatenate(
        (
            [np.interp(start_ns, timestamps_ns, powers_w)],
            powers_w[inside],
            [np.interp(end_ns, timestamps_ns, powers_w)],
        )
    )
    energy_j = float(
        np.sum(
            (segment_powers[:-1] + segment_powers[1:])
            * 0.5
            * np.diff(segment_times)
            / 1_000_000_000.0
        )
    )
    return energy_j, len(segment_times)


def analyze_power_log(path: Path, boundaries: dict[str, int], monitor_ms: float) -> dict:
    timestamps: list[int] = []
    powers: list[float] = []
    bus_values: list[float] = []
    power_errors = 0
    auxiliary_errors = 0
    measured_start = boundaries["pre_idle_start_ns"]
    measured_end = boundaries["post_idle_end_ns"]
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "monotonic_ns",
            "power_W",
            "power_read_error",
            "bus_voltage_V",
            "aux_refreshed",
            "aux_monotonic_ns",
            "aux_read_error",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise PowerAnalysisError("ESP32 power log has an unexpected schema")
        for row in reader:
            row_time = int(row["monotonic_ns"]) if row["monotonic_ns"] else None
            inside = row_time is not None and measured_start <= row_time <= measured_end
            if row["power_read_error"]:
                if inside:
                    power_errors += 1
            elif row["power_W"] and row_time is not None:
                power = float(row["power_W"])
                if not math.isfinite(power) or power < 0:
                    raise PowerAnalysisError("Power log contains invalid power")
                timestamps.append(row_time)
                powers.append(power)
            else:
                raise PowerAnalysisError(
                    "Power row contains neither a value nor an error"
                )
            if row["aux_read_error"] and inside:
                auxiliary_errors += 1
            if row["aux_refreshed"] == "1" and row["aux_monotonic_ns"]:
                aux_time = int(row["aux_monotonic_ns"])
                if measured_start <= aux_time <= measured_end and row["bus_voltage_V"]:
                    bus = float(row["bus_voltage_V"])
                    if not math.isfinite(bus):
                        raise PowerAnalysisError(
                            "Power log contains invalid bus voltage"
                        )
                    bus_values.append(bus)

    timestamp_array = np.asarray(timestamps, dtype=np.int64)
    power_array = np.asarray(powers, dtype=np.float64)
    if len(timestamp_array) < 2 or np.any(np.diff(timestamp_array) <= 0):
        raise PowerAnalysisError("Power log has too few ordered valid observations")
    first = max(int(np.searchsorted(timestamp_array, measured_start)) - 1, 0)
    last = min(
        int(np.searchsorted(timestamp_array, measured_end, side="right")),
        len(timestamp_array) - 1,
    )
    relevant = timestamp_array[first : last + 1]
    if relevant[0] > measured_start or relevant[-1] < measured_end:
        raise PowerAnalysisError("Power log does not bracket the complete measurement")
    gaps_ms = np.diff(relevant).astype(np.float64) / 1_000_000.0
    phases = {}
    for phase in MEASURED_PHASES:
        start = boundaries[f"{phase}_start_ns"]
        end = boundaries[f"{phase}_end_ns"]
        energy_j, points = interpolate_segment(
            timestamp_array, power_array, start, end
        )
        duration_s = (end - start) / 1_000_000_000.0
        phases[phase] = {
            "duration_s": duration_s,
            "energy_uJ": energy_j * 1_000_000.0,
            "mean_power_mW": energy_j / duration_s * 1000.0,
            "integration_point_count": points,
        }
    return {
        "valid_power_observation_count": len(relevant),
        "power_read_errors": power_errors,
        "auxiliary_read_errors": auxiliary_errors,
        "maximum_power_poll_gap_ms": float(np.max(gaps_ms)),
        "mean_power_poll_gap_ms": float(np.mean(gaps_ms)),
        "p95_power_poll_gap_ms": float(np.percentile(gaps_ms, 95)),
        "power_poll_gaps_over_monitor_interval": int(np.sum(gaps_ms > monitor_ms)),
        "minimum_bus_voltage_V": min(bus_values) if bus_values else None,
        "phases": phases,
    }
