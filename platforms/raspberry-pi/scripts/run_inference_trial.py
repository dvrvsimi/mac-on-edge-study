#!/usr/bin/env python3
"""Run one controlled Raspberry Pi LiteRT inference-energy trial.

The runner orchestrates the existing raw power logger. It does not alter CPU,
cooling, power-monitor, or operating-system settings. Pilot trials create raw
evidence without entering the formal trial register. Formal trials append one
row, including failed attempts, to the current 32-field register.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np


REGISTER_FIELDS = [
    "trial_id",
    "model",
    "precision",
    "repeat_index",
    "execution_order",
    "trial_start_utc",
    "successful_inferences",
    "failed_inferences",
    "pre_idle_duration_s",
    "inference_window_duration_s",
    "post_idle_duration_s",
    "inference_window_energy_uJ",
    "pre_idle_power_mW",
    "post_idle_power_mW",
    "idle_power_drift_pct",
    "net_energy_per_inference_uJ",
    "median_invoke_latency_ms",
    "p95_invoke_latency_ms",
    "minimum_bus_voltage_V",
    "temperature_start_C",
    "temperature_end_C",
    "cpu_frequency_khz_start",
    "cpu_frequency_khz_end",
    "throttled_flags_start_hex",
    "throttled_flags_end_hex",
    "maximum_power_poll_gap_ms",
    "power_poll_gaps_over_monitor_interval",
    "logger_read_errors",
    "valid_trial",
    "exclusion_reason",
    "trial_evidence_directory",
    "measurement_notes",
]

LATENCY_FIELDS = [
    "attempt_index",
    "input_sequence_index",
    "invoke_start_monotonic_ns",
    "invoke_end_monotonic_ns",
    "invoke_latency_ns",
    "invoke_succeeded",
    "error",
]

PHASE_FIELDS = ["event", "monotonic_ns", "utc_ns"]
TRIAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class TrialError(RuntimeError):
    """A failure that makes the attempted trial unusable."""


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be a finite number greater than zero")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("value must be a finite non-negative number")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return number


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_row_sha256(row: dict) -> str:
    payload = json.dumps(
        [str(row.get(field, "")) for field in REGISTER_FIELDS],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def input_sequence_sha256(inputs: np.ndarray) -> str:
    array = np.ascontiguousarray(inputs)
    digest = hashlib.sha256()
    digest.update(b"edge-energy-input-sequence-v1\0")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(
        json.dumps(list(array.shape), separators=(",", ":")).encode("ascii")
    )
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise TrialError(f"Cannot read JSON {path}: {exc}") from exc


def load_config(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise TrialError(f"Cannot read TOML configuration {path}: {exc}") from exc


def validate_config(config: dict) -> None:
    """Reject unknown, incomplete, contradictory or unsupported configuration."""

    expected_keys = {
        "host": {
            "wifi_interface", "required_wifi_radio_state",
            "required_wifi_interface_operstate", "network_policy",
        },
        "artifacts": {
            "model_directory", "tflite_manifest", "input_manifest",
            "deployment_report", "smoke_script", "runner_script", "logger_script",
            "session_controller_script", "host_preparation_script",
            "formal_schedule", "trial_template",
            "require_manifest_hash_match",
        },
        "runtime": {
            "implementation", "version", "backend", "threads",
            "inference_cpu_affinity", "logger_cpu_affinity", "cpu_governor",
            "cpu_frequency_khz", "timebase",
        },
        "monitor": {
            "model", "driver", "i2c_bus", "i2c_address",
            "require_address_confirmation_before_activation",
            "shunt_resistor_uohm", "update_interval_requested_ms",
            "update_interval_actual_ms", "require_update_interval_readback",
            "require_external_calibration", "external_calibration_performed",
            "absolute_energy_traceable", "raw_power_source",
            "raw_voltage_source", "raw_current_source",
            "sensor_poll_interval_ms",
            "auxiliary_voltage_current_poll_interval_ms",
            "platform_poll_interval_ms", "current_scale_policy",
            "zero_current_characterization_performed", "zero_current_offset_mA",
            "current_offset_applied", "zero_offset_policy",
            "require_zero_offset_disclosure", "require_reference_voltage_check",
            "reference_voltage_check_status", "calibration_grounding_status",
        },
        "trial": {
            "idle_match_policy", "logger_lead_s", "logger_trail_s",
            "logger_overrun_margin_s", "require_raw_power_log",
            "require_raw_latency_log", "require_sample_timestamps",
            "require_randomized_trial_order", "energy_integration_method",
            "net_energy_formula", "per_inference_formula",
            "require_pre_and_post_idle", "require_input_sequence_sha256",
            "require_invocation_failure_count",
        },
        "validity": {
            "require_throttled_start_hex", "require_throttled_end_hex",
            "require_governor_match", "require_frequency_match",
            "require_affinity_match", "require_complete_power_samples",
            "temperature_start_policy", "temperature_start_max_c",
            "temperature_end_max_c", "max_abs_idle_power_drift_pct",
            "max_power_poll_gap_ms", "max_auxiliary_poll_gap_ms",
            "max_platform_poll_gap_ms",
            "require_zero_measured_auxiliary_errors",
            "require_zero_measured_platform_errors", "minimum_bus_voltage_v",
        },
        "cooling": {
            "configuration", "pretrial_max_c", "stable_duration_s",
            "poll_interval_s", "maximum_wait_s",
        },
        "pilot_required": {
            "temperature_start_policy", "cooling_configuration",
            "settle_duration_s", "active_batch_target_s", "warmup_count",
            "shunt_value_policy", "pilot_current_range_for_ti_error_tool",
        },
        "analysis": {
            "status", "primary_outcome", "primary_predictor",
            "primary_competing_predictor", "primary_scale", "primary_model",
            "confidence_interval_method", "primary_pair_multiplicity",
            "sensitivity_pair_multiplicity", "primary_pair_count",
            "sensitivity_pair_count", "trial_repeat_policy",
            "invalid_trial_policy", "failed_deployment_policy",
            "negative_net_energy_policy",
            "minimum_valid_trials_for_condition_summary",
            "exploratory_scale_sensitivity",
        },
    }
    top_level = {"schema_version", *expected_keys}
    if set(config) != top_level:
        raise TrialError(
            f"Configuration top-level keys differ: observed={sorted(config)}, "
            f"expected={sorted(top_level)}"
        )
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise TrialError("Unsupported measurement configuration schema_version")
    for name, keys in expected_keys.items():
        section = config[name]
        if not isinstance(section, dict) or set(section) != keys:
            observed = sorted(section) if isinstance(section, dict) else type(section).__name__
            raise TrialError(
                f"Configuration [{name}] keys differ: observed={observed}, "
                f"expected={sorted(keys)}"
            )

    def require_bool(section: str, key: str, expected: bool | None = None) -> bool:
        value = config[section][key]
        if type(value) is not bool or (expected is not None and value is not expected):
            detail = "boolean" if expected is None else repr(expected)
            raise TrialError(f"Configuration {section}.{key} must be {detail}")
        return value

    def require_number(
        section: str, key: str, *, minimum: float | None = None,
        maximum: float | None = None, integer: bool = False,
    ) -> float:
        value = config[section][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrialError(f"Configuration {section}.{key} must be numeric")
        if integer and type(value) is not int:
            raise TrialError(f"Configuration {section}.{key} must be an integer")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise TrialError(f"Configuration {section}.{key} must be finite")
        if minimum is not None and numeric < minimum:
            raise TrialError(f"Configuration {section}.{key} is below {minimum}")
        if maximum is not None and numeric > maximum:
            raise TrialError(f"Configuration {section}.{key} exceeds {maximum}")
        return numeric

    def require_text(section: str, key: str, expected: str | None = None) -> str:
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise TrialError(f"Configuration {section}.{key} must be non-empty text")
        if expected is not None and value != expected:
            raise TrialError(
                f"Configuration {section}.{key} must be {expected!r}, got {value!r}"
            )
        return value

    host = config["host"]
    require_text("host", "wifi_interface")
    require_text("host", "required_wifi_radio_state", "disabled")
    require_text("host", "required_wifi_interface_operstate", "down")
    require_text("host", "network_policy")

    for key in (
        "model_directory", "tflite_manifest", "input_manifest",
        "deployment_report", "smoke_script", "runner_script", "logger_script",
        "session_controller_script", "host_preparation_script",
        "formal_schedule", "trial_template",
    ):
        value = Path(require_text("artifacts", key))
        if value.is_absolute() or ".." in value.parts:
            raise TrialError(f"Configuration artifacts.{key} must be a safe relative path")
    require_bool("artifacts", "require_manifest_hash_match", True)

    require_text("runtime", "implementation", "ai-edge-litert")
    require_text("runtime", "version")
    require_text("runtime", "backend", "XNNPACK")
    if require_number("runtime", "threads", minimum=1, integer=True) != 1:
        raise TrialError("Only the frozen one-thread runtime is supported")
    affinities = []
    for key in ("inference_cpu_affinity", "logger_cpu_affinity"):
        value = config["runtime"][key]
        if (
            not isinstance(value, list) or not value
            or any(type(cpu) is not int or cpu < 0 for cpu in value)
            or len(value) != len(set(value))
        ):
            raise TrialError(f"Configuration runtime.{key} is not a CPU list")
        affinities.append(set(value))
    if affinities[0] & affinities[1]:
        raise TrialError("Inference and logger CPU affinities overlap")
    require_text("runtime", "cpu_governor", "performance")
    require_number("runtime", "cpu_frequency_khz", minimum=1, integer=True)
    require_text("runtime", "timebase", "CLOCK_MONOTONIC")

    require_text("monitor", "model", "INA226")
    require_text("monitor", "driver", "ina2xx")
    require_number("monitor", "i2c_bus", minimum=0, maximum=255, integer=True)
    require_number("monitor", "i2c_address", minimum=0x03, maximum=0x77, integer=True)
    require_bool("monitor", "require_address_confirmation_before_activation", True)
    require_number("monitor", "shunt_resistor_uohm", minimum=1, integer=True)
    requested_update = require_number(
        "monitor", "update_interval_requested_ms", minimum=1, integer=True
    )
    actual_update = require_number(
        "monitor", "update_interval_actual_ms", minimum=1, integer=True
    )
    if requested_update != actual_update:
        raise TrialError("Requested and actual monitor update intervals differ")
    require_bool("monitor", "require_update_interval_readback", True)
    for key in (
        "require_external_calibration", "external_calibration_performed",
        "absolute_energy_traceable", "current_offset_applied",
        "zero_current_characterization_performed", "require_zero_offset_disclosure",
        "require_reference_voltage_check",
    ):
        require_bool("monitor", key)
    require_number("monitor", "zero_current_offset_mA")
    for key in (
        "raw_power_source", "raw_voltage_source", "raw_current_source",
        "current_scale_policy", "zero_offset_policy",
        "reference_voltage_check_status", "calibration_grounding_status",
    ):
        require_text("monitor", key)
    require_text("monitor", "raw_power_source", "power1_input")
    require_text("monitor", "raw_voltage_source", "in1_input")
    require_text("monitor", "raw_current_source", "curr1_input")
    sensor_poll = require_number("monitor", "sensor_poll_interval_ms", minimum=0.001)
    auxiliary_poll = require_number(
        "monitor", "auxiliary_voltage_current_poll_interval_ms", minimum=0.001
    )
    platform_poll = require_number(
        "monitor", "platform_poll_interval_ms", minimum=0.001
    )

    required_trial_text = {
        "idle_match_policy": "same_duration_immediately_adjacent",
        "energy_integration_method": "trapezoidal_power_over_actual_monotonic_timestamps",
        "net_energy_formula": "active_energy - adjacent_idle_power * active_duration",
        "per_inference_formula": "net_energy / successful_inference_count",
    }
    for key, expected in required_trial_text.items():
        require_text("trial", key, expected)
    for key in ("logger_lead_s", "logger_trail_s", "logger_overrun_margin_s"):
        require_number("trial", key, minimum=0.001)
    for key in (
        "require_raw_power_log", "require_raw_latency_log",
        "require_sample_timestamps", "require_randomized_trial_order",
        "require_pre_and_post_idle", "require_input_sequence_sha256",
        "require_invocation_failure_count",
    ):
        require_bool("trial", key, True)

    validity = config["validity"]
    for key in ("require_throttled_start_hex", "require_throttled_end_hex"):
        value = require_text("validity", key).lower()
        if not re.fullmatch(r"0x[0-9a-f]+", value):
            raise TrialError(f"Configuration validity.{key} is not hexadecimal")
    for key in (
        "require_governor_match", "require_frequency_match",
        "require_affinity_match", "require_complete_power_samples",
        "require_zero_measured_auxiliary_errors",
        "require_zero_measured_platform_errors",
    ):
        require_bool("validity", key, True)
    require_text(
        "validity", "temperature_start_policy", "upper_bound_only; no lower bound"
    )
    start_max = require_number("validity", "temperature_start_max_c")
    end_max = require_number("validity", "temperature_end_max_c")
    if end_max < start_max:
        raise TrialError("End-temperature ceiling is below the start ceiling")
    require_number("validity", "max_abs_idle_power_drift_pct", minimum=0)
    power_gap = require_number("validity", "max_power_poll_gap_ms", minimum=0.001)
    auxiliary_gap = require_number(
        "validity", "max_auxiliary_poll_gap_ms", minimum=0.001
    )
    platform_gap = require_number(
        "validity", "max_platform_poll_gap_ms", minimum=0.001
    )
    require_number("validity", "minimum_bus_voltage_v", minimum=0.001)
    if power_gap < actual_update or auxiliary_gap < auxiliary_poll or platform_gap < platform_poll:
        raise TrialError("A validity gap limit is shorter than its source interval")
    if sensor_poll > power_gap:
        raise TrialError("Power polling request exceeds the maximum permitted gap")

    cooling_max = require_number("cooling", "pretrial_max_c")
    require_number("cooling", "stable_duration_s", minimum=0.001)
    require_number("cooling", "poll_interval_s", minimum=0.001)
    require_number("cooling", "maximum_wait_s", minimum=0.001)
    require_text("cooling", "configuration")
    if cooling_max > start_max:
        raise TrialError("Cooling threshold exceeds the trial start-temperature ceiling")

    pilot = config["pilot_required"]
    require_text(
        "pilot_required", "temperature_start_policy",
        "upper_bound_only_at_or_below_55_C",
    )
    for key in (
        "cooling_configuration", "shunt_value_policy",
        "pilot_current_range_for_ti_error_tool",
    ):
        require_text("pilot_required", key)
    require_number("pilot_required", "settle_duration_s", minimum=0)
    require_number("pilot_required", "active_batch_target_s", minimum=0.001)
    require_number("pilot_required", "warmup_count", minimum=0, integer=True)

    analysis = config["analysis"]
    for key in expected_keys["analysis"] - {
        "primary_pair_count", "sensitivity_pair_count",
        "minimum_valid_trials_for_condition_summary",
    }:
        require_text("analysis", key)
    require_text("analysis", "status", "frozen_before_restarted_formal_measurement")
    if require_number("analysis", "primary_pair_count", minimum=1, integer=True) != 2:
        raise TrialError("Primary pair count must be two")
    if require_number("analysis", "sensitivity_pair_count", minimum=0, integer=True) != 8:
        raise TrialError("Sensitivity pair count must be eight")
    require_number(
        "analysis", "minimum_valid_trials_for_condition_summary",
        minimum=1, maximum=3, integer=True,
    )


def apply_config_defaults(args, config: dict) -> None:
    trial = config["trial"]
    for argument, key in (
        ("logger_lead_s", "logger_lead_s"),
        ("logger_trail_s", "logger_trail_s"),
        ("logger_overrun_margin_s", "logger_overrun_margin_s"),
    ):
        if getattr(args, argument) is None:
            setattr(args, argument, float(trial[key]))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def replace_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".rewrite.partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_csv(path: Path, fields: list[str], rows: list[tuple]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def acquire_exclusive_lock(path: Path, metadata: dict):
    """Hold a non-blocking process lock for the lifetime of one real trial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.seek(0)
        holder = stream.read().strip() or "holder metadata unavailable"
        stream.close()
        raise TrialError(
            f"Another inference-energy trial is already running ({holder})"
        ) from exc
    stream.seek(0)
    stream.truncate()
    json.dump(metadata, stream, sort_keys=True)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
    return stream


def utc_now() -> str:
    seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + (
        f".{nanoseconds:09d}Z"
    )


def read_number(path: Path, divisor: float = 1.0) -> float:
    value = float(path.read_text().strip()) / divisor
    if not math.isfinite(value):
        raise TrialError(f"Non-finite numeric value read from {path}")
    return value


def run_text(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TrialError(f"Command failed ({' '.join(command)}): {exc}") from exc
    return result.stdout.strip()


def find_ina226_hwmon(i2c_bus: int, i2c_address: int) -> Path:
    device = Path(
        f"/sys/bus/i2c/devices/{i2c_bus}-{i2c_address:04x}/hwmon"
    )
    matches = list(device.glob("hwmon*"))
    if len(matches) != 1:
        raise TrialError(
            f"Expected exactly one INA226 hwmon directory beneath {device}; "
            f"found {len(matches)}"
        )
    if (matches[0] / "name").read_text().strip() != "ina226":
        raise TrialError(f"Device at I2C {i2c_bus}-0x{i2c_address:02x} is not ina226")
    return matches[0]


def read_throttled_flags() -> str:
    output = run_text(["vcgencmd", "get_throttled"])
    match = re.fullmatch(r"throttled=(0x[0-9a-fA-F]+)", output)
    if not match:
        raise TrialError(f"Unexpected vcgencmd output: {output!r}")
    return f"0x{int(match.group(1), 16):x}"


def read_wifi_radio_state() -> str:
    state = run_text(["nmcli", "radio", "wifi"]).lower()
    if state not in {"enabled", "disabled"}:
        raise TrialError(f"Unexpected nmcli Wi-Fi radio state: {state!r}")
    return state


def read_platform_state(config: dict, hwmon: Path) -> dict:
    frequency_root = Path("/sys/devices/system/cpu/cpufreq/policy0")
    wifi_interface = config["host"]["wifi_interface"]
    wifi_path = Path("/sys/class/net") / wifi_interface
    if not wifi_path.is_dir():
        raise TrialError(f"Configured Wi-Fi interface is absent: {wifi_interface}")
    state = {
        "monotonic_ns": time.monotonic_ns(),
        "utc": utc_now(),
        "temperature_C": read_number(
            Path("/sys/class/thermal/thermal_zone0/temp"), 1000.0
        ),
        "cpu_frequency_khz": int(read_number(frequency_root / "scaling_cur_freq")),
        "cpu_frequency_min_khz": int(
            read_number(frequency_root / "scaling_min_freq")
        ),
        "cpu_frequency_max_khz": int(
            read_number(frequency_root / "scaling_max_freq")
        ),
        "cpu_governor": (frequency_root / "scaling_governor").read_text().strip(),
        "throttled_flags_hex": read_throttled_flags(),
        "wifi_interface": wifi_interface,
        "wifi_radio_state": read_wifi_radio_state(),
        "wifi_interface_operstate": wifi_path.joinpath("operstate").read_text().strip(),
        "monitor_update_interval_ms": int(
            read_number(hwmon / "update_interval")
        ),
        "shunt_resistor_uohm": int(read_number(hwmon / "shunt_resistor")),
        "runner_affinity": sorted(os.sched_getaffinity(0)),
    }
    return state


def platform_mismatches(
    state: dict, config: dict, expected_throttled_hex: str
) -> list[str]:
    runtime = config["runtime"]
    monitor = config["monitor"]
    host = config["host"]
    expected_affinity = sorted(runtime["inference_cpu_affinity"])
    expected_frequency = int(runtime["cpu_frequency_khz"])
    checks = [
        (
            state["cpu_governor"] == runtime["cpu_governor"],
            f"cpu_governor={state['cpu_governor']!r}",
        ),
        (
            state["cpu_frequency_min_khz"] == expected_frequency,
            f"cpu_frequency_min_khz={state['cpu_frequency_min_khz']}",
        ),
        (
            state["cpu_frequency_max_khz"] == expected_frequency,
            f"cpu_frequency_max_khz={state['cpu_frequency_max_khz']}",
        ),
        (
            state["cpu_frequency_khz"] == expected_frequency,
            f"cpu_frequency_khz={state['cpu_frequency_khz']}",
        ),
        (
            state["throttled_flags_hex"] == expected_throttled_hex,
            f"throttled_flags={state['throttled_flags_hex']}",
        ),
        (
            state["monitor_update_interval_ms"]
            == int(monitor["update_interval_actual_ms"]),
            f"monitor_update_interval_ms={state['monitor_update_interval_ms']}",
        ),
        (
            state["shunt_resistor_uohm"] == int(monitor["shunt_resistor_uohm"]),
            f"shunt_resistor_uohm={state['shunt_resistor_uohm']}",
        ),
        (
            state["runner_affinity"] == expected_affinity,
            f"runner_affinity={state['runner_affinity']}",
        ),
        (
            state["wifi_radio_state"] == host["required_wifi_radio_state"],
            f"wifi_radio_state={state['wifi_radio_state']!r}",
        ),
        (
            state["wifi_interface_operstate"]
            == host["required_wifi_interface_operstate"],
            f"wifi_interface_operstate={state['wifi_interface_operstate']!r}",
        ),
    ]
    return [detail for passed, detail in checks if not passed]


def artifact_record(manifest_path: Path, model: str) -> dict:
    manifest = load_json(manifest_path)
    if not isinstance(manifest, list):
        raise TrialError("Artifact manifest must contain a JSON list")
    matches = [record for record in manifest if record.get("model") == model]
    if len(matches) != 1:
        raise TrialError(
            f"Expected one artifact-manifest record for {model!r}; found {len(matches)}"
        )
    if matches[0].get("status") != "complete":
        raise TrialError(f"Artifact manifest does not mark {model!r} complete")
    return matches[0]


def verify_artifact(path: Path, record: dict, precision: str) -> dict:
    if not path.is_file():
        raise TrialError(f"Model artifact does not exist: {path}")
    expected_name = f"{record['model']}_{precision}.tflite"
    if path.name != expected_name:
        raise TrialError(
            f"Artifact filename {path.name!r} does not match {expected_name!r}"
        )
    hash_key = "int8_sha256" if precision == "int8" else "fp32_sha256"
    size_key = "int8_size_bytes" if precision == "int8" else "fp32_tflite_size_bytes"
    observed_hash = sha256_file(path)
    if observed_hash != record.get(hash_key):
        raise TrialError(f"SHA-256 mismatch for {path}")
    if path.stat().st_size != int(record[size_key]):
        raise TrialError(f"File-size mismatch for {path}")
    return {"sha256": observed_hash, "size_bytes": path.stat().st_size}


def bank_record(input_manifest_path: Path, model: str) -> tuple[dict, dict]:
    manifest = load_json(input_manifest_path)
    banks = manifest.get("banks", {})
    matches = [
        (record, manifest)
        for record in banks.values()
        if model in record.get("models", [])
    ]
    if len(matches) != 1:
        raise TrialError(
            f"Expected one input-bank record containing {model!r}; found {len(matches)}"
        )
    return matches[0]


def load_and_verify_bank(input_manifest_path: Path, model: str) -> tuple[np.ndarray, dict]:
    record, top_level = bank_record(input_manifest_path, model)
    bank_path = input_manifest_path.parent / record["file"]
    if not bank_path.is_file():
        raise TrialError(f"Input bank does not exist: {bank_path}")
    bank_hash = sha256_file(bank_path)
    if bank_hash != record["bank_file_sha256"]:
        raise TrialError(f"Input-bank file SHA-256 mismatch: {bank_path}")
    try:
        with np.load(bank_path, allow_pickle=False) as archive:
            inputs = np.ascontiguousarray(archive["inputs"])
    except (OSError, KeyError, ValueError) as exc:
        raise TrialError(f"Cannot load input bank {bank_path}: {exc}") from exc
    if inputs.dtype != np.float32:
        raise TrialError(f"Stored input bank must be float32, not {inputs.dtype}")
    if len(inputs) != int(record["input_count"]):
        raise TrialError(f"Input count does not match manifest for {bank_path}")
    sequence_hash = input_sequence_sha256(inputs)
    if sequence_hash != record["input_sequence_sha256"]:
        raise TrialError(f"Input-sequence SHA-256 mismatch: {bank_path}")
    metadata = {
        "bank_path": str(bank_path),
        "bank_file_sha256": bank_hash,
        "input_sequence_id": record["input_sequence_id"],
        "input_sequence_sha256": sequence_hash,
        "input_count": len(inputs),
        "source_split": record["source_split"],
        "runtime_policy": top_level["runtime_policy"],
    }
    return inputs, metadata


def load_interpreter(model_path: Path, config: dict):
    runtime = config["runtime"]
    if runtime["implementation"] != "ai-edge-litert":
        raise TrialError(
            f"Unsupported frozen runtime implementation: {runtime['implementation']!r}"
        )
    expected_version = str(runtime["version"])
    try:
        observed_version = importlib.metadata.version("ai-edge-litert")
    except importlib.metadata.PackageNotFoundError as exc:
        raise TrialError("The ai-edge-litert package is not installed") from exc
    if observed_version != expected_version:
        raise TrialError(
            f"ai-edge-litert version is {observed_version}, expected {expected_version}"
        )
    try:
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(
            model_path=str(model_path), num_threads=int(runtime["threads"])
        )
        interpreter.allocate_tensors()
    except Exception as exc:
        raise TrialError(f"LiteRT allocation failed: {type(exc).__name__}: {exc}") from exc
    return interpreter, observed_version


def prepare_inputs(
    stored_inputs: np.ndarray,
    interpreter,
    artifact: dict,
    precision: str,
) -> tuple[np.ndarray, dict, dict]:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise TrialError(
            f"Runner requires one input and one output; observed "
            f"{len(input_details)} inputs and {len(output_details)} outputs"
        )
    input_detail = input_details[0]
    output_detail = output_details[0]
    target_shape = tuple(int(value) for value in input_detail["shape"])
    if not target_shape or target_shape[0] != 1:
        raise TrialError(f"Expected fixed batch-one input shape, got {target_shape}")
    sample_elements = int(np.prod(target_shape[1:], dtype=np.int64))
    if int(np.prod(stored_inputs.shape[1:], dtype=np.int64)) != sample_elements:
        raise TrialError(
            f"Stored sample shape {stored_inputs.shape[1:]} cannot be reshaped to "
            f"model sample shape {target_shape[1:]}"
        )
    reshaped = np.ascontiguousarray(
        stored_inputs.reshape((len(stored_inputs),) + target_shape[1:], order="C")
    )

    if precision == "fp32":
        if input_detail["dtype"] != np.float32:
            raise TrialError(f"FP32 artifact input dtype is {input_detail['dtype']}")
        prepared = reshaped.astype(np.float32, copy=False)
        expected_io = artifact["fp32_io"]
        quantization = {"scale": 0.0, "zero_point": 0}
    else:
        if input_detail["dtype"] != np.int8:
            raise TrialError(f"INT8 artifact input dtype is {input_detail['dtype']}")
        scale, zero_point = input_detail["quantization"]
        if not math.isfinite(float(scale)) or float(scale) <= 0:
            raise TrialError(f"Invalid INT8 input scale: {scale}")
        prepared = np.clip(
            np.rint(reshaped / float(scale) + int(zero_point)), -128, 127
        ).astype(np.int8)
        expected_io = artifact
        quantization = {"scale": float(scale), "zero_point": int(zero_point)}

    expected_shape = tuple(int(value) for value in expected_io["input_shape"])
    if target_shape != expected_shape:
        raise TrialError(
            f"Runtime input shape {target_shape} differs from manifest {expected_shape}"
        )
    if precision == "int8":
        if not math.isclose(
            quantization["scale"], float(expected_io["input_scale"]), rel_tol=0, abs_tol=1e-12
        ) or quantization["zero_point"] != int(expected_io["input_zero_point"]):
            raise TrialError("Runtime INT8 input quantization differs from manifest")

    output_shape = tuple(int(value) for value in output_detail["shape"])
    expected_output_shape = tuple(int(value) for value in expected_io["output_shape"])
    if output_shape != expected_output_shape:
        raise TrialError(
            f"Runtime output shape {output_shape} differs from manifest "
            f"{expected_output_shape}"
        )
    expected_dtype = np.int8 if precision == "int8" else np.float32
    if output_detail["dtype"] != expected_dtype:
        raise TrialError(
            f"Runtime output dtype {output_detail['dtype']} differs from expected "
            f"{expected_dtype}"
        )
    output_scale, output_zero_point = output_detail["quantization"]
    output_quantization = {
        "scale": float(output_scale),
        "zero_point": int(output_zero_point),
    }
    if precision == "int8" and (
        not math.isclose(
            output_quantization["scale"],
            float(expected_io["output_scale"]),
            rel_tol=0,
            abs_tol=1e-12,
        )
        or output_quantization["zero_point"]
        != int(expected_io["output_zero_point"])
    ):
        raise TrialError("Runtime INT8 output quantization differs from manifest")
    runtime_io = {
        "input_index": int(input_detail["index"]),
        "output_index": int(output_detail["index"]),
        "input_shape": list(target_shape),
        "output_shape": list(output_shape),
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "input_quantization": quantization,
        "output_quantization": output_quantization,
    }
    return prepared, input_detail, {**runtime_io, "output_detail": output_detail}


def invoke_once(interpreter, input_detail: dict, output_detail: dict, value: np.ndarray):
    interpreter.set_tensor(int(input_detail["index"]), value[np.newaxis, ...])
    interpreter.invoke()
    output = interpreter.get_tensor(int(output_detail["index"]))
    if not np.isfinite(output).all():
        raise TrialError("Interpreter output contains a non-finite value")
    return output


def sleep_until(deadline_ns: int) -> None:
    while True:
        remaining_ns = deadline_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return
        time.sleep(remaining_ns / 1_000_000_000)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def interpolate_segment(
    timestamps_ns: np.ndarray,
    powers_w: np.ndarray,
    start_ns: int,
    end_ns: int,
) -> tuple[float, int]:
    if end_ns <= start_ns:
        raise TrialError("Power-integration interval is not positive")
    if len(timestamps_ns) < 2:
        raise TrialError("At least two valid power observations are required")
    if timestamps_ns[0] > start_ns or timestamps_ns[-1] < end_ns:
        raise TrialError("Power log does not bracket a requested phase boundary")
    if np.any(np.diff(timestamps_ns) <= 0):
        raise TrialError("Power timestamps are not strictly increasing")

    start_power = float(np.interp(start_ns, timestamps_ns, powers_w))
    end_power = float(np.interp(end_ns, timestamps_ns, powers_w))
    interior = (timestamps_ns > start_ns) & (timestamps_ns < end_ns)
    times = np.concatenate(
        ([start_ns], timestamps_ns[interior], [end_ns])
    ).astype(np.float64)
    powers = np.concatenate(([start_power], powers_w[interior], [end_power]))
    seconds = (times - float(start_ns)) / 1_000_000_000.0
    energy_j = float(
        np.sum((powers[:-1] + powers[1:]) * 0.5 * np.diff(seconds))
    )
    return energy_j, len(times)


def analyze_power_log(
    path: Path,
    boundaries: dict[str, int],
    monitor_interval_ms: float,
    expected_frequency_khz: int,
) -> dict:
    timestamps = []
    powers = []
    bus_voltages = []
    auxiliary_timestamps = []
    temperatures = []
    frequencies = []
    platform_timestamps = []
    total_power_errors = 0
    total_auxiliary_errors = 0
    total_platform_errors = 0
    measured_power_errors = 0
    measured_auxiliary_errors = 0
    measured_platform_errors = 0
    measured_start_ns = boundaries["pre_idle_start_ns"]
    measured_end_ns = boundaries["post_idle_end_ns"]

    def finite_float(value: str, field: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise TrialError(f"Raw power log contains non-finite {field}")
        return parsed

    def positive_timestamp(value: str, field: str) -> int:
        parsed = int(value)
        if parsed <= 0:
            raise TrialError(f"Raw power log contains non-positive {field}")
        return parsed

    try:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            required = {
                "monotonic_ns",
                "power_W",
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
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise TrialError("Raw power log has an unexpected schema")
            for row in reader:
                for flag in ("aux_refreshed", "platform_refreshed"):
                    if row[flag] not in {"0", "1"}:
                        raise TrialError(f"Raw power log contains invalid {flag}")
                row_time_ns = (
                    positive_timestamp(row["monotonic_ns"], "monotonic_ns")
                    if row["monotonic_ns"] else None
                )
                row_inside_measurement = (
                    row_time_ns is not None
                    and measured_start_ns <= row_time_ns <= measured_end_ns
                )
                if row["power_read_error"]:
                    if row["power_W"]:
                        raise TrialError(
                            "Raw power log row contains both power and a power error"
                        )
                    total_power_errors += 1
                    if row_inside_measurement:
                        measured_power_errors += 1
                elif row["power_W"] and row["monotonic_ns"]:
                    timestamps.append(row_time_ns)
                    power = finite_float(row["power_W"], "power_W")
                    if power < 0:
                        raise TrialError("Raw power log contains negative power_W")
                    powers.append(power)
                else:
                    raise TrialError("Raw power log row lacks both power and an error")
                if row["aux_read_error"]:
                    if row["aux_refreshed"] == "1":
                        raise TrialError(
                            "Raw power log row marks auxiliary data refreshed and failed"
                        )
                    total_auxiliary_errors += 1
                    if row_inside_measurement:
                        measured_auxiliary_errors += 1
                if row["platform_read_error"]:
                    if row["platform_refreshed"] == "1":
                        raise TrialError(
                            "Raw power log row marks platform data refreshed and failed"
                        )
                    total_platform_errors += 1
                    if row_inside_measurement:
                        measured_platform_errors += 1
                if row["aux_refreshed"] == "1":
                    if not all(
                        row[field] for field in (
                            "shunt_voltage_mV", "bus_voltage_V", "current_A",
                            "aux_monotonic_ns",
                        )
                    ):
                        raise TrialError("Refreshed auxiliary row is incomplete")
                    auxiliary_time_ns = positive_timestamp(
                        row["aux_monotonic_ns"], "aux_monotonic_ns"
                    )
                    finite_float(row["shunt_voltage_mV"], "shunt_voltage_mV")
                    bus_voltage = finite_float(row["bus_voltage_V"], "bus_voltage_V")
                    finite_float(row["current_A"], "current_A")
                    if measured_start_ns <= auxiliary_time_ns <= measured_end_ns:
                        auxiliary_timestamps.append(auxiliary_time_ns)
                        bus_voltages.append(bus_voltage)
                if row["platform_refreshed"] == "1":
                    if not all(
                        row[field] for field in (
                            "temperature_C", "cpu_frequency_khz",
                            "platform_monotonic_ns",
                        )
                    ):
                        raise TrialError("Refreshed platform row is incomplete")
                    platform_time_ns = positive_timestamp(
                        row["platform_monotonic_ns"], "platform_monotonic_ns"
                    )
                    inside_measurement = (
                        platform_time_ns is not None
                        and measured_start_ns <= platform_time_ns <= measured_end_ns
                    )
                    if inside_measurement:
                        platform_timestamps.append(platform_time_ns)
                    temperature = finite_float(row["temperature_C"], "temperature_C")
                    frequency_float = finite_float(
                        row["cpu_frequency_khz"], "cpu_frequency_khz"
                    )
                    if not frequency_float.is_integer() or frequency_float <= 0:
                        raise TrialError(
                            "Raw power log contains invalid cpu_frequency_khz"
                        )
                    if inside_measurement:
                        temperatures.append(temperature)
                        frequencies.append(int(frequency_float))
    except (OSError, csv.Error, ValueError) as exc:
        raise TrialError(f"Cannot analyze raw power log {path}: {exc}") from exc

    timestamp_array = np.asarray(timestamps, dtype=np.int64)
    power_array = np.asarray(powers, dtype=np.float64)
    if len(timestamp_array) < 2:
        raise TrialError("Raw power log contains fewer than two valid power observations")
    if np.any(np.diff(timestamp_array) <= 0):
        raise TrialError("Raw power timestamps are not strictly increasing")

    first_relevant = max(int(np.searchsorted(timestamp_array, measured_start_ns)) - 1, 0)
    last_relevant = min(
        int(np.searchsorted(timestamp_array, measured_end_ns, side="right")),
        len(timestamp_array) - 1,
    )
    relevant_timestamps = timestamp_array[first_relevant : last_relevant + 1]
    if (
        len(relevant_timestamps) < 2
        or relevant_timestamps[0] > measured_start_ns
        or relevant_timestamps[-1] < measured_end_ns
    ):
        raise TrialError("Raw power log does not bracket the complete measured interval")
    measured_gaps_ms = (
        np.diff(relevant_timestamps).astype(np.float64) / 1_000_000.0
    )
    complete_log_gaps_ms = (
        np.diff(timestamp_array).astype(np.float64) / 1_000_000.0
    )

    def coverage_gap_ms(values: list[int]) -> float | None:
        if not values:
            return None
        ordered = np.asarray(
            [measured_start_ns, *sorted(values), measured_end_ns], dtype=np.int64
        )
        if np.any(np.diff(ordered) < 0):
            raise TrialError("Auxiliary/platform timestamps are outside measurement")
        return float(np.max(np.diff(ordered).astype(np.float64) / 1_000_000.0))

    phase_results = {}
    for phase in ("pre_idle", "active", "post_idle"):
        energy_j, integration_points = interpolate_segment(
            timestamp_array,
            power_array,
            boundaries[f"{phase}_start_ns"],
            boundaries[f"{phase}_end_ns"],
        )
        duration_s = (
            boundaries[f"{phase}_end_ns"] - boundaries[f"{phase}_start_ns"]
        ) / 1_000_000_000.0
        phase_results[phase] = {
            "duration_s": duration_s,
            "energy_uJ": energy_j * 1_000_000.0,
            "mean_power_mW": energy_j / duration_s * 1000.0,
            "integration_points": integration_points,
        }

    frequency_mismatch_count = sum(
        value != expected_frequency_khz for value in frequencies
    )
    return {
        # Unqualified diagnostics below deliberately describe only the interval
        # used for pre-idle, active and post-idle energy. Logger lead/trail data
        # remain available separately for audit and cannot invalidate a trial.
        "valid_power_sample_count": len(relevant_timestamps),
        "power_read_errors": measured_power_errors,
        "auxiliary_read_errors": measured_auxiliary_errors,
        "platform_read_errors": measured_platform_errors,
        "total_read_errors": (
            measured_power_errors
            + measured_auxiliary_errors
            + measured_platform_errors
        ),
        "maximum_power_poll_gap_ms": float(np.max(measured_gaps_ms)),
        "mean_power_poll_gap_ms": float(np.mean(measured_gaps_ms)),
        "p95_power_poll_gap_ms": percentile(measured_gaps_ms.tolist(), 95),
        "power_poll_gaps_over_monitor_interval": int(
            np.sum(measured_gaps_ms > monitor_interval_ms)
        ),
        "measured_auxiliary_sample_count": len(auxiliary_timestamps),
        "maximum_auxiliary_poll_gap_ms": coverage_gap_ms(auxiliary_timestamps),
        "measured_platform_sample_count": len(platform_timestamps),
        "maximum_platform_poll_gap_ms": coverage_gap_ms(platform_timestamps),
        "minimum_bus_voltage_V": min(bus_voltages) if bus_voltages else None,
        "maximum_logged_temperature_C": max(temperatures) if temperatures else None,
        "minimum_logged_frequency_khz": min(frequencies) if frequencies else None,
        "maximum_logged_frequency_khz": max(frequencies) if frequencies else None,
        "frequency_mismatch_sample_count": frequency_mismatch_count,
        "complete_logger_diagnostics": {
            "valid_power_sample_count": len(timestamp_array),
            "power_read_errors": total_power_errors,
            "auxiliary_read_errors": total_auxiliary_errors,
            "platform_read_errors": total_platform_errors,
            "total_read_errors": (
                total_power_errors + total_auxiliary_errors + total_platform_errors
            ),
            "maximum_power_poll_gap_ms": float(np.max(complete_log_gaps_ms)),
            "mean_power_poll_gap_ms": float(np.mean(complete_log_gaps_ms)),
            "p95_power_poll_gap_ms": percentile(complete_log_gaps_ms.tolist(), 95),
        },
        "phases": phase_results,
    }


def logger_validity_reasons(power_analysis: dict, args, config: dict) -> list[str]:
    """Return predeclared exclusions derived from measured-window logger data."""
    reasons = []
    for label in ("power", "auxiliary", "platform"):
        count = int(power_analysis[f"{label}_read_errors"])
        if count:
            reasons.append(f"{label}_read_errors={count}")
    if power_analysis["frequency_mismatch_sample_count"]:
        reasons.append(
            "logged CPU-frequency mismatches="
            f"{power_analysis['frequency_mismatch_sample_count']}"
        )
    if (
        args.max_power_gap_ms is not None
        and power_analysis["maximum_power_poll_gap_ms"] > args.max_power_gap_ms
    ):
        reasons.append(
            f"maximum_power_poll_gap_ms={power_analysis['maximum_power_poll_gap_ms']:.6f} "
            f"exceeds {args.max_power_gap_ms}"
        )
    for metric, limit_key in (
        ("maximum_auxiliary_poll_gap_ms", "max_auxiliary_poll_gap_ms"),
        ("maximum_platform_poll_gap_ms", "max_platform_poll_gap_ms"),
    ):
        observed = power_analysis[metric]
        limit = float(config["validity"][limit_key])
        if observed is None or observed > limit:
            reasons.append(f"{metric}={observed} exceeds {limit}")
    if (
        args.minimum_bus_voltage_v is not None
        and (
            power_analysis["minimum_bus_voltage_V"] is None
            or power_analysis["minimum_bus_voltage_V"] < args.minimum_bus_voltage_v
        )
    ):
        reasons.append(
            f"minimum_bus_voltage_V={power_analysis['minimum_bus_voltage_V']} is below "
            f"{args.minimum_bus_voltage_v}"
        )
    return reasons


def append_formal_register(path: Path, row: dict) -> None:
    if not path.is_file():
        raise TrialError(f"Formal trial register does not exist: {path}")
    with path.open("r+", newline="") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise TrialError(f"Formal trial register is empty: {path}") from exc
        if header != REGISTER_FIELDS:
            raise TrialError(
                f"Formal trial register does not have the expected 32-field schema: {path}"
            )
        existing_ids = {existing[0] for existing in reader if existing}
        if row["trial_id"] in existing_ids:
            raise TrialError(f"Trial ID already exists in formal register: {row['trial_id']}")
        stream.seek(0, os.SEEK_END)
        writer = csv.DictWriter(stream, fieldnames=REGISTER_FIELDS)
        writer.writerow({field: row.get(field, "") for field in REGISTER_FIELDS})
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def frozen_protocol_check(args, config: dict) -> None:
    if args.phase != "formal":
        return
    unresolved = {
        key: value
        for key, value in config.get("pilot_required", {}).items()
        if "UNRESOLVED" in str(value).upper()
    }
    if unresolved:
        raise TrialError(f"Formal protocol still has unresolved values: {unresolved}")
    analysis = config.get("analysis", {})
    if analysis.get("status") != "frozen_before_restarted_formal_measurement":
        raise TrialError("Formal statistical analysis policy is not frozen")
    if (
        analysis.get("primary_pair_count") != 2
        or analysis.get("sensitivity_pair_count") != 8
    ):
        raise TrialError("Formal matched-pair policy must be two primary plus eight sensitivity")
    required_limits = {
        "start_temp_max_c": args.start_temp_max_c,
        "end_temp_max_c": args.end_temp_max_c,
        "max_abs_idle_drift_pct": args.max_abs_idle_drift_pct,
        "max_power_gap_ms": args.max_power_gap_ms,
        "minimum_bus_voltage_v": args.minimum_bus_voltage_v,
    }
    missing = [key for key, value in required_limits.items() if value is None]
    if missing:
        raise TrialError(
            "Formal trials require frozen validity limits: " + ", ".join(missing)
        )
    if args.register is None:
        raise TrialError("Formal trials require --register")
    frozen_paths = {
        "configuration": (
            args.config, args.project_root / "measurement_controls.toml"
        ),
        "artifact manifest": (
            args.artifact_manifest,
            args.project_root / str(config["artifacts"]["tflite_manifest"]),
        ),
        "input manifest": (
            args.input_manifest,
            args.project_root / str(config["artifacts"]["input_manifest"]),
        ),
        "logger": (
            args.logger,
            args.project_root / str(config["artifacts"]["logger_script"]),
        ),
    }
    for label, (observed, expected) in frozen_paths.items():
        if observed.resolve() != expected.resolve():
            raise TrialError(
                f"Formal {label} must be {expected.resolve()}, got {observed.resolve()}"
            )
    expected_model_file = (
        args.project_root / str(config["artifacts"]["model_directory"])
        / f"{args.model}_{args.precision}.tflite"
    ).resolve()
    if args.model_file.resolve() != expected_model_file:
        raise TrialError(
            f"Formal model artifact must be {expected_model_file}, got "
            f"{args.model_file.resolve()}"
        )
    expected_output_root = (args.project_root / "measurements/formal").resolve()
    if args.output_root.resolve() != expected_output_root:
        raise TrialError(
            f"Formal output root must be {expected_output_root}, got "
            f"{args.output_root.resolve()}"
        )
    expected_register = (
        args.project_root / str(config["artifacts"]["trial_template"])
    ).resolve()
    if args.register.resolve() != expected_register:
        raise TrialError(
            f"Formal register must be {expected_register}, got {args.register.resolve()}"
        )
    try:
        pilot = config["pilot_required"]
        validity = config["validity"]
        frozen_values = {
            "warmup_count": (args.warmup_count, int(pilot["warmup_count"])),
            "settle_s": (args.settle_s, float(pilot["settle_duration_s"])),
            "window_s": (args.window_s, float(pilot["active_batch_target_s"])),
            "start_temp_max_c": (
                args.start_temp_max_c,
                float(validity["temperature_start_max_c"]),
            ),
            "end_temp_max_c": (
                args.end_temp_max_c,
                float(validity["temperature_end_max_c"]),
            ),
            "max_abs_idle_drift_pct": (
                args.max_abs_idle_drift_pct,
                float(validity["max_abs_idle_power_drift_pct"]),
            ),
            "max_power_gap_ms": (
                args.max_power_gap_ms,
                float(validity["max_power_poll_gap_ms"]),
            ),
            "minimum_bus_voltage_v": (
                args.minimum_bus_voltage_v,
                float(validity["minimum_bus_voltage_v"]),
            ),
            "logger_lead_s": (
                args.logger_lead_s,
                float(config["trial"]["logger_lead_s"]),
            ),
            "logger_trail_s": (
                args.logger_trail_s,
                float(config["trial"]["logger_trail_s"]),
            ),
            "logger_overrun_margin_s": (
                args.logger_overrun_margin_s,
                float(config["trial"]["logger_overrun_margin_s"]),
            ),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise TrialError(
            f"Formal configuration is missing a required frozen numeric value: {exc}"
        ) from exc
    mismatches = [
        f"{name}: command={observed!r}, frozen={expected!r}"
        for name, (observed, expected) in frozen_values.items()
        if observed is None or not math.isclose(float(observed), float(expected), abs_tol=1e-12)
    ]
    if mismatches:
        raise TrialError("Formal command differs from frozen protocol: " + "; ".join(mismatches))
    frozen_start_min = validity.get("temperature_start_min_c")
    if frozen_start_min is None:
        if args.start_temp_min_c is not None:
            raise TrialError(
                "Formal command supplies a start-temperature minimum, but the frozen "
                "protocol intentionally has no lower bound"
            )
    elif args.start_temp_min_c is None or not math.isclose(
        float(args.start_temp_min_c), float(frozen_start_min), abs_tol=1e-12
    ):
        raise TrialError(
            "Formal command start-temperature minimum differs from the frozen protocol"
        )
    if not args.schedule_sha256 or not re.fullmatch(r"[0-9a-f]{64}", args.schedule_sha256):
        raise TrialError("Formal trials require the frozen schedule SHA-256")
    if args.order_within_repeat is None or args.randomization_seed is None:
        raise TrialError("Formal trials require complete frozen schedule-row identity")


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run one controlled LiteRT inference-energy trial on Raspberry Pi 4."
    )
    parser.add_argument("--phase", choices=("pilot", "formal"), default="pilot")
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=("fp32", "int8"), required=True)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--repeat-index", required=True, type=positive_int)
    parser.add_argument("--execution-order", required=True, type=positive_int)
    parser.add_argument("--order-within-repeat", type=positive_int)
    parser.add_argument("--randomization-seed", type=int)
    parser.add_argument("--schedule-sha256")
    parser.add_argument("--warmup-count", required=True, type=nonnegative_int)
    parser.add_argument("--settle-s", required=True, type=nonnegative_float)
    parser.add_argument("--window-s", required=True, type=positive_float)
    parser.add_argument("--logger-lead-s", type=positive_float)
    parser.add_argument("--logger-trail-s", type=positive_float)
    parser.add_argument("--logger-overrun-margin-s", type=positive_float)
    parser.add_argument("--start-temp-min-c", type=float)
    parser.add_argument("--start-temp-max-c", type=float)
    parser.add_argument("--end-temp-max-c", type=float)
    parser.add_argument("--max-abs-idle-drift-pct", type=nonnegative_float)
    parser.add_argument("--max-power-gap-ms", type=positive_float)
    parser.add_argument("--minimum-bus-voltage-v", type=positive_float)
    parser.add_argument("--notes", default="")
    parser.add_argument("--dry-run", action="store_true")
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
    parser.add_argument(
        "--logger", type=Path, default=project_root / "scripts/measure_power.py"
    )
    parser.add_argument(
        "--output-root", type=Path, default=project_root / "measurements/pilots"
    )
    parser.add_argument("--register", type=Path)
    parser.set_defaults(project_root=project_root)
    return parser


def validate_arguments(args) -> None:
    if not TRIAL_ID_PATTERN.fullmatch(args.trial_id):
        raise TrialError(
            "Trial ID must contain only letters, digits, period, underscore and hyphen"
        )
    limits = [args.start_temp_min_c, args.start_temp_max_c, args.end_temp_max_c]
    if any(value is not None and not math.isfinite(value) for value in limits):
        raise TrialError("Temperature limits must be finite")
    if (
        args.start_temp_min_c is not None
        and args.start_temp_max_c is not None
        and args.start_temp_min_c > args.start_temp_max_c
    ):
        raise TrialError("Start-temperature minimum exceeds maximum")


def dry_run(args, config: dict, artifact: dict, artifact_info: dict, bank_info: dict):
    frozen_protocol_check(args, config)
    plan = {
        "status": "dry_run_complete",
        "trial_id": args.trial_id,
        "phase": args.phase,
        "model": args.model,
        "precision": args.precision,
        "artifact": {"path": str(args.model_file), **artifact_info},
        "input_bank": bank_info,
        "warmup_count": args.warmup_count,
        "settle_s": args.settle_s,
        "window_s": args.window_s,
        "logger_lead_s": args.logger_lead_s,
        "logger_trail_s": args.logger_trail_s,
        "logger_overrun_margin_s": args.logger_overrun_margin_s,
        "runtime": config["runtime"],
        "host": config["host"],
        "monitor": {
            "update_interval_actual_ms": config["monitor"][
                "update_interval_actual_ms"
            ],
            "sensor_poll_interval_ms": config["monitor"]["sensor_poll_interval_ms"],
            "auxiliary_voltage_current_poll_interval_ms": config["monitor"][
                "auxiliary_voltage_current_poll_interval_ms"
            ],
            "platform_poll_interval_ms": config["monitor"][
                "platform_poll_interval_ms"
            ],
        },
        "validity": config["validity"],
        "artifact_manifest_status": artifact["status"],
    }
    print(json.dumps(plan, indent=2, sort_keys=True))


def execute_trial(args, config: dict):
    project_root = args.project_root
    trial_start_utc = utc_now()
    evidence_dir = args.output_root / args.trial_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "power": evidence_dir / "raw_power.csv",
        "latency": evidence_dir / "invocation_latency.csv",
        "phases": evidence_dir / "phase_events.csv",
        "summary": evidence_dir / "trial_summary.json",
        "logger_output": evidence_dir / "logger_output.txt",
    }

    summary = {
        "schema_version": 1,
        "trial_id": args.trial_id,
        "measurement_phase": args.phase,
        "model": args.model,
        "precision": args.precision,
        "repeat_index": args.repeat_index,
        "execution_order": args.execution_order,
        "trial_start_utc": trial_start_utc,
        "status": "running",
        "valid_trial": False,
        "exclusion_reasons": [],
        "measurement_notes": args.notes,
        "schedule_identity": {
            "sha256": args.schedule_sha256,
            "order_within_repeat": args.order_within_repeat,
            "randomization_seed": args.randomization_seed,
        },
        "artifact": {"path": str(args.model_file.resolve())},
        "input_bank": {},
        "configuration": {
            "path": str(args.config.resolve()),
            "sha256": sha256_file(args.config),
            "runtime": config["runtime"],
            "host": config["host"],
            "monitor": config["monitor"],
            "warmup_count": args.warmup_count,
            "settle_s": args.settle_s,
            "window_target_s": args.window_s,
            "logger_lead_s": args.logger_lead_s,
            "logger_trail_s": args.logger_trail_s,
            "logger_overrun_margin_s": args.logger_overrun_margin_s,
            "validity_limits": {
                "start_temp_min_c": args.start_temp_min_c,
                "start_temp_max_c": args.start_temp_max_c,
                "end_temp_max_c": args.end_temp_max_c,
                "max_abs_idle_drift_pct": args.max_abs_idle_drift_pct,
                "max_power_gap_ms": args.max_power_gap_ms,
                "minimum_bus_voltage_v": args.minimum_bus_voltage_v,
            },
        },
        "manifests": {
            "artifact": {
                "path": str(args.artifact_manifest.resolve()),
                "sha256": sha256_file(args.artifact_manifest),
            },
            "input": {
                "path": str(args.input_manifest.resolve()),
                "sha256": sha256_file(args.input_manifest),
            },
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "runner_sha256": sha256_file(Path(__file__)),
            "logger_path": str(args.logger.resolve()),
            "os": platform.platform(),
            "kernel": platform.release(),
        },
        "evidence": {key: relative_path(value, project_root) for key, value in paths.items()},
    }

    register_row = {field: "" for field in REGISTER_FIELDS}
    register_row.update(
        {
            "trial_id": args.trial_id,
            "model": args.model,
            "precision": args.precision,
            "repeat_index": args.repeat_index,
            "execution_order": args.execution_order,
            "trial_start_utc": trial_start_utc,
            "valid_trial": "false",
            "trial_evidence_directory": relative_path(evidence_dir, project_root) + "/",
            "measurement_notes": args.notes,
        }
    )

    logger_process = None
    logger_output_stream = None
    phase_events = []
    latency_rows = []
    failure = None
    current_stage = "initialization"
    formal_row_written = False
    successful_inferences = 0
    failed_inferences = 0

    try:
        frozen_protocol_check(args, config)
        if not args.logger.is_file():
            raise TrialError(f"Power logger does not exist: {args.logger}")
        summary["software"]["logger_sha256"] = sha256_file(args.logger)
        artifact = artifact_record(args.artifact_manifest, args.model)
        artifact_info = verify_artifact(args.model_file, artifact, args.precision)
        stored_inputs, bank_info = load_and_verify_bank(args.input_manifest, args.model)
        summary["artifact"].update(artifact_info)
        summary["input_bank"] = bank_info
        if os.name != "posix" or not hasattr(os, "sched_setaffinity"):
            raise TrialError("This runner requires Linux process-affinity support")

        inference_affinity = set(config["runtime"]["inference_cpu_affinity"])
        logger_affinity = set(config["runtime"]["logger_cpu_affinity"])
        if inference_affinity & logger_affinity:
            raise TrialError("Inference and logger CPU affinities overlap")
        os.sched_setaffinity(0, inference_affinity)

        monitor = config["monitor"]
        hwmon = find_ina226_hwmon(
            int(monitor["i2c_bus"]), int(monitor["i2c_address"])
        )

        current_stage = "runtime_load"
        interpreter, runtime_version = load_interpreter(args.model_file, config)
        prepared_inputs, input_detail, runtime_io = prepare_inputs(
            stored_inputs, interpreter, artifact, args.precision
        )
        output_detail = runtime_io.pop("output_detail")
        summary["software"]["ai_edge_litert"] = runtime_version
        summary["runtime_io"] = runtime_io
        summary["active_window_scope"] = (
            "Energy includes input tensor assignment, invoke, and output retrieval; "
            "per-invocation latency times invoke only."
        )

        def event(name: str) -> int:
            monotonic_ns = time.monotonic_ns()
            phase_events.append(
                (name, monotonic_ns, time.time_ns())
            )
            return monotonic_ns

        current_stage = "warmup"
        event("warmup_start")
        for index in range(args.warmup_count):
            invoke_once(
                interpreter,
                input_detail,
                output_detail,
                prepared_inputs[index % len(prepared_inputs)],
            )
        event("warmup_end")

        current_stage = "settling"
        event("settle_start")
        sleep_until(time.monotonic_ns() + round(args.settle_s * 1_000_000_000))
        event("settle_end")

        current_stage = "logger_start"
        logger_duration = (
            args.logger_lead_s
            + 3.0 * args.window_s
            + args.logger_trail_s
            + args.logger_overrun_margin_s
        )
        logger_command = [
            "taskset",
            "-c",
            ",".join(str(cpu) for cpu in sorted(logger_affinity)),
            sys.executable,
            str(args.logger),
            "--output",
            str(paths["power"]),
            "--duration",
            str(logger_duration),
            "--poll-ms",
            str(monitor["sensor_poll_interval_ms"]),
            "--aux-ms",
            str(monitor["auxiliary_voltage_current_poll_interval_ms"]),
            "--platform-ms",
            str(monitor["platform_poll_interval_ms"]),
            "--i2c-bus",
            str(monitor["i2c_bus"]),
            "--i2c-address",
            hex(int(monitor["i2c_address"])),
        ]
        logger_output_stream = paths["logger_output"].open("x", buffering=1)
        event("logger_process_start")
        logger_process = subprocess.Popen(
            logger_command,
            stdout=logger_output_stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
        sleep_until(time.monotonic_ns() + round(args.logger_lead_s * 1_000_000_000))
        if logger_process.poll() is not None:
            raise TrialError(f"Power logger exited early with code {logger_process.returncode}")
        observed_logger_affinity = sorted(os.sched_getaffinity(logger_process.pid))
        if observed_logger_affinity != sorted(logger_affinity):
            raise TrialError(
                f"Logger affinity is {observed_logger_affinity}, expected {sorted(logger_affinity)}"
            )
        summary["logger"] = {
            "command": logger_command,
            "pid": logger_process.pid,
            "affinity": observed_logger_affinity,
        }

        current_stage = "start_preflight"
        start_state = read_platform_state(config, hwmon)
        summary["platform_state_start"] = start_state
        register_row.update(
            {
                "temperature_start_C": start_state["temperature_C"],
                "cpu_frequency_khz_start": start_state["cpu_frequency_khz"],
                "throttled_flags_start_hex": start_state["throttled_flags_hex"],
            }
        )
        start_mismatches = platform_mismatches(
            start_state,
            config,
            str(config["validity"]["require_throttled_start_hex"]).lower(),
        )
        if start_mismatches:
            raise TrialError("Start-state mismatch: " + "; ".join(start_mismatches))
        if args.start_temp_min_c is not None and start_state["temperature_C"] < args.start_temp_min_c:
            raise TrialError(
                f"Start temperature {start_state['temperature_C']:.3f} C is below limit"
            )
        if args.start_temp_max_c is not None and start_state["temperature_C"] > args.start_temp_max_c:
            raise TrialError(
                f"Start temperature {start_state['temperature_C']:.3f} C is above limit"
            )

        boundaries = {}
        current_stage = "pre_idle"
        boundaries["pre_idle_start_ns"] = event("pre_idle_start")
        sleep_until(
            boundaries["pre_idle_start_ns"] + round(args.window_s * 1_000_000_000)
        )
        boundaries["pre_idle_end_ns"] = event("pre_idle_end")

        current_stage = "active_inference"
        boundaries["active_start_ns"] = event("active_start")
        active_deadline_ns = boundaries["active_start_ns"] + round(
            args.window_s * 1_000_000_000
        )
        attempt_index = 0
        while time.monotonic_ns() < active_deadline_ns:
            sequence_index = attempt_index % len(prepared_inputs)
            invoke_start_ns = None
            invoke_end_ns = None
            try:
                interpreter.set_tensor(
                    int(input_detail["index"]),
                    prepared_inputs[sequence_index][np.newaxis, ...],
                )
                invoke_start_ns = time.monotonic_ns()
                interpreter.invoke()
                invoke_end_ns = time.monotonic_ns()




                # Output retrieval is part of the declared active inference
                # scope. Output-value validation belongs in unmeasured
                # smoke/warm-up work: scanning every returned tensor here
                # would add output-size-dependent NumPy work to measured energy.
                interpreter.get_tensor(int(output_detail["index"]))
                latency_ns = invoke_end_ns - invoke_start_ns
                successful_inferences += 1
                latency_rows.append(
                    (
                        attempt_index,
                        sequence_index,
                        invoke_start_ns,
                        invoke_end_ns,
                        latency_ns,
                        "true",
                        "",
                    )
                )
            except Exception as exc:
                failed_inferences += 1
                latency_rows.append(
                    (
                        attempt_index,
                        sequence_index,
                        invoke_start_ns or "",
                        invoke_end_ns or "",
                        (
                            invoke_end_ns - invoke_start_ns
                            if invoke_start_ns is not None and invoke_end_ns is not None
                            else ""
                        ),
                        "false",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                raise TrialError(
                    f"Inference attempt {attempt_index} failed: {type(exc).__name__}: {exc}"
                ) from exc
            finally:
                attempt_index += 1
        boundaries["active_end_ns"] = event("active_end")

        current_stage = "post_idle"
        boundaries["post_idle_start_ns"] = event("post_idle_start")
        sleep_until(
            boundaries["post_idle_start_ns"] + round(args.window_s * 1_000_000_000)
        )
        boundaries["post_idle_end_ns"] = event("post_idle_end")

        current_stage = "end_preflight"
        end_state = read_platform_state(config, hwmon)
        summary["platform_state_end"] = end_state
        register_row.update(
            {
                "successful_inferences": successful_inferences,
                "failed_inferences": failed_inferences,
                "temperature_end_C": end_state["temperature_C"],
                "cpu_frequency_khz_end": end_state["cpu_frequency_khz"],
                "throttled_flags_end_hex": end_state["throttled_flags_hex"],
            }
        )
        end_mismatches = platform_mismatches(
            end_state,
            config,
            str(config["validity"]["require_throttled_end_hex"]).lower(),
        )
        if end_mismatches:
            summary["exclusion_reasons"].append(
                "End-state mismatch: " + "; ".join(end_mismatches)
            )

        current_stage = "logger_finish"
        event("logger_measurement_end")
        sleep_until(time.monotonic_ns() + round(args.logger_trail_s * 1_000_000_000))
        try:
            logger_returncode = logger_process.wait(
                timeout=args.logger_overrun_margin_s + 5.0
            )
        except subprocess.TimeoutExpired as exc:
            raise TrialError("Power logger did not finish within its declared duration") from exc
        if logger_returncode != 0:
            raise TrialError(f"Power logger exited with code {logger_returncode}")
        event("logger_process_end")
        logger_output_stream.close()
        logger_output_stream = None

        current_stage = "analysis"
        power_analysis = analyze_power_log(
            paths["power"],
            boundaries,
            float(monitor["update_interval_actual_ms"]),
            int(config["runtime"]["cpu_frequency_khz"]),
        )
        pre = power_analysis["phases"]["pre_idle"]
        active = power_analysis["phases"]["active"]
        post = power_analysis["phases"]["post_idle"]
        successful_latency_ns = [
            row[4] for row in latency_rows if row[5] == "true"
        ]
        if not successful_latency_ns or successful_inferences <= 0:
            raise TrialError("No successful inference was completed")
        matched_idle_power_mw = (pre["mean_power_mW"] + post["mean_power_mW"]) / 2.0
        idle_drift_pct = (
            100.0
            * (post["mean_power_mW"] - pre["mean_power_mW"])
            / pre["mean_power_mW"]
        )
        matched_idle_energy_uj = matched_idle_power_mw * active["duration_s"] * 1000.0
        net_energy_uj = active["energy_uJ"] - matched_idle_energy_uj
        net_energy_per_inference_uj = net_energy_uj / successful_inferences
        latency_ms = np.asarray(successful_latency_ns, dtype=np.float64) / 1_000_000.0
        derived_numeric_values = {
            "matched_idle_power_mW": matched_idle_power_mw,
            "idle_power_drift_pct": idle_drift_pct,
            "matched_idle_energy_uJ": matched_idle_energy_uj,
            "net_energy_uJ": net_energy_uj,
            "net_energy_per_inference_uJ": net_energy_per_inference_uj,
        }
        if any(not math.isfinite(value) for value in derived_numeric_values.values()):
            raise TrialError(
                "A derived energy/idle result is non-finite: "
                + repr(derived_numeric_values)
            )

        results = {
            "successful_inferences": successful_inferences,
            "failed_inferences": failed_inferences,
            "median_invoke_latency_ms": float(np.median(latency_ms)),
            "p95_invoke_latency_ms": float(np.percentile(latency_ms, 95)),
            "pre_idle_duration_s": pre["duration_s"],
            "inference_window_duration_s": active["duration_s"],
            "post_idle_duration_s": post["duration_s"],
            "inference_window_energy_uJ": active["energy_uJ"],
            "pre_idle_power_mW": pre["mean_power_mW"],
            "post_idle_power_mW": post["mean_power_mW"],
            "matched_idle_power_mW": matched_idle_power_mw,
            "matched_idle_energy_for_active_window_uJ": matched_idle_energy_uj,
            "net_inference_window_energy_uJ": net_energy_uj,
            "net_energy_per_inference_uJ": net_energy_per_inference_uj,
            "idle_power_drift_pct": idle_drift_pct,
        }
        summary["phase_boundaries_monotonic_ns"] = boundaries
        summary["power_analysis"] = power_analysis
        summary["results"] = results

        reasons = summary["exclusion_reasons"]
        if failed_inferences:
            reasons.append(f"failed_inferences={failed_inferences}")
        reasons.extend(logger_validity_reasons(power_analysis, args, config))
        if (
            args.max_abs_idle_drift_pct is not None
            and abs(idle_drift_pct) > args.max_abs_idle_drift_pct
        ):
            reasons.append(
                f"abs_idle_power_drift_pct={abs(idle_drift_pct):.6f} exceeds "
                f"{args.max_abs_idle_drift_pct}"
            )
        observed_max_temperature = power_analysis["maximum_logged_temperature_C"]
        if args.end_temp_max_c is not None and (
            end_state["temperature_C"] > args.end_temp_max_c
            or (
                observed_max_temperature is not None
                and observed_max_temperature > args.end_temp_max_c
            )
        ):
            reasons.append(
                f"maximum/end temperature exceeds {args.end_temp_max_c} C"
            )

        summary["valid_trial"] = not reasons
        summary["status"] = "complete"
        summary["trial_end_utc"] = utc_now()

        register_row.update(
            {
                "successful_inferences": successful_inferences,
                "failed_inferences": failed_inferences,
                "pre_idle_duration_s": pre["duration_s"],
                "inference_window_duration_s": active["duration_s"],
                "post_idle_duration_s": post["duration_s"],
                "inference_window_energy_uJ": active["energy_uJ"],
                "pre_idle_power_mW": pre["mean_power_mW"],
                "post_idle_power_mW": post["mean_power_mW"],
                "idle_power_drift_pct": idle_drift_pct,
                "net_energy_per_inference_uJ": net_energy_per_inference_uj,
                "median_invoke_latency_ms": float(np.median(latency_ms)),
                "p95_invoke_latency_ms": float(np.percentile(latency_ms, 95)),
                "minimum_bus_voltage_V": power_analysis["minimum_bus_voltage_V"],
                "temperature_start_C": start_state["temperature_C"],
                "temperature_end_C": end_state["temperature_C"],
                "cpu_frequency_khz_start": start_state["cpu_frequency_khz"],
                "cpu_frequency_khz_end": end_state["cpu_frequency_khz"],
                "throttled_flags_start_hex": start_state["throttled_flags_hex"],
                "throttled_flags_end_hex": end_state["throttled_flags_hex"],
                "maximum_power_poll_gap_ms": power_analysis[
                    "maximum_power_poll_gap_ms"
                ],
                "power_poll_gaps_over_monitor_interval": power_analysis[
                    "power_poll_gaps_over_monitor_interval"
                ],
                "logger_read_errors": power_analysis["total_read_errors"],
                "valid_trial": str(summary["valid_trial"]).lower(),
                "exclusion_reason": "; ".join(reasons),
            }
        )
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        reason = f"{current_stage}: {type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        summary["valid_trial"] = False
        summary["exclusion_reasons"].append(reason)
        summary["trial_end_utc"] = utc_now()
        summary["partial_invocation_counts"] = {
            "successful_inferences": successful_inferences,
            "failed_inferences": failed_inferences,
        }
        register_row["successful_inferences"] = successful_inferences
        register_row["failed_inferences"] = failed_inferences
        register_row["valid_trial"] = "false"
        register_row["exclusion_reason"] = "; ".join(summary["exclusion_reasons"])
    finally:
        if logger_process is not None and logger_process.poll() is None:
            logger_process.terminate()
            try:
                logger_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger_process.kill()
                logger_process.wait(timeout=5)
        if logger_output_stream is not None and not logger_output_stream.closed:
            logger_output_stream.close()

        try:
            write_csv(paths["latency"], LATENCY_FIELDS, latency_rows)
            write_csv(paths["phases"], PHASE_FIELDS, phase_events)
        except Exception as evidence_exc:
            reason = f"evidence_write: {type(evidence_exc).__name__}: {evidence_exc}"
            summary["status"] = "failed"
            summary["valid_trial"] = False
            summary["exclusion_reasons"].append(reason)
            register_row["valid_trial"] = "false"
            register_row["exclusion_reason"] = "; ".join(summary["exclusion_reasons"])
            if failure is None:
                failure = evidence_exc

        evidence_integrity = {}
        for name in ("power", "latency", "phases", "logger_output"):
            evidence_path = paths[name]
            if evidence_path.is_file():
                evidence_integrity[name] = {
                    "size_bytes": evidence_path.stat().st_size,
                    "sha256": sha256_file(evidence_path),
                }
        summary["evidence_integrity"] = evidence_integrity
        if args.phase == "formal":
            summary["formal_register_row_sha256"] = register_row_sha256(register_row)

        try:
            write_json(paths["summary"], summary)
        except Exception as summary_exc:
            register_row["valid_trial"] = "false"
            existing = register_row["exclusion_reason"]
            reason = f"summary_write: {type(summary_exc).__name__}: {summary_exc}"
            register_row["exclusion_reason"] = "; ".join(
                value for value in (existing, reason) if value
            )
            if failure is None:
                failure = summary_exc

        if args.phase == "formal":
            try:
                append_formal_register(args.register, register_row)
                formal_row_written = True
            except Exception as register_exc:
                summary["formal_register_error"] = (
                    f"{type(register_exc).__name__}: {register_exc}"
                )
                summary["status"] = "failed"
                summary["valid_trial"] = False
                summary["exclusion_reasons"].append(
                    "formal_register: " + summary["formal_register_error"]
                )
                try:
                    replace_json(paths["summary"], summary)
                except Exception:
                    pass
                if failure is None:
                    failure = register_exc

    print(f"trial_id={args.trial_id}")
    print(f"status={summary['status']}")
    print(f"valid_trial={str(summary['valid_trial']).lower()}")
    print(f"evidence_directory={evidence_dir}")
    if args.phase == "formal":
        print(f"formal_register_row_written={str(formal_row_written).lower()}")
    if failure is not None:
        raise failure


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    apply_config_defaults(args, config)
    validate_arguments(args)
    if args.dry_run:
        artifact = artifact_record(args.artifact_manifest, args.model)
        artifact_info = verify_artifact(args.model_file, artifact, args.precision)
        _, bank_info = load_and_verify_bank(args.input_manifest, args.model)
        dry_run(args, config, artifact, artifact_info, bank_info)
        return
    lock_path = args.project_root / "measurements/.inference-trial.lock"
    lock_stream = acquire_exclusive_lock(
        lock_path,
        {
            "pid": os.getpid(),
            "trial_id": args.trial_id,
            "phase": args.phase,
            "started_utc": utc_now(),
        },
    )
    try:
        execute_trial(args, config)
    finally:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        lock_stream.close()


if __name__ == "__main__":
    main()
