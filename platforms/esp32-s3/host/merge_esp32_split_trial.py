#!/usr/bin/env python3
"""Merge Mac UART evidence with Raspberry Pi power evidence for one trial."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path


class MergeError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MergeError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise MergeError(f"Expected a JSON object in {path}")
    return value


def phase_duration_crosscheck(serial_summary: dict, power_summary: dict) -> dict:
    firmware = serial_summary["phase_boundaries_esp_timer_us"]
    pi = power_summary["phase_boundaries_host_monotonic_ns"]
    checks = {}
    for phase in ("pre_idle", "active", "post_idle"):
        firmware_ms = (
            int(firmware[f"{phase}_end"]) - int(firmware[f"{phase}_start"])
        ) / 1000.0
        pi_ms = (
            int(pi[f"{phase}_end_ns"]) - int(pi[f"{phase}_start_ns"])
        ) / 1_000_000.0
        checks[phase] = {
            "firmware_duration_ms": firmware_ms,
            "pi_gpio_duration_ms": pi_ms,
            "absolute_difference_ms": abs(firmware_ms - pi_ms),
        }
    return checks


def merge_summaries(
    serial_summary: dict,
    power_summary: dict,
    acceptance_limits: dict | None = None,
) -> dict:
    serial_trial_id = str(serial_summary.get("plan", {}).get("trial_id", ""))
    power_trial_id = str(power_summary.get("trial_id", ""))
    if not serial_trial_id or serial_trial_id != power_trial_id:
        raise MergeError(
            f"Trial ID mismatch: serial={serial_trial_id!r}, power={power_trial_id!r}"
        )
    if serial_summary.get("status") != "complete" or not serial_summary.get(
        "valid_serial_trial"
    ):
        raise MergeError("Mac serial evidence is not a complete valid trial")
    if power_summary.get("status") != "complete" or not power_summary.get(
        "valid_power_capture"
    ):
        raise MergeError("Pi power evidence is not a complete valid capture")

    serial_results = serial_summary["results"]
    power_results = power_summary["results"]
    serial_window_s = float(serial_summary["plan"]["window_s"])
    power_window_s = float(power_summary["idle_window_s"])
    if not math.isclose(serial_window_s, power_window_s, rel_tol=0.0, abs_tol=1e-9):
        raise MergeError(
            "Window-duration mismatch: "
            f"serial={serial_window_s}s, power={power_window_s}s"
        )
    successful = int(serial_results["successful_inferences"])
    net_window_uj = float(power_results["net_inference_window_energy_uJ"])
    if successful <= 0 or not math.isfinite(net_window_uj):
        raise MergeError("Invalid inference count or net energy")
    timing = phase_duration_crosscheck(serial_summary, power_summary)
    maximum_timing_difference_ms = max(
        float(check["absolute_difference_ms"]) for check in timing.values()
    )
    monitor_interval_ms = float(
        power_summary["monitor_state_start"]["update_interval_ms"]
    )
    if not math.isfinite(monitor_interval_ms) or monitor_interval_ms <= 0:
        raise MergeError("Invalid INA226 update interval in Pi evidence")
    active_alignment_difference_ms = float(
        timing["active"]["absolute_difference_ms"]
    )
    alignment_consistent = active_alignment_difference_ms <= monitor_interval_ms
    exclusion_reasons = (
        []
        if alignment_consistent
        else [
            "active phase-duration disagreement exceeded one INA226 update interval"
        ]
    )
    if acceptance_limits is not None:
        maximum_idle_drift = float(
            acceptance_limits["maximum_absolute_idle_drift_pct"]
        )
        maximum_power_gap = float(acceptance_limits["maximum_power_poll_gap_ms"])
        minimum_bus_voltage = float(acceptance_limits["minimum_bus_voltage_V"])
        observed_idle_drift = abs(float(power_results["idle_power_drift_pct"]))
        observed_power_gap = float(power_summary["power_analysis"]["maximum_power_poll_gap_ms"])
        observed_bus_voltage = float(power_summary["power_analysis"]["minimum_bus_voltage_V"])
        if observed_idle_drift > maximum_idle_drift:
            exclusion_reasons.append(
                f"absolute idle-power drift {observed_idle_drift:.6f}% exceeded "
                f"{maximum_idle_drift:.6f}%"
            )
        if observed_power_gap > maximum_power_gap:
            exclusion_reasons.append(
                f"maximum power polling gap {observed_power_gap:.6f} ms exceeded "
                f"{maximum_power_gap:.6f} ms"
            )
        if observed_bus_voltage < minimum_bus_voltage:
            exclusion_reasons.append(
                f"minimum bus voltage {observed_bus_voltage:.6f} V was below "
                f"{minimum_bus_voltage:.6f} V"
            )

    results = {
        **power_results,
        **serial_results,
        "net_energy_per_inference_uJ": net_window_uj / successful,
    }
    return {
        "schema_version": 1,
        "status": "complete",
        "valid_trial": not exclusion_reasons,
        "exclusion_reasons": exclusion_reasons,
        "warnings": list(power_summary.get("warnings", [])),
        "trial_id": serial_trial_id,
        "model": serial_summary["plan"]["model"],
        "precision": "int8",
        "phase": serial_summary["plan"]["phase"],
        "repeat_index": serial_summary["plan"]["repeat_index"],
        "execution_order": serial_summary["plan"]["execution_order"],
        "plan": serial_summary["plan"],
        "firmware": serial_summary["firmware"],
        "monitor_state_start": power_summary["monitor_state_start"],
        "monitor_state_end": power_summary["monitor_state_end"],
        "phase_duration_crosscheck": timing,
        "maximum_phase_duration_difference_ms": maximum_timing_difference_ms,
        "active_phase_duration_difference_ms": active_alignment_difference_ms,
        "active_alignment_limit_ms": monitor_interval_ms,
        "acceptance_limits": acceptance_limits,
        "phase_duration_crosscheck_interpretation": (
            "Pi GPIO timestamps define integration; active-duration disagreement "
            "must not exceed one INA226 update interval"
        ),
        "power_analysis": power_summary["power_analysis"],
        "results": results,
        "calibration": power_summary["calibration"],
        "measurement_boundary": power_summary["measurement_boundary"],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge matching Mac UART and Pi power summaries."
    )
    parser.add_argument("--serial-summary", required=True, type=Path)
    parser.add_argument("--power-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    serial_summary = load_json(args.serial_summary)
    power_summary = load_json(args.power_summary)
    acceptance_limits = None
    if args.config is not None:
        try:
            with args.config.open("rb") as stream:
                config = tomllib.load(stream)
            acceptance_limits = config["formal_measurement"]
        except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
            raise MergeError(f"Cannot load formal acceptance limits: {exc}") from exc
    merged = merge_summaries(serial_summary, power_summary, acceptance_limits)
    merged["source_evidence"] = {
        "serial_summary": {
            "path": str(args.serial_summary),
            "sha256": sha256_file(args.serial_summary),
        },
        "power_summary": {
            "path": str(args.power_summary),
            "sha256": sha256_file(args.power_summary),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"trial_id={merged['trial_id']}")
    print(f"valid_trial={str(merged['valid_trial']).lower()}")
    print(
        "net_energy_per_inference_uJ="
        f"{merged['results']['net_energy_per_inference_uJ']:.9f}"
    )
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
