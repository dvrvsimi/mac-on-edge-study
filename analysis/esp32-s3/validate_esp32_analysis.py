#!/usr/bin/env python3
"""Independent final audit of ESP32-S3 evidence and derived analysis artifacts.

This validator deliberately does not import the acquisition, merger, or main
analysis modules. It recomputes phase energy and headline statistics from the
retained CSV/JSON evidence, verifies identities and hashes, and checks the
generated artifact manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EVIDENCE_ROOT = REPO_ROOT.parent / "mac-on-edge-evidence"
ESP32 = REPO_ROOT / "platforms/esp32-s3"
PUBLIC_SPLIT_ROOT = ESP32 / "results/split_trials"
ARCHIVED_SPLIT_ROOT = (
    EVIDENCE_ROOT / "esp32-s3/esp-nn-1.4.1/raw/split_trials"
)
SPLIT_ROOT = (
    PUBLIC_SPLIT_ROOT if PUBLIC_SPLIT_ROOT.is_dir() else ARCHIVED_SPLIT_ROOT
)
SCHEDULE = ESP32 / "schedules/formal_espnn141_amended_a01.csv"
MERGED = SPLIT_ROOT / "merged/measurements"
PI = SPLIT_ROOT / "pi/measurements"
MAC = SPLIT_ROOT / "mac/measurements"
RPI_MANIFEST = REPO_ROOT / "runs/canonical/artifacts/tables/tflite_manifest.json"
FLASH_MANIFEST = ESP32 / "edge_energy_tflm/flash_assets/flash_bundle_manifest.json"
ANALYSIS_MANIFEST = HERE / "analysis_manifest.json"
TRIAL_TABLE = HERE / "tables/esp32_trial_summary.csv"
CONDITION_TABLE = HERE / "tables/esp32_condition_summary.csv"
CORRELATION_TABLE = HERE / "tables/platform_predictor_correlations.csv"
PAIR_TABLE = HERE / "tables/primary_near_mac_cross_platform.csv"
CROSS_TABLE = HERE / "tables/cross_platform_correlations.csv"
CHANNEL_TRIAL_TABLE = HERE / "tables/power_channel_sensitivity_by_trial.csv"
CHANNEL_CONDITION_TABLE = HERE / "tables/power_channel_sensitivity_by_condition.csv"

EXPECTED_TRIALS = 129
EXPECTED_MODELS = 43
EXPECTED_REPEATS = 3
IDLE_WINDOW_NS = 10_000_000_000
ABSOLUTE_ENERGY_TOLERANCE_UJ = 1e-4
STATISTIC_TOLERANCE = 1e-12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def assert_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tolerance:
        raise AssertionError(
            f"{label}: actual={actual!r}, expected={expected!r}, tolerance={tolerance}"
        )


def integrate(
    timestamps_ns: np.ndarray,
    values_w: np.ndarray,
    start_ns: int,
    end_ns: int,
) -> float:
    if end_ns <= start_ns:
        raise AssertionError("Non-positive integration interval")
    if timestamps_ns[0] > start_ns or timestamps_ns[-1] < end_ns:
        raise AssertionError("Samples do not bracket integration interval")
    inside = (timestamps_ns > start_ns) & (timestamps_ns < end_ns)
    times = np.concatenate(([start_ns], timestamps_ns[inside], [end_ns])).astype(
        np.float64
    )
    values = np.concatenate(
        (
            [np.interp(start_ns, timestamps_ns, values_w)],
            values_w[inside],
            [np.interp(end_ns, timestamps_ns, values_w)],
        )
    )
    return float(
        np.sum(
            (values[:-1] + values[1:])
            * 0.5
            * np.diff(times)
            / 1_000_000_000.0
        )
    )


def phase_results(
    timestamps_ns: np.ndarray,
    powers_w: np.ndarray,
    boundaries: dict[str, int],
) -> dict[str, dict[str, float]]:
    results = {}
    for phase in ("pre_idle", "active", "post_idle"):
        start = boundaries[f"{phase}_start_ns"]
        end = boundaries[f"{phase}_end_ns"]
        energy_j = integrate(timestamps_ns, powers_w, start, end)
        duration_s = (end - start) / 1_000_000_000.0
        results[phase] = {
            "energy_uJ": energy_j * 1_000_000.0,
            "mean_power_mW": energy_j / duration_s * 1_000.0,
            "duration_s": duration_s,
        }
    return results


def net_per_inference(phases: dict[str, dict[str, float]], count: int) -> float:
    idle_mw = 0.5 * (
        phases["pre_idle"]["mean_power_mW"]
        + phases["post_idle"]["mean_power_mW"]
    )
    matched_idle_uJ = idle_mw * phases["active"]["duration_s"] * 1_000.0
    return (phases["active"]["energy_uJ"] - matched_idle_uJ) / count


def percentile(values: np.ndarray, level: float) -> float:
    ordered = np.sort(values.astype(float))
    position = (len(ordered) - 1) * level / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1 - fraction) + ordered[upper] * fraction)


def read_power(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    primary_time: list[int] = []
    primary_power: list[float] = []
    auxiliary_time: list[int] = []
    auxiliary_power: list[float] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if not row["power_read_error"] and row["monotonic_ns"] and row["power_W"]:
                primary_time.append(int(row["monotonic_ns"]))
                primary_power.append(float(row["power_W"]))
            if (
                row["aux_refreshed"] == "1"
                and not row["aux_read_error"]
                and row["aux_monotonic_ns"]
                and row["bus_voltage_V"]
                and row["current_A"]
            ):
                auxiliary_time.append(int(row["aux_monotonic_ns"]))
                auxiliary_power.append(
                    float(row["bus_voltage_V"]) * float(row["current_A"])
                )
    return (
        np.asarray(primary_time, dtype=np.int64),
        np.asarray(primary_power, dtype=np.float64),
        np.asarray(auxiliary_time, dtype=np.int64),
        np.asarray(auxiliary_power, dtype=np.float64),
    )


def read_boundaries(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as stream:
        events = list(csv.DictReader(stream))
    if len(events) != 2 or [row["edge"] for row in events] != ["rising", "falling"]:
        raise AssertionError(f"Unexpected GPIO sequence in {path}")
    rising = int(events[0]["monotonic_ns"])
    falling = int(events[1]["monotonic_ns"])
    if falling <= rising:
        raise AssertionError(f"Non-positive GPIO active interval in {path}")
    return {
        "pre_idle_start_ns": rising - IDLE_WINDOW_NS,
        "pre_idle_end_ns": rising,
        "active_start_ns": rising,
        "active_end_ns": falling,
        "post_idle_start_ns": falling,
        "post_idle_end_ns": falling + IDLE_WINDOW_NS,
    }


def check_evidence_hashes(trial_id: str, merged: dict) -> None:
    power_summary_path = PI / trial_id / "power_capture_summary.json"
    serial_summary_path = MAC / trial_id / "serial_trial_summary.json"
    if sha256_file(power_summary_path) != merged["source_evidence"]["power_summary"]["sha256"]:
        raise AssertionError(f"Merged power-summary hash mismatch: {trial_id}")
    if sha256_file(serial_summary_path) != merged["source_evidence"]["serial_summary"]["sha256"]:
        raise AssertionError(f"Merged serial-summary hash mismatch: {trial_id}")

    power_summary = load_json(power_summary_path)
    serial_summary = load_json(serial_summary_path)
    power_files = {
        "power": PI / trial_id / "raw_power.csv",
        "gpio": PI / trial_id / "gpio_phase_events.csv",
        "gpio_monitor_output": PI / trial_id / "gpiomon_output.txt",
        "logger_output": PI / trial_id / "logger_output.txt",
    }
    serial_files = {
        "latency": MAC / trial_id / "invocation_latency.csv",
        "uart": MAC / trial_id / "raw_uart.csv",
    }
    for key, path in {**power_files, **serial_files}.items():
        source = power_summary if key in power_files else serial_summary
        expected = source["evidence_integrity"][key]
        if path.stat().st_size != int(expected["size_bytes"]):
            raise AssertionError(f"Evidence size mismatch: {path}")
        if sha256_file(path) != expected["sha256"]:
            raise AssertionError(f"Evidence hash mismatch: {path}")


def main() -> None:
    with SCHEDULE.open(newline="", encoding="utf-8") as stream:
        schedule = list(csv.DictReader(stream))
    if len(schedule) != EXPECTED_TRIALS:
        raise AssertionError(f"Expected {EXPECTED_TRIALS} schedule rows")
    if sorted(int(row["execution_order"]) for row in schedule) != list(
        range(1, EXPECTED_TRIALS + 1)
    ):
        raise AssertionError("Execution orders are not exactly 1..129")
    if len({row["trial_id"] for row in schedule}) != EXPECTED_TRIALS:
        raise AssertionError("Trial IDs are not unique")

    rpi_manifest = {row["model"]: row for row in load_json(RPI_MANIFEST)}
    flash = load_json(FLASH_MANIFEST)
    flash_models = {row["model"]: row for row in flash["models"]}
    flash_banks = {row["task"]: row for row in flash["input_banks"]}
    if set(rpi_manifest) != set(flash_models) or len(flash_models) != EXPECTED_MODELS:
        raise AssertionError("Frozen Raspberry Pi and ESP32 model sets differ")
    for model in flash_models:
        if flash_models[model]["sha256"] != rpi_manifest[model]["int8_sha256"]:
            raise AssertionError(f"Frozen model hash differs across platforms: {model}")

    rows: list[dict] = []
    firmware_hashes: set[str] = set()
    source_bank_hashes: dict[str, set[str]] = {}
    quantized_bank_hashes: dict[str, set[str]] = {}
    maximum_primary_error = 0.0
    maximum_phase_error = 0.0
    maximum_latency_error = 0.0
    smallest_primary_step_w = math.inf
    for plan in schedule:
        trial_id = plan["trial_id"]
        summary = load_json(MERGED / trial_id / "trial_summary.json")
        if summary["status"] != "complete" or summary["valid_trial"] is not True:
            raise AssertionError(f"Accepted trial is not valid/complete: {trial_id}")
        if (
            summary["trial_id"] != trial_id
            or summary["model"] != plan["model"]
            or int(summary["repeat_index"]) != int(plan["repeat_index"])
            or int(summary["execution_order"]) != int(plan["execution_order"])
        ):
            raise AssertionError(f"Schedule identity mismatch: {trial_id}")
        check_evidence_hashes(trial_id, summary)

        firmware = summary["firmware"]
        if firmware["artifact_sha256"] != plan["model_sha256"]:
            raise AssertionError(f"Schedule/firmware model hash mismatch: {trial_id}")
        if firmware["artifact_sha256"] != rpi_manifest[plan["model"]]["int8_sha256"]:
            raise AssertionError(f"Cross-platform artifact mismatch: {trial_id}")
        firmware_hashes.add(firmware["firmware_elf_sha256"])
        task = firmware["task"]
        source_bank_hashes.setdefault(task, set()).add(
            firmware["source_input_sequence_sha256"]
        )
        quantized_bank_hashes.setdefault(task, set()).add(
            firmware["quantized_input_bank_sha256"]
        )
        fixed_controls = {
            "firmware_version": "10",
            "cpu_frequency_mhz": "240",
            "kernel_mode": "esp_nn_optimized",
            "model_storage": "memory_mapped_flash",
            "tensor_arena_placement": "psram",
            "input_bank_trial_storage": "psram",
            "warmup_count": "25",
            "settle_ms": "5000",
            "window_target_ms": "10000",
            "phase_signal_gpio": "4",
            "phase_signal_mode": "active_gate",
            "phase_signal_edge_sequence": "rising,falling",
            "trial_status": "pass",
            "failed_inferences": "0",
        }
        for key, expected in fixed_controls.items():
            if firmware[key] != expected:
                raise AssertionError(f"Firmware control {key} differs: {trial_id}")

        boundaries = read_boundaries(PI / trial_id / "gpio_phase_events.csv")
        capture = load_json(PI / trial_id / "power_capture_summary.json")
        if boundaries != {
            key: int(value)
            for key, value in capture["phase_boundaries_host_monotonic_ns"].items()
        }:
            raise AssertionError(f"GPIO/capture boundaries differ: {trial_id}")
        primary_t, primary_w, auxiliary_t, auxiliary_w = read_power(
            PI / trial_id / "raw_power.csv"
        )
        if np.any(np.diff(primary_t) <= 0) or np.any(np.diff(auxiliary_t) <= 0):
            raise AssertionError(f"Non-monotonic power timestamps: {trial_id}")
        unique_primary = np.unique(primary_w)
        if len(unique_primary) > 1:
            smallest_primary_step_w = min(
                smallest_primary_step_w,
                float(np.min(np.diff(unique_primary))),
            )
        primary_phases = phase_results(primary_t, primary_w, boundaries)
        auxiliary_phases = phase_results(auxiliary_t, auxiliary_w, boundaries)
        successful = int(firmware["successful_inferences"])
        primary_net = net_per_inference(primary_phases, successful)
        auxiliary_net = net_per_inference(auxiliary_phases, successful)
        stored_net = float(summary["results"]["net_energy_per_inference_uJ"])
        maximum_primary_error = max(maximum_primary_error, abs(primary_net - stored_net))
        assert_close(
            primary_net,
            stored_net,
            ABSOLUTE_ENERGY_TOLERANCE_UJ,
            f"Net energy {trial_id}",
        )
        for phase in ("pre_idle", "active", "post_idle"):
            stored_phase = float(summary["power_analysis"]["phases"][phase]["energy_uJ"])
            error = abs(primary_phases[phase]["energy_uJ"] - stored_phase)
            maximum_phase_error = max(maximum_phase_error, error)
            assert_close(
                primary_phases[phase]["energy_uJ"],
                stored_phase,
                ABSOLUTE_ENERGY_TOLERANCE_UJ,
                f"{phase} energy {trial_id}",
            )

        latencies = []
        with (MAC / trial_id / "invocation_latency.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            for row in csv.DictReader(stream):
                if row["success"] == "True":
                    latencies.append(float(row["latency_us"]) / 1000.0)
        latency_array = np.asarray(latencies, dtype=float)
        if len(latency_array) != successful:
            raise AssertionError(f"Latency/inference count differs: {trial_id}")
        median = percentile(latency_array, 50)
        p95 = percentile(latency_array, 95)
        median_error = abs(median - float(summary["results"]["median_invoke_latency_ms"]))
        p95_error = abs(p95 - float(summary["results"]["p95_invoke_latency_ms"]))
        maximum_latency_error = max(maximum_latency_error, median_error, p95_error)
        assert_close(
            median,
            float(summary["results"]["median_invoke_latency_ms"]),
            STATISTIC_TOLERANCE,
            f"Median latency {trial_id}",
        )
        assert_close(
            p95,
            float(summary["results"]["p95_invoke_latency_ms"]),
            STATISTIC_TOLERANCE,
            f"P95 latency {trial_id}",
        )
        rows.append(
            {
                "trial_id": trial_id,
                "model": plan["model"],
                "repeat_index": int(plan["repeat_index"]),
                "primary_energy_uJ": primary_net,
                "auxiliary_energy_uJ": auxiliary_net,
                "median_latency_ms": median,
                "incremental_power_mW": (
                    primary_phases["active"]["mean_power_mW"]
                    - 0.5
                    * (
                        primary_phases["pre_idle"]["mean_power_mW"]
                        + primary_phases["post_idle"]["mean_power_mW"]
                    )
                ),
                "matched_idle_power_mW": 0.5
                * (
                    primary_phases["pre_idle"]["mean_power_mW"]
                    + primary_phases["post_idle"]["mean_power_mW"]
                ),
            }
        )

    if len(firmware_hashes) != 1:
        raise AssertionError("Accepted trials used multiple firmware builds")
    for task, values in source_bank_hashes.items():
        if len(values) != 1 or next(iter(values)) != flash_banks[task]["source_sequence_sha256"]:
            raise AssertionError(f"Source input bank differs for task {task}")
    for task, values in quantized_bank_hashes.items():
        if len(values) != 1 or next(iter(values)) != flash_banks[task]["sha256"]:
            raise AssertionError(f"Quantized input bank differs for task {task}")

    raw_trials = pd.DataFrame(rows).sort_values("trial_id").reset_index(drop=True)
    saved_trials = pd.read_csv(TRIAL_TABLE).sort_values("trial_id").reset_index(drop=True)
    if raw_trials["trial_id"].tolist() != saved_trials["trial_id"].tolist():
        raise AssertionError("Generated trial table has different trial identities")
    for raw_column, saved_column in (
        ("primary_energy_uJ", "net_energy_per_inference_uJ"),
        ("median_latency_ms", "median_latency_ms"),
        ("incremental_power_mW", "incremental_active_power_mW"),
        ("matched_idle_power_mW", "matched_idle_power_mW"),
    ):
        maximum = float(
            np.max(
                np.abs(
                    raw_trials[raw_column].to_numpy(float)
                    - saved_trials[saved_column].to_numpy(float)
                )
            )
        )
        if maximum > ABSOLUTE_ENERGY_TOLERANCE_UJ:
            raise AssertionError(f"Generated trial column differs: {saved_column}")

    raw_conditions = (
        raw_trials.groupby("model", sort=True)
        .agg(
            energy_mean_uJ=("primary_energy_uJ", "mean"),
            energy_sd_uJ=("primary_energy_uJ", "std"),
            median_latency_mean_ms=("median_latency_ms", "mean"),
            auxiliary_energy_mean_uJ=("auxiliary_energy_uJ", "mean"),
        )
        .reset_index()
    )
    saved_conditions = pd.read_csv(CONDITION_TABLE).sort_values("model").reset_index(drop=True)
    if raw_conditions["model"].tolist() != saved_conditions["model"].tolist():
        raise AssertionError("Generated condition table has different model identities")
    for column in ("energy_mean_uJ", "energy_sd_uJ", "median_latency_mean_ms"):
        error = float(
            np.max(
                np.abs(
                    raw_conditions[column].to_numpy(float)
                    - saved_conditions[column].to_numpy(float)
                )
            )
        )
        if error > ABSOLUTE_ENERGY_TOLERANCE_UJ:
            raise AssertionError(f"Generated condition column differs: {column}")

    correlations = pd.read_csv(CORRELATION_TABLE)
    headline = {}
    for platform, outcome in (
        ("esp32_s3", saved_conditions["energy_mean_uJ"].to_numpy(float)),
        ("raspberry_pi_4", saved_conditions["rpi_energy_mean_uJ"].to_numpy(float)),
    ):
        for scale in ("raw", "log10"):
            macs = saved_conditions["MACs"].to_numpy(float)
            y = outcome.copy()
            if scale == "log10":
                macs = np.log10(macs)
                y = np.log10(y)
            expected = correlations[
                (correlations["platform"] == platform)
                & (correlations["predictor"] == "MACs")
                & (correlations["scale"] == scale)
            ].iloc[0]
            actual_pearson = pearsonr(macs, y).statistic
            actual_spearman = spearmanr(macs, y).statistic
            assert_close(
                actual_pearson,
                float(expected["pearson_r"]),
                STATISTIC_TOLERANCE,
                f"{platform} {scale} MAC Pearson",
            )
            assert_close(
                actual_spearman,
                float(expected["spearman_rho"]),
                STATISTIC_TOLERANCE,
                f"{platform} {scale} MAC Spearman",
            )
            headline[f"{platform}_{scale}_mac_pearson_r"] = actual_pearson

    cross = pd.read_csv(CROSS_TABLE)
    cross_expected = cross[(cross["metric"] == "energy") & (cross["scale"] == "log10")].iloc[0]
    cross_r = pearsonr(
        np.log10(saved_conditions["rpi_energy_mean_uJ"]),
        np.log10(saved_conditions["energy_mean_uJ"]),
    ).statistic
    assert_close(
        cross_r,
        float(cross_expected["pearson_r"]),
        STATISTIC_TOLERANCE,
        "Cross-platform log energy Pearson",
    )

    channel_trials = pd.read_csv(CHANNEL_TRIAL_TABLE).sort_values("trial_id").reset_index(drop=True)
    assert_close(
        float(
            np.max(
                np.abs(
                    channel_trials["auxiliary_voltage_times_current_net_energy_uJ"].to_numpy(float)
                    - raw_trials["auxiliary_energy_uJ"].to_numpy(float)
                )
            )
        ),
        0.0,
        ABSOLUTE_ENERGY_TOLERANCE_UJ,
        "Auxiliary per-trial table",
    )
    channel_conditions = pd.read_csv(CHANNEL_CONDITION_TABLE).sort_values("model").reset_index(drop=True)
    channel_raw_r = pearsonr(
        channel_conditions["primary_power_register_energy_mean_uJ"],
        channel_conditions["auxiliary_voltage_times_current_energy_mean_uJ"],
    ).statistic
    channel_log_r = pearsonr(
        np.log10(channel_conditions["primary_power_register_energy_mean_uJ"]),
        np.log10(channel_conditions["auxiliary_voltage_times_current_energy_mean_uJ"]),
    ).statistic
    channel_spearman = spearmanr(
        channel_conditions["primary_power_register_energy_mean_uJ"],
        channel_conditions["auxiliary_voltage_times_current_energy_mean_uJ"],
    ).statistic

    pairs = pd.read_csv(PAIR_TABLE)
    condition_index = saved_conditions.set_index("model")
    pair_results = {}
    for _, pair in pairs.iterrows():
        standard = condition_index.loc[pair["standard_model"]]
        depthwise = condition_index.loc[pair["depthwise_model"]]
        ratio = depthwise["energy_mean_uJ"] / standard["energy_mean_uJ"]
        assert_close(
            ratio,
            float(pair["esp32_energy_ratio_depthwise_over_standard"]),
            STATISTIC_TOLERANCE,
            f"Primary pair ratio {pair['task']}",
        )
        pair_results[pair["task"]] = float(ratio)

    analysis_manifest = load_json(ANALYSIS_MANIFEST)
    for relative, expected_hash in analysis_manifest["outputs"].items():
        path = REPO_ROOT / relative
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise AssertionError(f"Analysis-manifest output mismatch: {path}")

    conformance = load_json(
        REPO_ROOT
        / "results/esp32-s3/conformance/20261012T142448Z_esp32_43_model_conformance_summary.json"
    )
    report = {
        "audit_status": "pass",
        "audit_date": "2026-10-13",
        "validator_sha256": sha256_file(Path(__file__).resolve()),
        "analysis_manifest_sha256": sha256_file(ANALYSIS_MANIFEST),
        "accepted_trial_count": len(raw_trials),
        "model_condition_count": raw_trials["model"].nunique(),
        "technical_repetitions_per_model": EXPECTED_REPEATS,
        "artifact_hash_mismatches": 0,
        "input_bank_hash_mismatches": 0,
        "firmware_build_count": len(firmware_hashes),
        "raw_evidence_hash_mismatches": 0,
        "raw_energy_recomputation_mismatches": 0,
        "maximum_net_energy_recomputation_error_uJ": maximum_primary_error,
        "maximum_phase_energy_recomputation_error_uJ": maximum_phase_error,
        "maximum_latency_recomputation_error_ms": maximum_latency_error,
        "primary_power_smallest_observed_step_W": float(smallest_primary_step_w),
        "incremental_active_power_mW_min": float(raw_trials["incremental_power_mW"].min()),
        "incremental_active_power_mW_max": float(raw_trials["incremental_power_mW"].max()),
        "matched_idle_power_mW_min": float(raw_trials["matched_idle_power_mW"].min()),
        "matched_idle_power_mW_max": float(raw_trials["matched_idle_power_mW"].max()),
        "auxiliary_over_primary_trial_ratio_min": float(
            channel_trials["auxiliary_over_primary_energy_ratio"].min()
        ),
        "auxiliary_over_primary_trial_ratio_median": float(
            channel_trials["auxiliary_over_primary_energy_ratio"].median()
        ),
        "auxiliary_over_primary_trial_ratio_max": float(
            channel_trials["auxiliary_over_primary_energy_ratio"].max()
        ),
        "primary_vs_auxiliary_condition_raw_pearson_r": float(channel_raw_r),
        "primary_vs_auxiliary_condition_log_pearson_r": float(channel_log_r),
        "primary_vs_auxiliary_condition_spearman_rho": float(channel_spearman),
        "cross_platform_log_energy_pearson_r": float(cross_r),
        "primary_pair_esp32_depthwise_over_standard": pair_results,
        "conformance_model_count": int(conformance["completed_model_count"]),
        "conformance_classification_comparisons": 5040,
        "conformance_classifier_decision_mismatches": int(
            conformance["classifier_decision_mismatch_count"]
        ),
        "headline_correlations": headline,
        "interpretation_limits": [
            "Absolute INA226 current, power and energy are nominal and not traceably calibrated.",
            "The voltage-times-current channel has a different absolute scale but preserves condition ordering.",
            "GPIO4 phase signalling adds a small consistent active-only load that was not independently metered.",
            "One classification comparison changed predicted class in desktop-versus-ESP32 conformance testing.",
            "Results are from one ESP32-S3 unit with three technical repetitions per condition.",
        ],
    }
    output = HERE / "validation_report.json"
    with output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
