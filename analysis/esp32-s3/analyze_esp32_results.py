#!/usr/bin/env python3
"""Generate reproducible ESP32-S3 and cross-platform result artifacts.

Accepted ESP32 trial summaries provide the primary results, while retained raw
power evidence supports an independent voltage-times-current sensitivity check.
Static model quantities and Raspberry Pi INT8 condition summaries come from the
frozen Raspberry Pi analysis bundle. The script never edits raw evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, spearmanr


ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parents[1]
EVIDENCE_ROOT = REPO_ROOT.parent / "mac-on-edge-evidence"
ESP32_ROOT = REPO_ROOT / "platforms/esp32-s3"
TABLE_DIR = ANALYSIS_DIR / "tables"
FIGURE_DIR = ANALYSIS_DIR / "figures"

PUBLIC_SPLIT_ROOT = ESP32_ROOT / "results/split_trials"
ARCHIVED_SPLIT_ROOT = (
    EVIDENCE_ROOT / "esp32-s3/esp-nn-1.4.1/raw/split_trials"
)
SPLIT_ROOT = (
    PUBLIC_SPLIT_ROOT if PUBLIC_SPLIT_ROOT.is_dir() else ARCHIVED_SPLIT_ROOT
)

SCHEDULE = ESP32_ROOT / "schedules/formal_espnn141_amended_a01.csv"
MERGED_ROOT = SPLIT_ROOT / "merged/measurements"
MAC_ROOT = SPLIT_ROOT / "mac/measurements"
PI_ROOT = SPLIT_ROOT / "pi/measurements"
CONTROLS = ESP32_ROOT / "measurement_controls.toml"
CONFORMANCE = (
    REPO_ROOT
    / "results/esp32-s3/conformance/20261012T142448Z_esp32_43_model_conformance_summary.json"
)
FAILED_UART = (
    MAC_ROOT
    / "formal_espnn141_esp32s3_r02_o011_highres_lowchan_20_int8"
    / "serial_trial_summary.json"
)
RPI_CONDITIONS = (
    REPO_ROOT / "analysis/raspberry-pi/tables/rpi4_condition_summary.csv"
)
RPI_TRIALS = (
    REPO_ROOT / "results/raspberry-pi/measurement_trials_formal.csv"
)
COMPLEXITY = (
    REPO_ROOT / "runs/canonical/artifacts/tables/complexity_table.csv"
)

ANALYSIS_SEED = 20260827
BOOTSTRAP_REPLICATES = 10_000
EXPECTED_MODELS = 43
EXPECTED_REPEATS = 3
EXPECTED_TRIALS = EXPECTED_MODELS * EXPECTED_REPEATS

PRIMARY_PAIRS = [
    ("CIFAR-10", "std_conv_32", "dw_conv_64"),
    ("Speech Commands", "kws_std_conv_32", "kws_dw_conv_64"),
]
SENSITIVITY_PAIRS = [
    *[(task, standard, depthwise, "primary") for task, standard, depthwise in PRIMARY_PAIRS],
    ("CIFAR-10", "std_conv_36", "dw_conv_72", "exploratory"),
    ("CIFAR-10", "std_conv_40", "dw_conv_80", "exploratory"),
    ("CIFAR-10", "std_conv_28", "dw_conv_56", "exploratory"),
    ("CIFAR-10", "std_conv_24", "dw_conv_48", "exploratory"),
    ("CIFAR-10", "std_conv_20", "dw_conv_40", "exploratory"),
    ("Speech Commands", "kws_std_conv_28", "kws_dw_conv_56", "exploratory"),
    ("Speech Commands", "kws_std_conv_24", "kws_dw_conv_48", "exploratory"),
    ("Speech Commands", "kws_std_conv_20", "kws_dw_conv_40", "exploratory"),
]

FAMILY_LABELS = {
    "bottleneck_residual": "bottleneck residual",
    "dw_conv": "dw conv",
    "highres_lowchan": "highres lowchan",
    "kws": "kws",
    "kws_dense_bottleneck": "kws dense bottleneck",
    "kws_dw_conv": "kws dw conv",
    "kws_std_conv": "kws std conv",
    "lowres_highchan": "lowres highchan",
    "mlp": "mlp",
    "mobilenet_vww": "mobilenet vww",
    "resnet": "resnet",
    "std_conv": "std conv",
    "toyadmos_ae": "toyadmos ae",
}
# This is the same model-family palette used by the Raspberry Pi figures.
FAMILY_COLORS = {
    "bottleneck_residual": "#1f77b4",
    "dw_conv": "#ff7f0e",
    "highres_lowchan": "#ffbb78",
    "kws": "#98df8a",
    "kws_dense_bottleneck": "#d62728",
    "kws_dw_conv": "#9467bd",
    "kws_std_conv": "#8c564b",
    "lowres_highchan": "#c49c94",
    "mlp": "#f7b6d2",
    "mobilenet_vww": "#7f7f7f",
    "resnet": "#bcbd22",
    "std_conv": "#17becf",
    "toyadmos_ae": "#9edae5",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def percentile_interval(values: list[float] | np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return math.nan, math.nan
    return tuple(np.percentile(finite, [2.5, 97.5]))


def task_domain(value: str) -> str:
    return {"cifar10_probe": "cifar10", "kws_probe": "kws"}.get(value, value)


def load_trial_table() -> tuple[pd.DataFrame, list[Path]]:
    with SCHEDULE.open(newline="", encoding="utf-8") as stream:
        schedule = list(csv.DictReader(stream))
    if len(schedule) != EXPECTED_TRIALS:
        raise RuntimeError(f"Expected {EXPECTED_TRIALS} schedule rows; got {len(schedule)}")

    rows: list[dict] = []
    sources: list[Path] = []
    evidence_files = [
        (MAC_ROOT, "raw_uart.csv"),
        (MAC_ROOT, "invocation_latency.csv"),
        (MAC_ROOT, "serial_trial_summary.json"),
        (PI_ROOT, "raw_power.csv"),
        (PI_ROOT, "gpio_phase_events.csv"),
        (PI_ROOT, "gpiomon_output.txt"),
        (PI_ROOT, "logger_output.txt"),
        (PI_ROOT, "power_capture_summary.json"),
    ]
    for expected in schedule:
        trial_id = expected["trial_id"]
        summary_path = MERGED_ROOT / trial_id / "trial_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Missing merged summary: {summary_path}")
        for base, filename in evidence_files:
            path = base / trial_id / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty retained evidence: {path}")
        summary = load_json(summary_path)
        if summary.get("valid_trial") is not True or summary.get("status") != "complete":
            raise RuntimeError(f"Invalid accepted trial: {trial_id}")
        if (
            summary.get("trial_id") != trial_id
            or summary.get("model") != expected["model"]
            or int(summary.get("repeat_index")) != int(expected["repeat_index"])
            or int(summary.get("execution_order")) != int(expected["execution_order"])
        ):
            raise RuntimeError(f"Schedule/summary identity mismatch: {trial_id}")
        result = summary["results"]
        power = summary["power_analysis"]
        active = power["phases"]["active"]
        firmware = summary["firmware"]
        if firmware["esp_nn_component_version"] != "1.4.1":
            raise RuntimeError(f"Wrong ESP-NN version: {trial_id}")
        rows.append(
            {
                "trial_id": trial_id,
                "model": summary["model"],
                "repeat_index": int(summary["repeat_index"]),
                "execution_order": int(summary["execution_order"]),
                "successful_inferences": int(result["successful_inferences"]),
                "failed_inferences": int(result["failed_inferences"]),
                "net_energy_per_inference_uJ": float(result["net_energy_per_inference_uJ"]),
                "median_latency_ms": float(result["median_invoke_latency_ms"]),
                "p95_latency_ms": float(result["p95_invoke_latency_ms"]),
                "active_duration_s": float(active["duration_s"]),
                "active_mean_power_mW": float(active["mean_power_mW"]),
                "matched_idle_power_mW": float(result["matched_idle_power_mW"]),
                "incremental_active_power_mW": float(active["mean_power_mW"])
                - float(result["matched_idle_power_mW"]),
                "pre_idle_power_mW": float(result["pre_idle_power_mW"]),
                "post_idle_power_mW": float(result["post_idle_power_mW"]),
                "idle_power_drift_pct": float(result["idle_power_drift_pct"]),
                "minimum_bus_voltage_V": float(power["minimum_bus_voltage_V"]),
                "mean_power_poll_gap_ms": float(power["mean_power_poll_gap_ms"]),
                "p95_power_poll_gap_ms": float(power["p95_power_poll_gap_ms"]),
                "maximum_power_poll_gap_ms": float(power["maximum_power_poll_gap_ms"]),
                "power_read_errors": int(power["power_read_errors"]),
                "auxiliary_read_errors": int(power["auxiliary_read_errors"]),
                "active_alignment_difference_ms": float(
                    summary["active_phase_duration_difference_ms"]
                ),
                "temperature_start_C": float(firmware["temperature_start_C"]),
                "temperature_end_C": float(firmware["temperature_end_C"]),
                "maximum_temperature_C": max(
                    float(firmware["temperature_start_C"]),
                    float(firmware["temperature_end_C"]),
                ),
                "valid_trial": True,
            }
        )
        sources.append(summary_path)
    frame = pd.DataFrame(rows).sort_values("execution_order").reset_index(drop=True)
    coverage = frame.groupby("model")["repeat_index"].apply(lambda x: sorted(x.tolist()))
    if len(coverage) != EXPECTED_MODELS or any(x != [1, 2, 3] for x in coverage):
        raise RuntimeError("Every model must have exactly repeats 1, 2 and 3")
    return frame, sources


def load_condition_table(trials: pd.DataFrame) -> pd.DataFrame:
    grouped = trials.groupby("model", sort=True)
    conditions = grouped.agg(
        valid_trial_count=("trial_id", "count"),
        successful_inferences_mean=("successful_inferences", "mean"),
        energy_mean_uJ=("net_energy_per_inference_uJ", "mean"),
        energy_sd_uJ=("net_energy_per_inference_uJ", "std"),
        median_latency_mean_ms=("median_latency_ms", "mean"),
        p95_latency_mean_ms=("p95_latency_ms", "mean"),
        active_mean_power_mW=("active_mean_power_mW", "mean"),
        matched_idle_power_mW=("matched_idle_power_mW", "mean"),
        incremental_active_power_mW=("incremental_active_power_mW", "mean"),
        minimum_bus_voltage_V=("minimum_bus_voltage_V", "min"),
        maximum_power_poll_gap_ms=("maximum_power_poll_gap_ms", "max"),
        maximum_abs_idle_drift_pct=(
            "idle_power_drift_pct",
            lambda values: np.abs(values).max(),
        ),
        maximum_temperature_C=(
            "maximum_temperature_C",
            "max",
        ),
    ).reset_index()
    conditions["energy_cv_pct"] = (
        100.0 * conditions["energy_sd_uJ"] / conditions["energy_mean_uJ"]
    )

    rpi = pd.read_csv(RPI_CONDITIONS)
    rpi = rpi[rpi["precision"] == "int8"].copy()
    if len(rpi) != EXPECTED_MODELS or rpi["model"].nunique() != EXPECTED_MODELS:
        raise RuntimeError("Raspberry Pi INT8 condition table must contain 43 unique models")
    rpi["task_domain"] = rpi["task"].map(task_domain)
    keep = [
        "model",
        "task",
        "task_domain",
        "family",
        "experimental_role",
        "params",
        "MACs",
        "activation_output_bytes",
        "estimated_activation_rw_bytes",
        "model_size_KB",
        "accuracy",
        "balanced_accuracy",
        "reconstruction_mse",
        "auc",
        "pauc",
        "static_parameter_bytes",
        "model_size_bytes",
        "static_byte_access_proxy",
        "arithmetic_intensity_MAC_per_byte",
        "energy_mean_uJ",
        "energy_sd_uJ",
        "latency_median_mean_ms",
        "incremental_active_power_mW",
        "energy_cv_pct",
    ]
    rpi = rpi[keep].rename(
        columns={
            "energy_mean_uJ": "rpi_energy_mean_uJ",
            "energy_sd_uJ": "rpi_energy_sd_uJ",
            "latency_median_mean_ms": "rpi_median_latency_mean_ms",
            "incremental_active_power_mW": "rpi_incremental_active_power_mW",
            "energy_cv_pct": "rpi_energy_cv_pct",
        }
    )
    complexity = pd.read_csv(COMPLEXITY)
    complexity = complexity[complexity["precision"] == "int8"][["model", "FLOPs"]]
    if len(complexity) != EXPECTED_MODELS:
        raise RuntimeError("Complexity table must contain 43 INT8 rows")
    conditions = conditions.merge(rpi, on="model", validate="one_to_one")
    conditions = conditions.merge(complexity, on="model", validate="one_to_one")
    if not np.array_equal(
        conditions["FLOPs"].to_numpy(dtype=np.int64),
        2 * conditions["MACs"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("This corpus no longer satisfies FLOPs = 2 x MACs")
    conditions["esp32_over_rpi_energy_ratio"] = (
        conditions["energy_mean_uJ"] / conditions["rpi_energy_mean_uJ"]
    )
    conditions["esp32_over_rpi_latency_ratio"] = (
        conditions["median_latency_mean_ms"]
        / conditions["rpi_median_latency_mean_ms"]
    )
    return conditions.sort_values("model").reset_index(drop=True)


def family_draws(conditions: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    families = sorted(conditions["family"].unique())
    generator = np.random.default_rng(ANALYSIS_SEED)
    draws = generator.integers(0, len(families), size=(BOOTSTRAP_REPLICATES, len(families)))
    return families, draws


def expanded_indices(
    conditions: pd.DataFrame, families: list[str], draw: np.ndarray
) -> np.ndarray:
    members = {
        family: np.flatnonzero(conditions["family"].to_numpy() == family)
        for family in families
    }
    return np.concatenate([members[families[int(code)]] for code in draw])


def bootstrap_pearson(
    conditions: pd.DataFrame,
    families: list[str],
    draws: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float]:
    values = np.empty(len(draws), dtype=float)
    for number, draw in enumerate(draws):
        idx = expanded_indices(conditions, families, draw)
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            values[number] = math.nan
        else:
            values[number] = pearsonr(x[idx], y[idx]).statistic
    return percentile_interval(values)


def weighted_family_pearson(frame: pd.DataFrame, x: str, y: str) -> float:
    counts = frame["family"].map(frame["family"].value_counts()).to_numpy(float)
    weights = 1.0 / counts
    weights /= weights.sum()
    xv = frame[x].to_numpy(float)
    yv = frame[y].to_numpy(float)
    x_mean = np.sum(weights * xv)
    y_mean = np.sum(weights * yv)
    numerator = np.sum(weights * (xv - x_mean) * (yv - y_mean))
    denominator = math.sqrt(
        np.sum(weights * (xv - x_mean) ** 2)
        * np.sum(weights * (yv - y_mean) ** 2)
    )
    return numerator / denominator


def predictor_arrays(
    conditions: pd.DataFrame, platform_name: str, predictor: str, scale: str
) -> tuple[np.ndarray, np.ndarray]:
    outcome = "energy_mean_uJ" if platform_name == "esp32_s3" else "rpi_energy_mean_uJ"
    latency = (
        "median_latency_mean_ms"
        if platform_name == "esp32_s3"
        else "rpi_median_latency_mean_ms"
    )
    predictor_column = {
        "MACs": "MACs",
        "FLOPs": "FLOPs",
        "static_byte_access_proxy": "static_byte_access_proxy",
        "activation_output_bytes": "activation_output_bytes",
        "parameter_bytes": "static_parameter_bytes",
        "artifact_size": "model_size_bytes",
        "measured_latency": latency,
    }[predictor]
    x = conditions[predictor_column].to_numpy(float)
    y = conditions[outcome].to_numpy(float)
    if scale == "log10":
        x = np.log10(x)
        y = np.log10(y)
    return x, y


def correlation_tables(
    conditions: pd.DataFrame, families: list[str], draws: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlation_rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    predictors = [
        "MACs",
        "FLOPs",
        "static_byte_access_proxy",
        "activation_output_bytes",
        "parameter_bytes",
        "artifact_size",
        "measured_latency",
    ]
    for platform_name in ("esp32_s3", "raspberry_pi_4"):
        outcome = "energy_mean_uJ" if platform_name == "esp32_s3" else "rpi_energy_mean_uJ"
        latency = (
            "median_latency_mean_ms"
            if platform_name == "esp32_s3"
            else "rpi_median_latency_mean_ms"
        )
        column_map = {
            "MACs": "MACs",
            "FLOPs": "FLOPs",
            "static_byte_access_proxy": "static_byte_access_proxy",
            "activation_output_bytes": "activation_output_bytes",
            "parameter_bytes": "static_parameter_bytes",
            "artifact_size": "model_size_bytes",
            "measured_latency": latency,
        }
        for predictor in predictors:
            for scale in ("raw", "log10"):
                x, y = predictor_arrays(conditions, platform_name, predictor, scale)
                low, high = bootstrap_pearson(conditions, families, draws, x, y)
                correlation_rows.append(
                    {
                        "platform": platform_name,
                        "predictor": predictor,
                        "scale": scale,
                        "pearson_r": pearsonr(x, y).statistic,
                        "pearson_family_bootstrap_ci95_low": low,
                        "pearson_family_bootstrap_ci95_high": high,
                        "spearman_rho": spearmanr(x, y).statistic,
                        "model_count": len(conditions),
                        "family_count": len(families),
                        "bootstrap_replicates": len(draws),
                        "analysis_seed": ANALYSIS_SEED,
                    }
                )
        for predictor in ("MACs", "static_byte_access_proxy"):
            for scale in ("raw", "log10"):
                predictor_column = column_map[predictor]
                local = conditions[["family", predictor_column, outcome]].copy()
                if scale == "log10":
                    local[predictor_column] = np.log10(local[predictor_column])
                    local[outcome] = np.log10(local[outcome])
                ordinary = pearsonr(local[predictor_column], local[outcome]).statistic
                balanced = weighted_family_pearson(local, predictor_column, outcome)
                leave_out = []
                for family in families:
                    subset = local[local["family"] != family]
                    leave_out.append(
                        pearsonr(subset[predictor_column], subset[outcome]).statistic
                    )
                sensitivity_rows.append(
                    {
                        "platform": platform_name,
                        "predictor": predictor,
                        "scale": scale,
                        "ordinary_pearson_r": ordinary,
                        "family_balanced_pearson_r": balanced,
                        "leave_one_family_out_min_pearson_r": min(leave_out),
                        "leave_one_family_out_max_pearson_r": max(leave_out),
                        "model_count": len(conditions),
                        "family_count": len(families),
                    }
                )
    return pd.DataFrame(correlation_rows), pd.DataFrame(sensitivity_rows)


def fixed_task_design(conditions: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    categories = ["cifar10", "kws", "toyadmos", "vww"]
    values = conditions["task_domain"].to_numpy()
    columns = [(values == category).astype(float) for category in categories[1:]]
    return np.column_stack(columns), [f"task_{value}" for value in categories[1:]]


def fit_ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = x @ coefficients
    residual_sum = float(np.sum((y - fitted) ** 2))
    total_sum = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - residual_sum / total_sum
    rmse = math.sqrt(float(np.mean((y - fitted) ** 2)))
    return coefficients, r_squared, rmse


def regression_tables(
    conditions: pd.DataFrame, families: list[str], draws: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    task_matrix, task_terms = fixed_task_design(conditions)
    regression_rows: list[dict] = []
    residual_rows: list[dict] = []
    model_specs = [
        ("primary_parameter", ["MACs", "static_parameter_bytes"]),
        ("static_byte_sensitivity", ["MACs", "static_byte_access_proxy"]),
    ]
    for platform_name, outcome in (
        ("esp32_s3", "energy_mean_uJ"),
        ("raspberry_pi_4", "rpi_energy_mean_uJ"),
    ):
        for scale in ("linear", "log10"):
            y = conditions[outcome].to_numpy(float)
            if scale == "log10":
                y = np.log10(y)
            task_only = np.column_stack([np.ones(len(conditions)), task_matrix])
            _, _, _ = fit_ols(y, task_only)
            task_fitted = task_only @ np.linalg.lstsq(task_only, y, rcond=None)[0]
            task_sse = float(np.sum((y - task_fitted) ** 2))
            for model_name, predictors in model_specs:
                transformed = []
                term_names = []
                for predictor in predictors:
                    values = conditions[predictor].to_numpy(float)
                    if scale == "log10":
                        values = np.log10(values)
                    values = (values - values.mean()) / values.std(ddof=0)
                    transformed.append(values)
                    term_names.append(f"standardized_{predictor}")
                design = np.column_stack(
                    [np.ones(len(conditions)), *transformed, task_matrix]
                )
                coefficients, total_r2, rmse = fit_ols(y, design)
                fitted = design @ coefficients
                within_task_r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / task_sse
                bootstrap_coefficients = np.empty((len(draws), len(coefficients)))
                bootstrap_r2 = np.empty(len(draws))
                for number, draw in enumerate(draws):
                    idx = expanded_indices(conditions, families, draw)
                    boot_coefficients, boot_r2, _ = fit_ols(y[idx], design[idx])
                    bootstrap_coefficients[number] = boot_coefficients
                    bootstrap_r2[number] = boot_r2
                r2_low, r2_high = percentile_interval(bootstrap_r2)
                for offset, term in enumerate(term_names, start=1):
                    low, high = percentile_interval(bootstrap_coefficients[:, offset])
                    regression_rows.append(
                        {
                            "platform": platform_name,
                            "scale": scale,
                            "model": model_name,
                            "term": term,
                            "coefficient_per_one_sd": coefficients[offset],
                            "family_bootstrap_ci95_low": low,
                            "family_bootstrap_ci95_high": high,
                            "within_task_r2": within_task_r2,
                            "total_model_r2": total_r2,
                            "total_model_r2_family_bootstrap_ci95_low": r2_low,
                            "total_model_r2_family_bootstrap_ci95_high": r2_high,
                            "model_rmse": rmse,
                            "bootstrap_replicates": len(draws),
                            "analysis_seed": ANALYSIS_SEED,
                        }
                    )

        log_energy = np.log10(conditions[outcome].to_numpy(float))
        log_macs = np.log10(conditions["MACs"].to_numpy(float))
        log_static = np.log10(
            conditions["static_byte_access_proxy"].to_numpy(float)
        )
        mac_design = np.column_stack([np.ones(len(conditions)), log_macs])
        mac_coefficient, mac_r2, _ = fit_ols(log_energy, mac_design)
        residual = log_energy - mac_design @ mac_coefficient
        combined_design = np.column_stack(
            [np.ones(len(conditions)), log_macs, log_static]
        )
        combined_coefficient, combined_r2, _ = fit_ols(
            log_energy, combined_design
        )
        boot_residual_correlation = []
        boot_mac_coefficient = []
        boot_static_coefficient = []
        boot_combined_r2 = []
        boot_r2_change = []
        for draw in draws:
            idx = expanded_indices(conditions, families, draw)
            boot_mac, boot_mac_r2, _ = fit_ols(log_energy[idx], mac_design[idx])
            boot_residual = log_energy[idx] - mac_design[idx] @ boot_mac
            boot_residual_correlation.append(
                pearsonr(log_static[idx], boot_residual).statistic
            )
            boot_combined, boot_r2, _ = fit_ols(
                log_energy[idx], combined_design[idx]
            )
            boot_mac_coefficient.append(boot_combined[1])
            boot_static_coefficient.append(boot_combined[2])
            boot_combined_r2.append(boot_r2)
            boot_r2_change.append(boot_r2 - boot_mac_r2)
        residual_low, residual_high = percentile_interval(boot_residual_correlation)
        mac_low, mac_high = percentile_interval(boot_mac_coefficient)
        static_low, static_high = percentile_interval(boot_static_coefficient)
        combined_low, combined_high = percentile_interval(boot_combined_r2)
        change_low, change_high = percentile_interval(boot_r2_change)
        residual_rows.append(
            {
                "platform": platform_name,
                "mac_only_log_slope": mac_coefficient[1],
                "mac_only_log_r2": mac_r2,
                "pearson_log_static_vs_log_mac_residual": pearsonr(
                    log_static, residual
                ).statistic,
                "residual_correlation_family_bootstrap_ci95_low": residual_low,
                "residual_correlation_family_bootstrap_ci95_high": residual_high,
                "combined_log_model_MAC_coefficient": combined_coefficient[1],
                "combined_MAC_coefficient_family_bootstrap_ci95_low": mac_low,
                "combined_MAC_coefficient_family_bootstrap_ci95_high": mac_high,
                "combined_log_model_static_byte_coefficient": combined_coefficient[2],
                "combined_static_coefficient_family_bootstrap_ci95_low": static_low,
                "combined_static_coefficient_family_bootstrap_ci95_high": static_high,
                "combined_log_model_r2": combined_r2,
                "combined_r2_family_bootstrap_ci95_low": combined_low,
                "combined_r2_family_bootstrap_ci95_high": combined_high,
                "combined_minus_mac_only_r2": combined_r2 - mac_r2,
                "r2_change_family_bootstrap_ci95_low": change_low,
                "r2_change_family_bootstrap_ci95_high": change_high,
                "model_count": len(conditions),
                "family_count": len(families),
                "bootstrap_replicates": len(draws),
                "analysis_seed": ANALYSIS_SEED,
            }
        )
    return pd.DataFrame(regression_rows), pd.DataFrame(residual_rows)


def proxy_multiplier_sensitivity(conditions: pd.DataFrame) -> pd.DataFrame:
    base_bytes = (
        conditions["static_byte_access_proxy"]
        - 2 * conditions["activation_output_bytes"]
    ).to_numpy(float)
    macs = np.log10(conditions["MACs"].to_numpy(float))
    rows = []
    for platform_name, outcome in (
        ("esp32_s3", "energy_mean_uJ"),
        ("raspberry_pi_4", "rpi_energy_mean_uJ"),
    ):
        energy = conditions[outcome].to_numpy(float)
        log_energy = np.log10(energy)
        mac_design = np.column_stack([np.ones(len(conditions)), macs])
        _, mac_r2, _ = fit_ols(log_energy, mac_design)
        for multiplier in (1, 2, 3, 4):
            proxy = base_bytes + multiplier * conditions[
                "activation_output_bytes"
            ].to_numpy(float)
            log_proxy = np.log10(proxy)
            combined = np.column_stack([np.ones(len(conditions)), macs, log_proxy])
            coefficients, combined_r2, _ = fit_ols(log_energy, combined)
            rows.append(
                {
                    "platform": platform_name,
                    "activation_transfer_multiplier": multiplier,
                    "proxy_formula": (
                        "input_output_and_parameter_bytes + multiplier * "
                        "activation_output_bytes"
                    ),
                    "raw_pearson_r": pearsonr(proxy, energy).statistic,
                    "log10_pearson_r": pearsonr(log_proxy, log_energy).statistic,
                    "spearman_rho": spearmanr(proxy, energy).statistic,
                    "combined_log_MAC_coefficient": coefficients[1],
                    "combined_log_proxy_coefficient": coefficients[2],
                    "combined_log_model_r2": combined_r2,
                    "combined_minus_mac_only_r2": combined_r2 - mac_r2,
                }
            )
    return pd.DataFrame(rows)


def technical_ratio_interval(
    standard: np.ndarray, depthwise: np.ndarray, seed_offset: int
) -> tuple[float, float]:
    if len(standard) != EXPECTED_REPEATS or len(depthwise) != EXPECTED_REPEATS:
        raise RuntimeError("Pair interval requires three technical repeats per model")
    generator = np.random.default_rng(ANALYSIS_SEED + seed_offset)
    indexes = generator.integers(
        0, EXPECTED_REPEATS, size=(BOOTSTRAP_REPLICATES, EXPECTED_REPEATS)
    )
    values = depthwise[indexes].mean(axis=1) / standard[indexes].mean(axis=1)
    return percentile_interval(values)


def quality_value(row: pd.Series) -> float:
    for column in ("balanced_accuracy", "accuracy", "auc"):
        value = row[column]
        if pd.notna(value):
            return float(value)
    return math.nan


def pair_tables(
    trials: pd.DataFrame, conditions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rpi_trials = pd.read_csv(RPI_TRIALS)
    rpi_trials = rpi_trials[
        (rpi_trials["precision"] == "int8") & (rpi_trials["valid_trial"] == True)
    ].copy()
    condition_index = conditions.set_index("model")
    rows = []
    for pair_number, (task, standard_model, depthwise_model, role) in enumerate(
        SENSITIVITY_PAIRS, start=1
    ):
        standard = condition_index.loc[standard_model]
        depthwise = condition_index.loc[depthwise_model]
        esp_standard_trials = (
            trials[trials["model"] == standard_model]
            .sort_values("repeat_index")["net_energy_per_inference_uJ"]
            .to_numpy(float)
        )
        esp_depthwise_trials = (
            trials[trials["model"] == depthwise_model]
            .sort_values("repeat_index")["net_energy_per_inference_uJ"]
            .to_numpy(float)
        )
        rpi_standard_trials = (
            rpi_trials[rpi_trials["model"] == standard_model]
            .sort_values("repeat_index")["net_energy_per_inference_uJ"]
            .to_numpy(float)
        )
        rpi_depthwise_trials = (
            rpi_trials[rpi_trials["model"] == depthwise_model]
            .sort_values("repeat_index")["net_energy_per_inference_uJ"]
            .to_numpy(float)
        )
        esp_low, esp_high = technical_ratio_interval(
            esp_standard_trials, esp_depthwise_trials, pair_number * 2
        )
        rpi_low, rpi_high = technical_ratio_interval(
            rpi_standard_trials, rpi_depthwise_trials, pair_number * 2 + 1
        )
        esp_ratio = depthwise["energy_mean_uJ"] / standard["energy_mean_uJ"]
        rpi_ratio = (
            depthwise["rpi_energy_mean_uJ"] / standard["rpi_energy_mean_uJ"]
        )
        mac_difference = 100.0 * abs(depthwise["MACs"] - standard["MACs"]) / (
            (depthwise["MACs"] + standard["MACs"]) / 2.0
        )
        rows.append(
            {
                "task": task,
                "comparison_role": role,
                "standard_model": standard_model,
                "depthwise_model": depthwise_model,
                "standard_MACs": int(standard["MACs"]),
                "depthwise_MACs": int(depthwise["MACs"]),
                "MAC_difference_pct": mac_difference,
                "MAC_difference_below_10_pct": mac_difference < 10.0,
                "static_byte_ratio_depthwise_over_standard": depthwise[
                    "static_byte_access_proxy"
                ]
                / standard["static_byte_access_proxy"],
                "activation_byte_ratio_depthwise_over_standard": depthwise[
                    "activation_output_bytes"
                ]
                / standard["activation_output_bytes"],
                "absolute_quality_difference_percentage_points": 100.0
                * abs(quality_value(depthwise) - quality_value(standard)),
                "esp32_standard_energy_mean_uJ": standard["energy_mean_uJ"],
                "esp32_depthwise_energy_mean_uJ": depthwise["energy_mean_uJ"],
                "esp32_energy_ratio_depthwise_over_standard": esp_ratio,
                "esp32_energy_change_pct": 100.0 * (esp_ratio - 1.0),
                "esp32_energy_ratio_technical_bootstrap_ci95_low": esp_low,
                "esp32_energy_ratio_technical_bootstrap_ci95_high": esp_high,
                "esp32_latency_ratio_depthwise_over_standard": depthwise[
                    "median_latency_mean_ms"
                ]
                / standard["median_latency_mean_ms"],
                "esp32_incremental_power_ratio_depthwise_over_standard": depthwise[
                    "incremental_active_power_mW"
                ]
                / standard["incremental_active_power_mW"],
                "esp32_all_three_repeat_energy_differences_same_direction": bool(
                    np.all(esp_depthwise_trials > esp_standard_trials)
                    or np.all(esp_depthwise_trials < esp_standard_trials)
                ),
                "rpi_standard_energy_mean_uJ": standard["rpi_energy_mean_uJ"],
                "rpi_depthwise_energy_mean_uJ": depthwise["rpi_energy_mean_uJ"],
                "rpi_energy_ratio_depthwise_over_standard": rpi_ratio,
                "rpi_energy_change_pct": 100.0 * (rpi_ratio - 1.0),
                "rpi_energy_ratio_technical_bootstrap_ci95_low": rpi_low,
                "rpi_energy_ratio_technical_bootstrap_ci95_high": rpi_high,
                "rpi_latency_ratio_depthwise_over_standard": depthwise[
                    "rpi_median_latency_mean_ms"
                ]
                / standard["rpi_median_latency_mean_ms"],
                "rpi_incremental_power_ratio_depthwise_over_standard": depthwise[
                    "rpi_incremental_active_power_mW"
                ]
                / standard["rpi_incremental_active_power_mW"],
                "platform_direction_reversal": bool(
                    (esp_ratio - 1.0) * (rpi_ratio - 1.0) < 0
                ),
                "technical_repeat_count_per_platform": EXPECTED_REPEATS,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "analysis_seed": ANALYSIS_SEED,
            }
        )
    sensitivity = pd.DataFrame(rows)
    primary = sensitivity[sensitivity["comparison_role"] == "primary"].reset_index(
        drop=True
    )
    return primary, sensitivity


def cross_platform_tables(
    conditions: pd.DataFrame, families: list[str], draws: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    metrics = [
        ("energy", "energy_mean_uJ", "rpi_energy_mean_uJ"),
        ("latency", "median_latency_mean_ms", "rpi_median_latency_mean_ms"),
        (
            "incremental_active_power",
            "incremental_active_power_mW",
            "rpi_incremental_active_power_mW",
        ),
    ]
    for metric, esp32_column, rpi_column in metrics:
        for scale in ("raw", "log10"):
            x = conditions[rpi_column].to_numpy(float)
            y = conditions[esp32_column].to_numpy(float)
            if scale == "log10":
                x = np.log10(x)
                y = np.log10(y)
            low, high = bootstrap_pearson(conditions, families, draws, x, y)
            rows.append(
                {
                    "metric": metric,
                    "scale": scale,
                    "pearson_r": pearsonr(x, y).statistic,
                    "pearson_family_bootstrap_ci95_low": low,
                    "pearson_family_bootstrap_ci95_high": high,
                    "spearman_rho": spearmanr(x, y).statistic,
                    "model_count": len(conditions),
                    "family_count": len(families),
                    "bootstrap_replicates": len(draws),
                    "analysis_seed": ANALYSIS_SEED,
                }
            )
    model_columns = [
        "model",
        "task_domain",
        "family",
        "MACs",
        "static_byte_access_proxy",
        "energy_mean_uJ",
        "rpi_energy_mean_uJ",
        "esp32_over_rpi_energy_ratio",
        "median_latency_mean_ms",
        "rpi_median_latency_mean_ms",
        "esp32_over_rpi_latency_ratio",
        "incremental_active_power_mW",
        "rpi_incremental_active_power_mW",
    ]
    return pd.DataFrame(rows), conditions[model_columns].copy()


def integrate_samples(
    timestamps_ns: np.ndarray,
    values_w: np.ndarray,
    start_ns: int,
    end_ns: int,
) -> float:
    """Integrate a timestamped channel with interpolated phase boundaries."""
    if end_ns <= start_ns:
        raise RuntimeError("Cannot integrate a non-positive phase duration")
    if timestamps_ns[0] > start_ns or timestamps_ns[-1] < end_ns:
        raise RuntimeError("Auxiliary samples do not bracket a measured phase")
    inside = (timestamps_ns > start_ns) & (timestamps_ns < end_ns)
    segment_times = np.concatenate(
        ([start_ns], timestamps_ns[inside], [end_ns])
    ).astype(np.float64)
    segment_values = np.concatenate(
        (
            [np.interp(start_ns, timestamps_ns, values_w)],
            values_w[inside],
            [np.interp(end_ns, timestamps_ns, values_w)],
        )
    )
    return float(
        np.sum(
            (segment_values[:-1] + segment_values[1:])
            * 0.5
            * np.diff(segment_times)
            / 1_000_000_000.0
        )
    )


def power_channel_sensitivity(
    trials: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-estimate net energy from auxiliary bus-voltage x current samples.

    The primary result remains the INA226 hardware power register sampled at the
    higher logger cadence. This lower-cadence calculation is an independent
    channel sensitivity check, not a replacement measurement.
    """
    rows: list[dict] = []
    indexed_trials = trials.set_index("trial_id")
    for trial_id, trial in indexed_trials.iterrows():
        capture_path = PI_ROOT / trial_id / "power_capture_summary.json"
        raw_path = PI_ROOT / trial_id / "raw_power.csv"
        capture = load_json(capture_path)
        boundaries = {
            key: int(value)
            for key, value in capture["phase_boundaries_host_monotonic_ns"].items()
        }
        timestamps: list[int] = []
        powers: list[float] = []
        with raw_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                if (
                    row["aux_refreshed"] == "1"
                    and not row["aux_read_error"]
                    and row["aux_monotonic_ns"]
                    and row["bus_voltage_V"]
                    and row["current_A"]
                ):
                    timestamps.append(int(row["aux_monotonic_ns"]))
                    powers.append(float(row["bus_voltage_V"]) * float(row["current_A"]))
        timestamp_array = np.asarray(timestamps, dtype=np.int64)
        power_array = np.asarray(powers, dtype=np.float64)
        if len(timestamp_array) < 2 or np.any(np.diff(timestamp_array) <= 0):
            raise RuntimeError(f"Invalid auxiliary channel sequence: {trial_id}")

        phase_energy_j = {}
        phase_mean_power_w = {}
        for phase in ("pre_idle", "active", "post_idle"):
            start_ns = boundaries[f"{phase}_start_ns"]
            end_ns = boundaries[f"{phase}_end_ns"]
            energy_j = integrate_samples(
                timestamp_array, power_array, start_ns, end_ns
            )
            duration_s = (end_ns - start_ns) / 1_000_000_000.0
            phase_energy_j[phase] = energy_j
            phase_mean_power_w[phase] = energy_j / duration_s

        active_duration_s = (
            boundaries["active_end_ns"] - boundaries["active_start_ns"]
        ) / 1_000_000_000.0
        matched_idle_power_w = 0.5 * (
            phase_mean_power_w["pre_idle"] + phase_mean_power_w["post_idle"]
        )
        net_energy_j = (
            phase_energy_j["active"] - matched_idle_power_w * active_duration_s
        )
        successful = int(trial["successful_inferences"])
        auxiliary_energy_uJ = net_energy_j * 1_000_000.0 / successful
        primary_energy_uJ = float(trial["net_energy_per_inference_uJ"])
        rows.append(
            {
                "trial_id": trial_id,
                "model": trial["model"],
                "repeat_index": int(trial["repeat_index"]),
                "primary_power_register_net_energy_uJ": primary_energy_uJ,
                "auxiliary_voltage_times_current_net_energy_uJ": auxiliary_energy_uJ,
                "auxiliary_over_primary_energy_ratio": (
                    auxiliary_energy_uJ / primary_energy_uJ
                ),
            }
        )

    trial_frame = pd.DataFrame(rows)
    conditions = (
        trial_frame.groupby("model", sort=True)
        .agg(
            technical_repetitions=("trial_id", "count"),
            primary_power_register_energy_mean_uJ=(
                "primary_power_register_net_energy_uJ",
                "mean",
            ),
            auxiliary_voltage_times_current_energy_mean_uJ=(
                "auxiliary_voltage_times_current_net_energy_uJ",
                "mean",
            ),
        )
        .reset_index()
    )
    conditions["auxiliary_over_primary_energy_ratio"] = (
        conditions["auxiliary_voltage_times_current_energy_mean_uJ"]
        / conditions["primary_power_register_energy_mean_uJ"]
    )
    return trial_frame, conditions


def measurement_quality_table(trials: pd.DataFrame, conditions: pd.DataFrame) -> pd.DataFrame:
    conformance = load_json(CONFORMANCE)
    failure = load_json(FAILED_UART)
    records = [
        ("scheduled_valid_trials", len(trials), "trials"),
        ("valid_model_conditions", len(conditions), "conditions"),
        ("technical_repetitions_per_condition", EXPECTED_REPEATS, "repetitions"),
        ("retained_unmerged_attempts", 1, "attempts"),
        ("failed_inferences", int(trials["failed_inferences"].sum()), "failures"),
        ("power_read_errors", int(trials["power_read_errors"].sum()), "errors"),
        (
            "auxiliary_read_errors",
            int(trials["auxiliary_read_errors"].sum()),
            "errors",
        ),
        (
            "minimum_bus_voltage",
            float(trials["minimum_bus_voltage_V"].min()),
            "V",
        ),
        (
            "maximum_power_poll_gap",
            float(trials["maximum_power_poll_gap_ms"].max()),
            "ms",
        ),
        (
            "maximum_absolute_idle_drift",
            float(trials["idle_power_drift_pct"].abs().max()),
            "%",
        ),
        (
            "maximum_active_alignment_difference",
            float(trials["active_alignment_difference_ms"].abs().max()),
            "ms",
        ),
        (
            "minimum_temperature_start",
            float(trials["temperature_start_C"].min()),
            "C",
        ),
        (
            "maximum_temperature_start_or_end",
            float(trials["maximum_temperature_C"].max()),
            "C",
        ),
        (
            "median_condition_energy_cv",
            float(conditions["energy_cv_pct"].median()),
            "%",
        ),
        (
            "maximum_condition_energy_cv",
            float(conditions["energy_cv_pct"].max()),
            "%",
        ),
        (
            "conformance_completed_models",
            int(conformance["completed_model_count"]),
            "models",
        ),
        (
            "conformance_classifier_decision_mismatches",
            int(conformance["classifier_decision_mismatch_count"]),
            "samples",
        ),
        (
            "unmerged_serial_attempt_status",
            failure["status"],
            "status",
        ),
        (
            "unmerged_attempt_note",
            "Serial complete; no accepted power/merged record. Replacement trial ends _a02.",
            "text",
        ),
    ]
    return pd.DataFrame(records, columns=["metric", "value", "unit"])


def save_scatter(
    conditions: pd.DataFrame,
    x_column: str,
    output: Path,
    x_label: str,
    annotate: bool = False,
) -> None:
    fig, axis = plt.subplots(figsize=(9.6, 6.6))
    for family, label in FAMILY_LABELS.items():
        subset = conditions[conditions["family"] == family]
        if subset.empty:
            continue
        axis.errorbar(
            subset[x_column],
            subset["energy_mean_uJ"],
            yerr=subset["energy_sd_uJ"],
            fmt="o",
            markersize=6.5,
            capsize=2,
            linewidth=0.8,
            color=FAMILY_COLORS[family],
            label=label,
            alpha=0.9,
        )
    x = conditions[x_column].to_numpy(float)
    y = conditions["energy_mean_uJ"].to_numpy(float)
    coefficient = np.polyfit(np.log10(x), np.log10(y), 1)
    line_x = np.logspace(np.log10(x.min()), np.log10(x.max()), 250)
    line_y = 10 ** np.polyval(coefficient, np.log10(line_x))
    axis.plot(
        line_x,
        line_y,
        color="#20252b",
        linewidth=2,
        label="Log-log least-squares fit",
    )
    if annotate:
        labels = {
            "std_conv_32": ("Std-32", (6, 8), "left"),
            "dw_conv_64": ("DW-64", (6, -17), "left"),
            "kws_std_conv_32": ("KWS Std-32", (7, 7), "left"),
            "kws_dw_conv_64": ("KWS DW-64", (7, -16), "left"),
        }
        for model, (label, offset, alignment) in labels.items():
            row = conditions[conditions["model"] == model].iloc[0]
            axis.scatter(
                [row[x_column]],
                [row["energy_mean_uJ"]],
                facecolors="none",
                edgecolors="#111111",
                linewidths=1.5,
                s=95,
                zorder=5,
            )
            axis.annotate(
                label,
                (row[x_column], row["energy_mean_uJ"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                ha=alignment,
            )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Mean net board-input energy per inference (µJ)")
    axis.grid(True, which="major", color="#e0e3e8", linewidth=0.8)
    axis.grid(True, which="minor", color="#f4f6f7", linewidth=0.5)
    axis.legend(
        frameon=False,
        ncol=5,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_repeatability(conditions: pd.DataFrame, output: Path) -> None:
    ordered = conditions.sort_values("energy_cv_pct").reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(8.6, 5.2))
    x = np.arange(1, len(ordered) + 1)
    axis.scatter(x, ordered["energy_cv_pct"], color="#355c7d", s=42)
    maximum = ordered.iloc[-1]
    axis.annotate(
        f"{maximum['model']}: {maximum['energy_cv_pct']:.2f}%",
        (len(ordered), maximum["energy_cv_pct"]),
        xytext=(-8, -18),
        textcoords="offset points",
        ha="right",
        fontsize=9,
    )
    axis.set_xlim(0, len(ordered) + 1)
    axis.set_ylim(0, max(1.4, ordered["energy_cv_pct"].max() * 1.18))
    axis.set_xlabel("Model condition, ordered by repeat variation")
    axis.set_ylabel("Net-energy coefficient of variation across three repeats (%)")
    axis.grid(True, axis="y", color="#e0e3e8", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_primary_pair_figure(primary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True)
    colors = ["#4c78a8", "#f58518"]
    for axis, (_, row) in zip(axes, primary.iterrows()):
        ratios = [
            row["rpi_energy_ratio_depthwise_over_standard"],
            row["esp32_energy_ratio_depthwise_over_standard"],
        ]
        labels = ["Raspberry Pi 4", "ESP32-S3"]
        bars = axis.bar(labels, ratios, color=colors, width=0.62)
        axis.axhline(1.0, color="#20252b", linewidth=1.2, linestyle="--")
        for bar, ratio in zip(bars, ratios):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                ratio + 0.035,
                f"{(ratio - 1) * 100:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        axis.set_title(row["task"], fontsize=12)
        axis.set_ylim(0, max(ratios) * 1.18)
        axis.grid(True, axis="y", color="#e0e3e8", linewidth=0.8)
        axis.text(
            0.5,
            0.04,
            f"MAC difference: {row['MAC_difference_pct']:.3f}%",
            transform=axis.transAxes,
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylabel("Depthwise / standard mean net-energy ratio")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_cross_platform_scatter(conditions: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(9.0, 6.6))
    for family, label in FAMILY_LABELS.items():
        subset = conditions[conditions["family"] == family]
        if subset.empty:
            continue
        axis.scatter(
            subset["rpi_energy_mean_uJ"],
            subset["energy_mean_uJ"],
            s=48,
            color=FAMILY_COLORS[family],
            label=label,
            alpha=0.9,
        )
    x = conditions["rpi_energy_mean_uJ"].to_numpy(float)
    y = conditions["energy_mean_uJ"].to_numpy(float)
    coefficient = np.polyfit(np.log10(x), np.log10(y), 1)
    line_x = np.logspace(np.log10(x.min()), np.log10(x.max()), 250)
    axis.plot(
        line_x,
        10 ** np.polyval(coefficient, np.log10(line_x)),
        color="#20252b",
        linewidth=2,
        label="Log-log least-squares fit",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Raspberry Pi 4 INT8 mean net energy (µJ/inference)")
    axis.set_ylabel("ESP32-S3 INT8 mean net energy (µJ/inference)")
    axis.grid(True, which="major", color="#e0e3e8", linewidth=0.8)
    axis.grid(True, which="minor", color="#f4f6f7", linewidth=0.5)
    axis.legend(
        frameon=False,
        ncol=5,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_manifest(summary_sources: list[Path], output_paths: list[Path]) -> None:
    def source_label(path: Path) -> str:
        try:
            return str(path.relative_to(REPO_ROOT))
        except ValueError:
            return str(Path("../mac-on-edge-evidence") / path.relative_to(EVIDENCE_ROOT))

    aggregate = hashlib.sha256()
    raw_power_aggregate = hashlib.sha256()
    capture_summary_aggregate = hashlib.sha256()
    for path in sorted(summary_sources):
        trial_id = path.parent.name
        aggregate.update(trial_id.encode("utf-8"))
        aggregate.update(sha256_file(path).encode("ascii"))
        raw_power_path = PI_ROOT / trial_id / "raw_power.csv"
        capture_summary_path = PI_ROOT / trial_id / "power_capture_summary.json"
        raw_power_aggregate.update(trial_id.encode("utf-8"))
        raw_power_aggregate.update(sha256_file(raw_power_path).encode("ascii"))
        capture_summary_aggregate.update(trial_id.encode("utf-8"))
        capture_summary_aggregate.update(
            sha256_file(capture_summary_path).encode("ascii")
        )
    manifest = {
        "artifact_set": "ESP32-S3 formal-result and cross-platform analysis",
        "generated_on": "2026-10-13",
        "esp_nn_component_version": "1.4.1",
        "analysis_seed": ANALYSIS_SEED,
        "family_cluster_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "sources": {
            source_label(SCHEDULE): sha256_file(SCHEDULE),
            source_label(CONTROLS): sha256_file(CONTROLS),
            source_label(CONFORMANCE): sha256_file(CONFORMANCE),
            source_label(FAILED_UART): sha256_file(FAILED_UART),
            source_label(RPI_CONDITIONS): sha256_file(RPI_CONDITIONS),
            source_label(RPI_TRIALS): sha256_file(RPI_TRIALS),
            source_label(COMPLEXITY): sha256_file(COMPLEXITY),
            source_label(Path(__file__).resolve()): sha256_file(Path(__file__).resolve()),
            "esp32_accepted_trial_summary_set": {
                "count": len(summary_sources),
                "aggregate_sha256": aggregate.hexdigest(),
            },
            "esp32_raw_power_set": {
                "count": len(summary_sources),
                "aggregate_sha256": raw_power_aggregate.hexdigest(),
            },
            "esp32_power_capture_summary_set": {
                "count": len(summary_sources),
                "aggregate_sha256": capture_summary_aggregate.hexdigest(),
            },
        },
        "outputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path)
            for path in sorted(output_paths)
        },
        "interpretation_limits": [
            "Technical repetitions are not independent model observations.",
            "INA226 measurements are nominal and not traceably calibrated.",
            "Static byte estimates are not physical memory-traffic measurements.",
            "Near-MAC standard/depthwise pairs also differ in channel width.",
            "GPIO4 phase signalling adds a small consistent active-only load that was not independently metered.",
            "One of 5,040 classification conformance comparisons changed predicted class on ESP32.",
            "The unmerged attempt is retained outside the amended accepted schedule; its Pi-side failure cause is not established by the Mac record.",
        ],
    }
    with (ANALYSIS_DIR / "analysis_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    trials, summary_sources = load_trial_table()
    conditions = load_condition_table(trials)
    families, draws = family_draws(conditions)
    correlations, family_sensitivity = correlation_tables(conditions, families, draws)
    regressions, residual = regression_tables(conditions, families, draws)
    proxy_sensitivity = proxy_multiplier_sensitivity(conditions)
    primary_pairs, all_pairs = pair_tables(trials, conditions)
    cross_correlations, cross_models = cross_platform_tables(
        conditions, families, draws
    )
    channel_trials, channel_conditions = power_channel_sensitivity(trials)
    quality = measurement_quality_table(trials, conditions)

    outputs = {
        TABLE_DIR / "esp32_trial_summary.csv": trials,
        TABLE_DIR / "esp32_condition_summary.csv": conditions,
        TABLE_DIR / "esp32_measurement_quality_summary.csv": quality,
        TABLE_DIR / "power_channel_sensitivity_by_trial.csv": channel_trials,
        TABLE_DIR / "power_channel_sensitivity_by_condition.csv": channel_conditions,
        TABLE_DIR / "platform_predictor_correlations.csv": correlations,
        TABLE_DIR / "platform_family_sensitivity.csv": family_sensitivity,
        TABLE_DIR / "platform_regressions.csv": regressions,
        TABLE_DIR / "platform_log_residual_sensitivity.csv": residual,
        TABLE_DIR / "static_proxy_multiplier_sensitivity.csv": proxy_sensitivity,
        TABLE_DIR / "primary_near_mac_cross_platform.csv": primary_pairs,
        TABLE_DIR / "all_planned_near_mac_pairs.csv": all_pairs,
        TABLE_DIR / "cross_platform_correlations.csv": cross_correlations,
        TABLE_DIR / "cross_platform_model_comparison.csv": cross_models,
    }
    for path, frame in outputs.items():
        frame.to_csv(path, index=False)

    np.savez_compressed(
        TABLE_DIR / "family_bootstrap_draws.npz",
        family_names=np.asarray(families),
        family_draw_codes=draws,
        seed=np.asarray([ANALYSIS_SEED]),
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    save_scatter(
        conditions,
        "MACs",
        FIGURE_DIR / "esp32_energy_vs_macs.png",
        "Deployed-graph MACs per inference",
        annotate=True,
    )
    save_scatter(
        conditions,
        "static_byte_access_proxy",
        FIGURE_DIR / "esp32_energy_vs_static_bytes.png",
        "Static byte-access proxy (bytes per inference)",
    )
    save_scatter(
        conditions,
        "median_latency_mean_ms",
        FIGURE_DIR / "esp32_energy_vs_latency.png",
        "Mean median invocation latency (ms)",
    )
    save_repeatability(conditions, FIGURE_DIR / "esp32_repeatability.png")
    save_primary_pair_figure(
        primary_pairs, FIGURE_DIR / "primary_near_mac_comparison.png"
    )
    save_cross_platform_scatter(
        conditions, FIGURE_DIR / "cross_platform_energy_comparison.png"
    )

    generated = [*outputs, TABLE_DIR / "family_bootstrap_draws.npz"]
    generated.extend(sorted(FIGURE_DIR.glob("*.png")))
    write_manifest(summary_sources, generated)

    print(f"accepted_trials={len(trials)}")
    print(f"model_conditions={len(conditions)}")
    print(f"model_families={len(families)}")
    print(f"outputs={len(generated) + 1}")
    print(f"analysis_directory={ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
