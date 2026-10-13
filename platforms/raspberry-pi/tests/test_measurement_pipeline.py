#!/usr/bin/env python3
"""Regression tests for measurement-window analysis and frozen controls."""

from __future__ import annotations

import csv
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_inference_trial as trial  # noqa: E402


FIELDS = [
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


class PowerAnalysisTests(unittest.TestCase):
    base_ns = 1_000_000_000
    boundaries = {
        "pre_idle_start_ns": base_ns,
        "pre_idle_end_ns": base_ns + 100_000_000,
        "active_start_ns": base_ns + 100_000_000,
        "active_end_ns": base_ns + 200_000_000,
        "post_idle_start_ns": base_ns + 200_000_000,
        "post_idle_end_ns": base_ns + 300_000_000,
    }

    def make_rows(self, offsets_ms=None):
        offsets_ms = offsets_ms or list(range(-10, 311, 5))
        rows = []
        for index, offset in enumerate(offsets_ms):
            timestamp = self.base_ns + offset * 1_000_000
            aux = offset % 20 == 0
            platform = offset % 50 == 0
            rows.append(
                {
                    "sample_index": index,
                    "monotonic_ns": timestamp,
                    "utc_ns": timestamp,
                    "power_W": 3.0,
                    "power_read_duration_ns": 100_000,
                    "power_read_error": "",
                    "shunt_voltage_mV": 1.0 if aux else "",
                    "bus_voltage_V": 5.05 if aux else "",
                    "current_A": 0.6 if aux else "",
                    "aux_refreshed": 1 if aux else 0,
                    "aux_monotonic_ns": timestamp if aux else "",
                    "aux_read_error": "",
                    "temperature_C": 45.0 if platform else "",
                    "cpu_frequency_khz": 1_800_000 if platform else "",
                    "platform_refreshed": 1 if platform else 0,
                    "platform_monotonic_ns": timestamp if platform else "",
                    "platform_read_error": "",
                }
            )
        return rows

    def analyze(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw_power.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            return trial.analyze_power_log(path, self.boundaries, 9.0, 1_800_000)

    def reasons(self, result):
        args = SimpleNamespace(max_power_gap_ms=18.0, minimum_bus_voltage_v=4.9)
        config = trial.load_config(PROJECT_ROOT / "measurement_controls.toml")
        return trial.logger_validity_reasons(result, args, config)

    def test_trailing_stall_is_audit_only(self):
        rows = self.make_rows()
        final = dict(rows[-1])
        final["sample_index"] = len(rows)
        final["monotonic_ns"] = self.base_ns + 500_000_000
        final["utc_ns"] = final["monotonic_ns"]
        final["aux_refreshed"] = 0
        final["aux_monotonic_ns"] = ""
        final["platform_refreshed"] = 0
        final["platform_monotonic_ns"] = ""
        rows.append(final)
        result = self.analyze(rows)
        self.assertEqual(result["maximum_power_poll_gap_ms"], 5.0)
        self.assertEqual(
            result["complete_logger_diagnostics"]["maximum_power_poll_gap_ms"],
            190.0,
        )
        self.assertEqual(self.reasons(result), [])

    def test_internal_power_gap_is_measured(self):
        offsets = [value for value in range(-10, 311, 5) if not 140 <= value <= 170]
        result = self.analyze(self.make_rows(offsets))
        self.assertEqual(result["maximum_power_poll_gap_ms"], 40.0)
        self.assertTrue(any("maximum_power_poll_gap_ms" in value for value in self.reasons(result)))

    def test_outside_errors_do_not_invalidate_measurement(self):
        rows = self.make_rows()
        rows[0]["power_W"] = ""
        rows[0]["power_read_error"] = "OSError: outside"
        rows[0]["aux_read_error"] = "OSError: outside"
        rows[0]["platform_read_error"] = "OSError: outside"
        result = self.analyze(rows)
        self.assertEqual(result["total_read_errors"], 0)
        self.assertEqual(result["complete_logger_diagnostics"]["total_read_errors"], 3)

    def test_inside_errors_are_counted(self):
        rows = self.make_rows()
        inside = next(row for row in rows if row["monotonic_ns"] == self.base_ns + 50_000_000)
        inside["power_W"] = ""
        inside["power_read_error"] = "OSError: inside"
        inside["aux_read_error"] = "OSError: inside"
        inside["platform_read_error"] = "OSError: inside"
        inside["platform_refreshed"] = 0
        inside["platform_monotonic_ns"] = ""
        inside["temperature_C"] = ""
        inside["cpu_frequency_khz"] = ""
        result = self.analyze(rows)
        self.assertEqual(result["power_read_errors"], 1)
        self.assertEqual(result["auxiliary_read_errors"], 1)
        self.assertEqual(result["platform_read_errors"], 1)
        reasons = self.reasons(result)
        self.assertTrue(any(value.startswith("power_read_errors=") for value in reasons))
        self.assertTrue(any(value.startswith("auxiliary_read_errors=") for value in reasons))
        self.assertTrue(any(value.startswith("platform_read_errors=") for value in reasons))

    def test_missing_platform_coverage_is_explicit(self):
        rows = self.make_rows()
        for row in rows:
            row["platform_refreshed"] = 0
            row["platform_monotonic_ns"] = ""
            row["temperature_C"] = ""
            row["cpu_frequency_khz"] = ""
        result = self.analyze(rows)
        self.assertEqual(result["measured_platform_sample_count"], 0)
        self.assertIsNone(result["maximum_platform_poll_gap_ms"])
        self.assertIsNone(result["maximum_logged_temperature_C"])
        self.assertTrue(
            any("maximum_platform_poll_gap_ms=None" in value for value in self.reasons(result))
        )

    def test_constant_power_energy_is_exact(self):
        result = self.analyze(self.make_rows())
        for phase in ("pre_idle", "active", "post_idle"):
            self.assertAlmostEqual(result["phases"][phase]["energy_uJ"], 300_000.0)
            self.assertAlmostEqual(result["phases"][phase]["mean_power_mW"], 3_000.0)

    def test_nonfinite_measurements_are_rejected(self):
        cases = (
            (5, "power_W"),
            (20, "bus_voltage_V"),
            (50, "temperature_C"),
        )
        for offset, field in cases:
            with self.subTest(field=field):
                rows = self.make_rows()
                row = next(
                    value for value in rows
                    if value["monotonic_ns"] == self.base_ns + offset * 1_000_000
                )
                row[field] = "nan"
                with self.assertRaises(trial.TrialError):
                    self.analyze(rows)

    def test_inconsistent_refresh_state_is_rejected(self):
        rows = self.make_rows()
        row = next(value for value in rows if value["aux_refreshed"] == 1)
        row["aux_read_error"] = "OSError: contradictory"
        with self.assertRaises(trial.TrialError):
            self.analyze(rows)


class ConfigurationTests(unittest.TestCase):
    def test_current_configuration_is_enforceable(self):
        config = trial.load_config(PROJECT_ROOT / "measurement_controls.toml")
        trial.validate_config(config)

    def test_required_control_cannot_be_silently_disabled(self):
        config = trial.load_config(PROJECT_ROOT / "measurement_controls.toml")
        config["validity"]["require_complete_power_samples"] = False
        with self.assertRaises(trial.TrialError):
            trial.validate_config(config)

    def test_invalid_configuration_values_are_rejected(self):
        mutations = (
            ("runtime", "backend", "unknown"),
            ("runtime", "threads", 0),
            ("runtime", "inference_cpu_affinity", [2]),
            ("monitor", "sensor_poll_interval_ms", float("nan")),
            ("monitor", "i2c_address", 0x80),
            ("trial", "energy_integration_method", "rectangle"),
            ("validity", "max_power_poll_gap_ms", -1.0),
            ("cooling", "stable_duration_s", 0.0),
        )
        original = trial.load_config(PROJECT_ROOT / "measurement_controls.toml")
        for section, key, value in mutations:
            with self.subTest(field=f"{section}.{key}"):
                config = copy.deepcopy(original)
                config[section][key] = value
                with self.assertRaises(trial.TrialError):
                    trial.validate_config(config)

    def test_unknown_configuration_key_is_rejected(self):
        config = trial.load_config(PROJECT_ROOT / "measurement_controls.toml")
        config["runtime"]["typo"] = True
        with self.assertRaises(trial.TrialError):
            trial.validate_config(config)


if __name__ == "__main__":
    unittest.main()
