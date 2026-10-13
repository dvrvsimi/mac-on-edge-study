#!/usr/bin/env python3
"""Unit tests for split-host ESP32 trial capture and merging."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "host"
sys.path.insert(0, str(HOST))


def load_module(name: str, filename: str):
    specification = importlib.util.spec_from_file_location(name, HOST / filename)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


capture = load_module("capture_esp32_power_gpio", "capture_esp32_power_gpio.py")
serial_trial = load_module("run_esp32_serial_trial", "run_esp32_serial_trial.py")
merge = load_module("merge_esp32_split_trial", "merge_esp32_split_trial.py")
serve = load_module("serve_esp32_serial_trials", "serve_esp32_serial_trials.py")


class SplitTrialWorkflowTests(unittest.TestCase):
    def test_gpiomon_parser_preserves_nanosecond_timestamps(self) -> None:
        rows = capture.parse_gpiomon_output(
            "rising,15543.741067233,17\n"
            "falling,15545.819962454,17\n",
            17,
        )
        self.assertEqual(rows[0]["edge"], "rising")
        self.assertEqual(rows[1]["edge"], "falling")
        self.assertEqual(rows[0]["monotonic_ns"], 15_543_741_067_233)
        self.assertEqual(rows[1]["monotonic_ns"], 15_545_819_962_454)
        boundaries = capture.phase_boundaries_from_events(rows, 2_000_000_000)
        self.assertEqual(
            boundaries["active_end_ns"] - boundaries["active_start_ns"],
            2_078_895_221,
        )

    def test_gpiomon_parser_rejects_wrong_line_and_subnanosecond_time(self) -> None:
        with self.assertRaisesRegex(capture.CaptureError, "expected 17"):
            capture.parse_gpiomon_output(
                "rising,1.000000000,18\nfalling,2.000000000,18\n", 17
            )
        with self.assertRaisesRegex(capture.CaptureError, "whole nanosecond"):
            capture.parse_gpiomon_output(
                "rising,1.0000000001,17\nfalling,2.000000000,17\n", 17
            )

    def test_gpiomon_command_fixes_clock_bias_edge_count_and_format(self) -> None:
        command = capture.gpiomon_command(
            "/usr/bin/gpiomon", Path("/dev/gpiochip0"), 17
        )
        self.assertEqual(command[0], "/usr/bin/gpiomon")
        self.assertIn("pull-down", command)
        self.assertIn("monotonic", command)
        self.assertIn("%E,%S,%o", command)
        self.assertEqual(command[-1], "17")
        self.assertEqual(command[command.index("--num-events") + 1], "2")

    def test_serial_reader_accepts_valid_utf8_diagnostic_text(self) -> None:
        class Connection:
            @staticmethod
            def readline() -> bytes:
                return "temperature range includes °C\r\n".encode("utf-8")

        observed = serial_trial.read_line(Connection(), float("inf"))
        self.assertEqual(observed, "temperature range includes °C")

    def test_serial_reader_rejects_invalid_utf8(self) -> None:
        class Connection:
            @staticmethod
            def readline() -> bytes:
                return b"invalid byte: \xff\n"

        with self.assertRaisesRegex(
            serial_trial.SerialTrialError, "invalid UTF-8"
        ):
            serial_trial.read_line(Connection(), float("inf"))

    def test_macos_sleep_inhibitor_tracks_service_process(self) -> None:
        self.assertEqual(
            serve.macos_sleep_inhibitor_command(1234),
            ["/usr/bin/caffeinate", "-i", "-w", "1234"],
        )

    def test_capture_defaults_support_flattened_pi_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "esp32-split-host"
            bundle.mkdir()
            bundle = bundle.resolve()
            script = bundle / "capture_esp32_power_gpio.py"
            script.touch()
            (bundle / "measurement_controls.toml").touch()
            (bundle / "measure_esp32_power.py").touch()
            project_root, config, logger = capture.default_runtime_paths(script)
        self.assertEqual(project_root, bundle)
        self.assertEqual(config, bundle / "measurement_controls.toml")
        self.assertEqual(logger, bundle / "measure_esp32_power.py")

    def test_active_gate_edges_define_active_and_adjacent_idle_windows(self) -> None:
        rows = [
            {"edge": edge, "monotonic_ns": (index + 2) * 1_000_000_000}
            for index, edge in enumerate(capture.EXPECTED_EDGES)
        ]
        boundaries = capture.phase_boundaries_from_events(rows, 1_000_000_000)
        self.assertEqual(boundaries["pre_idle_start_ns"], 1_000_000_000)
        self.assertEqual(boundaries["pre_idle_end_ns"], 2_000_000_000)
        self.assertEqual(boundaries["active_start_ns"], 2_000_000_000)
        self.assertEqual(boundaries["active_end_ns"], 3_000_000_000)
        self.assertEqual(boundaries["post_idle_start_ns"], 3_000_000_000)
        self.assertEqual(boundaries["post_idle_end_ns"], 4_000_000_000)

    def test_gpio_edge_sequence_is_enforced(self) -> None:
        rows = [{"edge": "rising", "monotonic_ns": index + 1} for index in range(2)]
        with self.assertRaises(capture.CaptureError):
            capture.phase_boundaries_from_events(rows, 1_000_000_000)

    def test_active_power_module_integrates_on_direct_gpio_timebase(self) -> None:
        timestamps = np.asarray([0, 1_000_000_000, 2_000_000_000], dtype=np.int64)
        powers = np.asarray([2.0, 2.0, 2.0], dtype=np.float64)
        energy_j, points = capture.power_analysis.interpolate_segment(
            timestamps, powers, 250_000_000, 1_750_000_000
        )
        self.assertAlmostEqual(energy_j, 3.0)
        self.assertEqual(points, 3)

    def test_serial_parser_requires_successful_count_and_latency_agreement(self) -> None:
        lines = [serial_trial.TRIAL_BEGIN]
        for index, name in enumerate(
            (
                "pre_idle_start",
                "pre_idle_end",
                "active_start",
                "active_end",
                "post_idle_start",
                "post_idle_end",
            )
        ):
            lines.append(f"phase_event={name},esp_timer_us={1000 + index * 100}")
        lines.extend(
            [
                "phase_signal_mode=active_gate",
                "phase_signal_edge_sequence=rising,falling",
                "latency_record=attempt:0,sequence:0,latency_us:125,success:true",
                "successful_inferences=1",
                "failed_inferences=0",
                "trial_status=pass",
                serial_trial.TRIAL_END,
            ]
        )
        parsed = serial_trial.parse_trial(lines)
        self.assertEqual(parsed["latencies"][0]["latency_us"], 125)

    def test_serial_parser_rejects_task_watchdog_output(self) -> None:
        lines = [
            serial_trial.TRIAL_BEGIN,
            "E (1234) task_wdt: Task watchdog got triggered.",
            serial_trial.TRIAL_END,
        ]
        with self.assertRaisesRegex(
            serial_trial.SerialTrialError, "task-watchdog"
        ):
            serial_trial.parse_trial(lines)

    def test_serial_identity_must_match_requested_trial(self) -> None:
        plan = {
            "trial_id": "pilot_1",
            "model": "std_conv_32",
            "warmup_count": 5,
            "settle_s": 1.0,
            "window_s": 10.0,
        }
        scalars = {
            "firmware_version": "9",
            "tflm_component_version": "1.4.0",
            "esp_nn_component_version": "1.4.1",
            "kernel_mode": "esp_nn_optimized",
            "cpu_frequency_mhz": "240",
            "trial_id": "pilot_1",
            "model_name": "std_conv_32",
            "precision": "int8",
            "warmup_count": "5",
            "settle_ms": "1000",
            "window_target_ms": "10000",
        }
        runtime = {
            "tflm_component_version": "1.4.0",
            "esp_nn_component_version": "1.4.1",
            "kernel_mode": "esp_nn_optimized",
            "cpu_frequency_mhz": 240,
        }
        serial_trial.validate_returned_trial_identity(scalars, plan, 9, runtime)
        scalars["model_name"] = "dw_conv_64"
        with self.assertRaises(serial_trial.SerialTrialError):
            serial_trial.validate_returned_trial_identity(scalars, plan, 9, runtime)
        scalars["model_name"] = "std_conv_32"
        scalars["esp_nn_component_version"] = "1.3.1"
        with self.assertRaises(serial_trial.SerialTrialError):
            serial_trial.validate_returned_trial_identity(scalars, plan, 9, runtime)

    def test_merge_calculates_primary_energy_result(self) -> None:
        phases_us = {
            "pre_idle_start": 0,
            "pre_idle_end": 1_000_000,
            "active_start": 1_000_000,
            "active_end": 2_005_000,
            "post_idle_start": 2_005_000,
            "post_idle_end": 3_005_000,
        }
        phases_ns = {
            "pre_idle_start_ns": 0,
            "pre_idle_end_ns": 1_000_000_000,
            "active_start_ns": 1_000_000_000,
            "active_end_ns": 2_000_000_000,
            "post_idle_start_ns": 2_000_000_000,
            "post_idle_end_ns": 3_000_000_000,
        }
        serial_summary = {
            "status": "complete",
            "valid_serial_trial": True,
            "plan": {
                "trial_id": "pilot_1",
                "model": "std_conv_32",
                "phase": "pilot",
                "repeat_index": 1,
                "execution_order": 1,
                "window_s": 1.0,
            },
            "firmware": {"trial_status": "pass"},
            "phase_boundaries_esp_timer_us": phases_us,
            "results": {
                "successful_inferences": 4,
                "failed_inferences": 0,
                "median_invoke_latency_ms": 100.0,
                "p95_invoke_latency_ms": 101.0,
            },
        }
        power_summary = {
            "status": "complete",
            "valid_power_capture": True,
            "trial_id": "pilot_1",
            "idle_window_s": 1.0,
            "phase_boundaries_host_monotonic_ns": phases_ns,
            "results": {"net_inference_window_energy_uJ": 4000.0},
            "monitor_state_start": {"update_interval_ms": 9},
            "monitor_state_end": {},
            "power_analysis": {},
            "calibration": {},
            "measurement_boundary": "test",
        }
        merged = merge.merge_summaries(serial_summary, power_summary)
        self.assertTrue(merged["valid_trial"])
        self.assertAlmostEqual(
            merged["maximum_phase_duration_difference_ms"], 5.0
        )
        self.assertEqual(merged["results"]["net_energy_per_inference_uJ"], 1000.0)

        serial_summary["phase_boundaries_esp_timer_us"]["active_end"] = 2_010_000
        serial_summary["phase_boundaries_esp_timer_us"]["post_idle_start"] = 2_010_000
        serial_summary["phase_boundaries_esp_timer_us"]["post_idle_end"] = 3_010_000
        rejected = merge.merge_summaries(serial_summary, power_summary)
        self.assertFalse(rejected["valid_trial"])
        self.assertEqual(rejected["active_alignment_limit_ms"], 9.0)
        self.assertEqual(len(rejected["exclusion_reasons"]), 1)

    def test_merge_enforces_formal_power_quality_limits(self) -> None:
        phases_us = {
            "pre_idle_start": 0,
            "pre_idle_end": 1_000_000,
            "active_start": 1_000_000,
            "active_end": 2_000_000,
            "post_idle_start": 2_000_000,
            "post_idle_end": 3_000_000,
        }
        phases_ns = {
            "pre_idle_start_ns": 0,
            "pre_idle_end_ns": 1_000_000_000,
            "active_start_ns": 1_000_000_000,
            "active_end_ns": 2_000_000_000,
            "post_idle_start_ns": 2_000_000_000,
            "post_idle_end_ns": 3_000_000_000,
        }
        serial_summary = {
            "status": "complete",
            "valid_serial_trial": True,
            "plan": {
                "trial_id": "formal_1",
                "model": "std_conv_32",
                "phase": "measurement",
                "repeat_index": 1,
                "execution_order": 1,
                "window_s": 1.0,
            },
            "firmware": {},
            "phase_boundaries_esp_timer_us": phases_us,
            "results": {"successful_inferences": 2},
        }
        power_summary = {
            "status": "complete",
            "valid_power_capture": True,
            "trial_id": "formal_1",
            "idle_window_s": 1.0,
            "phase_boundaries_host_monotonic_ns": phases_ns,
            "results": {
                "net_inference_window_energy_uJ": 2000.0,
                "idle_power_drift_pct": 6.0,
            },
            "monitor_state_start": {"update_interval_ms": 9},
            "monitor_state_end": {},
            "power_analysis": {
                "maximum_power_poll_gap_ms": 51.0,
                "minimum_bus_voltage_V": 4.89,
            },
            "calibration": {},
            "measurement_boundary": "test",
        }
        merged = merge.merge_summaries(
            serial_summary,
            power_summary,
            {
                "maximum_absolute_idle_drift_pct": 5.0,
                "maximum_power_poll_gap_ms": 50.0,
                "minimum_bus_voltage_V": 4.90,
            },
        )
        self.assertFalse(merged["valid_trial"])
        self.assertEqual(len(merged["exclusion_reasons"]), 3)

    def test_merge_rejects_mismatched_declared_windows(self) -> None:
        serial_summary = {
            "status": "complete",
            "valid_serial_trial": True,
            "plan": {
                "trial_id": "pilot_1",
                "model": "std_conv_32",
                "phase": "pilot",
                "repeat_index": 1,
                "execution_order": 1,
                "window_s": 2.0,
            },
            "firmware": {"trial_status": "pass"},
            "phase_boundaries_esp_timer_us": {},
            "results": {"successful_inferences": 1},
        }
        power_summary = {
            "status": "complete",
            "valid_power_capture": True,
            "trial_id": "pilot_1",
            "idle_window_s": 1.0,
            "results": {"net_inference_window_energy_uJ": 1.0},
        }
        with self.assertRaises(merge.MergeError):
            merge.merge_summaries(serial_summary, power_summary)


if __name__ == "__main__":
    unittest.main()
