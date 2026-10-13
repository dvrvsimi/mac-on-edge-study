#!/usr/bin/env python3
"""Unit tests for the ESP32 full-bank conformance comparison."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "host/run_esp32_conformance.py"
SPEC = importlib.util.spec_from_file_location("run_esp32_conformance", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)
workflow.np = np


class ConformanceWorkflowTests(unittest.TestCase):
    def test_desktop_interpreter_explicitly_uses_reference_kernels(self) -> None:
        calls = []
        reference_resolver = object()

        def fake_interpreter(**kwargs):
            calls.append(kwargs)
            return object()

        original_tf = workflow.tf
        self.addCleanup(setattr, workflow, "tf", original_tf)
        workflow.tf = SimpleNamespace(
            lite=SimpleNamespace(
                Interpreter=fake_interpreter,
                experimental=SimpleNamespace(
                    OpResolverType=SimpleNamespace(BUILTIN_REF=reference_resolver)
                ),
            )
        )
        workflow.create_desktop_interpreter(Path("frozen_model.tflite"))
        self.assertEqual(calls[0]["model_path"], "frozen_model.tflite")
        self.assertIs(
            calls[0]["experimental_op_resolver_type"], reference_resolver
        )

    def test_output_record_round_trips_signed_int8(self) -> None:
        parsed = workflow.parse_output_record(
            "conformance_output=sample:7,latency_us:123,output_hex:80ff007f"
        )
        self.assertEqual(parsed["sample"], 7)
        self.assertEqual(parsed["latency_us"], 123)
        values = np.frombuffer(parsed["output_bytes"], dtype=np.int8)
        np.testing.assert_array_equal(values, [-128, -1, 0, 127])

    def test_exact_classifier_outputs(self) -> None:
        desktop = np.asarray([[-2, 4], [3, 1]], dtype=np.int8)
        records = [
            {"sample": 0, "latency_us": 10, "output_bytes": desktop[0].tobytes()},
            {"sample": 1, "latency_us": 11, "output_bytes": desktop[1].tobytes()},
        ]
        summary, rows, observed = workflow.compare_model_outputs(
            "test_model", "cifar10", desktop, records, 0.25
        )
        self.assertEqual(summary["comparison_status"], "exact")
        self.assertEqual(summary["different_sample_count"], 0)
        self.assertEqual(summary["classification_decision_mismatch_count"], 0)
        self.assertTrue(all(row["exact_output_match"] for row in rows))
        np.testing.assert_array_equal(observed, desktop)

    def test_differences_are_measured_without_tolerance(self) -> None:
        desktop = np.asarray([[1, 5], [7, 2]], dtype=np.int8)
        board = np.asarray([[1, 4], [3, 6]], dtype=np.int8)
        records = [
            {"sample": 0, "latency_us": 10, "output_bytes": board[0].tobytes()},
            {"sample": 1, "latency_us": 11, "output_bytes": board[1].tobytes()},
        ]
        summary, rows, _ = workflow.compare_model_outputs(
            "test_model", "speech_commands", desktop, records, 0.5
        )
        self.assertEqual(summary["comparison_status"], "different")
        self.assertEqual(summary["different_sample_count"], 2)
        self.assertEqual(summary["maximum_absolute_code_delta"], 4)
        self.assertEqual(summary["maximum_absolute_dequantized_delta"], 2.0)
        self.assertEqual(summary["classification_decision_mismatch_count"], 1)
        self.assertEqual(rows[0]["differing_output_element_count"], 1)

    def test_autoencoder_has_no_argmax_decision_claim(self) -> None:
        desktop = np.asarray([[1, 2, 3]], dtype=np.int8)
        records = [
            {
                "sample": 0,
                "latency_us": 9,
                "output_bytes": np.asarray([1, 2, 2], dtype=np.int8).tobytes(),
            }
        ]
        summary, rows, _ = workflow.compare_model_outputs(
            "autoencoder", "toyadmos", desktop, records, 0.1
        )
        self.assertIsNone(summary["classification_decision_match_count"])
        self.assertIsNone(rows[0]["decision_match"])


if __name__ == "__main__":
    unittest.main()
