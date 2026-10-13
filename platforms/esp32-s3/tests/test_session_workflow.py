#!/usr/bin/env python3
"""Tests for frozen ESP32 schedules and split-host session safeguards."""

from __future__ import annotations

import csv
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "host"
sys.path.insert(0, str(HOST))

import esp32_session_common as common  # noqa: E402
import run_esp32_measurement_session as session  # noqa: E402


MANIFEST = ROOT / "edge_energy_tflm/flash_assets/flash_bundle_manifest.json"


class SessionWorkflowTests(unittest.TestCase):
    def test_formal_schedule_contains_43_models_in_each_of_three_repeats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "schedule.csv"
            rows = common.create_schedule(
                output,
                MANIFEST,
                "measurement",
                3,
                20260825,
                "formal_esp32s3",
            )
        self.assertEqual(len(rows), 129)
        self.assertEqual({row["precision"] for row in rows}, {"int8"})
        self.assertEqual({int(row["repeat_index"]) for row in rows}, {1, 2, 3})
        expected_models = set(common.manifest_records(MANIFEST))
        for repeat in (1, 2, 3):
            observed = {
                row["model"] for row in rows if int(row["repeat_index"]) == repeat
            }
            self.assertEqual(observed, expected_models)

    def test_schedule_generation_is_deterministic_and_avoids_adjacent_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.csv"
            second = Path(directory) / "second.csv"
            common.create_schedule(
                first, MANIFEST, "measurement", 3, 20260825, "formal_esp32s3"
            )
            common.create_schedule(
                second, MANIFEST, "measurement", 3, 20260825, "formal_esp32s3"
            )
            first_bytes = first.read_bytes()
            second_bytes = second.read_bytes()
            rows = common.read_schedule(first)
        self.assertEqual(first_bytes, second_bytes)
        self.assertTrue(
            all(
                left["model"] != right["model"]
                for left, right in zip(rows, rows[1:])
            )
        )

    def test_formal_schedule_rejects_incomplete_model_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                common.SessionCommonError, "all manifest models"
            ):
                common.create_schedule(
                    Path(directory) / "bad.csv",
                    MANIFEST,
                    "measurement",
                    3,
                    1,
                    "bad",
                    ["std_conv_32"],
                )

    def test_schedule_validation_detects_changed_model_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "schedule.csv"
            common.create_schedule(
                output, MANIFEST, "pilot", 1, 3, "pilot", ["std_conv_32"]
            )
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            rows[0]["model_sha256"] = "0" * 64
            with output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=common.SCHEDULE_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(common.SessionCommonError, "identity mismatch"):
                common.validate_schedule(output, MANIFEST)

    def test_service_health_comparison_requires_exact_schedule_and_controls(self) -> None:
        rows = [
            {"phase": "measurement", "model": "a", "repeat_index": "1"},
            {"phase": "measurement", "model": "a", "repeat_index": "2"},
            {"phase": "measurement", "model": "a", "repeat_index": "3"},
        ]
        config = {
            "firmware": {"protocol_version": 10},
            "formal_measurement": {
                "repetitions": 3,
                "master_randomization_seed": 20260825,
                "warmup_count": 25,
                "settle_s": 5.0,
                "window_s": 10.0,
            },
        }
        health = {
            "status": "ready",
            "schedule_sha256": "abc",
            "configuration_sha256": "def",
            "phase": "measurement",
            "trials": 3,
            "models_per_repeat": 1,
            "repetitions": 3,
            "master_randomization_seed": 20260825,
            "protocol_version": 10,
            "warmup_count": 25,
            "settle_s": 5.0,
            "window_s": 10.0,
        }
        session.verify_service_health(health, "abc", "def", config, rows)
        health["window_s"] = 9.0
        with self.assertRaisesRegex(session.SessionError, "does not match"):
            session.verify_service_health(health, "abc", "def", config, rows)

    def test_formal_schedule_seed_must_match_toml_declaration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "schedule.csv"
            rows = common.create_schedule(
                output,
                MANIFEST,
                "measurement",
                3,
                20260825,
                "formal_esp32s3",
            )
        common.verify_schedule_declaration(
            rows,
            {
                "formal_measurement": {
                    "repetitions": 3,
                    "master_randomization_seed": 20260825,
                }
            },
        )
        with self.assertRaisesRegex(common.SessionCommonError, "master seed"):
            common.verify_schedule_declaration(
                rows,
                {
                    "formal_measurement": {
                        "repetitions": 3,
                        "master_randomization_seed": 20260826,
                    }
                },
            )

    def test_power_archive_contains_only_the_five_expected_evidence_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / "trial_1"
            evidence.mkdir()
            for name in session.POWER_EVIDENCE_FILES:
                (evidence / name).write_text(name, encoding="utf-8")
            archive_path = session.build_power_archive(evidence, "trial_1")
            try:
                with tarfile.open(archive_path, "r:gz") as archive:
                    names = {member.name for member in archive.getmembers()}
            finally:
                archive_path.unlink(missing_ok=True)
        self.assertEqual(
            names,
            {f"trial_1/{name}" for name in session.POWER_EVIDENCE_FILES},
        )

    def test_power_archive_refuses_missing_raw_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / "trial_1"
            evidence.mkdir()
            with self.assertRaisesRegex(session.SessionError, "missing"):
                session.build_power_archive(evidence, "trial_1")

    def test_complete_merged_summary_must_match_schedule_identity(self) -> None:
        row = {
            "trial_id": "formal_esp32s3_r01_o001_std_conv_32_int8",
            "model": "std_conv_32",
            "phase": "measurement",
            "repeat_index": "1",
            "execution_order": "1",
        }
        summary = {
            "status": "complete",
            "valid_trial": True,
            "trial_id": row["trial_id"],
            "model": row["model"],
            "precision": "int8",
            "phase": row["phase"],
            "repeat_index": 1,
            "execution_order": 1,
        }
        common.verify_merged_summary(summary, row)
        summary["execution_order"] = 2
        with self.assertRaisesRegex(common.SessionCommonError, "mismatches"):
            common.verify_merged_summary(summary, row)


if __name__ == "__main__":
    unittest.main()
