#!/usr/bin/env python3
"""Regression tests for frozen-session identity and exclusivity controls."""

from __future__ import annotations

import json
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import run_measurement_session as session


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SessionIntegrityTests(unittest.TestCase):
    def arguments(self, **overrides):
        values = {
            "project_root": PROJECT_ROOT,
            "schedule": PROJECT_ROOT / "schedules/formal_rpi4_three_repeats.csv",
            "artifact_manifest": PROJECT_ROOT / "tables/tflite_manifest.json",
            "input_manifest": PROJECT_ROOT / "input_banks/input_bank_manifest.json",
            "deployment_report": PROJECT_ROOT / "metadata/deployment_smoke_report.json",
            "register": PROJECT_ROOT / "tables/measurement_trials_formal.csv",
            "config": PROJECT_ROOT / "measurement_controls.toml",
            "runner": PROJECT_ROOT / "scripts/run_inference_trial.py",
            "logger": PROJECT_ROOT / "scripts/measure_power.py",
            "prepare_script": PROJECT_ROOT / "prepare_measurement_host.py",
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_frozen_paths_accept_only_declared_files(self):
        args = self.arguments()
        config = session.load_toml(args.config)
        session.verify_frozen_paths(args, config)
        with tempfile.TemporaryDirectory() as directory:
            args.schedule = Path(directory) / "replacement.csv"
            with self.assertRaises(session.SessionError):
                session.verify_frozen_paths(args, config)

    def test_session_lock_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.lock"
            first = session.acquire_session_lock(path, "first")
            try:
                with self.assertRaises(session.SessionError):
                    session.acquire_session_lock(path, "second")
            finally:
                import fcntl
                fcntl.flock(first.fileno(), fcntl.LOCK_UN)
                first.close()

    def test_deployment_report_rejects_output_digest_tampering(self):
        args = self.arguments()
        report = session.load_json(args.deployment_report)
        report["artifacts"][0]["output_sequence_sha256"] = "not-a-digest"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            args.deployment_report = path
            with self.assertRaises(session.SessionError):
                session.verify_deployment_report(
                    args, session.sha256_file(args.config)
                )

    def test_resume_accepts_recorded_invalid_trial_but_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trial_dir = root / "trial"
            trial_dir.mkdir()
            artifact_manifest = root / "artifacts.json"
            input_manifest = root / "inputs.json"
            artifact_manifest.write_text("[]", encoding="utf-8")
            input_manifest.write_text("{}", encoding="utf-8")
            runner = root / "runner.py"
            logger = root / "logger.py"
            runner.write_text("runner", encoding="utf-8")
            logger.write_text("logger", encoding="utf-8")
            artifact = root / "models/model_int8.tflite"
            artifact.parent.mkdir()
            artifact.write_bytes(b"model")
            bank = root / "bank.npz"
            bank.write_bytes(b"bank")
            evidence = {}
            for name, filename in session.EVIDENCE_FILENAMES.items():
                path = trial_dir / filename
                path.write_text(name, encoding="utf-8")
                evidence[name] = {
                    "size_bytes": path.stat().st_size,
                    "sha256": session.sha256_file(path),
                }

            row = {
                "trial_id": "formal_test_r01_o001_model_int8",
                "phase": "formal", "model": "model", "precision": "int8",
                "repeat_index": "1", "execution_order": "1",
                "order_within_repeat": "1", "randomization_seed": "7",
                "artifact_path": "models/model_int8.tflite",
            }
            parameters = {
                "warmup_count": 25, "settle_s": 5.0, "window_s": 10.0,
                "logger_lead_s": 0.25, "logger_trail_s": 0.25,
                "logger_overrun_margin_s": 2.0, "start_temp_min_c": None,
                "start_temp_max_c": 55.0, "end_temp_max_c": 63.0,
                "max_abs_idle_drift_pct": 5.0, "max_power_gap_ms": 18.0,
                "minimum_bus_voltage_v": 4.9,
            }
            register = root / "register.csv"
            register_row = {field: "" for field in session.FORMAL_REGISTER_FIELDS}
            register_row.update({
                "trial_id": row["trial_id"], "model": "model", "precision": "int8",
                "repeat_index": "1", "execution_order": "1",
                "valid_trial": "false", "exclusion_reason": "idle drift",
            })
            with register.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=session.FORMAL_REGISTER_FIELDS
                )
                writer.writeheader()
                writer.writerow(register_row)
            args = SimpleNamespace(
                project_root=root, artifact_manifest=artifact_manifest,
                input_manifest=input_manifest, runner=runner, logger=logger,
                register=register,
            )
            schedule_hash = "a" * 64
            config_hash = "b" * 64
            summary = {
                "trial_id": row["trial_id"], "measurement_phase": "formal",
                "model": "model", "precision": "int8", "repeat_index": 1,
                "execution_order": 1, "status": "complete", "valid_trial": False,
                "exclusion_reasons": ["idle drift"],
                "schedule_identity": {
                    "sha256": schedule_hash, "order_within_repeat": 1,
                    "randomization_seed": 7,
                },
                "configuration": {
                    "sha256": config_hash, "warmup_count": 25, "settle_s": 5.0,
                    "window_target_s": 10.0, "logger_lead_s": 0.25,
                    "logger_trail_s": 0.25, "logger_overrun_margin_s": 2.0,
                    "validity_limits": {
                        "start_temp_min_c": None, "start_temp_max_c": 55.0,
                        "end_temp_max_c": 63.0,
                        "max_abs_idle_drift_pct": 5.0,
                        "max_power_gap_ms": 18.0,
                        "minimum_bus_voltage_v": 4.9,
                    },
                },
                "manifests": {
                    "artifact": {"path": str(artifact_manifest.resolve()),
                                 "sha256": session.sha256_file(artifact_manifest)},
                    "input": {"path": str(input_manifest.resolve()),
                              "sha256": session.sha256_file(input_manifest)},
                },
                "artifact": {"path": str(artifact.resolve()),
                             "sha256": session.sha256_file(artifact),
                             "size_bytes": artifact.stat().st_size},
                "input_bank": {"bank_path": str(bank.resolve()),
                               "bank_file_sha256": session.sha256_file(bank),
                               "input_sequence_id": "held-out",
                               "input_sequence_sha256": "c" * 64},
                "software": {"runner_sha256": session.sha256_file(runner),
                             "logger_sha256": session.sha256_file(logger)},
                "evidence_integrity": evidence,
                "formal_register_row_sha256": session.register_row_sha256(register_row),
            }
            (trial_dir / "trial_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            artifacts = {"model": {
                "int8_sha256": session.sha256_file(artifact),
                "int8_size_bytes": artifact.stat().st_size,
            }}
            banks = {"model": {
                "path": bank.resolve(), "bank_file_sha256": session.sha256_file(bank),
                "input_sequence_id": "held-out", "input_sequence_sha256": "c" * 64,
            }}
            self.assertFalse(session.verify_existing_trial(
                trial_dir, row, args, parameters, schedule_hash, config_hash,
                artifacts, banks, [row], allow_invalid=True,
            ))
            with self.assertRaises(session.SessionError):
                session.verify_existing_trial(
                    trial_dir, row, args, parameters, schedule_hash, config_hash,
                    artifacts, banks, [row], allow_invalid=False,
                )
            (trial_dir / "raw_power.csv").write_text("tampered", encoding="utf-8")
            with self.assertRaises(session.SessionError):
                session.verify_existing_trial(
                    trial_dir, row, args, parameters, schedule_hash, config_hash,
                    artifacts, banks, [row], allow_invalid=True,
                )


if __name__ == "__main__":
    unittest.main()
