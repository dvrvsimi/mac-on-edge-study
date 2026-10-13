#!/usr/bin/env python3
"""Serve frozen ESP32 UART trials to the Raspberry Pi measurement controller.

The service accepts only trial IDs from one validated schedule.  It owns the
Mac serial port, retains UART/latency evidence, accepts the matching Pi power
evidence as a restricted archive, and runs the existing split-trial merger.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

from esp32_session_common import (
    SessionCommonError,
    load_json,
    sha256_file,
    validate_schedule,
    verify_schedule_declaration,
    verify_merged_summary,
    verify_power_summary,
    verify_serial_summary,
)


MAX_UPLOAD_BYTES = 64 * 1024 * 1024
POWER_EVIDENCE_FILES = {
    "gpio_phase_events.csv",
    "gpiomon_output.txt",
    "logger_output.txt",
    "power_capture_summary.json",
    "raw_power.csv",
}


class ServiceError(RuntimeError):
    """A request cannot be completed without compromising trial evidence."""


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ServiceError(f"Cannot read TOML {path}: {exc}") from exc


def phase_directory(phase: str) -> str:
    return "pilots" if phase == "pilot" else "measurements"


def macos_sleep_inhibitor_command(pid: int) -> list[str]:
    """Return the narrow macOS assertion used while the service is alive."""
    return ["/usr/bin/caffeinate", "-i", "-w", str(pid)]


def start_macos_sleep_inhibitor() -> subprocess.Popen | None:
    """Prevent idle system sleep from interrupting ESP32 UART capture."""
    if sys.platform != "darwin":
        return None
    executable = Path("/usr/bin/caffeinate")
    if not executable.is_file():
        raise ServiceError("macOS sleep inhibitor is unavailable: /usr/bin/caffeinate")
    process = subprocess.Popen(
        macos_sleep_inhibitor_command(os.getpid()),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        return_code = process.wait(timeout=0.1)
    except subprocess.TimeoutExpired:
        return process
    raise ServiceError(
        f"macOS sleep inhibitor exited during startup with code {return_code}"
    )


def stop_macos_sleep_inhibitor(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2.0)


class ServiceContext:
    def __init__(self, args: argparse.Namespace):
        self.project_root = args.project_root
        self.schedule_path = args.schedule.resolve()
        self.manifest_path = args.manifest.resolve()
        self.config_path = args.config.resolve()
        self.schedule_rows = validate_schedule(self.schedule_path, self.manifest_path)
        self.rows = {row["trial_id"]: row for row in self.schedule_rows}
        self.schedule_hash = sha256_file(self.schedule_path)
        self.config_hash = sha256_file(self.config_path)
        self.config = load_toml(self.config_path)
        verify_schedule_declaration(self.schedule_rows, self.config)
        self.serial_port = args.serial_port
        if not Path(self.serial_port).exists():
            raise ServiceError(f"Configured serial port does not exist: {self.serial_port}")
        self.allowed_client = args.allowed_client
        formal = self.config.get("formal_measurement", {})
        self.warmup_count = int(formal["warmup_count"])
        self.settle_s = float(formal["settle_s"])
        self.window_s = float(formal["window_s"])
        if self.warmup_count < 0:
            raise ServiceError("Configured warm-up count must be non-negative")
        for label, number in (("settle_s", self.settle_s), ("window_s", self.window_s)):
            if not math.isfinite(number) or number < 0 or (label == "window_s" and number == 0):
                raise ServiceError(f"Configured {label} is invalid")
        for label in (
            "maximum_absolute_idle_drift_pct",
            "maximum_power_poll_gap_ms",
            "minimum_bus_voltage_V",
        ):
            value = float(formal[label])
            if not math.isfinite(value) or value <= 0:
                raise ServiceError(f"Configured formal quality limit {label} is invalid")
        self.serial_runner = args.serial_runner.resolve()
        self.merger = args.merger.resolve()
        for path in (self.serial_runner, self.merger):
            if not path.is_file():
                raise ServiceError(f"Required workflow script is missing: {path}")
        self.mac_root = args.mac_output_root.resolve()
        self.pi_root = args.pi_output_root.resolve()
        self.merged_root = args.merged_output_root.resolve()

    def row(self, trial_id: str) -> dict:
        try:
            return self.rows[trial_id]
        except KeyError as exc:
            raise ServiceError(f"Trial ID is not in the frozen schedule: {trial_id}") from exc

    def evidence_paths(self, row: dict) -> dict[str, Path]:
        phase_dir = phase_directory(row["phase"])
        trial_id = row["trial_id"]
        return {
            "serial_dir": self.mac_root / phase_dir / trial_id,
            "serial_summary": self.mac_root / phase_dir / trial_id / "serial_trial_summary.json",
            "power_dir": self.pi_root / phase_dir / trial_id,
            "power_summary": self.pi_root / phase_dir / trial_id / "power_capture_summary.json",
            "merged_dir": self.merged_root / phase_dir / trial_id,
            "merged_summary": self.merged_root / phase_dir / trial_id / "trial_summary.json",
        }

    def health(self) -> dict:
        phase = self.schedule_rows[0]["phase"]
        return {
            "status": "ready",
            "service": "esp32_serial_measurement_service",
            "schedule": str(self.schedule_path),
            "schedule_sha256": self.schedule_hash,
            "configuration_sha256": self.config_hash,
            "phase": phase,
            "trials": len(self.schedule_rows),
            "models_per_repeat": len({row["model"] for row in self.schedule_rows}),
            "repetitions": len({row["repeat_index"] for row in self.schedule_rows}),
            "master_randomization_seed": int(
                self.config["formal_measurement"]["master_randomization_seed"]
            ),
            "serial_port": self.serial_port,
            "protocol_version": int(self.config["firmware"]["protocol_version"]),
            "warmup_count": self.warmup_count,
            "settle_s": self.settle_s,
            "window_s": self.window_s,
        }

    def status(self, row: dict) -> dict:
        paths = self.evidence_paths(row)
        result = {
            "trial_id": row["trial_id"],
            "serial": "absent",
            "power": "absent",
            "merged": "absent",
        }
        if paths["serial_dir"].exists():
            if not paths["serial_summary"].is_file():
                result["serial"] = "incomplete"
            else:
                try:
                    verify_serial_summary(load_json(paths["serial_summary"]), row)
                    result["serial"] = "complete_valid"
                except SessionCommonError:
                    result["serial"] = "failed_or_mismatched"
        if paths["power_dir"].exists():
            if not paths["power_summary"].is_file():
                result["power"] = "incomplete"
            else:
                try:
                    verify_power_summary(load_json(paths["power_summary"]), row)
                    result["power"] = "complete_valid"
                except SessionCommonError:
                    result["power"] = "failed_or_mismatched"
        if paths["merged_dir"].exists():
            if not paths["merged_summary"].is_file():
                result["merged"] = "incomplete"
            else:
                try:
                    verify_merged_summary(load_json(paths["merged_summary"]), row)
                    result["merged"] = "complete_valid"
                except SessionCommonError:
                    result["merged"] = "failed_or_mismatched"
        return result

    def run_serial_trial(self, row: dict) -> dict:
        paths = self.evidence_paths(row)
        if paths["serial_dir"].exists():
            if not paths["serial_summary"].is_file():
                raise ServiceError(
                    f"Existing Mac trial is incomplete and will not be overwritten: "
                    f"{paths['serial_dir']}"
                )
            summary = load_json(paths["serial_summary"])
            verify_serial_summary(summary, row)
            return {"status": "already_complete", "serial_summary": summary}

        command = [
            sys.executable,
            str(self.serial_runner),
            "--trial-id",
            row["trial_id"],
            "--model",
            row["model"],
            "--warmup-count",
            str(self.warmup_count),
            "--settle-s",
            str(self.settle_s),
            "--window-s",
            str(self.window_s),
            "--port",
            self.serial_port,
            "--phase",
            row["phase"],
            "--repeat-index",
            row["repeat_index"],
            "--execution-order",
            row["execution_order"],
            "--config",
            str(self.config_path),
            "--output-root",
            str(paths["serial_dir"].parent),
            "--notes",
            f"Frozen ESP32 schedule; schedule_sha256={self.schedule_hash}",
        ]
        timeout_s = float(self.config["serial"]["command_timeout_s"]) + 60.0
        process = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if process.stdout:
            print(process.stdout, end="" if process.stdout.endswith("\n") else "\n", flush=True)
        if process.returncode != 0:
            raise ServiceError(
                f"Serial runner failed for {row['trial_id']} with code "
                f"{process.returncode}"
            )
        summary = load_json(paths["serial_summary"])
        verify_serial_summary(summary, row)
        return {"status": "complete", "serial_summary": summary}

    def _receive_archive(self, handler: "TrialRequestHandler", row: dict) -> Path:
        length_text = handler.headers.get("Content-Length")
        expected_digest = handler.headers.get("X-Archive-SHA256", "")
        try:
            length = int(length_text or "")
        except ValueError as exc:
            raise ServiceError("Upload requires a valid Content-Length") from exc
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise ServiceError(
                f"Upload size must be between 1 and {MAX_UPLOAD_BYTES} bytes"
            )
        if not expected_digest or len(expected_digest) != 64:
            raise ServiceError("Upload requires X-Archive-SHA256")

        temporary = tempfile.NamedTemporaryFile(
            mode="wb", suffix=".tar.gz", prefix="esp32-power-", delete=False
        )
        temporary_path = Path(temporary.name)
        digest = hashlib.sha256()
        remaining = length
        try:
            while remaining:
                chunk = handler.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ServiceError("Upload ended before Content-Length bytes arrived")
                temporary.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            temporary.flush()
            os.fsync(temporary.fileno())
        finally:
            temporary.close()
        if digest.hexdigest() != expected_digest:
            temporary_path.unlink(missing_ok=True)
            raise ServiceError("Uploaded archive SHA-256 does not match its header")
        return temporary_path

    def _extract_power_archive(self, archive_path: Path, row: dict) -> Path:
        paths = self.evidence_paths(row)
        destination = paths["power_dir"]
        if destination.exists():
            if not paths["power_summary"].is_file():
                raise ServiceError(
                    f"Existing Pi evidence is incomplete and will not be overwritten: {destination}"
                )
            verify_power_summary(load_json(paths["power_summary"]), row)
            return destination

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{row['trial_id']}.", dir=destination.parent
        ) as temporary_directory:
            staging_root = Path(temporary_directory)
            staged_trial = staging_root / row["trial_id"]
            staged_trial.mkdir()
            observed: set[str] = set()
            try:
                archive = tarfile.open(archive_path, mode="r:gz")
            except (OSError, tarfile.TarError) as exc:
                raise ServiceError(f"Cannot read uploaded power archive: {exc}") from exc
            with archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts
                    if len(parts) != 2 or parts[0] != row["trial_id"]:
                        raise ServiceError(f"Unexpected archive path: {member.name!r}")
                    filename = parts[1]
                    if filename not in POWER_EVIDENCE_FILES or filename in observed:
                        raise ServiceError(f"Unexpected or repeated evidence file: {filename!r}")
                    if not member.isfile():
                        raise ServiceError(f"Evidence archive member is not a regular file: {filename}")
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise ServiceError(f"Cannot extract evidence file: {filename}")
                    target = staged_trial / filename
                    with target.open("xb") as output:
                        while True:
                            chunk = extracted.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                    observed.add(filename)
            missing = POWER_EVIDENCE_FILES - observed
            if missing:
                raise ServiceError(f"Power evidence archive is missing: {sorted(missing)}")
            verify_power_summary(
                load_json(staged_trial / "power_capture_summary.json"), row
            )
            os.replace(staged_trial, destination)
        return destination

    def merge_trial(self, row: dict) -> dict:
        paths = self.evidence_paths(row)
        serial_summary = load_json(paths["serial_summary"])
        power_summary = load_json(paths["power_summary"])
        verify_serial_summary(serial_summary, row)
        verify_power_summary(power_summary, row)
        if paths["merged_dir"].exists():
            if not paths["merged_summary"].is_file():
                raise ServiceError(
                    f"Existing merged trial is incomplete and will not be overwritten: "
                    f"{paths['merged_dir']}"
                )
            merged = load_json(paths["merged_summary"])
            verify_merged_summary(merged, row)
            return {"status": "already_complete", "merged_summary": merged}

        command = [
            sys.executable,
            str(self.merger),
            "--serial-summary",
            str(paths["serial_summary"]),
            "--power-summary",
            str(paths["power_summary"]),
            "--output",
            str(paths["merged_summary"]),
            "--config",
            str(self.config_path),
        ]
        process = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if process.stdout:
            print(process.stdout, end="" if process.stdout.endswith("\n") else "\n", flush=True)
        if process.returncode != 0:
            raise ServiceError(
                f"Merger failed for {row['trial_id']} with code {process.returncode}"
            )
        merged = load_json(paths["merged_summary"])
        verify_merged_summary(merged, row)
        return {"status": "complete", "merged_summary": merged}

    def receive_and_merge(
        self, handler: "TrialRequestHandler", row: dict
    ) -> dict:
        archive_path = self._receive_archive(handler, row)
        try:
            self._extract_power_archive(archive_path, row)
        finally:
            archive_path.unlink(missing_ok=True)
        return self.merge_trial(row)


class TrialRequestHandler(http.server.BaseHTTPRequestHandler):
    server_version = "ESP32MeasurementService/1"

    @property
    def context(self) -> ServiceContext:
        return self.server.context  # type: ignore[attr-defined]

    def _authorize(self) -> None:
        if (
            self.context.allowed_client is not None
            and self.client_address[0] != self.context.allowed_client
        ):
            raise ServiceError(
                f"Client {self.client_address[0]} is not the configured Pi host"
            )

    def _send_json(self, status: int, value: dict) -> None:
        payload = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _path_trial_id(self, prefix: str) -> str:
        path = urlparse(self.path).path
        if not path.startswith(prefix):
            raise ServiceError("Unknown service endpoint")
        trial_id = unquote(path[len(prefix) :])
        if not trial_id or "/" in trial_id:
            raise ServiceError("Malformed trial ID in request path")
        return trial_id

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        try:
            self._authorize()
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(200, self.context.health())
                return
            trial_id = self._path_trial_id("/status/")
            row = self.context.row(trial_id)
            self._send_json(200, self.context.status(row))
        except (ServiceError, SessionCommonError) as exc:
            self._send_json(400, {"status": "error", "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        try:
            self._authorize()
            path = urlparse(self.path).path
            if path.startswith("/run/"):
                trial_id = self._path_trial_id("/run/")
                row = self.context.row(trial_id)
                self._send_json(200, self.context.run_serial_trial(row))
                return
            if path.startswith("/upload/"):
                trial_id = self._path_trial_id("/upload/")
                row = self.context.row(trial_id)
                self._send_json(200, self.context.receive_and_merge(self, row))
                return
            raise ServiceError("Unknown service endpoint")
        except subprocess.TimeoutExpired as exc:
            self._send_json(
                500,
                {"status": "error", "error": f"Serial trial timed out: {exc}"},
            )
        except (ServiceError, SessionCommonError, OSError) as exc:
            self._send_json(409, {"status": "error", "error": str(exc)})

    def log_message(self, format_string: str, *args) -> None:
        print(
            f"service_client={self.client_address[0]} " + (format_string % args),
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Own the Mac UART and serve frozen ESP32 measurement trials."
    )
    parser.add_argument("--serial-port", required=True)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=positive_int, default=8010)
    parser.add_argument("--allowed-client")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "edge_energy_tflm/flash_assets/flash_bundle_manifest.json",
    )
    parser.add_argument(
        "--config", type=Path, default=project_root / "measurement_controls.toml"
    )
    parser.add_argument(
        "--serial-runner",
        type=Path,
        default=project_root / "host/run_esp32_serial_trial.py",
    )
    parser.add_argument(
        "--merger",
        type=Path,
        default=project_root / "host/merge_esp32_split_trial.py",
    )
    parser.add_argument(
        "--mac-output-root",
        type=Path,
        default=project_root / "results/split_trials/mac",
    )
    parser.add_argument(
        "--pi-output-root",
        type=Path,
        default=project_root / "results/split_trials/pi",
    )
    parser.add_argument(
        "--merged-output-root",
        type=Path,
        default=project_root / "results/split_trials/merged",
    )
    parser.set_defaults(project_root=project_root)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    context = ServiceContext(args)
    server = http.server.HTTPServer((args.bind, args.port), TrialRequestHandler)
    server.context = context  # type: ignore[attr-defined]
    sleep_inhibitor = start_macos_sleep_inhibitor()
    print(f"status=ready", flush=True)
    print(f"listen=http://{args.bind}:{args.port}", flush=True)
    print(f"schedule_sha256={context.schedule_hash}", flush=True)
    print(f"trials={len(context.schedule_rows)}", flush=True)
    print(f"serial_port={context.serial_port}", flush=True)
    print(
        "macos_idle_sleep_prevention="
        + ("active" if sleep_inhibitor is not None else "not_applicable"),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("status=stopped", flush=True)
    finally:
        server.server_close()
        stop_macos_sleep_inhibitor(sleep_inhibitor)


if __name__ == "__main__":
    try:
        main()
    except (ServiceError, SessionCommonError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
