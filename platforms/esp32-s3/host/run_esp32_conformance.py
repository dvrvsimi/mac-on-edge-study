#!/usr/bin/env python3
"""Compare ESP32-S3 TFLM outputs with desktop TFLite reference outputs.

The board and desktop execute the same frozen INT8 model artifacts over the
same prequantized input bytes.  This program records exact output differences;
it deliberately does not apply a numerical pass/fail tolerance.  The desktop
interpreter explicitly uses the portable built-in reference kernels so that an
automatically installed delegate such as XNNPACK cannot silently change the
comparison implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

np = None
serial = None
tf = None


BEGIN = "EDGE_ENERGY_CONFORMANCE_BEGIN"
END = "EDGE_ENERGY_CONFORMANCE_END"
LIST_BEGIN = "EDGE_ENERGY_MODEL_LIST_BEGIN"
LIST_END = "EDGE_ENERGY_MODEL_LIST_END"
OUTPUT_PREFIX = "conformance_output="
EXPECTED_PING = "pong=firmware:10,models:43,banks:4"
EXPECTED_TFLM_COMPONENT_VERSION = "1.4.0"
EXPECTED_ESP_NN_COMPONENT_VERSION = "1.4.1"
EXPECTED_KERNEL_MODE = "esp_nn_optimized"
EXPECTED_CPU_FREQUENCY_MHZ = "240"
SAFE_PORT = re.compile(
    r"^/dev/(?:cu|tty)\.[A-Za-z0-9._-]+$|^/dev/tty(?:USB|ACM)\d+$"
)
MODEL_NAME = re.compile(r"^[A-Za-z0-9_]+$")
DESKTOP_KERNEL_MODE = "tflite_builtin_reference"


class ConformanceError(RuntimeError):
    pass


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return parsed


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_line(connection: serial.Serial, deadline: float) -> str | None:
    while time.monotonic() < deadline:
        raw = connection.readline()
        if raw:
            try:
                return raw.decode("ascii").strip("\r\n")
            except UnicodeDecodeError as exc:
                raise ConformanceError("UART returned non-ASCII data") from exc
    return None


def establish_protocol(connection: serial.Serial, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        connection.write(b"PING\n")
        connection.flush()
        attempt_deadline = min(deadline, time.monotonic() + 1.0)
        while time.monotonic() < attempt_deadline:
            line = read_line(connection, attempt_deadline)
            if line == EXPECTED_PING:
                return line
    raise ConformanceError("ESP32 did not answer the required protocol-10 PING")


def read_model_catalog(
    connection: serial.Serial, deadline: float, raw_stream
) -> list[dict[str, object]]:
    connection.reset_input_buffer()
    connection.write(b"LIST\n")
    connection.flush()
    inside = False
    records: list[dict[str, object]] = []
    while time.monotonic() < deadline:
        line = read_line(connection, deadline)
        if line is None:
            break
        if line == LIST_BEGIN:
            inside = True
        if not inside:
            continue
        raw_stream.write(line + "\n")
        raw_stream.flush()
        if line.startswith("model="):
            fields = parse_named_fields(line.removeprefix("model="))
            records.append(
                {
                    "index": int(fields["index"]),
                    "name": fields["name"],
                    "task": fields["task"],
                }
            )
        if line == LIST_END:
            break
    if not records or line != LIST_END:
        raise ConformanceError("ESP32 model-list response was incomplete")
    if [record["index"] for record in records] != list(range(len(records))):
        raise ConformanceError("ESP32 model catalog indices are not contiguous")
    return records


def parse_named_fields(payload: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in payload.split(","):
        key, separator, value = item.partition(":")
        if not separator or not key or value == "" or key in fields:
            raise ConformanceError(f"Malformed firmware record: {payload}")
        fields[key] = value
    return fields


def parse_output_record(line: str) -> dict[str, object]:
    fields = parse_named_fields(line.removeprefix(OUTPUT_PREFIX))
    if set(fields) != {"sample", "latency_us", "output_hex"}:
        raise ConformanceError(f"Unexpected output-record fields: {line}")
    try:
        output_bytes = bytes.fromhex(fields["output_hex"])
    except ValueError as exc:
        raise ConformanceError("Firmware output contains invalid hexadecimal") from exc
    return {
        "sample": int(fields["sample"]),
        "latency_us": int(fields["latency_us"]),
        "output_bytes": output_bytes,
    }


def load_frozen_assets(project_root: Path) -> dict[str, object]:
    hardware_root = project_root.parents[1]
    bundle_dir = project_root / "edge_energy_tflm/flash_assets"
    manifest_path = bundle_dir / "flash_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_count") != 43 or manifest.get("input_bank_count") != 4:
        raise ConformanceError("Flash manifest does not describe 43 models and 4 banks")

    models_image = bundle_dir / "models.bin"
    inputs_image = bundle_dir / "inputs.bin"
    if sha256_file(models_image) != manifest["models_bundle_sha256"]:
        raise ConformanceError("models.bin hash does not match the flash manifest")
    if sha256_file(inputs_image) != manifest["inputs_bundle_sha256"]:
        raise ConformanceError("inputs.bin hash does not match the flash manifest")
    input_image_bytes = inputs_image.read_bytes()

    models: dict[str, dict[str, object]] = {}
    for record in manifest["models"]:
        model_path = hardware_root / str(record["source_path"])
        if sha256_file(model_path) != record["sha256"]:
            raise ConformanceError(f"Frozen model hash mismatch: {model_path}")
        copied = dict(record)
        copied["path"] = model_path
        models[str(record["model"])] = copied

    banks: dict[str, dict[str, object]] = {}
    for record in manifest["input_banks"]:
        start = int(record["offset"])
        size = int(record["size"])
        payload = input_image_bytes[start : start + size]
        if len(payload) != size or sha256_bytes(payload) != record["sha256"]:
            raise ConformanceError(
                f"Quantized input payload mismatch for task {record['task']}"
            )
        copied = dict(record)
        copied["payload"] = payload
        banks[str(record["task"])] = copied

    if len(models) != 43 or len(banks) != 4:
        raise ConformanceError("Flash manifest contains duplicated model or bank names")
    return {
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "models_image_sha256": sha256_file(models_image),
        "inputs_image_sha256": sha256_file(inputs_image),
        "models": models,
        "banks": banks,
    }


def create_desktop_interpreter(model_path: Path):
    return tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )


def run_desktop_model(
    model_record: dict[str, object], bank_record: dict[str, object]
):
    interpreter = create_desktop_interpreter(Path(model_record["path"]))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise ConformanceError(f"{model_record['model']}: expected one input and output")
    input_detail = input_details[0]
    output_detail = output_details[0]
    if input_detail["dtype"] != np.int8 or output_detail["dtype"] != np.int8:
        raise ConformanceError(f"{model_record['model']}: expected INT8 tensors")

    sample_count = int(bank_record["sample_count"])
    elements = int(bank_record["elements_per_sample"])
    input_shape = tuple(int(value) for value in input_detail["shape"])
    if int(np.prod(input_shape)) != elements:
        raise ConformanceError(f"{model_record['model']}: input element mismatch")
    input_scale, input_zero_point = input_detail["quantization"]
    if not math.isclose(
        float(input_scale), float(bank_record["scale"]), rel_tol=0.0, abs_tol=1e-12
    ) or int(input_zero_point) != int(bank_record["zero_point"]):
        raise ConformanceError(f"{model_record['model']}: input quantization mismatch")

    samples = np.frombuffer(bank_record["payload"], dtype=np.int8)
    if samples.size != sample_count * elements:
        raise ConformanceError(f"{model_record['model']}: input bank size mismatch")
    samples = samples.reshape(sample_count, elements)
    outputs = []
    for sample in samples:
        interpreter.set_tensor(input_detail["index"], sample.reshape(input_shape))
        interpreter.invoke()
        outputs.append(
            np.asarray(
                interpreter.get_tensor(output_detail["index"]), dtype=np.int8
            ).reshape(-1)
        )
    stacked = np.stack(outputs)
    output_scale, output_zero_point = output_detail["quantization"]
    return stacked, float(output_scale), int(output_zero_point)


def collect_board_outputs(
    connection: serial.Serial,
    model_name: str,
    timeout_s: float,
    raw_stream,
) -> tuple[dict[str, str], list[dict[str, object]]]:
    establish_protocol(connection, min(timeout_s, 15.0))
    connection.reset_input_buffer()
    connection.write(f"CONFORM {model_name}\n".encode("ascii"))
    connection.flush()
    deadline = time.monotonic() + timeout_s
    inside = False
    scalars: dict[str, str] = {}
    outputs: list[dict[str, object]] = []
    last_line = None
    while time.monotonic() < deadline:
        line = read_line(connection, deadline)
        if line is None:
            break
        last_line = line
        if line == BEGIN:
            inside = True
        if not inside:
            continue
        raw_stream.write(line + "\n")
        raw_stream.flush()
        if line.startswith(OUTPUT_PREFIX):
            outputs.append(parse_output_record(line))
        else:
            key, separator, value = line.partition("=")
            if separator and key not in {BEGIN, END}:
                if key in scalars:
                    raise ConformanceError(
                        f"{model_name}: repeated firmware scalar {key}"
                    )
                scalars[key] = value
        if line == END:
            break
    if last_line != END:
        raise ConformanceError(f"{model_name}: response ended without marker")
    if scalars.get("conformance_execution_status") != "pass":
        raise ConformanceError(
            f"{model_name}: firmware execution failed at "
            f"{scalars.get('failure_stage')}:{scalars.get('failure_reason')}"
        )
    return scalars, outputs


def compare_model_outputs(
    model_name: str,
    task: str,
    desktop_outputs,
    board_records: list[dict[str, object]],
    output_scale: float,
) -> tuple[dict[str, object], list[dict[str, object]], object]:
    sample_count, output_count = desktop_outputs.shape
    if [record["sample"] for record in board_records] != list(range(sample_count)):
        raise ConformanceError(f"{model_name}: sample indices are missing or reordered")
    board_rows = []
    for record in board_records:
        raw = record["output_bytes"]
        if len(raw) != output_count:
            raise ConformanceError(
                f"{model_name}: sample {record['sample']} output has wrong length"
            )
        board_rows.append(np.frombuffer(raw, dtype=np.int8).copy())
    board_outputs = np.stack(board_rows)
    delta = board_outputs.astype(np.int16) - desktop_outputs.astype(np.int16)
    absolute = np.abs(delta)
    exact_by_sample = np.all(delta == 0, axis=1)
    is_classifier = task != "toyadmos"
    decision_matches = (
        np.argmax(board_outputs, axis=1) == np.argmax(desktop_outputs, axis=1)
        if is_classifier
        else None
    )
    rows: list[dict[str, object]] = []
    for index, record in enumerate(board_records):
        rows.append(
            {
                "model": model_name,
                "task": task,
                "sample_index": index,
                "output_element_count": output_count,
                "exact_output_match": bool(exact_by_sample[index]),
                "differing_output_element_count": int(np.count_nonzero(delta[index])),
                "maximum_absolute_code_delta": int(np.max(absolute[index])),
                "mean_absolute_code_delta": float(np.mean(absolute[index])),
                "maximum_absolute_dequantized_delta": float(
                    np.max(absolute[index]) * output_scale
                ),
                "decision_match": (
                    bool(decision_matches[index]) if is_classifier else None
                ),
                "esp32_latency_us": int(record["latency_us"]),
            }
        )
    summary = {
        "model": model_name,
        "task": task,
        "sample_count": sample_count,
        "output_elements_per_sample": output_count,
        "total_output_elements": int(delta.size),
        "exact_sample_count": int(np.count_nonzero(exact_by_sample)),
        "different_sample_count": int(sample_count - np.count_nonzero(exact_by_sample)),
        "exact_output_element_count": int(delta.size - np.count_nonzero(delta)),
        "different_output_element_count": int(np.count_nonzero(delta)),
        "maximum_absolute_code_delta": int(np.max(absolute)),
        "mean_absolute_code_delta": float(np.mean(absolute)),
        "maximum_absolute_dequantized_delta": float(np.max(absolute) * output_scale),
        "mean_absolute_dequantized_delta": float(np.mean(absolute) * output_scale),
        "desktop_output_stream_sha256": sha256_bytes(desktop_outputs.tobytes()),
        "captured_esp32_output_stream_sha256": sha256_bytes(board_outputs.tobytes()),
        "classification_decision_match_count": (
            int(np.count_nonzero(decision_matches)) if is_classifier else None
        ),
        "classification_decision_mismatch_count": (
            int(sample_count - np.count_nonzero(decision_matches))
            if is_classifier
            else None
        ),
        "comparison_status": (
            "exact" if bool(np.all(exact_by_sample)) else "different"
        ),
    }
    return summary, rows, board_outputs


def validate_firmware_identity(
    model_name: str,
    model_record: dict[str, object],
    bank_record: dict[str, object],
    scalars: dict[str, str],
    board_records: list[dict[str, object]],
    output_scale: float,
    output_zero_point: int,
) -> None:
    expected = {
        "model_name": model_name,
        "task": str(model_record["task"]),
        "artifact_sha256": str(model_record["sha256"]),
        "quantized_input_bank_sha256": str(bank_record["sha256"]),
        "source_input_sequence_sha256": str(bank_record["source_sequence_sha256"]),
        "tflm_component_version": EXPECTED_TFLM_COMPONENT_VERSION,
        "esp_nn_component_version": EXPECTED_ESP_NN_COMPONENT_VERSION,
        "kernel_mode": EXPECTED_KERNEL_MODE,
        "cpu_frequency_mhz": EXPECTED_CPU_FREQUENCY_MHZ,
        "sample_count": str(bank_record["sample_count"]),
        "input_elements_per_sample": str(bank_record["elements_per_sample"]),
        "completed_samples": str(bank_record["sample_count"]),
        "output_zero_point": str(output_zero_point),
    }
    for key, value in expected.items():
        if scalars.get(key) != value:
            raise ConformanceError(
                f"{model_name}: firmware {key}={scalars.get(key)!r}, expected {value!r}"
            )
    if int(scalars.get("output_elements_per_sample", -1)) != len(
        board_records[0]["output_bytes"]
    ):
        raise ConformanceError(f"{model_name}: output element count disagreement")
    if not math.isclose(
        float(scalars.get("output_scale", "nan")),
        output_scale,
        rel_tol=1e-6,
        abs_tol=1e-9,
    ):
        raise ConformanceError(f"{model_name}: output scale disagreement")
    captured_sha = sha256_bytes(
        b"".join(record["output_bytes"] for record in board_records)
    )
    if scalars.get("esp32_output_stream_sha256") != captured_sha:
        raise ConformanceError(f"{model_name}: UART output stream hash disagreement")


def write_sample_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "model",
        "task",
        "sample_index",
        "output_element_count",
        "exact_output_match",
        "differing_output_element_count",
        "maximum_absolute_code_delta",
        "mean_absolute_code_delta",
        "maximum_absolute_dequantized_delta",
        "decision_match",
        "esp32_latency_us",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global np, serial, tf
    import numpy as numpy_module
    import serial as serial_module
    import tensorflow as tensorflow_module

    np = numpy_module
    serial = serial_module
    tf = tensorflow_module

    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Compare frozen ESP32 INT8 outputs with desktop TFLite reference "
            "kernels."
        )
    )
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--timeout-per-model-s", type=positive_float, default=300.0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "results/conformance",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        help="Optional model subset; default is the complete 43-model catalog.",
    )
    args = parser.parse_args()
    if not SAFE_PORT.fullmatch(args.port):
        raise ValueError(f"Serial port has an unexpected form: {args.port}")
    if args.models and any(not MODEL_NAME.fullmatch(name) for name in args.models):
        raise ValueError("A model name contains unexpected characters")

    assets = load_frozen_assets(project_root)
    models = assets["models"]
    banks = assets["banks"]
    requested_models = args.models or list(models)
    missing = set(requested_models) - set(models)
    if missing:
        raise ValueError(f"Unknown model names: {sorted(missing)}")
    if len(requested_models) != len(set(requested_models)):
        raise ValueError("The requested model list contains duplicates")

    args.output_root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    scope = "43_model" if len(requested_models) == 43 else f"{len(requested_models)}_model"
    stem = started.strftime(f"%Y%m%dT%H%M%SZ_esp32_{scope}_conformance")
    raw_path = args.output_root / f"{stem}_uart.txt"
    samples_path = args.output_root / f"{stem}_samples.csv"
    outputs_path = args.output_root / f"{stem}_outputs.npz"
    summary_path = args.output_root / f"{stem}_summary.json"
    failure_path = args.output_root / f"{stem}_failure.json"
    for path in (raw_path, samples_path, outputs_path, summary_path, failure_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite evidence: {path}")

    model_summaries: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []
    output_arrays: dict[str, object] = {}
    ping = ""
    try:
        with raw_path.open("w", encoding="ascii", buffering=1) as raw_stream:
            with serial.Serial(
                args.port,
                args.baud,
                timeout=0.2,
                write_timeout=2.0,
                exclusive=True,
            ) as connection:
                time.sleep(0.25)
                ping = establish_protocol(connection, 15.0)
                raw_stream.write(ping + "\n")
                device_catalog = read_model_catalog(
                    connection, time.monotonic() + 15.0, raw_stream
                )
                manifest_catalog = [
                    {
                        "index": index,
                        "name": name,
                        "task": models[name]["task"],
                    }
                    for index, name in enumerate(models)
                ]
                if device_catalog != manifest_catalog:
                    raise ConformanceError(
                        "ESP32 model catalog differs from the flash manifest"
                    )

                for position, model_name in enumerate(requested_models, start=1):
                    model_record = models[model_name]
                    task = str(model_record["task"])
                    bank_record = banks[task]
                    print(
                        f"[{position}/{len(requested_models)}] desktop={model_name}",
                        flush=True,
                    )
                    desktop_outputs, output_scale, output_zero_point = (
                        run_desktop_model(model_record, bank_record)
                    )
                    scalars, board_records = collect_board_outputs(
                        connection,
                        model_name,
                        args.timeout_per_model_s,
                        raw_stream,
                    )
                    if not board_records:
                        raise ConformanceError(f"{model_name}: no output records")
                    validate_firmware_identity(
                        model_name,
                        model_record,
                        bank_record,
                        scalars,
                        board_records,
                        output_scale,
                        output_zero_point,
                    )
                    comparison, rows, board_outputs = compare_model_outputs(
                        model_name,
                        task,
                        desktop_outputs,
                        board_records,
                        output_scale,
                    )
                    comparison["artifact_sha256"] = model_record["sha256"]
                    comparison["quantized_input_bank_sha256"] = bank_record["sha256"]
                    comparison["source_input_sequence_sha256"] = bank_record[
                        "source_sequence_sha256"
                    ]
                    comparison["output_scale"] = output_scale
                    comparison["output_zero_point"] = output_zero_point
                    comparison["esp32_reported"] = scalars
                    model_summaries.append(comparison)
                    sample_rows.extend(rows)
                    output_arrays[f"{model_name}__desktop"] = desktop_outputs
                    output_arrays[f"{model_name}__esp32"] = board_outputs
                    print(
                        f"[{position}/{len(requested_models)}] "
                        f"comparison={comparison['comparison_status']} "
                        f"different_samples={comparison['different_sample_count']} "
                        f"max_code_delta={comparison['maximum_absolute_code_delta']}",
                        flush=True,
                    )

        write_sample_csv(samples_path, sample_rows)
        np.savez_compressed(outputs_path, **output_arrays)
        classifier_summaries = [
            result
            for result in model_summaries
            if result["classification_decision_match_count"] is not None
        ]
        kernel_modes = {
            result["esp32_reported"].get("kernel_mode")
            for result in model_summaries
        }
        if len(kernel_modes) != 1 or None in kernel_modes:
            raise ConformanceError("Firmware kernel mode changed within the run")
        kernel_mode = str(next(iter(kernel_modes)))
        summary = {
            "schema_version": 2,
            "purpose": (
                "ESP32-S3 TFLM versus desktop TFLite built-in-reference "
                "full-bank INT8 output comparison"
            ),
            "comparison_policy": (
                "Report exact and numerical differences without an arbitrary "
                "acceptance tolerance"
            ),
            "started_at_utc": started.isoformat(),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "serial_port": args.port,
            "baud": args.baud,
            "protocol_handshake": ping,
            "esp32_kernel_mode": kernel_mode,
            "desktop_kernel_mode": DESKTOP_KERNEL_MODE,
            "desktop_tensorflow_version": tf.__version__,
            "desktop_numpy_version": np.__version__,
            "flash_manifest_path": str(assets["manifest_path"]),
            "flash_manifest_sha256": assets["manifest_sha256"],
            "models_image_sha256": assets["models_image_sha256"],
            "inputs_image_sha256": assets["inputs_image_sha256"],
            "requested_model_count": len(requested_models),
            "completed_model_count": len(model_summaries),
            "expected_sample_count": len(requested_models) * 120,
            "completed_sample_count": len(sample_rows),
            "exact_model_count": sum(
                result["comparison_status"] == "exact"
                for result in model_summaries
            ),
            "different_model_count": sum(
                result["comparison_status"] == "different"
                for result in model_summaries
            ),
            "exact_sample_count": sum(
                int(result["exact_sample_count"]) for result in model_summaries
            ),
            "different_sample_count": sum(
                int(result["different_sample_count"]) for result in model_summaries
            ),
            "maximum_absolute_code_delta": max(
                int(result["maximum_absolute_code_delta"])
                for result in model_summaries
            ),
            "classifier_decision_match_count": sum(
                int(result["classification_decision_match_count"])
                for result in classifier_summaries
            ),
            "classifier_decision_mismatch_count": sum(
                int(result["classification_decision_mismatch_count"])
                for result in classifier_summaries
            ),
            "execution_complete": len(model_summaries) == len(requested_models),
            "all_outputs_exact": all(
                result["comparison_status"] == "exact"
                for result in model_summaries
            ),
            "models": model_summaries,
            "raw_uart_log": str(raw_path),
            "sample_comparison_csv": str(samples_path),
            "output_arrays_npz": str(outputs_path),
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"summary={summary_path}")
        print(f"completed_sample_count={summary['completed_sample_count']}")
        print(f"different_sample_count={summary['different_sample_count']}")
        print(
            "classifier_decision_mismatch_count="
            f"{summary['classifier_decision_mismatch_count']}"
        )
    except Exception as exc:
        failure = {
            "schema_version": 2,
            "purpose": "Preserve a failed ESP32 conformance-workflow attempt",
            "desktop_kernel_mode": DESKTOP_KERNEL_MODE,
            "started_at_utc": started.isoformat(),
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "completed_model_count": len(model_summaries),
            "completed_sample_count": len(sample_rows),
            "raw_uart_log": str(raw_path),
        }
        failure_path.write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
