#!/usr/bin/env python3
"""Static validation for the canonical notebook and prespecified corpus.

This check does not download data, train models, or modify artifacts. It catches
syntax errors, missing registrations/training calls, undersampled families, and
configuration drift before an expensive canonical run starts.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "before_hardware_pipeline.ipynb"
CORPUS_CONFIG = ROOT / "reproducibility" / "corpus_config.json"


def notebook_sources() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    for index, source in enumerate(sources, start=1):
        try:
            ast.parse(source, filename=f"{NOTEBOOK.name}:code-cell-{index}")
        except SyntaxError as exc:
            raise RuntimeError(f"invalid Python in code cell {index}: {exc}") from exc
    return sources


def smoke_build_families(config: dict, sources: list[str], smoke_convert: bool = False) -> None:
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    namespace = {"np": np, "tf": tf, "keras": keras, "layers": layers}
    for source in sources:
        tree = ast.parse(source)
        builders = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (
                node.name.startswith("build_")
                or node.name in {
                    "tensor_elements",
                    "leaf_layers",
                    "layer_macs_and_activations",
                    "make_static_tflite_interpreter",
                    "tflite_tensor_elements",
                    "estimate_tflite_complexity",
                }
            )
        ]
        if builders:
            module = ast.Module(body=builders, type_ignores=[])
            exec(compile(module, NOTEBOOK.name, "exec"), namespace)

    calls = {
        "std_conv": lambda width: namespace["build_std_conv"](ch=width),
        "dw_conv": lambda width: namespace["build_dw_conv"](ch=width),
        "highres_lowchan": lambda width: namespace["build_highres_lowchan_conv"](ch=width),
        "lowres_highchan": lambda width: namespace["build_lowres_highchan_conv"](ch=width),
        "mlp": lambda width: namespace["build_mlp"](32 * 32 * 3, width=width),
        "bottleneck_residual": lambda width: namespace["build_bottleneck_residual_probe"](ch=width),
        "kws_std_conv": lambda width: namespace["build_std_conv"](
            input_shape=(49, 10, 1), n_classes=12, ch=width
        ),
        "kws_dw_conv": lambda width: namespace["build_dw_conv"](
            input_shape=(49, 10, 1), n_classes=12, ch=width
        ),
    }
    for family, details in config["replicated_families"].items():
        parameter_counts = []
        for width in details["widths"]:
            model = calls[family](width)
            parameter_counts.append(model.count_params())
            expected_classes = 12 if family.startswith("kws_") else 10
            if tuple(model.output_shape) != (None, expected_classes):
                raise RuntimeError(
                    f"{family}_{width} has output {model.output_shape}; expected (None, {expected_classes})"
                )
            keras.backend.clear_session()
        if any(right <= left for left, right in zip(parameter_counts, parameter_counts[1:])):
            raise RuntimeError(f"{family} parameter counts are not strictly increasing with width")
        print(
            f"  smoke-built {family}: {len(parameter_counts)} widths, "
            f"{parameter_counts[0]:,}–{parameter_counts[-1]:,} parameters"
        )

    if smoke_convert:
        model = namespace["build_bottleneck_residual_probe"](ch=20)
        fp32_converter = tf.lite.TFLiteConverter.from_keras_model(model)
        fp32_content = fp32_converter.convert()
        fp32_interpreter = tf.lite.Interpreter(model_content=fp32_content)
        fp32_interpreter.allocate_tensors()
        if fp32_interpreter.get_input_details()[0]["dtype"] != np.float32:
            raise RuntimeError("bottleneck-residual FP32 conversion did not preserve float32 input")

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        calibration = np.random.default_rng(42).normal(size=(8, 32, 32, 3)).astype(np.float32)

        def representative_dataset():
            for sample in calibration:
                yield [sample[None, ...]]

        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        model_content = converter.convert()
        interpreter = tf.lite.Interpreter(model_content=model_content)
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]
        if input_detail["dtype"] != np.int8 or output_detail["dtype"] != np.int8:
            raise RuntimeError("bottleneck-residual smoke conversion did not produce full INT8 I/O")
        ops = {
            op["op_name"]
            for op in interpreter._get_ops_details()
            if op["op_name"] != "DELEGATE"
        }
        if not {"ADD", "CONV_2D"}.issubset(ops):
            raise RuntimeError(f"bottleneck-residual INT8 graph has unexpected operators: {sorted(ops)}")
        keras_macs = namespace["layer_macs_and_activations"](model)[0]
        with tempfile.TemporaryDirectory() as temporary_directory:
            fp32_path = Path(temporary_directory) / "smoke_fp32.tflite"
            int8_path = Path(temporary_directory) / "smoke_int8.tflite"
            fp32_path.write_bytes(fp32_content)
            int8_path.write_bytes(model_content)
            fp32_macs = namespace["estimate_tflite_complexity"](fp32_path)[0]
            int8_macs = namespace["estimate_tflite_complexity"](int8_path)[0]
        if fp32_macs != keras_macs or int8_macs != keras_macs:
            raise RuntimeError(
                "FP32/INT8 graph MAC audit disagrees with the Keras estimator: "
                f"Keras={keras_macs}, FP32={fp32_macs}, INT8={int8_macs}"
            )
        print(
            f"  smoke-converted bottleneck_residual_20: FP32={len(fp32_content):,} bytes, "
            f"INT8={len(model_content):,} bytes, MACs={keras_macs:,}, "
            f"ops={sorted(ops)}"
        )


def expected_family_models(config: dict) -> dict[str, list[str]]:
    return {
        family: [f"{family}_{width}" for width in details["widths"]]
        for family, details in config["replicated_families"].items()
    }


def validate_calibration_sampler(sources: list[str]) -> None:
    import numpy as np

    namespace = {"np": np, "SEED": 42}
    found = False
    for source in sources:
        tree = ast.parse(source)
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "representative_sample_indices"
        ]
        if functions:
            exec(compile(ast.Module(body=functions, type_ignores=[]), NOTEBOOK.name, "exec"), namespace)
            found = True
            break
    if not found:
        raise RuntimeError("representative_sample_indices is missing from the canonical notebook")

    sampler = namespace["representative_sample_indices"]
    labels = np.repeat(np.arange(12, dtype=np.int64), 100)
    classifier_record = {"xtr": np.zeros((len(labels), 2), dtype=np.float32), "ytr": labels}
    first = sampler(classifier_record)
    second = sampler(classifier_record)
    _, counts = np.unique(labels[first], return_counts=True)
    if len(first) != 300 or not np.array_equal(first, second) or not np.all(counts == 25):
        raise RuntimeError("classification calibration sampling is not deterministic and class-balanced")

    autoencoder_record = {"xtr": np.zeros((500, 2), dtype=np.float32), "ytr": None}
    auto_indices = sampler(autoencoder_record)
    if len(auto_indices) != 300 or len(np.unique(auto_indices)) != 300:
        raise RuntimeError("autoencoder calibration sampling is not a deterministic sample without replacement")
    print("  calibration sampler: deterministic 300-item policy verified")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-build",
        action="store_true",
        help="Instantiate every configured replicated model and verify output/parameter scaling.",
    )
    parser.add_argument(
        "--smoke-convert",
        action="store_true",
        help="Also full-INT8 convert the new bottleneck-residual family representative.",
    )
    args = parser.parse_args()
    config = json.loads(CORPUS_CONFIG.read_text(encoding="utf-8"))
    sources = notebook_sources()
    code = "\n".join(sources)
    failures: list[str] = []

    family_models = expected_family_models(config)
    minimum = int(config["minimum_widths_per_replicated_family"])
    for family, models in family_models.items():
        widths = config["replicated_families"][family]["widths"]
        if len(widths) < minimum:
            failures.append(f"{family} has {len(widths)} widths; minimum is {minimum}")
        if len(widths) != len(set(widths)):
            failures.append(f"{family} contains duplicate widths")
        if f"FAMILY_WIDTHS['{family}']" not in code:
            failures.append(f"notebook does not register models from the configured {family} widths")

    expected_models = (
        list(config["application_anchors"])
        + list(config["singleton_structural_controls"])
        + [model for models in family_models.values() for model in models]
    )
    if len(expected_models) != config["expected_model_count"]:
        failures.append(
            f"configured model count is {len(expected_models)}, expected_model_count is "
            f"{config['expected_model_count']}"
        )
    if len(expected_models) != len(set(expected_models)):
        failures.append("configured model identifiers are not unique")

    for model in config["application_anchors"] + config["singleton_structural_controls"]:
        if not re.search(rf"register\(['\"]{re.escape(model)}['\"]", code):
            failures.append(f"missing explicit registration for {model}")

    explicitly_trained = list(config["application_anchors"]) + list(
        config["singleton_structural_controls"]
    )
    for model in explicitly_trained:
        training_pattern = rf"(?:train_registered_(?:classifier|transfer_classifier|autoencoder)|run_training_step)\(['\"]{re.escape(model)}['\"]"
        if not re.search(training_pattern, code):
            failures.append(f"missing training invocation for {model}")

    for family in family_models:
        family_pattern = rf"train_registered_family\(['\"]{re.escape(family)}['\"]\)"
        if not re.search(family_pattern, code):
            failures.append(f"missing complete-family training invocation for {family}")

    for pair in config["primary_controlled_pairs"]:
        for key in ("model_a", "model_b"):
            if pair[key] not in expected_models:
                failures.append(f"primary pair references unconfigured model: {pair[key]}")

    required_guards = [
        "EXPECTED_MODEL_COUNT",
        "minimum_widths_per_replicated_family",
        "RUN_STATE_PATH",
        "random.seed(SEED)",
        "enable_op_determinism",
        "assert_training_complete()",
        "Cannot convert a partial corpus",
        "RUN_NAME = 'canonical'",
        "ALLOW_DOWNLOADS = True",
        "to_fp32_tflite",
        "quality_gates",
        "pipeline_status.json",
        "download_verified",
        "keras_sha256",
        "representative_indices_sha256",
        "conversion_failed",
        "tensorflow_version",
    ]
    for token in required_guards:
        if token not in code:
            failures.append(f"canonical notebook is missing required guard: {token}")

    for unsafe_resume in ("'--continue-at'", "'-C', '-'"):
        if unsafe_resume in code:
            failures.append(f"canonical notebook still contains unsafe direct resume: {unsafe_resume}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1

    print("Canonical pipeline static validation")
    print(f"  model count: {len(expected_models)}")
    print(f"  replicated families: {len(family_models)}")
    print(f"  minimum widths per family: {min(len(v) for v in family_models.values())}")
    print(f"  primary controlled pairs: {len(config['primary_controlled_pairs'])}")
    validate_calibration_sampler(sources)
    if args.smoke_build or args.smoke_convert:
        smoke_build_families(config, sources, smoke_convert=args.smoke_convert)
    print("PASS: notebook syntax and corpus configuration are internally consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
