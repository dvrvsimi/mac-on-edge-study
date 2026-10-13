# Reproducibility

`before_hardware_pipeline.ipynb` is the canonical 43-model training and artifact-generation notebook. Its retained outputs document the completed run; absolute paths inside those outputs are historical provenance and are not runtime configuration.

## Environment

The completed run's principal package versions are recorded in `environment.json`, while `requirements-core.txt` lists the direct Python dependencies needed to recreate the notebook environment.

From the repository root:

```bash
python3.11 -m venv .venv-canonical
.venv-canonical/bin/python -m pip install --upgrade pip
.venv-canonical/bin/python -m pip install -r reproducibility/requirements-core.txt
```

Downloaded source datasets are intentionally not committed. The notebook recreates `data/raw/` using the sources and checks recorded in `provenance_config.json`. Large derived training arrays are retained separately in the sibling `mac-on-edge-evidence/` directory.

## Validate and rebuild

Run the static corpus checks before a rebuild:

```bash
.venv-canonical/bin/python scripts/validate_canonical_pipeline.py
```

Then launch `before_hardware_pipeline.ipynb` from the repository root and execute it from top to bottom. Generated Keras checkpoints, TensorFlow Lite artifacts, training histories, tables, and figures are written under `runs/canonical/artifacts/`. The public snapshot retains the exact deployed TensorFlow Lite artifacts but excludes the larger Keras checkpoints; those checkpoints are preserved in the sibling evidence collection.

The optional unattended runner writes to a fresh timestamped run directory:

```bash
.venv-canonical/bin/python -m pip install nbclient==0.11.0 nbformat==5.10.4
.venv-canonical/bin/python scripts/run_canonical_pipeline.py
```

## Repository integrity

Regenerate and verify the public repository manifest with:

```bash
python3 scripts/capture_reproducibility.py
python3 scripts/verify_reproducibility.py
```

The capture command does not replace the completed-run environment record. Use `--capture-environment` only when intentionally recording a new execution environment.

## Hardware-result analysis

The public repository contains the compact trial and condition tables used in the manuscript plus complete raw evidence for the primary near-MAC comparisons. Full reanalysis of all ESP32-S3 trials reads the complete raw campaign from the sibling archive:

```bash
python3 analysis/esp32-s3/analyze_esp32_results.py
python3 analysis/esp32-s3/validate_esp32_analysis.py
```

The programs first look for an in-repository acquisition workspace and otherwise use `../mac-on-edge-evidence/esp32-s3/esp-nn-1.4.1/raw/split_trials/`. The archive is required to recompute every trial from raw power and UART evidence; it is not required to inspect the committed validated tables and figures.

Exact Keras checkpoints, complete raw power traces and large derived training arrays are retained in `mac-on-edge-evidence/`. The public repository retains the TensorFlow Lite deployment artifacts, input banks, exact firmware source and dependency lock, schedules, analysis code, validated tables, figures and measurement workflows used by the paper.

ESP-IDF build output, downloaded components and the two flash-partition images are intentionally excluded. Recreate them from the retained source and frozen artifacts with `platforms/esp32-s3/edge_energy_tflm/tools/build_flash_bundles.py` followed by the normal ESP-IDF dependency resolution and build process.
