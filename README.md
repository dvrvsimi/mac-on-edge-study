# Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference

This repository contains the model corpus, deployment artifacts, hardware-measurement workflows, derived results, analysis code and manuscript for a controlled study of whether multiply-accumulate operation (MAC) counts reliably predict neural-network inference energy across edge-hardware classes.

The study compares a Raspberry Pi 4 Linux single-board computer with an ESP32-S3 microcontroller. MAC count describes arithmetic workload; the experiment tests whether it also preserves energy trends and model ordering across different architectures, precisions, runtimes and hardware.

**Technical case study:** [Benchmarking operation-count metrics for energy consumption on edge platforms](https://dvrvsimi.com/projects/edge-inference-energy/)

## Study design

- **Corpus:** 43 trained networks spanning CIFAR-10, Speech Commands, a visual-wake-word-style task and ToyADMOS acoustic anomaly detection.
- **Raspberry Pi 4:** all 43 models in FP32 and INT8, measured in three randomized technical repetitions: 258 accepted trials. Inference used single-thread LiteRT/XNNPACK.
- **ESP32-S3:** the same 43 INT8 TensorFlow Lite artifacts, measured in three randomized repetitions: 129 accepted trials. Inference used TensorFlow Lite Micro 1.4.0 with ESP-NN pinned to 1.4.1.
- **Common cross-platform condition:** identical INT8 artifacts and deterministic input sequences. FP32 was a Raspberry Pi within-platform precision comparison.
- **Energy measurement:** an INA226 recorded board-input power during adjacent pre-idle, repeated-inference and post-idle windows. Matched idle energy was subtracted before dividing by the successful inference count.
- **Predictors:** deployed-graph MAC count was the primary arithmetic metric. Parameter bytes, activation-output bytes, artifact size and a graph-derived static byte-access proxy were tested as structural predictors. FLOPs were exactly twice MAC count in this corpus and therefore produced the same ranking.

## Main findings

MAC count captured broad energy scaling within both platforms but did not reliably distinguish structurally different models with nearly equal arithmetic workloads.

- The log-scale MAC–energy Pearson correlation was **0.973** for Raspberry Pi INT8 and **0.877** for ESP32-S3 INT8.
- Across the 43 common INT8 models, the two platforms' energy rankings were strongly related but not identical: log-scale Pearson **r = 0.931** and Spearman **rho = 0.941**.
- The two primary standard/depthwise pairs differed by only **0.203%–1.074% in MAC count**. The depthwise models nevertheless used **44.8%–49.5% more energy** on the Raspberry Pi and **82.4%–88.9% more energy** on the ESP32-S3.
- Measured latency tracked energy very closely on both platforms, but latency is a post-deployment measurement rather than a hardware-independent static predictor.

The earlier ESP-NN 1.3.1 campaign produced a different standard/depthwise ordering on the ESP32-S3. Its specialized 3×3 standard-convolution path was disabled; ESP-NN 1.4.1 enabled a corrected optimized path for eligible layers. Repeating all 129 ESP32-S3 trials with 1.4.1 changed the ordering without changing the models, inputs or MAC counts. This is direct evidence that MAC count cannot encode runtime implementation effects.

## Repository map

| Location | Contents |
|---|---|
| [`paper/`](paper/) | Current conference manuscript and its embedded figure assets |
| [`before_hardware_pipeline.ipynb`](before_hardware_pipeline.ipynb) | Canonical model-training and artifact-generation notebook |
| [`runs/canonical/artifacts/`](runs/canonical/artifacts/) | Frozen TensorFlow Lite models, training histories, static metrics and pre-hardware figures |
| [`input_banks/`](input_banks/) | Deterministic measurement inputs and validation records |
| [`platforms/raspberry-pi/`](platforms/raspberry-pi/) | Raspberry Pi logger, runner, schedules, controls and tests |
| [`platforms/esp32-s3/`](platforms/esp32-s3/) | ESP32-S3 firmware, exact dependency lock, schedules and split-host measurement workflow |
| [`results/`](results/) | Raspberry Pi formal register and ESP32-S3 deployment-conformance records |
| [`analysis/`](analysis/) | Analysis programs, validated trial/condition tables, figures and integrity reports |
| [`evidence/`](evidence/) | Complete raw records for all repetitions of the two primary near-MAC comparisons on both platforms |
| [`reproducibility/`](reproducibility/) | Environment, corpus, provenance, full evidence archives and repository-integrity records |
| [`docs/`](docs/) | Measurement schema and ESP-NN version provenance |

## Reproducibility and evidence policy

The public repository retains the frozen deployment artifacts, input banks, exact platform source and configuration, schedules, compact result tables, analysis code, figures and the raw evidence behind the primary comparisons. Start with [`reproducibility/README.md`](reproducibility/README.md) for validation commands.

The [complete raw evidence archives](reproducibility/evidence-archive.md) are published as GitHub Release assets. Extracting them beside the repository re-creates the `../mac-on-edge-evidence/` path used for full raw-trial reanalysis. Firmware build directories, downloaded components, generated flash images, superseded scripts, transfer copies and temporary files are excluded because they are reproducible from the retained source and frozen artifacts.
