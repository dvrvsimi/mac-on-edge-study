# ESP-NN version provenance and rerun outcome

## Why the ESP32-S3 campaign was repeated

The first complete ESP32-S3 campaign used TensorFlow Lite Micro 1.4.0 with ESP-NN 1.3.1. Inspection of that exact dependency showed that its specialized signed-INT8 3×3 standard-convolution route was disabled behind `#if 0` because of an inline-assembly priming error and a documented performance regression.

ESP-NN 1.4.1 contains a corrected implementation and dispatches eligible 3×3 layers through the optimized route. The relevant upstream change is [Espressif commit `0c428a3`](https://github.com/espressif/esp-nn/commit/0c428a386a9a08b8436827f54cf735c25bc58bf2). Because several standard-convolution models in the corpus meet the route's shape and channel requirements, this runtime change could alter their latency and energy without changing their graphs, inputs or MAC counts.

The final firmware therefore pinned:

- ESP-IDF 5.5.5
- TensorFlow Lite Micro 1.4.0
- ESP-NN 1.4.1 exactly
- optimized ESP-NN kernels at 240 MHz

The component manifest and resolved dependency lock are retained under [`platforms/esp32-s3/edge_energy_tflm/`](../platforms/esp32-s3/edge_energy_tflm/).

## Replacement campaign

All 43 frozen INT8 artifacts were rerun in three randomized repetitions using the same input banks, protocol and declared randomization seed. All 129 replacement trials passed the frozen validity checks. The accepted schedule is [`formal_espnn141_amended_a01.csv`](../platforms/esp32-s3/schedules/formal_espnn141_amended_a01.csv); it preserves the replacement identifier for one failed acquisition attempt rather than overwriting that attempt.

Before energy measurement, the 1.4.1 firmware completed all 5,160 model-sample executions. Of 5,040 classification comparisons with desktop TensorFlow Lite reference kernels, 5,039 retained the same predicted class. The single changed prediction is recorded rather than excluded.

## Effect on the result

The version change materially altered the primary standard/depthwise comparison. Under ESP-NN 1.3.1, depthwise energy was 19.9% and 2.3% lower than standard convolution in the two primary pairs. Under ESP-NN 1.4.1, depthwise energy was 82.4% and 88.9% higher. The models, inputs and MAC counts did not change.

The 1.4.1 campaign is therefore the final ESP32-S3 result set. The 1.3.1 campaign remains useful historical evidence that energy ordering can depend on runtime implementation details that operation counts do not represent.

## Evidence locations

- Final derived analysis: [`analysis/esp32-s3/`](../analysis/esp32-s3/)
- Public primary-pair raw evidence: [`evidence/primary-near-mac/esp32-s3/`](../evidence/primary-near-mac/esp32-s3/)
- [Complete final raw campaign](../reproducibility/evidence-archive.md): extract to `../mac-on-edge-evidence/esp32-s3/esp-nn-1.4.1/raw/split_trials/`
- [Archived superseded campaign](../reproducibility/evidence-archive.md): extract to `../mac-on-edge-evidence/esp32-s3/esp-nn-1.3.1/`
