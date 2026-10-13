# Primary-comparison measurement evidence

This directory contains the complete raw records for the two prespecified INT8 near-MAC comparisons on both hardware platforms. The subset was fixed by the primary comparison design rather than selected after the energy results were inspected.

The four included model conditions are:

- CIFAR-10: `std_conv_32_int8` and `dw_conv_64_int8`
- Speech Commands: `kws_std_conv_32_int8` and `kws_dw_conv_64_int8`

Each condition has all three randomized technical repetitions on each platform: 12 Raspberry Pi trials and 12 ESP32-S3 trials.

## Layout

| Location | Evidence |
|---|---|
| [`primary-near-mac/raspberry-pi/`](primary-near-mac/raspberry-pi/) | INA226 power samples, phase records, invocation latency, logger output and trial summaries |
| [`primary-near-mac/esp32-s3/`](primary-near-mac/esp32-s3/) | INA226 power samples, GPIO phase edges, UART output, invocation latency and merged trial summaries |

The copied files are unmodified. Historical absolute paths inside summaries and logger output are retained as provenance and are not current repository paths.

This is a bounded public audit subset. The complete ESP-NN 1.4.1 raw campaign is retained under `mac-on-edge-evidence/esp32-s3/esp-nn-1.4.1/raw/split_trials/`. The superseded ESP-NN 1.3.1 campaign remains separately archived and is not mixed with the final results.
