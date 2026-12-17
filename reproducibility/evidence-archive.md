# Complete raw measurement evidence

The complete raw evidence is published as assets of the [Complete measurement evidence release](https://github.com/dvrvsimi/mac-on-edge-study/releases/tag/v1.0.0-evidence). The main repository retains a compact audit subset for the two primary comparisons; this release enables full raw-trial reanalysis.

| Archive | Contents |
|---|---|
| [`mac-on-edge-rpi-raw-trials.tar.gz`](https://github.com/dvrvsimi/mac-on-edge-study/releases/download/v1.0.0-evidence/mac-on-edge-rpi-raw-trials.tar.gz) | All Raspberry Pi trial directories, including accepted and excluded attempts. |
| [`mac-on-edge-esp32-s3-espnn-1.4.1-raw-trials.tar.gz`](https://github.com/dvrvsimi/mac-on-edge-study/releases/download/v1.0.0-evidence/mac-on-edge-esp32-s3-espnn-1.4.1-raw-trials.tar.gz) | The final 129-trial ESP32-S3 campaign using ESP-NN 1.4.1. |
| [`mac-on-edge-esp32-s3-espnn-1.3.1-historical.tar.gz`](https://github.com/dvrvsimi/mac-on-edge-study/releases/download/v1.0.0-evidence/mac-on-edge-esp32-s3-espnn-1.3.1-historical.tar.gz) | The superseded 145-trial ESP-NN 1.3.1 campaign, retained as historical evidence. |
| [`mac-on-edge-evidence-v1.0.0-SHA256SUMS.txt`](https://github.com/dvrvsimi/mac-on-edge-study/releases/download/v1.0.0-evidence/mac-on-edge-evidence-v1.0.0-SHA256SUMS.txt) | SHA-256 checksums for the three archives. |

To re-create the archive location expected by the analysis scripts, download the required archives and extract them beside the repository:

```bash
mkdir -p ../mac-on-edge-evidence
tar -xzf mac-on-edge-rpi-raw-trials.tar.gz -C ../mac-on-edge-evidence
tar -xzf mac-on-edge-esp32-s3-espnn-1.4.1-raw-trials.tar.gz -C ../mac-on-edge-evidence
```

The 8.3 GB derived training arrays are not part of this release: the canonical notebook rebuilds them from the documented source datasets. The repository already contains the exact TensorFlow Lite deployment artifacts used for the hardware experiments.
