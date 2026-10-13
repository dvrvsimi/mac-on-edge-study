# Primary Architecture Pilot Results

## Status

The primary INT8 architecture pilot completed successfully on 25 August 2026.
The session completed all 12 scheduled trials. Every trial was marked complete
and valid, and no trial was excluded.

This file records pilot behaviour. It is not the final formal statistical
result, because each condition has only three pilot repeats and FP32 has not yet
been measured under this randomized architecture-pair schedule.

## Evidence identity

- Session: `measurements/sessions/primary_archpairs_int8_s01/`
- Trial evidence: `measurements/pilots/archpair_*/`
- Schedule: `schedules/pilot_primary_architecture_pairs_int8.csv`
- Schedule SHA-256:
  `bedc937ea97821758269e5a06b5176c2575afba8e3f13a30b735a22fb2465c37`
- Measurement configuration SHA-256:
  `6b92108d883730126f653597ce7fb3d58e3b3dc281efbbfa9a36e1f925b6f8f1`
- Runtime: LiteRT 2.1.6 with XNNPACK, one inference thread, inference on CPU 3
- CPU: performance governor, fixed at 1.8 GHz
- Measurement windows: 10 seconds pre-idle, 10 seconds repeated inference and
  10 seconds post-idle
- Warm-up: 25 unmeasured invocations

## Why these comparisons isolate architecture better than dataset counts

The pilot used two near-MAC-matched standard-convolution versus
depthwise-convolution pairs. Each comparison stays within one task and uses the
same input bank and representation:

| Task | Standard model | Depthwise model | MAC difference | Activation-output byte ratio |
|---|---|---|---:|---:|
| CIFAR-10 | `std_conv_32` | `dw_conv_64` | 1.07% | 3.89 times |
| Speech Commands | `kws_std_conv_32` | `kws_dw_conv_64` | 0.20% | 3.97 times |

Dataset identity is not itself an inference-energy mechanism. Dataset loading
and preprocessing occur before the measured windows. A corpus-level association
between task/dataset and energy would be confounded by input shape, MAC count,
operators, activation traffic and architecture. These paired comparisons avoid
claiming that CIFAR-10 or Speech Commands causes an energy difference.

## Repeat-level results

Energy is net board-level energy per successful inference. Latency is the
median time spent in `invoke()`.

| Pair | Repeat | Standard energy (microjoules) | Depthwise energy (microjoules) | Depthwise energy change | Standard latency (ms) | Depthwise latency (ms) | Depthwise latency change |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 1 | 1211.374 | 1636.878 | +35.13% | 1.242504 | 1.769026 | +42.38% |
| CIFAR-10 | 2 | 1055.229 | 1581.664 | +49.89% | 1.152227 | 1.771269 | +53.73% |
| CIFAR-10 | 3 | 1227.952 | 1673.659 | +36.30% | 1.277872 | 1.789067 | +40.00% |
| Speech Commands | 1 | 504.417 | 730.165 | +44.75% | 0.529346 | 0.833861 | +57.53% |
| Speech Commands | 2 | 514.271 | 749.084 | +45.66% | 0.524531 | 0.831824 | +58.58% |
| Speech Commands | 3 | 493.151 | 772.752 | +56.70% | 0.544696 | 0.836691 | +53.61% |

## Model summaries

| Model | Mean energy (microjoules) | Energy sample CV | Mean median latency (ms) | Latency sample CV |
|---|---:|---:|---:|---:|
| `std_conv_32` | 1164.852 | 8.18% | 1.224201 | 5.29% |
| `dw_conv_64` | 1630.734 | 2.84% | 1.776454 | 0.62% |
| `kws_std_conv_32` | 503.946 | 2.10% | 0.532858 | 1.98% |
| `kws_dw_conv_64` | 750.667 | 2.84% | 0.834125 | 0.29% |

Across matched repeats, the CIFAR depthwise model used an average of 465.882
microjoules more per inference, an average relative increase of 40.44%. It was
45.37% slower on average.

Across matched repeats, the Speech Commands depthwise model used an average of
246.721 microjoules more per inference, an average relative increase of 49.04%.
It was 56.57% slower on average.

The direction was the same in every repeat: the depthwise model was slower and
used more net energy than its near-MAC-matched standard-convolution counterpart.

## Observed runtime behaviour

The depthwise models did not consume more energy because they drew greater
instantaneous power. Their mean active power was slightly lower than that of
the corresponding standard models. Their inference latency was substantially
longer, so the board remained above idle for longer per inference and total net
energy was higher.

This is preliminary evidence that MAC count alone does not describe deployed
energy across architectures. The approximately four-times-larger static
activation-output estimate and the efficiency of the LiteRT/XNNPACK kernels are
plausible contributors. The pilot does not separately identify their causal
contributions.

The `std_conv_32` mean from this independently scheduled session was 1164.852
microjoules. The preceding quiet-host repeatability session measured 1168.847
microjoules, a difference of only 0.34% between session means. This supports
cross-session stability even though one standard-convolution repeat in the new
session produced a lower value and raised its within-session CV.

## Validity and operating conditions

All 12 trials met the provisional pilot gates:

- no failed inference invocations;
- no sensor, auxiliary or platform read errors;
- no CPU-frequency mismatch samples;
- start and end throttling flags were `0x0`;
- starting temperature ranged from 44.303 to 46.251 C;
- ending temperature ranged from 45.764 to 47.225 C;
- maximum logged temperature ranged from 49.660 to 51.121 C;
- absolute adjacent-idle drift did not exceed 2.999%, below the 5% gate;
- minimum bus voltage ranged from 4.999 to 5.018 V, above the 4.90 V gate; and
- maximum power-sample gaps ranged from 5.222 to 6.435 ms, below the pilot's
  provisional 50 ms gate. The frozen formal gate was subsequently tightened to
  18 ms, equal to two INA226 update intervals.

## Interpretation boundaries

These results support a primary pilot observation, not yet a final population
estimate. In particular:

- there are only three paired repeats per task;
- the evidence is INT8-only;
- the comparison concerns these deployed graphs under LiteRT/XNNPACK on this
  Raspberry Pi 4 configuration;
- the pair changes the overall standard/depthwise architecture and associated
  activation footprint, not one isolated operator; and
- absolute comparisons between the two tasks cannot be attributed to dataset
  type because their input shapes and computation differ.

## Formal-transition decision and current status

A separate FP32-only pilot is not required merely to prove that the logger can
measure FP32. All 86 artifacts have already passed load, tensor allocation and
single-invocation deployment checks, and earlier integration pilots included
FP32 artifacts.

The pilot-derived controls have now been frozen and the formal schedule has
been generated and verified. It includes all 43 models in both FP32 and INT8,
so it will provide the FP32 primary-pair results and the
architecture-by-precision comparison without creating a separate FP32 batch
that is confounded with measurement time.

Completed formal-transition work:

1. Frozen the 25-invocation warm-up, 5-second settling period, 10-second phase
   windows, fixed fan position, cooldown rule and validity gates.
2. Resolved the remaining formal-configuration placeholders and verified that
   formal mode reads exactly those frozen values.
3. Generated the 258-row schedule: 86 model/precision conditions in each of
   three independently randomized repetitions. Its SHA-256 is
   `d3f9de0d011d9ec33c7f82e4dba0f6643cde0bee1d054ac5cd9990131fc3608b`.
4. Validated the schedule, all artifacts, all input banks, the formal register
   and all 86 formal file-only dry runs without running inference.

The next action is the first bounded ten-trial formal block. FP32 and INT8
remain mixed in the frozen randomized order rather than being run as separate
batches. The exact command is in `hardware-run.txt` and
`MEASUREMENT_SESSION_RUNNER.md`.
