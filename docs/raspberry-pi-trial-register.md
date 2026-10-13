# Raspberry Pi formal-inference trial register

`measurement_trials_formal.csv` is the analysis register for formal Raspberry
Pi 4 inference trials only. It starts with a header and receives one row for
every attempted formal trial, including invalid attempts. Hardware baselines,
sampling-characterization runs and inference pilots do not belong in this file.

The register has 32 fields. Fixed platform, unit, protocol, artifact-hash and
input-bank information is retained in the platform record, frozen measurement
protocol, model manifest, input-bank manifest and per-trial JSON instead of
being repeated in every row.

A blank value means unavailable or not applicable; it never means zero.

## Data dictionary

| # | Field | Accepted value and example | Purpose |
|---:|---|---|---|
| 1 | `trial_id` | Unique identifier, e.g. `rp4_std_conv_32_int8_r03` | Identifies one attempted trial and its evidence directory. |
| 2 | `model` | Registered name, e.g. `std_conv_32`, `resnet8` | Identifies the model invoked. |
| 3 | `precision` | `fp32` or `int8` | Identifies the deployed numeric format. |
| 4 | `repeat_index` | Positive integer, e.g. `3` | Identifies which complete experimental repetition contains the trial. |
| 5 | `execution_order` | Positive integer, e.g. `17` | Gives the trial's position in the randomized order for that repetition. |
| 6 | `trial_start_utc` | UTC timestamp, e.g. `2026-08-07T14:32:10.481Z` | Records chronology; it is not used for integration. |
| 7 | `successful_inferences` | Non-negative integer, e.g. `1842` | Counts completed active-window invocations. |
| 8 | `failed_inferences` | Non-negative integer, e.g. `0` | Counts invocation failures. |
| 9 | `pre_idle_duration_s` | Seconds, e.g. `10.001842` | Records actual pre-inference idle duration. |
| 10 | `inference_window_duration_s` | Seconds, e.g. `20.004716` | Records actual repeated-inference duration. |
| 11 | `post_idle_duration_s` | Seconds, e.g. `10.002103` | Records actual post-inference idle duration. |
| 12 | `inference_window_energy_uJ` | Microjoules, e.g. `84291324.6` | Stores board energy integrated during inference before idle subtraction. |
| 13 | `pre_idle_power_mW` | Milliwatts, e.g. `3517.89` | Stores time-weighted mean power immediately before inference. |
| 14 | `post_idle_power_mW` | Milliwatts, e.g. `3542.31` | Stores time-weighted mean power immediately after inference. |
| 15 | `idle_power_drift_pct` | Signed percentage, e.g. `0.694` | Quantifies post-versus-pre idle-power drift. |
| 16 | `net_energy_per_inference_uJ` | Microjoules, e.g. `218.73` | Stores the paper's primary outcome after matched-idle subtraction. |
| 17 | `median_invoke_latency_ms` | Milliseconds, e.g. `4.812` | Stores typical successful `invoke()` latency. |
| 18 | `p95_invoke_latency_ms` | Milliseconds, e.g. `5.346` | Stores tail successful `invoke()` latency. |
| 19 | `minimum_bus_voltage_V` | Volts, e.g. `4.917` | Records the lowest Pi-side INA226 bus-voltage observation. |
| 20 | `temperature_start_C` | Degrees Celsius, e.g. `47.2` | Records Pi SoC temperature before the measured windows. |
| 21 | `temperature_end_C` | Degrees Celsius, e.g. `50.1` | Records Pi SoC temperature after the measured windows. |
| 22 | `cpu_frequency_khz_start` | Kilohertz, e.g. `1800000` | Confirms starting CPU frequency. |
| 23 | `cpu_frequency_khz_end` | Kilohertz, e.g. `1800000` | Confirms ending CPU frequency. |
| 24 | `throttled_flags_start_hex` | Firmware bitmask, e.g. `0x0` | Records Raspberry Pi fault flags before measurement. |
| 25 | `throttled_flags_end_hex` | Firmware bitmask, e.g. `0x0` or `0x50000` | Records fault flags after measurement. |
| 26 | `maximum_power_poll_gap_ms` | Milliseconds, e.g. `6.842` | Stores the longest gap between power samples relevant to the measured pre-idle through post-idle interval, including its integration brackets; logger-only lead/trail gaps are excluded. |
| 27 | `power_poll_gaps_over_monitor_interval` | Non-negative integer, e.g. `0` | Counts relevant measured-interval power-timestamp gaps longer than the selected INA226 update interval. |
| 28 | `logger_read_errors` | Non-negative integer, e.g. `0` | Counts primary, auxiliary and platform read failures whose logger rows fall inside the measured interval. Whole-logger totals remain in `trial_summary.json`. |
| 29 | `valid_trial` | `true` or `false` | States whether the attempt passed every predeclared rule. |
| 30 | `exclusion_reason` | Blank if valid; otherwise, e.g. `throttled_flags_end_hex=0x50000` | Explains why an attempted trial was rejected. |
| 31 | `trial_evidence_directory` | Relative path, e.g. `measurements/trials/rp4_std_conv_32_int8_r03/` | Locates raw power, latency, phase-event and JSON evidence. |
| 32 | `measurement_notes` | Blank or short text, e.g. `External interruption during post-idle` | Records exceptional context not represented elsewhere. |

## Ordering fields

One repetition measures every planned model–precision condition once. The
conditions receive a new randomized order in each repetition. `repeat_index`
identifies the repetition and `execution_order` identifies the position within
it. This distributes each condition across the experiment instead of measuring
all repeats consecutively while the board state drifts.

## Derived outcomes

Let `P_pre` and `P_post` be the adjacent idle means, `T_active` the inference
window duration, `E_active` its integrated energy and `N` the successful
inference count. After converting milliwatts and seconds to microjoules:

```
P_idle = (P_pre + P_post) / 2
E_net = E_active - P_idle * T_active
net_energy_per_inference_uJ = E_net / N
idle_power_drift_pct = 100 * (P_post - P_pre) / P_pre
```

The primary paper outcome is `net_energy_per_inference_uJ`. Static model MACs
remain in the model table and are joined by `model` during analysis.

## Evidence separation

The formal register is a summary, not the raw measurement file. Every trial's
evidence directory must contain:

- the complete timestamped power/platform log;
- the per-invocation latency log;
- exact pre-idle, inference and post-idle phase boundaries; and
- a JSON summary containing fixed configuration read-backs, exact model/input
  hashes, calculation details and validity diagnostics.

The runner should populate objective fields automatically. `exclusion_reason`
is automatic for detectable faults and manual only for external events.
`measurement_notes` is the main optional user-authored field.
