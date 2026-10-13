# Raspberry Pi measurement-session runner

## Purpose

`scripts/run_measurement_session.py` is the single terminal entry point for a
controlled group of inference-energy trials. It does not replace the existing
one-trial runner or raw logger. It prepares and verifies their environment,
waits for the declared thermal starting condition, and calls them in a frozen
schedule.

Run it from the Raspberry Pi's ordinary terminal after closing Codex, VS Code,
browsers, Jupyter and notebooks. Those applications consume board power and
therefore contaminate an INA226 measurement even when they use CPUs other than
the inference CPU.

## What it controls

At session start it:

1. validates the complete schedule and every scheduled artifact hash;
2. refuses to run if a second session exists;
3. refuses to run while a blocked foreground application is active;
4. calls `prepare_measurement_host.py` through `sudo`;
5. verifies the 9 ms INA226 interval, 2000 micro-ohm shunt, performance
   governor, fixed 1.8 GHz frequency and clean throttling flags; and
6. creates an auditable session directory.

The controller pins itself to CPU 0. The one-trial runner remains pinned to CPU
3 and the raw logger to CPU 2, as declared in `measurement_controls.toml`.

Before every trial it:

1. samples SoC temperature, throttling flags and one-minute load average;
2. waits until temperature remains at or below `--cooldown-max-c` for the full
   `--cooldown-stable-s` interval;
3. checks that the host controls have not changed;
4. checks blocked applications again; and
5. invokes `scripts/run_inference_trial.py` for exactly one scheduled
   model-precision condition.

The one-trial runner then measures temperature throughout pre-idle, active and
post-idle through the existing logger. The controller does not duplicate or
alter those samples.

## Repetitions and random order

A formal condition is one model at one precision. There are 43 models and two
precisions, so one repetition contains 86 trials. Three repetitions contain
258 trials.

The schedule generator derives a separate repeat seed from the supplied master
seed and shuffles all 86 conditions independently within every repetition. It
records the master-derived seed, repeat index, within-repeat order, global
execution order, model, precision, artifact and trial ID. For multi-model
schedules it uses reproducible constrained randomization so the same model is
not placed in adjacent positions, including across repetition boundaries.

The schedule is generated once and then frozen. Resuming a session never
reshuffles it.

## Failure and power-outage behaviour

There are no automatic retries.

- A matching complete valid scheduled trial can be skipped with `--resume`.
- A complete but invalid formal attempt is retained without replacement and
  the session continues; `--resume` verifies and skips it later.
- Failed or incomplete evidence still blocks resumption and requires review.
- An existing incomplete directory is never overwritten or reused.
- A replacement attempt requires a new trial ID and an explicitly amended
  schedule.
- The session summary is updated after each successful trial.

Both the controller and one-trial runner use non-blocking file locks. A second
session or overlapping inference trial fails before measurement begins.

`--max-trials` can deliberately split a long schedule across clean boots. The
next invocation uses a new session ID and `--resume`; completed valid trial IDs
retain their original positions.

## Completed pilots and frozen formal controls

The three-trial quiet-host repeatability pilot and the 12-trial primary INT8
architecture-pair pilot both completed successfully. All 15 controlled trials
were complete and valid. The formal protocol now freezes:

- 25 unmeasured warm-up invocations and 5 seconds settling;
- 10 seconds each for pre-idle, active inference and post-idle;
- the same external fan directly beside the board for every run;
- cooldown at or below 48 C for 60 continuous seconds;
- no lower starting-temperature bound and a 55 C upper bound;
- a 63 C maximum during/end temperature;
- 5 percent maximum absolute adjacent-idle drift;
- an 18 ms maximum power-sample gap, equal to two 9 ms INA226 updates; and
- a 4.90 V minimum bus voltage.

Additional absolute-calibration and shunt-sensitivity work is deferred and is
not a formal-run gate. The nominal 0.002-ohm shunt is used without a fitted
correction, and the lack of traceable absolute calibration remains disclosed.

## Frozen formal schedule

The declared master seed is `20260825`. The generated schedule is:

```text
schedules/formal_rpi4_three_repeats.csv
```

Its SHA-256 is:

```text
d3f9de0d011d9ec33c7f82e4dba0f6643cde0bee1d054ac5cd9990131fc3608b
```

It contains 258 rows: all 43 models at FP32 and INT8 in each of three
independently shuffled repetitions. Independent validation confirmed 86 unique
conditions per repetition, 43 of each precision, three occurrences of every
model/precision condition, contiguous unique IDs/orders, no adjacent trials of
the same model, valid artifact/input-bank hashes and an exact 32-field formal
register. All 86 conditions also passed the formal file-only dry-run.

## First bounded formal block

After closing Codex, VS Code, browsers and notebooks, run this in the ordinary
local Pi terminal. The first command disables Wi-Fi only for the measurement
block; the second confirms the required state:

```bash
nmcli radio wifi off
nmcli radio wifi

cd ~/edge-energy
source .venv/bin/activate
python scripts/run_measurement_session.py run \
  --schedule schedules/formal_rpi4_three_repeats.csv \
  --session-id formal_rpi4_s01 \
  --cooldown-max-c 48 \
  --cooldown-stable-s 60 \
  --temperature-poll-s 5 \
  --max-cooldown-wait-s 1800 \
  --register tables/measurement_trials_formal.csv \
  --max-trials 10
```

`nmcli radio wifi` must print `disabled`. The controller checks this before it
creates the session directory, host preparation checks again, and each trial
records/verifies the Wi-Fi radio and wlan0 state at the beginning and end. When
the session exits, restore networking for Codex review with:

```bash
nmcli radio wifi on
```

The rejected preliminary block and its duplicate archive were deleted. The
active formal directory is empty and the formal register contains only its
header.

The command may request the Pi password once for host-control preparation.
Formal trial controls are read from the frozen TOML. Ten newly completed trials take
at least about 16 minutes plus warm-up, checks and any additional cooling.

After a planned stop and a later clean boot, use the same command with a new
session ID such as `formal_rpi4_s02` and add `--resume`. Never change the frozen
schedule, configuration, artifacts, input banks, runner or logger between
blocks. Resume verifies all those identities and the four raw evidence hashes
before skipping a prior terminal trial.
