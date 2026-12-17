# ESP32-S3 measurement workflow

## Recorded protocol

This workflow produced the final ESP32-S3 campaign: the same 43 frozen INT8
models and input banks, three randomized repetitions each, measured with the
firmware pinned to ESP-NN 1.4.1. All 129 accepted trials passed the frozen
validity checks.

The ESP32-S3 runs inference. The Raspberry Pi reads the INA226 and timestamps
the ESP32 GPIO4 active gate on Pi GPIO17. The MacBook Pro owns the ESP32 UART,
records invocation latency and merges the Pi and Mac evidence.

## Physical connections

- ESP32 GPIO4 to Raspberry Pi GPIO17, physical pin 11.
- ESP32 ground and Raspberry Pi ground connected.
- INA226 VCC to Pi 3.3 V physical pin 1, GND to pin 6, SDA to pin 3 and SCL to
  pin 5.
- The ESP32 USB 5 V conductor passes through the INA226 shunt; USB ground stays
  continuous.
- The fan is powered separately and remains outside the measured boundary.
- The ESP32 UART cable is connected to the MacBook Pro and no serial monitor is
  open.

## Files in the Pi bundle

- `run_esp32_measurement_session.py`: validates and runs/resumes the schedule.
- `capture_esp32_power_gpio.py`: records one trial's INA226 and GPIO evidence.
- `measure_esp32_power.py`: reads the INA226 sysfs channels.
- `esp32_power_analysis.py`: integrates the three measurement windows.
- `esp32_session_common.py`: shared identity and evidence validation.
- `measurement_controls.toml`: frozen controls, including ESP-NN 1.4.1.
- `flash_bundle_manifest.json`: identities of all flashed models and banks.
- `formal_espnn141_esp32s3_int8_three_repeats.csv`: the 129-trial schedule.

The final accepted register uses
`formal_espnn141_amended_a01.csv`. It differs only at the failed acquisition's
row, where a new `_a02` trial identifier preserves the original attempt instead
of overwriting it.

## Pi configuration after a reboot

The INA226 update interval normally returns to 35 ms after reboot. On the Pi:

```bash
ina_hwmon_path=$(find /sys/bus/i2c/devices/1-0040/hwmon -mindepth 1 -maxdepth 1 -type d -name 'hwmon*' | head -n 1)
printf '%s\n' "$ina_hwmon_path"
printf '9\n' | sudo tee "$ina_hwmon_path/update_interval"
cat "$ina_hwmon_path/name"
cat "$ina_hwmon_path/shunt_resistor"
cat "$ina_hwmon_path/update_interval"
command -v gpiomon
gpiomon --version
```

The required monitor values are `ina226`, `2000` and `9`.

## Host addresses after a reboot or reconnection

On the MacBook Pro:

```bash
ipconfig getifaddr en0
find /dev -maxdepth 1 -name 'cu.usb*' -print
```

On the Pi:

```bash
hostname -I
```

Use the observed addresses and serial port in the commands below. Do not assume
that a previous address or device path is still correct.

The MacBook Pro service automatically prevents idle system sleep while it is
running. System sleep suspends the USB-UART stream and invalidates an active
trial. Closing the MacBook lid still interrupts the session and must be avoided.

## Start the MacBook Pro measurement service

From the canonical repository on the MacBook Pro, substitute the current Pi IP
and serial port:

```bash
cd /path/to/mac-on-edge-study
python3 platforms/esp32-s3/host/serve_esp32_serial_trials.py \
  --serial-port /dev/cu.usbmodemDEVICE \
  --schedule platforms/esp32-s3/schedules/formal_espnn141_esp32s3_int8_three_repeats.csv \
  --bind 0.0.0.0 \
  --port 8010 \
  --allowed-client PI_IPV4_ADDRESS
```

Leave that terminal open. The service must report `status=ready`, `trials=129`
and `macos_idle_sleep_prevention=active`.

## Validate the Pi bundle

From the extracted `esp32-split-host` directory on the Pi:

```bash
~/edge-energy/.venv/bin/python run_esp32_measurement_session.py check \
  --schedule formal_espnn141_esp32s3_int8_three_repeats.csv
```

Required result: `trials=129` and `status=valid`.

Then verify the Mac service, substituting its current IPv4 address:

```bash
curl -fsS http://MAC_IPV4_ADDRESS:8010/health
```

The response must identify the same schedule and report `ready`.

## Run the first batch

```bash
~/edge-energy/.venv/bin/python run_esp32_measurement_session.py run \
  --schedule formal_espnn141_esp32s3_int8_three_repeats.csv \
  --session-id formal_espnn141_s01 \
  --server-url http://MAC_IPV4_ADDRESS:8010 \
  --max-trials 10
```

`status=planned_stop` after ten new trials is expected and is not a failure.

## Run subsequent batches

Use the next unused session ID and add `--resume`:

```bash
~/edge-energy/.venv/bin/python run_esp32_measurement_session.py run \
  --schedule formal_espnn141_esp32s3_int8_three_repeats.csv \
  --session-id formal_espnn141_s02 \
  --server-url http://MAC_IPV4_ADDRESS:8010 \
  --max-trials 10 \
  --resume
```

Continue with `s03`, `s04` and so on. The final planned batch reports
`status=complete`. Never reuse a session ID.

After a restart, restore the INA226 9 ms interval, restart the Mac service with
the same schedule, choose the next unused session ID and use `--resume`. The
controller verifies existing evidence and skips only complete matching trials.

## Failure policy

- Stop when `status=failed` is printed.
- Do not delete a failed or incomplete trial directory.
- Do not reuse a trial ID after a genuine partial measurement.
- Do not alter or reshuffle the schedule after seeing results.
- A replacement trial requires an explicit schedule amendment and a new ID.
- Unexpected energy values are retained; they are not an exclusion reason.

## Evidence locations

During acquisition, the Pi bundle stored power/GPIO evidence beneath
`results/split_trials/pi/measurements/` and session audits beneath
`results/split_trials/pi/sessions/`. The MacBook Pro stored UART, uploaded Pi
and merged evidence beneath
`platforms/esp32-s3/results/split_trials/{mac,pi,merged}/measurements/`.

The complete final workspace is published as a [downloadable evidence archive](../../../reproducibility/evidence-archive.md). Extract it beside the repository to create
`../mac-on-edge-evidence/esp32-s3/esp-nn-1.4.1/raw/split_trials/`. The public
repository also retains the 12 ESP32-S3 trials behind the primary comparisons.

The primary outcome in each merged `trial_summary.json` is
`results.net_energy_per_inference_uJ`.
