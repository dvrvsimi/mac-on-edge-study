#!/usr/bin/env python3
"""Apply or verify the Raspberry Pi controls required for energy trials."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path


def read_text(path):
    return path.read_text().strip()


def write_text(path, value):
    path.write_text(f"{value}\n")


def load_config(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def locate_hwmon(config):
    monitor = config["monitor"]
    device = Path("/sys/bus/i2c/devices") / (
        f"{monitor['i2c_bus']}-{monitor['i2c_address']:04x}"
    )
    if not device.is_dir():
        raise RuntimeError(f"Configured I2C device is absent: {device}")
    driver = device / "driver"
    if not driver.exists() or driver.resolve().name != monitor["driver"]:
        observed = driver.resolve().name if driver.exists() else "unbound"
        raise RuntimeError(
            f"Expected driver {monitor['driver']!r}; observed {observed!r}"
        )
    matches = [p for p in (device / "hwmon").glob("hwmon*") if p.is_dir()]
    matches = [p for p in matches if read_text(p / "name") == monitor["model"].lower()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {monitor['model']} hwmon node")
    return matches[0]


def throttling_status():
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not read Raspberry Pi throttling state: {exc}") from exc
    if not result.startswith("throttled="):
        raise RuntimeError(f"Unexpected vcgencmd output: {result!r}")
    return result.split("=", 1)[1]


def wifi_radio_state():
    try:
        state = subprocess.run(
            ["nmcli", "radio", "wifi"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip().lower()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not read NetworkManager Wi-Fi radio state: {exc}") from exc
    if state not in {"enabled", "disabled"}:
        raise RuntimeError(f"Unexpected nmcli Wi-Fi radio state: {state!r}")
    return state


def inspect_state(config):
    hwmon = locate_hwmon(config)
    wifi_interface = config["host"]["wifi_interface"]
    wifi_path = Path("/sys/class/net") / wifi_interface
    if not wifi_path.is_dir():
        raise RuntimeError(f"Configured Wi-Fi interface is absent: {wifi_interface}")
    policies = sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*"))
    if not policies:
        raise RuntimeError("No CPU frequency policies were found")
    cpu_states = []
    for policy in policies:
        cpu_states.append(
            {
                "policy": policy.name,
                "affected_cpus": read_text(policy / "affected_cpus"),
                "governor": read_text(policy / "scaling_governor"),
                "minimum_khz": int(read_text(policy / "scaling_min_freq")),
                "maximum_khz": int(read_text(policy / "scaling_max_freq")),
                "current_khz": int(read_text(policy / "scaling_cur_freq")),
                "hardware_minimum_khz": int(read_text(policy / "cpuinfo_min_freq")),
                "hardware_maximum_khz": int(read_text(policy / "cpuinfo_max_freq")),
            }
        )
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            key, value, _unit = line.split()
            memory[key.rstrip(":")] = int(value)
    return {
        "hwmon_path": str(hwmon),
        "monitor_name": read_text(hwmon / "name"),
        "update_interval_ms": int(read_text(hwmon / "update_interval")),
        "shunt_resistor_uohm": int(read_text(hwmon / "shunt_resistor")),
        "bus_voltage_V": float(read_text(hwmon / "in1_input")) / 1000.0,
        "current_A": float(read_text(hwmon / "curr1_input")) / 1000.0,
        "power_W": float(read_text(hwmon / "power1_input")) / 1_000_000.0,
        "temperature_C": float(
            read_text(Path("/sys/class/thermal/thermal_zone0/temp"))
        )
        / 1000.0,
        "throttled_hex": throttling_status(),
        "wifi_interface": wifi_interface,
        "wifi_radio_state": wifi_radio_state(),
        "wifi_interface_operstate": read_text(wifi_path / "operstate"),
        "load_average_1m_5m_15m": list(os.getloadavg()),
        "memory_kib": memory,
        "cpu_policies": cpu_states,
    }


def state_mismatches(config, state):
    host = config["host"]
    runtime = config["runtime"]
    monitor = config["monitor"]
    validity = config["validity"]
    mismatches = []
    if state["wifi_radio_state"] != host["required_wifi_radio_state"]:
        mismatches.append(
            f"Wi-Fi radio is {state['wifi_radio_state']}, "
            f"expected {host['required_wifi_radio_state']}"
        )
    if state["wifi_interface_operstate"] != host["required_wifi_interface_operstate"]:
        mismatches.append(
            f"{state['wifi_interface']} operstate is "
            f"{state['wifi_interface_operstate']}, expected "
            f"{host['required_wifi_interface_operstate']}"
        )
    if state["update_interval_ms"] != monitor["update_interval_actual_ms"]:
        mismatches.append(
            f"INA226 update interval is {state['update_interval_ms']} ms, "
            f"expected {monitor['update_interval_actual_ms']} ms"
        )
    if state["shunt_resistor_uohm"] != monitor["shunt_resistor_uohm"]:
        mismatches.append(
            f"shunt value is {state['shunt_resistor_uohm']} uOhm, "
            f"expected {monitor['shunt_resistor_uohm']} uOhm"
        )
    expected_frequency = runtime["cpu_frequency_khz"]
    for policy in state["cpu_policies"]:
        if policy["governor"] != runtime["cpu_governor"]:
            mismatches.append(
                f"{policy['policy']} governor is {policy['governor']}, "
                f"expected {runtime['cpu_governor']}"
            )
        if policy["minimum_khz"] != expected_frequency:
            mismatches.append(
                f"{policy['policy']} minimum is {policy['minimum_khz']} kHz, "
                f"expected {expected_frequency} kHz"
            )
        if policy["maximum_khz"] != expected_frequency:
            mismatches.append(
                f"{policy['policy']} maximum is {policy['maximum_khz']} kHz, "
                f"expected {expected_frequency} kHz"
            )
        if policy["current_khz"] != expected_frequency:
            mismatches.append(
                f"{policy['policy']} current frequency is {policy['current_khz']} kHz, "
                f"expected {expected_frequency} kHz"
            )
    if state["throttled_hex"] != validity["require_throttled_start_hex"]:
        mismatches.append(
            f"throttling state is {state['throttled_hex']}, "
            f"expected {validity['require_throttled_start_hex']}"
        )
    return mismatches


def apply_controls(config):
    if os.geteuid() != 0:
        raise RuntimeError("Applying controls requires sudo; use --check-only to read")
    runtime = config["runtime"]
    monitor = config["monitor"]
    hwmon = locate_hwmon(config)
    desired = runtime["cpu_frequency_khz"]
    policies = sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*"))
    for policy in policies:
        hardware_min = int(read_text(policy / "cpuinfo_min_freq"))
        hardware_max = int(read_text(policy / "cpuinfo_max_freq"))
        if not hardware_min <= desired <= hardware_max:
            raise RuntimeError(
                f"Requested {desired} kHz is outside {policy.name}'s hardware range "
                f"{hardware_min}-{hardware_max} kHz"
            )
        available_governors = read_text(policy / "scaling_available_governors").split()
        if runtime["cpu_governor"] not in available_governors:
            raise RuntimeError(
                f"Governor {runtime['cpu_governor']!r} is unavailable for {policy.name}: "
                f"{available_governors}"
            )
    # All prerequisites are checked before the first sysfs write.
    write_text(hwmon / "update_interval", monitor["update_interval_requested_ms"])
    for policy in policies:
        write_text(policy / "scaling_governor", runtime["cpu_governor"])
        write_text(policy / "scaling_max_freq", desired)
        write_text(policy / "scaling_min_freq", desired)


def main():
    parser = argparse.ArgumentParser(
        description="Apply and verify the fixed Raspberry Pi measurement controls."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("measurement_controls.toml")
    )
    parser.add_argument(
        "--check-only", action="store_true", help="read and verify without writing"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.check_only:
        apply_controls(config)
    state = inspect_state(config)
    mismatches = state_mismatches(config, state)
    print(json.dumps({"state": state, "mismatches": mismatches}, indent=2))
    if mismatches:
        raise SystemExit(2)
    print("Measurement host controls verified.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
