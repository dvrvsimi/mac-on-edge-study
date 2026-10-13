#include <Arduino.h>
#include <math.h>

// INA226 zero-current characterization at the final 3.3 V logic supply.
//
// Target: classic 5 V ATmega328P Arduino Nano.
//
// Final test wiring (only after this sketch has been uploaded):
//   INA226 VCC -> Nano 3V3
//   INA226 GND -> Nano GND
//   INA226 SDA -> Nano A4
//   INA226 SCL -> Nano A5
//
// The Raspberry Pi USB-C load must remain unplugged. The charger keeps the
// monitored bus near 5 V, but no Pi load current passes through the shunt.
//
// IMPORTANT ELECTRICAL DESIGN:
// This sketch deliberately does not use Arduino Wire. A classic Nano is a
// 5 V controller, and Wire may enable pull-ups toward 5 V. Instead, the code
// implements slow open-drain I2C:
//   - LOW is produced only by switching a line to OUTPUT LOW.
//   - HIGH is produced only by releasing the line to INPUT.
//   - Neither SDA nor SCL is ever configured as OUTPUT HIGH.
// The INA226 module must provide pull-ups to its 3.3 V VCC. If it does not,
// the idle-line preflight or device acknowledgement fails and the test stops.

constexpr uint8_t SDA_PIN = A4;
constexpr uint8_t SCL_PIN = A5;
constexpr uint8_t INA226_ADDRESS = 0x40;

constexpr uint8_t REG_CONFIG = 0x00;
constexpr uint8_t REG_SHUNT_VOLTAGE = 0x01;
constexpr uint8_t REG_BUS_VOLTAGE = 0x02;
constexpr uint8_t REG_MANUFACTURER_ID = 0xFE;
constexpr uint8_t REG_DIE_ID = 0xFF;

// Four-sample averaging, 1.1 ms bus conversion, 1.1 ms shunt conversion,
// continuous shunt-and-bus mode. Typical complete update interval:
// 4 * (1.1 ms + 1.1 ms) = 8.8 ms, matching the selected Pi setting of 9 ms.
constexpr uint16_t CONFIG_9_MS = 0x4327;

constexpr float SHUNT_LSB_UV = 2.5f;
constexpr float BUS_LSB_V = 0.00125f;
constexpr float NOMINAL_SHUNT_MOHM = 2.0f;

// The Nano ADC uses its approximately 5 V supply as the default reference.
// A correctly pulled-up 3.3 V line is expected near code 675. These broad
// limits reject a missing pull-up and a line still pulled near 5 V. They do
// not replace the required multimeter check before connecting the charger.
constexpr int IDLE_HIGH_ADC_MIN = 450;
constexpr int IDLE_HIGH_ADC_MAX = 820;
constexpr int DIGITAL_HIGH_ADC_THRESHOLD = 400;

// Slow timing gives the module pull-ups ample rise time. The INA226 does not
// need high I2C throughput for this characterization.
constexpr unsigned int I2C_HALF_PERIOD_US = 40;

// Software I2C is intentionally slower than Wire. Sampling every 15 ms avoids
// serial/I2C backlog while retaining thousands of observations over one minute.
constexpr unsigned long SAMPLE_INTERVAL_MS = 15;
constexpr uint32_t SAMPLE_COUNT = 4000;
constexpr uint8_t MAX_CONSECUTIVE_READ_ERRORS = 10;

void releaseLine(uint8_t pin) {
  // Clear the AVR PORT bit before selecting INPUT so the internal 5 V pull-up
  // remains disabled.
  digitalWrite(pin, LOW);
  pinMode(pin, INPUT);
}

void driveLineLow(uint8_t pin) {
  // The output latch is set LOW before enabling output drive. There is no
  // transient or steady OUTPUT HIGH state.
  digitalWrite(pin, LOW);
  pinMode(pin, OUTPUT);
}

int readLineAdc(uint8_t pin) {
  return analogRead(pin);
}

bool readSdaHigh() {
  return readLineAdc(SDA_PIN) >= DIGITAL_HIGH_ADC_THRESHOLD;
}

void releaseBus() {
  releaseLine(SDA_PIN);
  releaseLine(SCL_PIN);
}

void i2cDelay() {
  delayMicroseconds(I2C_HALF_PERIOD_US);
}

bool i2cStart() {
  // START: SDA transitions high-to-low while SCL is released high.
  releaseBus();
  i2cDelay();

  if (readLineAdc(SDA_PIN) < IDLE_HIGH_ADC_MIN ||
      readLineAdc(SCL_PIN) < IDLE_HIGH_ADC_MIN) {
    releaseBus();
    return false;
  }

  driveLineLow(SDA_PIN);
  i2cDelay();
  driveLineLow(SCL_PIN);
  i2cDelay();
  return true;
}

bool i2cRepeatedStart() {
  // From SCL low: release SDA first, then release SCL, then generate START.
  releaseLine(SDA_PIN);
  i2cDelay();
  releaseLine(SCL_PIN);
  i2cDelay();

  if (readLineAdc(SDA_PIN) < IDLE_HIGH_ADC_MIN ||
      readLineAdc(SCL_PIN) < IDLE_HIGH_ADC_MIN) {
    releaseBus();
    return false;
  }

  driveLineLow(SDA_PIN);
  i2cDelay();
  driveLineLow(SCL_PIN);
  i2cDelay();
  return true;
}

void i2cStop() {
  // STOP: SDA transitions low-to-high while SCL is released high.
  driveLineLow(SDA_PIN);
  i2cDelay();
  releaseLine(SCL_PIN);
  i2cDelay();
  releaseLine(SDA_PIN);
  i2cDelay();
}

void i2cWriteBit(bool high) {
  driveLineLow(SCL_PIN);
  if (high) {
    releaseLine(SDA_PIN);
  } else {
    driveLineLow(SDA_PIN);
  }
  i2cDelay();
  releaseLine(SCL_PIN);
  i2cDelay();
  driveLineLow(SCL_PIN);
  i2cDelay();
}

bool i2cReadBit() {
  driveLineLow(SCL_PIN);
  releaseLine(SDA_PIN);
  i2cDelay();
  releaseLine(SCL_PIN);
  i2cDelay();
  const bool high = readSdaHigh();
  driveLineLow(SCL_PIN);
  i2cDelay();
  return high;
}

bool i2cWriteByte(uint8_t value) {
  for (int8_t bit = 7; bit >= 0; --bit) {
    i2cWriteBit((value & (1U << bit)) != 0);
  }

  // The receiver acknowledges by holding SDA low during the ninth clock.
  return !i2cReadBit();
}

uint8_t i2cReadByte(bool sendAcknowledgement) {
  uint8_t value = 0;
  for (uint8_t bit = 0; bit < 8; ++bit) {
    value = static_cast<uint8_t>((value << 1) | (i2cReadBit() ? 1 : 0));
  }

  // ACK is LOW; NACK is a released HIGH. NACK terminates the final byte.
  i2cWriteBit(!sendAcknowledgement);
  releaseLine(SDA_PIN);
  return value;
}

bool writeRegister16(uint8_t reg, uint16_t value) {
  if (!i2cStart()) {
    return false;
  }

  bool ok = i2cWriteByte(static_cast<uint8_t>(INA226_ADDRESS << 1));
  ok = ok && i2cWriteByte(reg);
  ok = ok && i2cWriteByte(static_cast<uint8_t>(value >> 8));
  ok = ok && i2cWriteByte(static_cast<uint8_t>(value & 0xFF));
  i2cStop();
  return ok;
}

bool readRegister16(uint8_t reg, uint16_t &value) {
  if (!i2cStart()) {
    return false;
  }

  if (!i2cWriteByte(static_cast<uint8_t>(INA226_ADDRESS << 1)) ||
      !i2cWriteByte(reg) || !i2cRepeatedStart() ||
      !i2cWriteByte(static_cast<uint8_t>((INA226_ADDRESS << 1) | 1U))) {
    i2cStop();
    return false;
  }

  const uint8_t mostSignificantByte = i2cReadByte(true);
  const uint8_t leastSignificantByte = i2cReadByte(false);
  i2cStop();

  value = (static_cast<uint16_t>(mostSignificantByte) << 8) |
          static_cast<uint16_t>(leastSignificantByte);
  return true;
}

void stopWithError(const __FlashStringHelper *message) {
  releaseBus();
  Serial.print(F("ERROR,"));
  Serial.println(message);
  Serial.println(F("# Lines released; power off before changing any wire."));
  while (true) {
    delay(1000);
  }
}

void printHex16(uint16_t value) {
  Serial.print(F("0x"));
  if (value < 0x1000) Serial.print('0');
  if (value < 0x0100) Serial.print('0');
  if (value < 0x0010) Serial.print('0');
  Serial.print(value, HEX);
}

void setup() {
  // First executable action: release both lines with internal pull-ups off.
  releaseBus();

  Serial.begin(115200);
  delay(1000);

  Serial.println(F("# INA226 zero-current characterization"));
  Serial.println(F("# controller=classic_5V_ATmega328P_Nano"));
  Serial.println(F("# INA226_logic_supply_target_V=3.3_from_Nano_3V3"));
  Serial.println(F("# I2C=software_open_drain_no_5V_pullups"));
  Serial.println(F("# Raspberry_Pi_USB-C_load=unplugged"));
  Serial.println(F("# monitored_bus_target_V=approximately_5"));

  delay(10);
  const int sdaIdleAdc = readLineAdc(SDA_PIN);
  const int sclIdleAdc = readLineAdc(SCL_PIN);

  Serial.print(F("# preflight_SDA_idle_ADC="));
  Serial.println(sdaIdleAdc);
  Serial.print(F("# preflight_SCL_idle_ADC="));
  Serial.println(sclIdleAdc);
  Serial.print(F("# accepted_idle_ADC_range="));
  Serial.print(IDLE_HIGH_ADC_MIN);
  Serial.print('-');
  Serial.println(IDLE_HIGH_ADC_MAX);

  if (sdaIdleAdc < IDLE_HIGH_ADC_MIN || sclIdleAdc < IDLE_HIGH_ADC_MIN) {
    stopWithError(F("SDA/SCL are not pulled high; stop and inspect 3.3-V pull-ups/wiring"));
  }
  if (sdaIdleAdc > IDLE_HIGH_ADC_MAX || sclIdleAdc > IDLE_HIGH_ADC_MAX) {
    stopWithError(F("SDA/SCL appear above the allowed 3.3-V range; do not continue"));
  }

  uint16_t manufacturerId = 0;
  uint16_t dieId = 0;
  if (!readRegister16(REG_MANUFACTURER_ID, manufacturerId) ||
      !readRegister16(REG_DIE_ID, dieId)) {
    stopWithError(F("INA226 did not respond correctly at address 0x40"));
  }

  Serial.print(F("# manufacturer_id="));
  printHex16(manufacturerId);
  Serial.println();
  Serial.print(F("# die_id="));
  printHex16(dieId);
  Serial.println();

  if (manufacturerId != 0x5449 || (dieId & 0xFFF0) != 0x2260) {
    stopWithError(F("identity registers do not identify a TI INA226"));
  }

  if (!writeRegister16(REG_CONFIG, CONFIG_9_MS)) {
    stopWithError(F("could not write INA226 configuration"));
  }

  uint16_t observedConfig = 0;
  if (!readRegister16(REG_CONFIG, observedConfig)) {
    stopWithError(F("could not read back INA226 configuration"));
  }

  Serial.print(F("# requested_config="));
  printHex16(CONFIG_9_MS);
  Serial.println();
  Serial.print(F("# observed_config="));
  printHex16(observedConfig);
  Serial.println();

  if (observedConfig != CONFIG_9_MS) {
    stopWithError(F("INA226 configuration read-back mismatch"));
  }

  // Allow several complete averaged conversions after configuration changes.
  delay(150);

  uint16_t rawBusStart = 0;
  if (!readRegister16(REG_BUS_VOLTAGE, rawBusStart)) {
    stopWithError(F("could not read initial INA226 bus voltage"));
  }

  const float busVoltageStartV = rawBusStart * BUS_LSB_V;
  Serial.print(F("# initial_bus_voltage_V="));
  Serial.println(busVoltageStartV, 5);

  if (busVoltageStartV < 4.0f || busVoltageStartV > 5.5f) {
    stopWithError(F("monitored bus voltage is outside the expected 4.0-5.5 V range"));
  }

  Serial.println(F("# shunt_voltage_uV=signed_raw_shunt_code*2.5"));
  Serial.println(F("# apparent_current_mA=shunt_voltage_uV/2.0_mOhm"));
  Serial.println(F("sample_index,elapsed_ms,raw_shunt_code,shunt_voltage_uV,apparent_current_mA"));
}

void loop() {
  static bool completed = false;
  if (completed) {
    releaseBus();
    delay(1000);
    return;
  }

  uint32_t validSamples = 0;
  uint32_t readErrors = 0;
  uint8_t consecutiveReadErrors = 0;
  double meanCurrentMa = 0.0;
  double currentM2 = 0.0;
  double firstHalfCurrentSumMa = 0.0;
  double secondHalfCurrentSumMa = 0.0;
  uint32_t firstHalfCount = 0;
  uint32_t secondHalfCount = 0;
  float minimumCurrentMa = 0.0f;
  float maximumCurrentMa = 0.0f;

  const unsigned long startMs = millis();
  unsigned long nextSampleMs = startMs;

  for (uint32_t sampleIndex = 0; sampleIndex < SAMPLE_COUNT; ++sampleIndex) {
    while (static_cast<long>(millis() - nextSampleMs) < 0) {
      // Wait for the scheduled observation without issuing an early read.
    }

    const unsigned long elapsedMs = millis() - startMs;
    uint16_t rawShuntUnsigned = 0;

    if (!readRegister16(REG_SHUNT_VOLTAGE, rawShuntUnsigned)) {
      ++readErrors;
      ++consecutiveReadErrors;
      Serial.print(sampleIndex);
      Serial.print(',');
      Serial.print(elapsedMs);
      Serial.println(F(",READ_ERROR,READ_ERROR,READ_ERROR"));

      if (consecutiveReadErrors >= MAX_CONSECUTIVE_READ_ERRORS) {
        stopWithError(F("ten consecutive INA226 reads failed; measurement aborted"));
      }
    } else {
      consecutiveReadErrors = 0;
      const int16_t rawShunt = static_cast<int16_t>(rawShuntUnsigned);
      const float shuntVoltageUv = rawShunt * SHUNT_LSB_UV;
      const float apparentCurrentMa = shuntVoltageUv / NOMINAL_SHUNT_MOHM;

      ++validSamples;
      const double delta = apparentCurrentMa - meanCurrentMa;
      meanCurrentMa += delta / validSamples;
      const double deltaAfterMean = apparentCurrentMa - meanCurrentMa;
      currentM2 += delta * deltaAfterMean;

      if (sampleIndex < SAMPLE_COUNT / 2) {
        firstHalfCurrentSumMa += apparentCurrentMa;
        ++firstHalfCount;
      } else {
        secondHalfCurrentSumMa += apparentCurrentMa;
        ++secondHalfCount;
      }

      if (validSamples == 1 || apparentCurrentMa < minimumCurrentMa) {
        minimumCurrentMa = apparentCurrentMa;
      }
      if (validSamples == 1 || apparentCurrentMa > maximumCurrentMa) {
        maximumCurrentMa = apparentCurrentMa;
      }

      Serial.print(sampleIndex);
      Serial.print(',');
      Serial.print(elapsedMs);
      Serial.print(',');
      Serial.print(rawShunt);
      Serial.print(',');
      Serial.print(shuntVoltageUv, 3);
      Serial.print(',');
      Serial.println(apparentCurrentMa, 3);
    }

    nextSampleMs += SAMPLE_INTERVAL_MS;
    if (static_cast<long>(millis() - nextSampleMs) >= 0) {
      nextSampleMs = millis() + SAMPLE_INTERVAL_MS;
    }
  }

  uint16_t rawBusEnd = 0;
  if (!readRegister16(REG_BUS_VOLTAGE, rawBusEnd)) {
    stopWithError(F("could not read final INA226 bus voltage"));
  }

  const double sampleVariance =
      validSamples > 1 ? currentM2 / (validSamples - 1) : 0.0;
  const double sampleStandardDeviation = sqrt(sampleVariance);
  const double firstHalfMean =
      firstHalfCount > 0 ? firstHalfCurrentSumMa / firstHalfCount : 0.0;
  const double secondHalfMean =
      secondHalfCount > 0 ? secondHalfCurrentSumMa / secondHalfCount : 0.0;

  Serial.println(F("# complete"));
  Serial.print(F("# valid_samples="));
  Serial.println(validSamples);
  Serial.print(F("# read_errors="));
  Serial.println(readErrors);
  Serial.print(F("# apparent_zero_current_mean_mA="));
  Serial.println(meanCurrentMa, 6);
  Serial.print(F("# apparent_zero_current_sample_variance_mA2="));
  Serial.println(sampleVariance, 6);
  Serial.print(F("# apparent_zero_current_sample_sd_mA="));
  Serial.println(sampleStandardDeviation, 6);
  Serial.print(F("# apparent_zero_current_min_mA="));
  Serial.println(minimumCurrentMa, 3);
  Serial.print(F("# apparent_zero_current_max_mA="));
  Serial.println(maximumCurrentMa, 3);
  Serial.print(F("# first_half_mean_mA="));
  Serial.println(firstHalfMean, 6);
  Serial.print(F("# second_half_mean_mA="));
  Serial.println(secondHalfMean, 6);
  Serial.print(F("# second_minus_first_half_mA="));
  Serial.println(secondHalfMean - firstHalfMean, 6);
  Serial.print(F("# final_bus_voltage_V="));
  Serial.println(rawBusEnd * BUS_LSB_V, 5);

  completed = true;
  releaseBus();
}
