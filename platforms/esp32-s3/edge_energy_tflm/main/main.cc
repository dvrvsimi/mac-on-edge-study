#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "driver/gpio.h"
#include "driver/temperature_sensor.h"
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_rom_uart.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "generated_model_catalog.h"
#include "mbedtls/sha256.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr uint32_t kFirmwareVersion = 10;
constexpr uint8_t kBundleVersion = 1;
constexpr gpio_num_t kPhaseSignalGpio = GPIO_NUM_4;
constexpr char kModelMagic[8] = {'E', 'E', 'M', 'D', 'L', '0', '0', '1'};
constexpr char kInputMagic[8] = {'E', 'E', 'I', 'N', 'P', '0', '0', '1'};
constexpr size_t kBundleIndexAreaBytes = 4096;
constexpr size_t kTensorArenaBytes = 2U * 1024U * 1024U;
constexpr size_t kSha256Bytes = 32;
constexpr size_t kMaximumLatencyRecords = 100000;
constexpr uint32_t kMaximumWarmupCount = 100000;
constexpr uint32_t kMaximumSettleMs = 10U * 60U * 1000U;
constexpr uint32_t kMaximumWindowMs = 10U * 60U * 1000U;

#pragma pack(push, 1)
struct BundleHeader {
  char magic[8];
  uint32_t version;
  uint32_t count;
  uint32_t entry_size;
  uint32_t data_offset;
  uint8_t index_sha256[kSha256Bytes];
};

struct ModelEntry {
  char name[48];
  uint32_t offset;
  uint32_t size;
  uint8_t sha256[kSha256Bytes];
};

struct InputEntry {
  char task[32];
  uint32_t offset;
  uint32_t data_size;
  uint32_t sample_count;
  uint32_t elements_per_sample;
  uint32_t rank;
  uint32_t shape[4];
  float scale;
  int32_t zero_point;
  uint8_t sha256[kSha256Bytes];
  uint8_t source_sequence_sha256[kSha256Bytes];
};
#pragma pack(pop)

static_assert(sizeof(BundleHeader) == 56, "bundle header layout changed");
static_assert(sizeof(ModelEntry) == 88, "model entry layout changed");
static_assert(sizeof(InputEntry) == 140, "input entry layout changed");

struct Failure {
  const char *stage = "none";
  const char *reason = "none";
};

struct OutputComparison {
  int maximum_delta = 0;
  bool exact_match = true;
  int esp32_argmax = 0;
  int host_argmax = 0;
  bool argmax_match = true;
};

class PartitionMapping {
public:
  PartitionMapping() = default;
  PartitionMapping(const PartitionMapping &) = delete;
  PartitionMapping &operator=(const PartitionMapping &) = delete;
  ~PartitionMapping() {
    if (mapped_) {
      esp_partition_munmap(handle_);
    }
  }
  bool map(const esp_partition_t *partition, size_t offset, size_t size) {
    if (mapped_) {
      return false;
    }
    const esp_err_t result = esp_partition_mmap(
        partition, offset, size, ESP_PARTITION_MMAP_DATA, &data_, &handle_);
    mapped_ = result == ESP_OK;
    return mapped_;
  }
  const uint8_t *bytes() const { return static_cast<const uint8_t *>(data_); }

private:
  const void *data_ = nullptr;
  esp_partition_mmap_handle_t handle_ = 0;
  bool mapped_ = false;
};

class PsramBuffer {
public:
  explicit PsramBuffer(size_t size)
      : data_(static_cast<uint8_t *>(heap_caps_aligned_alloc(
            16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT))) {}
  PsramBuffer(const PsramBuffer &) = delete;
  PsramBuffer &operator=(const PsramBuffer &) = delete;
  ~PsramBuffer() { heap_caps_free(data_); }
  uint8_t *data() const { return data_; }

private:
  uint8_t *data_;
};

const esp_partition_t *modelPartition() {
  return esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                  ESP_PARTITION_SUBTYPE_ANY, "models");
}

const esp_partition_t *inputPartition() {
  return esp_partition_find_first(ESP_PARTITION_TYPE_DATA,
                                  ESP_PARTITION_SUBTYPE_ANY, "inputs");
}

void setFailure(Failure *failure, const char *stage, const char *reason) {
  failure->stage = stage;
  failure->reason = reason;
}

bool initializePhaseSignal() {
  gpio_config_t config = {};
  config.pin_bit_mask = 1ULL << static_cast<uint32_t>(kPhaseSignalGpio);
  config.mode = GPIO_MODE_OUTPUT;
  config.pull_up_en = GPIO_PULLUP_DISABLE;
  config.pull_down_en = GPIO_PULLDOWN_DISABLE;
  config.intr_type = GPIO_INTR_DISABLE;
  return gpio_config(&config) == ESP_OK &&
         gpio_set_level(kPhaseSignalGpio, 0) == ESP_OK;
}

bool setPhaseSignalLevel(int level, Failure *failure) {
  if (gpio_set_level(kPhaseSignalGpio, level) == ESP_OK) {
    return true;
  }
  setFailure(failure, "phase_signal", "gpio_level_change_failed");
  return false;
}

bool sha256Memory(const uint8_t *data, size_t size,
                  uint8_t digest[kSha256Bytes]) {
  mbedtls_sha256_context context;
  mbedtls_sha256_init(&context);
  bool ok = mbedtls_sha256_starts(&context, 0) == 0;
  if (ok) {
    ok = mbedtls_sha256_update(&context, data, size) == 0;
  }
  if (ok) {
    ok = mbedtls_sha256_finish(&context, digest) == 0;
  }
  mbedtls_sha256_free(&context);
  return ok;
}

void digestToHex(const uint8_t digest[kSha256Bytes], char hex[65]) {
  constexpr char kHexDigits[] = "0123456789abcdef";
  for (size_t index = 0; index < kSha256Bytes; ++index) {
    hex[2 * index] = kHexDigits[digest[index] >> 4];
    hex[2 * index + 1] = kHexDigits[digest[index] & 0x0f];
  }
  hex[64] = '\0';
}

bool validateBundleIndex(const esp_partition_t *partition,
                         const char expected_magic[8], size_t entry_size,
                         BundleHeader *header, PartitionMapping *mapping) {
  if (partition == nullptr || partition->size < kBundleIndexAreaBytes ||
      !mapping->map(partition, 0, kBundleIndexAreaBytes)) {
    return false;
  }
  std::memcpy(header, mapping->bytes(), sizeof(*header));
  if (std::memcmp(header->magic, expected_magic, sizeof(header->magic)) != 0 ||
      header->version != kBundleVersion || header->entry_size != entry_size ||
      header->data_offset != kBundleIndexAreaBytes || header->count == 0) {
    return false;
  }
  const size_t index_bytes = static_cast<size_t>(header->count) * entry_size;
  if (sizeof(BundleHeader) + index_bytes > kBundleIndexAreaBytes) {
    return false;
  }
  uint8_t observed[kSha256Bytes];
  return sha256Memory(mapping->bytes() + sizeof(BundleHeader), index_bytes,
                      observed) &&
         std::memcmp(observed, header->index_sha256, kSha256Bytes) == 0;
}

bool findModelEntry(const esp_partition_t *partition, const char *name,
                    ModelEntry *selected, uint32_t *count = nullptr) {
  BundleHeader header = {};
  PartitionMapping mapping;
  if (!validateBundleIndex(partition, kModelMagic, sizeof(ModelEntry), &header,
                           &mapping)) {
    return false;
  }
  if (count != nullptr) {
    *count = header.count;
  }
  const uint8_t *entries = mapping.bytes() + sizeof(BundleHeader);
  for (uint32_t index = 0; index < header.count; ++index) {
    ModelEntry candidate = {};
    std::memcpy(&candidate, entries + index * sizeof(ModelEntry),
                sizeof(candidate));
    candidate.name[sizeof(candidate.name) - 1] = '\0';
    const size_t end = static_cast<size_t>(candidate.offset) + candidate.size;
    if (candidate.offset < header.data_offset || candidate.size == 0 ||
        end > partition->size) {
      return false;
    }
    if (std::strcmp(candidate.name, name) == 0) {
      *selected = candidate;
      return true;
    }
  }
  return false;
}

bool findInputEntry(const esp_partition_t *partition, const char *task,
                    InputEntry *selected, uint32_t *count = nullptr) {
  BundleHeader header = {};
  PartitionMapping mapping;
  if (!validateBundleIndex(partition, kInputMagic, sizeof(InputEntry), &header,
                           &mapping)) {
    return false;
  }
  if (count != nullptr) {
    *count = header.count;
  }
  const uint8_t *entries = mapping.bytes() + sizeof(BundleHeader);
  for (uint32_t index = 0; index < header.count; ++index) {
    InputEntry candidate = {};
    std::memcpy(&candidate, entries + index * sizeof(InputEntry),
                sizeof(candidate));
    candidate.task[sizeof(candidate.task) - 1] = '\0';
    const size_t end =
        static_cast<size_t>(candidate.offset) + candidate.data_size;
    const size_t expected_size = static_cast<size_t>(candidate.sample_count) *
                                 candidate.elements_per_sample;
    if (candidate.offset < header.data_offset || candidate.data_size == 0 ||
        end > partition->size || candidate.rank > 4 ||
        candidate.data_size != expected_size) {
      return false;
    }
    if (std::strcmp(candidate.task, task) == 0) {
      *selected = candidate;
      return true;
    }
  }
  return false;
}

const model_catalog::Reference *findReference(const char *model_name) {
  for (const auto &reference : model_catalog::kReferences) {
    if (std::strcmp(reference.model_name, model_name) == 0) {
      return &reference;
    }
  }
  return nullptr;
}

bool registerOperators(tflite::MicroMutableOpResolver<8> &resolver) {
  return resolver.AddAdd() == kTfLiteOk && resolver.AddConv2D() == kTfLiteOk &&
         resolver.AddDepthwiseConv2D() == kTfLiteOk &&
         resolver.AddFullyConnected() == kTfLiteOk &&
         resolver.AddMaxPool2D() == kTfLiteOk &&
         resolver.AddMean() == kTfLiteOk && resolver.AddMul() == kTfLiteOk &&
         resolver.AddSoftmax() == kTfLiteOk;
}

bool hasShape(const TfLiteTensor *tensor, const int expected[5],
              int expected_rank) {
  if (tensor == nullptr || tensor->dims == nullptr || expected_rank < 1 ||
      expected_rank > 5 || tensor->dims->size != expected_rank) {
    return false;
  }
  for (int index = 0; index < expected_rank; ++index) {
    if (tensor->dims->data[index] != expected[index]) {
      return false;
    }
  }
  return true;
}

bool validateTensorContracts(const model_catalog::Reference &reference,
                             const InputEntry &input_entry,
                             const TfLiteTensor *input,
                             const TfLiteTensor *output, Failure *failure) {
  const float input_tolerance =
      std::max(1.0e-9F, std::fabs(reference.input_scale) * 1.0e-6F);
  const float output_tolerance =
      std::max(1.0e-9F, std::fabs(reference.output_scale) * 1.0e-6F);
  const bool input_ok =
      input != nullptr && input->type == kTfLiteInt8 &&
      hasShape(input, reference.input_shape, reference.input_rank) &&
      input->bytes == input_entry.elements_per_sample &&
      input->params.zero_point == reference.input_zero_point &&
      std::fabs(input->params.scale - reference.input_scale) <=
          input_tolerance &&
      input_entry.zero_point == reference.input_zero_point &&
      std::fabs(input_entry.scale - reference.input_scale) <= input_tolerance;
  const bool output_ok =
      output != nullptr && output->type == kTfLiteInt8 &&
      hasShape(output, reference.output_shape, reference.output_rank) &&
      output->bytes == reference.output_count &&
      output->params.zero_point == reference.output_zero_point &&
      std::fabs(output->params.scale - reference.output_scale) <=
          output_tolerance;
  if (!input_ok || !output_ok) {
    setFailure(failure, "tensor_contract",
               !input_ok ? "input_contract_mismatch"
                         : "output_contract_mismatch");
    return false;
  }
  return true;
}

bool verifyModelIdentity(const ModelEntry &entry,
                         const model_catalog::Reference &reference,
                         const uint8_t *model_bytes, Failure *failure) {
  char declared_sha[65];
  digestToHex(entry.sha256, declared_sha);
  if (std::strcmp(declared_sha, reference.model_sha256) != 0) {
    setFailure(failure, "model_identity", "catalog_hash_mismatch");
    return false;
  }
  uint8_t observed_sha[kSha256Bytes];
  if (!sha256Memory(model_bytes, entry.size, observed_sha) ||
      std::memcmp(observed_sha, entry.sha256, kSha256Bytes) != 0) {
    setFailure(failure, "model_hash", "stored_model_hash_mismatch");
    return false;
  }
  return true;
}

void compareOutput(const model_catalog::Reference &reference,
                   const TfLiteTensor *output, OutputComparison *comparison) {
  const int8_t *expected =
      model_catalog::kHostOutputs + reference.output_offset;
  for (size_t index = 0; index < reference.output_count; ++index) {
    const int delta = std::abs(static_cast<int>(output->data.int8[index]) -
                               static_cast<int>(expected[index]));
    comparison->maximum_delta = std::max(comparison->maximum_delta, delta);
    comparison->exact_match = comparison->exact_match && delta == 0;
    if (output->data.int8[index] >
        output->data.int8[comparison->esp32_argmax]) {
      comparison->esp32_argmax = static_cast<int>(index);
    }
    if (expected[index] > expected[comparison->host_argmax]) {
      comparison->host_argmax = static_cast<int>(index);
    }
  }
  comparison->argmax_match =
      comparison->esp32_argmax == comparison->host_argmax;
}

bool invokeReference(const model_catalog::Reference &reference,
                     uint8_t *tensor_arena, size_t *arena_used,
                     int64_t *latency_us, OutputComparison *comparison,
                     Failure *failure) {
  const esp_partition_t *model_partition = modelPartition();
  const esp_partition_t *input_partition = inputPartition();
  if (model_partition == nullptr || input_partition == nullptr) {
    setFailure(failure, "partition_lookup", "models_or_inputs_missing");
    return false;
  }
  ModelEntry model_entry = {};
  InputEntry input_entry = {};
  if (!findModelEntry(model_partition, reference.model_name, &model_entry)) {
    setFailure(failure, "model_index", "model_not_found_or_index_invalid");
    return false;
  }
  if (!findInputEntry(input_partition, reference.task_name, &input_entry)) {
    setFailure(failure, "input_index", "bank_not_found_or_index_invalid");
    return false;
  }
  PartitionMapping model_mapping;
  if (!model_mapping.map(model_partition, model_entry.offset,
                         model_entry.size)) {
    setFailure(failure, "model_map", "model_flash_map_failed");
    return false;
  }
  if (!verifyModelIdentity(model_entry, reference, model_mapping.bytes(),
                           failure)) {
    return false;
  }
  PartitionMapping input_mapping;
  if (!input_mapping.map(input_partition, input_entry.offset,
                         input_entry.elements_per_sample)) {
    setFailure(failure, "input_map", "sample_zero_flash_map_failed");
    return false;
  }
  const tflite::Model *model = tflite::GetModel(model_mapping.bytes());
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    setFailure(failure, "model_schema", "unsupported_or_null_model");
    return false;
  }
  tflite::MicroMutableOpResolver<8> resolver;
  if (!registerOperators(resolver)) {
    setFailure(failure, "operator_registration", "resolver_setup_failed");
    return false;
  }
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       kTensorArenaBytes);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    setFailure(failure, "allocate_tensors", "tensor_allocation_failed");
    return false;
  }
  *arena_used = interpreter.arena_used_bytes();
  TfLiteTensor *input = interpreter.input(0);
  TfLiteTensor *output = interpreter.output(0);
  if (!validateTensorContracts(reference, input_entry, input, output,
                               failure)) {
    return false;
  }
  std::memcpy(input->data.int8, input_mapping.bytes(), input->bytes);
  const int64_t start_us = esp_timer_get_time();
  const TfLiteStatus status = interpreter.Invoke();
  const int64_t end_us = esp_timer_get_time();
  *latency_us = end_us - start_us;
  if (status != kTfLiteOk) {
    setFailure(failure, "invoke", "tflm_invoke_failed");
    return false;
  }
  compareOutput(reference, output, comparison);
  return true;
}

void printDeviceHeader() {
  esp_chip_info_t chip_info = {};
  esp_chip_info(&chip_info);
  std::printf("firmware_version=%" PRIu32 "\n", kFirmwareVersion);
  char firmware_sha256[65];
  digestToHex(esp_app_get_description()->app_elf_sha256, firmware_sha256);
  std::printf("firmware_elf_sha256=%s\n", firmware_sha256);
  std::printf("esp_idf_version=%s\n", esp_get_idf_version());
  std::printf("tflm_component_version=%s\n",
              EDGE_ENERGY_TFLM_COMPONENT_VERSION);
  std::printf("tflm_component_commit=%s\n",
              EDGE_ENERGY_TFLM_COMPONENT_COMMIT);
  std::printf("esp_nn_component_version=%s\n",
              EDGE_ENERGY_ESP_NN_COMPONENT_VERSION);
  std::printf("kernel_mode=%s\n", EDGE_ENERGY_KERNEL_MODE);
  std::printf("chip_cores=%d\n", chip_info.cores);
  std::printf("cpu_frequency_mhz=%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
  std::printf("task_watchdog_timeout_s=%d\n", CONFIG_ESP_TASK_WDT_TIMEOUT_S);
  std::printf("psram_detected=%s\n",
              esp_psram_is_initialized() ? "true" : "false");
  std::printf("psram_bytes=%zu\n", esp_psram_get_size());
  std::printf("tensor_arena_placement=psram\n");
  std::printf("tensor_arena_capacity_bytes=%zu\n", kTensorArenaBytes);
  std::printf("model_storage=memory_mapped_flash\n");
  std::printf("input_bank_trial_storage=psram\n");
  std::printf("phase_signal_gpio=%d\n", static_cast<int>(kPhaseSignalGpio));
  std::printf("phase_signal_mode=active_gate\n");
  std::printf("phase_signal_edge_sequence=rising,falling\n");
}

void runSmoke(const char *model_name) {
  std::printf("EDGE_ENERGY_TFLM_SMOKE_BEGIN\n");
  printDeviceHeader();
  std::printf("model_name=%s\n", model_name);
  const model_catalog::Reference *reference = findReference(model_name);
  if (reference == nullptr) {
    std::printf("failure_stage=model_catalog\n");
    std::printf("failure_reason=model_not_in_frozen_catalog\n");
    std::printf("deployment_smoke=fail\n");
    std::printf("EDGE_ENERGY_TFLM_SMOKE_END\n");
    return;
  }
  PsramBuffer arena(kTensorArenaBytes);
  if (arena.data() == nullptr) {
    std::printf("failure_stage=tensor_arena\n");
    std::printf("failure_reason=psram_allocation_failed\n");
    std::printf("deployment_smoke=fail\n");
    std::printf("EDGE_ENERGY_TFLM_SMOKE_END\n");
    return;
  }
  size_t arena_used = 0;
  int64_t latency_us = 0;
  OutputComparison comparison;
  Failure failure;
  const bool passed = invokeReference(*reference, arena.data(), &arena_used,
                                      &latency_us, &comparison, &failure);
  std::printf("task=%s\n", reference->task_name);
  std::printf("tensor_arena_used_bytes=%zu\n", arena_used);
  std::printf("single_invoke_latency_us=%" PRId64 "\n", latency_us);
  std::printf("maximum_output_delta=%d\n", comparison.maximum_delta);
  std::printf("exact_output_match=%s\n",
              comparison.exact_match ? "true" : "false");
  std::printf("esp32_argmax=%d\n", comparison.esp32_argmax);
  std::printf("host_argmax=%d\n", comparison.host_argmax);
  std::printf("argmax_match=%s\n", comparison.argmax_match ? "true" : "false");
  std::printf("sample_zero_output_comparison=%s\n",
              comparison.exact_match ? "exact" : "different");
  if (!passed) {
    std::printf("failure_stage=%s\n", failure.stage);
    std::printf("failure_reason=%s\n", failure.reason);
  }
  std::printf("deployment_smoke=%s\n", passed ? "pass" : "fail");
  std::printf("EDGE_ENERGY_TFLM_SMOKE_END\n");
}

void runDeploymentSweep() {
  std::printf("EDGE_ENERGY_DEPLOYMENT_SWEEP_BEGIN\n");
  printDeviceHeader();
  std::printf("expected_model_count=%zu\n", model_catalog::kReferenceCount);
  PsramBuffer arena(kTensorArenaBytes);
  if (arena.data() == nullptr) {
    std::printf("sweep_failure=tensor_arena_allocation_failed\n");
    std::printf("deployment_pass_count=0\n");
    std::printf("deployment_fail_count=%zu\n", model_catalog::kReferenceCount);
    std::printf("EDGE_ENERGY_DEPLOYMENT_SWEEP_END\n");
    return;
  }
  size_t passed_count = 0;
  size_t sample_zero_difference_count = 0;
  for (size_t index = 0; index < model_catalog::kReferenceCount; ++index) {
    const auto &reference = model_catalog::kReferences[index];
    size_t arena_used = 0;
    int64_t latency_us = 0;
    OutputComparison comparison;
    Failure failure;
    const bool passed = invokeReference(reference, arena.data(), &arena_used,
                                        &latency_us, &comparison, &failure);
    passed_count += passed ? 1U : 0U;
    sample_zero_difference_count +=
        passed && !comparison.exact_match ? 1U : 0U;
    std::printf(
        "sweep_result=index:%zu,model:%s,task:%s,status:%s,arena_used_bytes:%"
        "zu,"
        "latency_us:%" PRId64 ",maximum_output_delta:%d,exact_output_match:%s,"
        "esp32_argmax:%d,host_argmax:%d,argmax_match:%s,"
        "sample_zero_output_comparison:%s,"
        "failure_stage:%s,failure_reason:%s\n",
        index, reference.model_name, reference.task_name,
        passed ? "pass" : "fail", arena_used, latency_us,
        comparison.maximum_delta, comparison.exact_match ? "true" : "false",
        comparison.esp32_argmax, comparison.host_argmax,
        comparison.argmax_match ? "true" : "false",
        comparison.exact_match ? "exact" : "different", failure.stage,
        failure.reason);
  }
  std::printf("deployment_pass_count=%zu\n", passed_count);
  std::printf("deployment_fail_count=%zu\n",
              model_catalog::kReferenceCount - passed_count);
  std::printf("sample_zero_difference_count=%zu\n",
              sample_zero_difference_count);
  std::printf("EDGE_ENERGY_DEPLOYMENT_SWEEP_END\n");
}

void printHexBytes(const int8_t *data, size_t size) {
  constexpr char kHexDigits[] = "0123456789abcdef";
  for (size_t index = 0; index < size; ++index) {
    const uint8_t value = static_cast<uint8_t>(data[index]);
    std::putchar(kHexDigits[value >> 4]);
    std::putchar(kHexDigits[value & 0x0f]);
  }
}

void printConformanceFailure(const char *model_name, const Failure &failure,
                             size_t completed_samples) {
  (void)model_name;
  std::printf("completed_samples=%zu\n", completed_samples);
  std::printf("failure_stage=%s\n", failure.stage);
  std::printf("failure_reason=%s\n", failure.reason);
  std::printf("conformance_execution_status=fail\n");
  std::printf("EDGE_ENERGY_CONFORMANCE_END\n");
}

void runConformance(const char *model_name) {
  std::printf("EDGE_ENERGY_CONFORMANCE_BEGIN\n");
  printDeviceHeader();
  std::printf("model_name=%s\n", model_name);

  Failure failure;
  const model_catalog::Reference *reference = findReference(model_name);
  if (reference == nullptr) {
    setFailure(&failure, "model_catalog", "model_not_in_frozen_catalog");
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  const esp_partition_t *model_partition = modelPartition();
  const esp_partition_t *input_partition = inputPartition();
  ModelEntry model_entry = {};
  InputEntry input_entry = {};
  if (model_partition == nullptr || input_partition == nullptr) {
    setFailure(&failure, "partition_lookup", "models_or_inputs_missing");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  if (!findModelEntry(model_partition, model_name, &model_entry) ||
      !findInputEntry(input_partition, reference->task_name, &input_entry)) {
    setFailure(&failure, "bundle_index", "model_or_input_not_found");
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  PartitionMapping model_mapping;
  if (!model_mapping.map(model_partition, model_entry.offset,
                         model_entry.size)) {
    setFailure(&failure, "model_map", "model_flash_map_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  if (!verifyModelIdentity(model_entry, *reference, model_mapping.bytes(),
                           &failure)) {
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  PsramBuffer input_bank(input_entry.data_size);
  if (input_bank.data() == nullptr ||
      esp_partition_read(input_partition, input_entry.offset, input_bank.data(),
                         input_entry.data_size) != ESP_OK) {
    setFailure(&failure, "input_bank_load", "psram_load_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  uint8_t observed_input_sha[kSha256Bytes];
  if (!sha256Memory(input_bank.data(), input_entry.data_size,
                    observed_input_sha) ||
      std::memcmp(observed_input_sha, input_entry.sha256, kSha256Bytes) != 0) {
    setFailure(&failure, "input_bank_hash", "loaded_bank_hash_mismatch");
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  PsramBuffer arena(kTensorArenaBytes);
  if (arena.data() == nullptr) {
    setFailure(&failure, "tensor_arena", "psram_allocation_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  const tflite::Model *model = tflite::GetModel(model_mapping.bytes());
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    setFailure(&failure, "model_schema", "unsupported_or_null_model");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  tflite::MicroMutableOpResolver<8> resolver;
  if (!registerOperators(resolver)) {
    setFailure(&failure, "operator_registration", "resolver_setup_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(),
                                       kTensorArenaBytes);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    setFailure(&failure, "allocate_tensors", "tensor_allocation_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }
  TfLiteTensor *input = interpreter.input(0);
  TfLiteTensor *output = interpreter.output(0);
  if (!validateTensorContracts(*reference, input_entry, input, output,
                               &failure)) {
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  char model_sha[65];
  char input_sha[65];
  char source_input_sha[65];
  digestToHex(model_entry.sha256, model_sha);
  digestToHex(input_entry.sha256, input_sha);
  digestToHex(input_entry.source_sequence_sha256, source_input_sha);
  std::printf("task=%s\n", reference->task_name);
  std::printf("artifact_sha256=%s\n", model_sha);
  std::printf("quantized_input_bank_sha256=%s\n", input_sha);
  std::printf("source_input_sequence_sha256=%s\n", source_input_sha);
  std::printf("sample_count=%" PRIu32 "\n", input_entry.sample_count);
  std::printf("input_elements_per_sample=%" PRIu32 "\n",
              input_entry.elements_per_sample);
  std::printf("output_elements_per_sample=%zu\n", output->bytes);
  std::printf("output_scale=%.17g\n",
              static_cast<double>(output->params.scale));
  std::printf("output_zero_point=%" PRId32 "\n",
              output->params.zero_point);
  std::printf("tensor_arena_used_bytes=%zu\n", interpreter.arena_used_bytes());

  mbedtls_sha256_context output_hash_context;
  mbedtls_sha256_init(&output_hash_context);
  if (mbedtls_sha256_starts(&output_hash_context, 0) != 0) {
    mbedtls_sha256_free(&output_hash_context);
    setFailure(&failure, "output_hash", "sha256_start_failed");
    printConformanceFailure(model_name, failure, 0);
    return;
  }

  size_t completed_samples = 0;
  for (uint32_t index = 0; index < input_entry.sample_count; ++index) {
    const int8_t *sample = reinterpret_cast<const int8_t *>(input_bank.data()) +
                           static_cast<size_t>(index) *
                               input_entry.elements_per_sample;
    std::memcpy(input->data.int8, sample, input->bytes);
    const int64_t start_us = esp_timer_get_time();
    const TfLiteStatus status = interpreter.Invoke();
    const int64_t latency_us = esp_timer_get_time() - start_us;
    if (status != kTfLiteOk) {
      mbedtls_sha256_free(&output_hash_context);
      setFailure(&failure, "invoke", "tflm_invoke_failed");
      printConformanceFailure(model_name, failure, completed_samples);
      return;
    }
    if (mbedtls_sha256_update(
            &output_hash_context,
            reinterpret_cast<const uint8_t *>(output->data.int8),
            output->bytes) != 0) {
      mbedtls_sha256_free(&output_hash_context);
      setFailure(&failure, "output_hash", "sha256_update_failed");
      printConformanceFailure(model_name, failure, completed_samples);
      return;
    }
    std::printf("conformance_output=sample:%" PRIu32
                ",latency_us:%" PRId64 ",output_hex:",
                index, latency_us);
    printHexBytes(output->data.int8, output->bytes);
    std::putchar('\n');
    ++completed_samples;
    // Conformance can run for minutes across a complete bank.  It is not a
    // measured energy phase, so briefly block between invokes to let the idle
    // task service the task watchdog without changing invoke-only latency.
    vTaskDelay(1);
  }

  uint8_t output_digest[kSha256Bytes];
  if (mbedtls_sha256_finish(&output_hash_context, output_digest) != 0) {
    mbedtls_sha256_free(&output_hash_context);
    setFailure(&failure, "output_hash", "sha256_finish_failed");
    printConformanceFailure(model_name, failure, completed_samples);
    return;
  }
  mbedtls_sha256_free(&output_hash_context);
  char output_sha[65];
  digestToHex(output_digest, output_sha);
  std::printf("completed_samples=%zu\n", completed_samples);
  std::printf("esp32_output_stream_sha256=%s\n", output_sha);
  std::printf("conformance_execution_status=pass\n");
  std::printf("EDGE_ENERGY_CONFORMANCE_END\n");
}

int64_t emitUnmeasuredPhaseEvent(const char *name) {
  const int64_t timestamp_us = esp_timer_get_time();
  std::printf("phase_event=%s,esp_timer_us=%" PRId64 "\n", name, timestamp_us);
  return timestamp_us;
}

void printMeasuredPhaseEvent(const char *name, int64_t timestamp_us) {
  std::printf("phase_event=%s,esp_timer_us=%" PRId64 "\n", name, timestamp_us);
}

void idleForMilliseconds(uint32_t duration_ms) {
  const TickType_t ticks = pdMS_TO_TICKS(duration_ms);
  if (ticks > 0) {
    vTaskDelay(ticks);
  }
}

void idleForAtLeastMilliseconds(uint32_t duration_ms) {
  // Add one scheduler tick so the physical idle interval cannot be slightly
  // shorter than the requested duration because the call begins part-way
  // through the current FreeRTOS tick. The Pi selects exactly duration_ms next
  // to the active edges; any additional idle time is intentionally ignored.
  vTaskDelay(pdMS_TO_TICKS(duration_ms) + 1);
}

bool readChipTemperature(float *temperature_c) {
  temperature_sensor_handle_t handle = nullptr;
  temperature_sensor_config_t config =
      TEMPERATURE_SENSOR_CONFIG_DEFAULT(-10, 80);
  esp_err_t result = temperature_sensor_install(&config, &handle);
  if (result == ESP_OK) {
    result = temperature_sensor_enable(handle);
  }
  if (result == ESP_OK) {
    result = temperature_sensor_get_celsius(handle, temperature_c);
  }
  if (handle != nullptr) {
    (void)temperature_sensor_disable(handle);
    (void)temperature_sensor_uninstall(handle);
  }
  return result == ESP_OK && std::isfinite(*temperature_c);
}

void drainConsoleUart() {
  std::fflush(stdout);
#if CONFIG_ESP_CONSOLE_UART
  esp_rom_output_tx_wait_idle(CONFIG_ESP_CONSOLE_UART_NUM);
#endif
}

void printTrialFailure(const char *trial_id, const char *model_name,
                       const Failure &failure, size_t successful,
                       size_t failed) {
  (void)gpio_set_level(kPhaseSignalGpio, 0);
  std::printf("trial_id=%s\n", trial_id);
  std::printf("model_name=%s\n", model_name);
  std::printf("successful_inferences=%zu\n", successful);
  std::printf("failed_inferences=%zu\n", failed);
  std::printf("failure_stage=%s\n", failure.stage);
  std::printf("failure_reason=%s\n", failure.reason);
  std::printf("trial_status=fail\n");
  std::printf("EDGE_ENERGY_ESP32_TRIAL_END\n");
}

void runMeasurementTrial(const char *trial_id, const char *model_name,
                         uint32_t warmup_count, uint32_t settle_ms,
                         uint32_t window_ms) {
  std::printf("EDGE_ENERGY_ESP32_TRIAL_BEGIN\n");
  printDeviceHeader();
  std::printf("trial_id=%s\n", trial_id);
  std::printf("model_name=%s\n", model_name);
  std::printf("precision=int8\n");
  std::printf("warmup_count=%" PRIu32 "\n", warmup_count);
  std::printf("settle_ms=%" PRIu32 "\n", settle_ms);
  std::printf("window_target_ms=%" PRIu32 "\n", window_ms);

  Failure failure;
  if (!setPhaseSignalLevel(0, &failure)) {
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  const model_catalog::Reference *reference = findReference(model_name);
  if (reference == nullptr) {
    setFailure(&failure, "model_catalog", "model_not_in_frozen_catalog");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  const esp_partition_t *model_partition = modelPartition();
  const esp_partition_t *input_partition = inputPartition();
  ModelEntry model_entry = {};
  InputEntry input_entry = {};
  if (model_partition == nullptr || input_partition == nullptr) {
    setFailure(&failure, "partition_lookup", "models_or_inputs_missing");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  if (!findModelEntry(model_partition, model_name, &model_entry) ||
      !findInputEntry(input_partition, reference->task_name, &input_entry)) {
    setFailure(&failure, "bundle_index", "model_or_input_not_found");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  PartitionMapping model_mapping;
  if (!model_mapping.map(model_partition, model_entry.offset,
                         model_entry.size)) {
    setFailure(&failure, "model_map", "model_flash_map_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  if (!verifyModelIdentity(model_entry, *reference, model_mapping.bytes(),
                           &failure)) {
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }

  PsramBuffer input_bank(input_entry.data_size);
  if (input_bank.data() == nullptr ||
      esp_partition_read(input_partition, input_entry.offset, input_bank.data(),
                         input_entry.data_size) != ESP_OK) {
    setFailure(&failure, "input_bank_load", "psram_load_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  uint8_t observed_input_sha[kSha256Bytes];
  if (!sha256Memory(input_bank.data(), input_entry.data_size,
                    observed_input_sha) ||
      std::memcmp(observed_input_sha, input_entry.sha256, kSha256Bytes) != 0) {
    setFailure(&failure, "input_bank_hash", "loaded_bank_hash_mismatch");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }

  PsramBuffer arena(kTensorArenaBytes);
  PsramBuffer latency_storage(kMaximumLatencyRecords * sizeof(uint32_t));
  if (arena.data() == nullptr || latency_storage.data() == nullptr) {
    setFailure(&failure, "psram_allocation", "arena_or_latency_storage_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  auto *latencies_us = reinterpret_cast<uint32_t *>(latency_storage.data());
  const tflite::Model *model = tflite::GetModel(model_mapping.bytes());
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    setFailure(&failure, "model_schema", "unsupported_or_null_model");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  tflite::MicroMutableOpResolver<8> resolver;
  if (!registerOperators(resolver)) {
    setFailure(&failure, "operator_registration", "resolver_setup_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(),
                                       kTensorArenaBytes);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    setFailure(&failure, "allocate_tensors", "tensor_allocation_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  TfLiteTensor *input = interpreter.input(0);
  TfLiteTensor *output = interpreter.output(0);
  if (!validateTensorContracts(*reference, input_entry, input, output,
                               &failure)) {
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }
  auto *output_copy = static_cast<int8_t *>(
      heap_caps_malloc(output->bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (output_copy == nullptr) {
    setFailure(&failure, "output_buffer", "internal_allocation_failed");
    printTrialFailure(trial_id, model_name, failure, 0, 0);
    return;
  }

  std::printf("task=%s\n", reference->task_name);
  std::printf("artifact_bytes=%" PRIu32 "\n", model_entry.size);
  std::printf("input_sample_count=%" PRIu32 "\n", input_entry.sample_count);
  std::printf("input_elements_per_sample=%" PRIu32 "\n",
              input_entry.elements_per_sample);
  std::printf("tensor_arena_used_bytes=%zu\n", interpreter.arena_used_bytes());
  char model_sha[65];
  char input_sha[65];
  char source_input_sha[65];
  digestToHex(model_entry.sha256, model_sha);
  digestToHex(input_entry.sha256, input_sha);
  digestToHex(input_entry.source_sequence_sha256, source_input_sha);
  std::printf("artifact_sha256=%s\n", model_sha);
  std::printf("quantized_input_bank_sha256=%s\n", input_sha);
  std::printf("source_input_sequence_sha256=%s\n", source_input_sha);

  size_t successful = 0;
  size_t failed = 0;
  volatile uint32_t output_checksum = 0;
  emitUnmeasuredPhaseEvent("warmup_start");
  for (uint32_t index = 0; index < warmup_count; ++index) {
    const size_t sequence_index = index % input_entry.sample_count;
    const int8_t *sample = reinterpret_cast<const int8_t *>(input_bank.data()) +
                           sequence_index * input_entry.elements_per_sample;
    std::memcpy(input->data.int8, sample, input->bytes);
    if (interpreter.Invoke() != kTfLiteOk) {
      setFailure(&failure, "warmup", "tflm_invoke_failed");
      heap_caps_free(output_copy);
      printTrialFailure(trial_id, model_name, failure, successful, failed + 1);
      return;
    }
    std::memcpy(output_copy, output->data.int8, output->bytes);
    output_checksum = output_checksum +
                      static_cast<uint8_t>(output_copy[index % output->bytes]);
  }
  emitUnmeasuredPhaseEvent("warmup_end");
  emitUnmeasuredPhaseEvent("settle_start");
  idleForMilliseconds(settle_ms);
  emitUnmeasuredPhaseEvent("settle_end");

  float temperature_start_c = 0.0F;
  if (!readChipTemperature(&temperature_start_c)) {
    setFailure(&failure, "temperature_start", "internal_sensor_read_failed");
    heap_caps_free(output_copy);
    printTrialFailure(trial_id, model_name, failure, successful, failed);
    return;
  }
  std::printf("temperature_start_C=%.3f\n",
              static_cast<double>(temperature_start_c));

  // Ensure every setup message has physically left the UART before the first
  // measured timestamp. Otherwise the beginning of pre-idle could include
  // residual serial-transmit energy from the setup phase.
  drainConsoleUart();

  // No UART output occurs from this point until all three measured phases end.
  // GPIO4 is LOW while idle and HIGH only while repeated inference is active.
  // The Raspberry Pi timestamps the rising and falling edges with the same
  // CLOCK_MONOTONIC timebase used by its INA226 logger. It selects equal idle
  // windows immediately outside those edges. ESP timestamps remain independent
  // firmware evidence; no cross-device clock conversion is required.
  const int64_t pre_start_us = esp_timer_get_time();
  idleForAtLeastMilliseconds(window_ms);
  const int64_t pre_end_us = esp_timer_get_time();
  if (!setPhaseSignalLevel(1, &failure)) {
    heap_caps_free(output_copy);
    printTrialFailure(trial_id, model_name, failure, successful, failed);
    return;
  }
  const int64_t active_start_us = esp_timer_get_time();
  const int64_t active_deadline_us =
      active_start_us + static_cast<int64_t>(window_ms) * 1000;
  while (esp_timer_get_time() < active_deadline_us) {
    if (successful >= kMaximumLatencyRecords) {
      setFailure(&failure, "latency_storage", "record_capacity_exceeded");
      break;
    }
    const size_t sequence_index = successful % input_entry.sample_count;
    const int8_t *sample = reinterpret_cast<const int8_t *>(input_bank.data()) +
                           sequence_index * input_entry.elements_per_sample;
    std::memcpy(input->data.int8, sample, input->bytes);
    const int64_t invoke_start_us = esp_timer_get_time();
    const TfLiteStatus status = interpreter.Invoke();
    const int64_t invoke_end_us = esp_timer_get_time();
    if (status != kTfLiteOk) {
      ++failed;
      setFailure(&failure, "active_inference", "tflm_invoke_failed");
      break;
    }
    const int64_t observed_latency_us = invoke_end_us - invoke_start_us;
    if (observed_latency_us < 0 || observed_latency_us > UINT32_MAX) {
      ++failed;
      setFailure(&failure, "latency", "invalid_invoke_duration");
      break;
    }
    latencies_us[successful] = static_cast<uint32_t>(observed_latency_us);
    std::memcpy(output_copy, output->data.int8, output->bytes);
    output_checksum =
        output_checksum +
        static_cast<uint8_t>(output_copy[successful % output->bytes]);
    ++successful;
  }
  const int64_t active_end_us = esp_timer_get_time();
  if (!setPhaseSignalLevel(0, &failure)) {
    heap_caps_free(output_copy);
    printTrialFailure(trial_id, model_name, failure, successful, failed);
    return;
  }
  const int64_t post_start_us = esp_timer_get_time();
  idleForAtLeastMilliseconds(window_ms);
  const int64_t post_end_us = esp_timer_get_time();
  heap_caps_free(output_copy);

  float temperature_end_c = 0.0F;
  const bool temperature_end_ok = readChipTemperature(&temperature_end_c);

  printMeasuredPhaseEvent("pre_idle_start", pre_start_us);
  printMeasuredPhaseEvent("pre_idle_end", pre_end_us);
  printMeasuredPhaseEvent("active_start", active_start_us);
  printMeasuredPhaseEvent("active_end", active_end_us);
  printMeasuredPhaseEvent("post_idle_start", post_start_us);
  printMeasuredPhaseEvent("post_idle_end", post_end_us);

  for (size_t index = 0; index < successful; ++index) {
    std::printf("latency_record=attempt:%zu,sequence:%zu,latency_us:%" PRIu32
                ",success:true\n",
                index, static_cast<size_t>(index % input_entry.sample_count),
                latencies_us[index]);
  }
  std::printf("successful_inferences=%zu\n", successful);
  std::printf("failed_inferences=%zu\n", failed);
  std::printf("pre_idle_duration_us=%" PRId64 "\n", pre_end_us - pre_start_us);
  std::printf("active_duration_us=%" PRId64 "\n",
              active_end_us - active_start_us);
  std::printf("post_idle_duration_us=%" PRId64 "\n",
              post_end_us - post_start_us);
  std::printf("output_retrieval_checksum=%" PRIu32 "\n",
              static_cast<uint32_t>(output_checksum));
  if (!temperature_end_ok && std::strcmp(failure.stage, "none") == 0) {
    setFailure(&failure, "temperature_end", "internal_sensor_read_failed");
  }
  if (temperature_end_ok) {
    std::printf("temperature_end_C=%.3f\n",
                static_cast<double>(temperature_end_c));
  }
  const bool passed =
      std::strcmp(failure.stage, "none") == 0 && failed == 0 && successful > 0;
  if (!passed) {
    std::printf("failure_stage=%s\n", failure.stage);
    std::printf("failure_reason=%s\n", failure.reason);
  }
  std::printf("trial_status=%s\n", passed ? "pass" : "fail");
  std::printf("EDGE_ENERGY_ESP32_TRIAL_END\n");
}

bool parseUnsigned(const char *text, uint32_t maximum, uint32_t *value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || parsed > maximum) {
    return false;
  }
  *value = static_cast<uint32_t>(parsed);
  return true;
}

void printHelp() {
  std::printf("command=PING\n");
  std::printf("command=SYNC nonce\n");
  std::printf("command=LIST\n");
  std::printf("command=SMOKE model_name\n");
  std::printf("command=SWEEP\n");
  std::printf("command=CONFORM model_name\n");
  std::printf(
      "command=RUN trial_id model_name warmup_count settle_ms window_ms\n");
}

void processCommand(char *line) {
  char *save = nullptr;
  char *command = strtok_r(line, " \t\r\n", &save);
  if (command == nullptr) {
    return;
  }
  if (std::strcmp(command, "PING") == 0) {
    std::printf("pong=firmware:%" PRIu32 ",models:%zu,banks:4\n",
                kFirmwareVersion, model_catalog::kReferenceCount);
  } else if (std::strcmp(command, "SYNC") == 0) {
    const char *nonce = strtok_r(nullptr, " \t\r\n", &save);
    std::printf("sync_reply=nonce:%s,esp_timer_us:%" PRId64 "\n",
                nonce == nullptr ? "missing" : nonce, esp_timer_get_time());
  } else if (std::strcmp(command, "HELP") == 0) {
    printHelp();
  } else if (std::strcmp(command, "LIST") == 0) {
    std::printf("EDGE_ENERGY_MODEL_LIST_BEGIN\n");
    for (size_t index = 0; index < model_catalog::kReferenceCount; ++index) {
      const auto &reference = model_catalog::kReferences[index];
      std::printf("model=index:%zu,name:%s,task:%s\n", index,
                  reference.model_name, reference.task_name);
    }
    std::printf("EDGE_ENERGY_MODEL_LIST_END\n");
  } else if (std::strcmp(command, "SMOKE") == 0) {
    const char *model = strtok_r(nullptr, " \t\r\n", &save);
    runSmoke(model == nullptr ? "std_conv_32" : model);
  } else if (std::strcmp(command, "SWEEP") == 0) {
    runDeploymentSweep();
  } else if (std::strcmp(command, "CONFORM") == 0) {
    const char *model = strtok_r(nullptr, " \t\r\n", &save);
    if (model == nullptr) {
      std::printf("command_error=invalid_CONFORM_arguments\n");
      printHelp();
      return;
    }
    runConformance(model);
  } else if (std::strcmp(command, "RUN") == 0) {
    const char *trial_id = strtok_r(nullptr, " \t\r\n", &save);
    const char *model = strtok_r(nullptr, " \t\r\n", &save);
    const char *warmup = strtok_r(nullptr, " \t\r\n", &save);
    const char *settle = strtok_r(nullptr, " \t\r\n", &save);
    const char *window = strtok_r(nullptr, " \t\r\n", &save);
    uint32_t warmup_count = 0;
    uint32_t settle_ms = 0;
    uint32_t window_ms = 0;
    const bool valid =
        trial_id != nullptr && model != nullptr &&
        parseUnsigned(warmup, kMaximumWarmupCount, &warmup_count) &&
        parseUnsigned(settle, kMaximumSettleMs, &settle_ms) &&
        parseUnsigned(window, kMaximumWindowMs, &window_ms) && window_ms > 0;
    if (!valid) {
      std::printf("command_error=invalid_RUN_arguments\n");
      printHelp();
      return;
    }
    runMeasurementTrial(trial_id, model, warmup_count, settle_ms, window_ms);
  } else {
    std::printf("command_error=unknown_command:%s\n", command);
    printHelp();
  }
}

} // namespace

extern "C" void app_main(void) {
  setvbuf(stdin, nullptr, _IONBF, 0);
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (!initializePhaseSignal()) {
    std::printf("fatal_error=phase_signal_gpio_initialization_failed\n");
    return;
  }
  std::printf("EDGE_ENERGY_COMMAND_READY\n");
  printDeviceHeader();
  std::printf("available_model_count=%zu\n", model_catalog::kReferenceCount);
  printHelp();

  char line[256];
  size_t line_length = 0;
  bool line_overflow = false;
  while (true) {
    const int character = std::fgetc(stdin);
    if (character == EOF) {
      clearerr(stdin);
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }
    if (character == '\r') {
      continue;
    }
    if (character == '\n') {
      if (line_overflow) {
        std::printf("command_error=line_too_long\n");
      } else if (line_length > 0) {
        line[line_length] = '\0';
        processCommand(line);
      }
      line_length = 0;
      line_overflow = false;
      continue;
    }
    if (line_length + 1 < sizeof(line)) {
      line[line_length++] = static_cast<char>(character);
    } else {
      line_overflow = true;
    }
  }
}
