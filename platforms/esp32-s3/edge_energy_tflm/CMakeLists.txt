cmake_minimum_required(VERSION 3.16)

option(EDGE_ENERGY_USE_ESP_NN
       "Use Espressif ESP-NN optimized TensorFlow Lite Micro kernels" ON)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edge_energy_tflm)

set(MODEL_BUNDLE "${CMAKE_CURRENT_LIST_DIR}/flash_assets/models.bin")
set(INPUT_BUNDLE "${CMAKE_CURRENT_LIST_DIR}/flash_assets/inputs.bin")
set(SMOKE_REFERENCE
    "${CMAKE_CURRENT_LIST_DIR}/main/generated_smoke_reference.h")

foreach(REQUIRED_FILE IN ITEMS "${MODEL_BUNDLE}" "${INPUT_BUNDLE}"
                               "${SMOKE_REFERENCE}")
    if(NOT EXISTS "${REQUIRED_FILE}")
        message(FATAL_ERROR
            "Missing generated flash asset: ${REQUIRED_FILE}. "
            "Run tools/build_flash_bundles.py before configuring ESP-IDF.")
    endif()
endforeach()

esptool_py_flash_to_partition(flash "models" "${MODEL_BUNDLE}")
esptool_py_flash_to_partition(flash "inputs" "${INPUT_BUNDLE}")
