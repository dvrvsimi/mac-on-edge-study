idf_component_register(
    SRCS "main.cc"
    INCLUDE_DIRS "."
    REQUIRES esp_app_format esp_driver_gpio esp_driver_tsens esp_partition esp_psram esp_rom esp_timer mbedtls
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    -Wall
    -Wextra
    -Werror
)

if(EDGE_ENERGY_USE_ESP_NN)
    set(EDGE_ENERGY_KERNEL_MODE "esp_nn_optimized")
else()
    set(EDGE_ENERGY_KERNEL_MODE "tflm_reference")
endif()

target_compile_definitions(${COMPONENT_LIB} PRIVATE
    EDGE_ENERGY_KERNEL_MODE="${EDGE_ENERGY_KERNEL_MODE}"
    EDGE_ENERGY_TFLM_COMPONENT_VERSION="1.4.0"
    EDGE_ENERGY_TFLM_COMPONENT_COMMIT="75e189e376132a2dcc572995d1b73b5dae6229ec"
    EDGE_ENERGY_ESP_NN_COMPONENT_VERSION="1.4.1"
)
