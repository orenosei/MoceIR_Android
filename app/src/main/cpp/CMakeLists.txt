cmake_minimum_required(VERSION 3.22.1)
project(moceir_litert LANGUAGES C CXX)

if(NOT DEFINED LITERT_LIBRARY_DIR)
    message(FATAL_ERROR "LITERT_LIBRARY_DIR must point to the extracted LiteRT AAR libraries")
endif()

set(LITERT_LIBRARY "${LITERT_LIBRARY_DIR}/${ANDROID_ABI}/libLiteRt.so")
if(NOT EXISTS "${LITERT_LIBRARY}")
    message(FATAL_ERROR "LiteRT library not found: ${LITERT_LIBRARY}")
endif()

add_library(litert SHARED IMPORTED)
set_target_properties(litert PROPERTIES IMPORTED_LOCATION "${LITERT_LIBRARY}")

set(LITERT_BUILD_CONFIG_DISABLE_GPU 0)
set(LITERT_BUILD_CONFIG_DISABLE_NPU 1)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/litert/build_common")
configure_file(
    include/litert/build_common/build_config.h.in
    "${CMAKE_CURRENT_BINARY_DIR}/generated/litert/build_common/build_config.h"
)

add_library(moceir_litert SHARED moceir_litert.cpp)
target_include_directories(moceir_litert PRIVATE
    include
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_compile_features(moceir_litert PRIVATE cxx_std_17)
target_compile_options(moceir_litert PRIVATE -Wall -Wextra)

find_library(android-log log)
target_link_libraries(moceir_litert PRIVATE litert ${android-log} ${CMAKE_DL_LIBS})
