# qwengine-linux -- native Linux C++20 / HIP inference engine for Qwen4-35B-A3B on gfx1101.
#
# The one hard invariant: this tree contains no CUDA. Every device translation unit is
# compiled by the ROCm clang (HIP language) and every host TU sees <hip/hip_runtime.h>.
cmake_minimum_required(VERSION 3.28)

# gfx1101 only.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1101 CACHE STRING "HIP architectures to build" FORCE)
endif()
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1101")
  message(FATAL_ERROR "qwengine-linux supports only gfx1101; got '${CMAKE_HIP_ARCHITECTURES}'")
endif()

project(qwengine-linux VERSION 0.1.0 LANGUAGES C CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(QWR_BUILD_TESTS "Build qwengine-linux tests" OFF)
option(QWR_BUILD_BENCH "Build qwengine-linux-bench" OFF)
option(QWR_ENABLE_LOOP "Build recurrent-depth loop support" OFF)

# Opt-in ISA turbo. Default OFF keeps the -O3 baseline byte-for-byte in behaviour.
option(QWR_RDNA3_TURBO
  "Opt-in gfx1101 host/device ISA turbo: -march=native + RDNA3 LLVM peepholes" OFF)
set(QWR_HOST_MARCH "native" CACHE STRING
  "Host -march/-mtune value used when QWR_RDNA3_TURBO=ON (native | x86-64-v3 | ...)")
set(QWR_RDNA3_EXTRA_HOST_FLAGS "" CACHE STRING
  "Extra host compiler flags appended when QWR_RDNA3_TURBO=ON (space separated)")
set(QWR_RDNA3_EXTRA_DEVICE_FLAGS "" CACHE STRING
  "Extra HIP/device compiler flags appended when QWR_RDNA3_TURBO=ON (space separated)")

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwr_link=1)
  set(CMAKE_JOB_POOL_LINK qwr_link)
endif()

include(cmake/hip.cmake)
include(cmake/Dependencies.cmake)

# Optional asset directory for GGUF/GGUF-PLE tests and the legacy CLI default.
if(NOT DEFINED QWR_MODELS_DIR)
  get_filename_component(QWR_MODELS_DIR "${PROJECT_SOURCE_DIR}/models/qwen4_true" ABSOLUTE)
endif()
set(QWR_MODELS_DIR "${QWR_MODELS_DIR}" CACHE PATH "Qwen4 GGUF model directory")

add_subdirectory(src)
add_subdirectory(apps)
if(QWR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "qwengine-linux: build type ${CMAKE_BUILD_TYPE}, HIP arch ${CMAKE_HIP_ARCHITECTURES}")
message(STATUS "qwengine-linux: QWR_RDNA3_TURBO=${QWR_RDNA3_TURBO} (host -march=${QWR_HOST_MARCH})")
message(STATUS "qwengine-linux: third-party root ${QWR_THIRD_PARTY}")
