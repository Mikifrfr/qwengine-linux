# cmake/Dependencies.cmake -- HIP runtime, threads, and the vendored header-only deps.

find_package(Threads REQUIRED)

if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
elseif(EXISTS "/opt/rocm")
  list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
endif()
find_package(hip REQUIRED CONFIG)   # hip::host, hip::device (ROCm 7.x)

if(NOT DEFINED QWR_THIRD_PARTY AND DEFINED ENV{QWR_THIRD_PARTY})
  set(QWR_THIRD_PARTY "$ENV{QWR_THIRD_PARTY}")
endif()
if(NOT DEFINED QWR_THIRD_PARTY)
  if(EXISTS ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib/httplib.h)
    set(QWR_THIRD_PARTY ${PROJECT_SOURCE_DIR}/third_party)
  else()
    message(FATAL_ERROR
      "no third_party tree found: set -DQWR_THIRD_PARTY=<path to qwengine-linux/third_party>")
  endif()
endif()
set(QWR_THIRD_PARTY ${QWR_THIRD_PARTY} CACHE PATH "Vendored third-party root")

# ROCm include root (hip/hip_runtime.h, hip/hip_bfloat16.h, roctx.h).
if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}/include/hip/hip_runtime.h")
  set(QWR_HIP_INCLUDE_DIR "$ENV{ROCM_PATH}/include")
elseif(DEFINED HIP_INCLUDE_DIR AND EXISTS "${HIP_INCLUDE_DIR}/hip/hip_runtime.h")
  set(QWR_HIP_INCLUDE_DIR "${HIP_INCLUDE_DIR}")
elseif(EXISTS "/opt/rocm/include/hip/hip_runtime.h")
  set(QWR_HIP_INCLUDE_DIR "/opt/rocm/include")
else()
  message(FATAL_ERROR "cannot locate the ROCm HIP include directory (set ROCM_PATH)")
endif()
get_filename_component(QWR_HIP_ROOT ${QWR_HIP_INCLUDE_DIR} DIRECTORY)
set(QWR_HIP_BIN_DIR ${QWR_HIP_ROOT}/bin)

# Optional device-library override for non-standard ROCm layouts.
if(NOT DEFINED QWR_HIP_DEVICE_LIB_DIR AND DEFINED ENV{ROCM_PATH})
  if(EXISTS "$ENV{ROCM_PATH}/lib/llvm/amdgcn/bitcode")
    set(QWR_HIP_DEVICE_LIB_DIR "$ENV{ROCM_PATH}/lib/llvm/amdgcn/bitcode"
      CACHE PATH "ROCm device-library bitcode directory")
  endif()
endif()

# qwr_hip: carries the platform define (needed when clang compiles host .cpp with
# <hip/hip_runtime.h>) and the HIP include root.
add_library(qwr_hip INTERFACE)
target_compile_definitions(qwr_hip INTERFACE __HIP_PLATFORM_AMD__=1)
target_include_directories(qwr_hip SYSTEM INTERFACE ${QWR_HIP_INCLUDE_DIR})
target_link_libraries(qwr_hip INTERFACE hip::host Threads::Threads)

add_library(qwr_json INTERFACE)
target_include_directories(qwr_json INTERFACE ${QWR_THIRD_PARTY})

add_library(qwr_httplib INTERFACE)
target_include_directories(qwr_httplib INTERFACE ${QWR_THIRD_PARTY}/cpp-httplib)

add_subdirectory(${QWR_THIRD_PARTY}/llama-jinja
  ${CMAKE_BINARY_DIR}/third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(${QWR_THIRD_PARTY}/spdlog
  ${CMAKE_BINARY_DIR}/third_party/spdlog EXCLUDE_FROM_ALL)

add_library(qwr_utf8proc STATIC ${QWR_THIRD_PARTY}/utf8proc/utf8proc.c)
target_include_directories(qwr_utf8proc PUBLIC ${QWR_THIRD_PARTY})
target_compile_definitions(qwr_utf8proc PUBLIC UTF8PROC_STATIC)

# Explicitly NO rocblas / hipblaslt / MIOpen: every GEMM is ours.
