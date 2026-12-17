# cmake/hip.cmake -- one toolchain for C, C++ and HIP (the ROCm clang), one ABI.

# HIP device code flags. Kept as a real CMake list: "-mllvm -amdgpu-early-inline-all=true"
# must reach clang as two argv entries.
set(QWR_HIP_FLAGS
  -O3
  -fno-gpu-rdc
  -Wno-unused-command-line-argument
  -Wno-deprecated-declarations
  -Wno-unused-parameter
  -mllvm
  -amdgpu-early-inline-all=true)

# Host (C++) compile flags for the same clang.
set(QWR_CXX_FLAGS
  -O3
  -Wno-unused-command-line-argument
  -Wno-unused-parameter
  -Wno-deprecated-declarations
  -Wno-missing-field-initializers
  -Wno-unused-but-set-variable)

# ---------------------------------------------------------------------------
# QWR_RDNA3_TURBO (opt-in, default OFF): ISA-level turbo for gfx1101 + host.
#
# Arithmetic-neutral by construction. Nothing here permits reassociation or
# approximate math (-ffast-math / -funsafe-math-optimizations are never passed),
# and -ffp-contract=off keeps the FMA-free rounding of the plain -O3 build
# (baseline has no x86 FMA enabled, so no contraction happens today either).
# Result: the 0/96 golden token stream is unchanged.
#
# Host: -march/-mtune=<QWR_HOST_MARCH>. On this box that is AVX2/BMI2/FMA seen
#       by PLE hashing, router/CPU dispatch and the serving path.
# Device (AMD clang 23.0.0git, gfx1101/wave32): instruction-selection and
#       scheduling peepholes only --
#         -amdgpu-enable-vopd          RDNA3 VALU dual-issue packing
#         -amdgpu-enable-merge-m0      merge/hoist M0 register inits
#         -amdgpu-remove-redundant-endcf
#         -amdgpu-scalarize-global-loads  provably-uniform loads -> s_load
#       All five names verified present in this clang via
#       `clang++ -cc1 -mllvm -help-hidden`.
# Deliberately rejected: -amdgpu-waves-per-eu (occupancy/VGPR spill cliff on
# kernels whose register pressure is already tuned), -amdgpu-kernarg-preload
# (changes kernel-descriptor metadata + launch path for ~0 gain), and every
# flag that can touch FP32 rounding.
# ---------------------------------------------------------------------------
if(QWR_RDNA3_TURBO)
  # NOTE on plumbing: clang needs one "-mllvm" per backend option and one
  # "-Xarch_host" per host-only flag, but target_compile_options() de-duplicates
  # identical options. Going through it would collapse the repeats and leave
  # "-amdgpu-...=true" as a bare unknown clang argument. CMAKE_HIP_FLAGS is a
  # raw command-line string, so the pairs survive verbatim; QWR_CXX_FLAGS stays
  # a normal list because all of its tokens are unique.
  set(_qwr_hip_turbo "")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    list(APPEND QWR_CXX_FLAGS -march=${QWR_HOST_MARCH} -mtune=${QWR_HOST_MARCH})
    # A HIP TU is compiled by two cc1 passes; -Xarch_host keeps the host ISA
    # flags out of the amdgcn pass (the device never sees -march=native).
    string(APPEND _qwr_hip_turbo " -Xarch_host -march=${QWR_HOST_MARCH}")
  else()
    message(WARNING "qwr: QWR_RDNA3_TURBO host -march=${QWR_HOST_MARCH} skipped on "
      "'${CMAKE_SYSTEM_PROCESSOR}' (x86-64 only)")
  endif()
  list(APPEND QWR_CXX_FLAGS -ffp-contract=off)
  string(APPEND _qwr_hip_turbo " -Xarch_host -ffp-contract=off")

  # gfx1101 / LLVM 23 device peepholes (see block comment above).
  string(APPEND _qwr_hip_turbo " -mllvm -amdgpu-enable-vopd=true")
  string(APPEND _qwr_hip_turbo " -mllvm -amdgpu-enable-merge-m0=true")
  string(APPEND _qwr_hip_turbo " -mllvm -amdgpu-remove-redundant-endcf=true")
  string(APPEND _qwr_hip_turbo " -mllvm -amdgpu-scalarize-global-loads=true")

  # Per-build A/B escape hatches: space-separated, no blank space inside a flag.
  if(QWR_RDNA3_EXTRA_HOST_FLAGS)
    separate_arguments(_qwr_host_extra NATIVE_COMMAND "${QWR_RDNA3_EXTRA_HOST_FLAGS}")
    list(APPEND QWR_CXX_FLAGS ${_qwr_host_extra})
    foreach(_qwr_f IN LISTS _qwr_host_extra)
      string(APPEND _qwr_hip_turbo " -Xarch_host ${_qwr_f}")
    endforeach()
  endif()
  if(QWR_RDNA3_EXTRA_DEVICE_FLAGS)
    string(APPEND _qwr_hip_turbo " ${QWR_RDNA3_EXTRA_DEVICE_FLAGS}")
  endif()

  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS}${_qwr_hip_turbo}")
  message(STATUS "qwr: QWR_RDNA3_TURBO=ON  host=-march=${QWR_HOST_MARCH} fp-contract=off  "
    "dev=[vopd,m0,endcf,scalar-loads]")
endif()

function(qwr_hip_target target)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${QWR_HIP_FLAGS}>)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QWR_CXX_FLAGS}>)
  set_target_properties(${target} PROPERTIES HIP_SEPARABLE_COMPILATION OFF)
endfunction()

function(qwr_cxx_target target)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QWR_CXX_FLAGS}>)
endfunction()

function(qwr_internal_includes target)
  get_target_property(_qwr_inc_type ${target} TYPE)
  if(_qwr_inc_type STREQUAL "INTERFACE_LIBRARY")
    target_include_directories(${target} INTERFACE
      ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${QWR_THIRD_PARTY})
  else()
    target_include_directories(${target} PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
      ${QWR_THIRD_PARTY})
    # Public include root so downstream owners can include "core/...", "io/...", "serve/...".
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR}/include)
  endif()
endfunction()

# A kernel area (src/kernels/<area>) builds every .cpp/.cu it currently contains. Before the
# owner lands sources it is an INTERFACE placeholder, so `cmake` stays green in Wave 1 and the
# owner can simply drop files in (CONFIGURE_DEPENDS re-globs on the next build).
function(qwr_kernel_area area)
  file(GLOB _qwr_area_sources CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/*/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/*/*.cu)
  if(_qwr_area_sources)
    foreach(_qwr_src ${_qwr_area_sources})
      if(_qwr_src MATCHES "\\.cu$")
        set_source_files_properties("${_qwr_src}" PROPERTIES LANGUAGE HIP)
      endif()
    endforeach()
    add_library(qwr_kernels_${area} STATIC ${_qwr_area_sources})
    qwr_hip_target(qwr_kernels_${area})
    qwr_internal_includes(qwr_kernels_${area})
    target_link_libraries(qwr_kernels_${area} PUBLIC qwr_core)
  else()
    add_library(qwr_kernels_${area} INTERFACE)
    qwr_internal_includes(qwr_kernels_${area})
    message(STATUS "qwr: kernels/${area} is a Wave-1 stub (no sources yet)")
  endif()
endfunction()

# Link a target's consumers regardless of whether it is STATIC or an INTERFACE placeholder.
function(qwr_link_public target)
  get_target_property(_qwr_type ${target} TYPE)
  if(_qwr_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} PUBLIC ${ARGN})
  endif()
endfunction()

# Build a STATIC library from the listed sources that exist, or an INTERFACE placeholder when
# the directory is still a Wave-1 stub. This lets QR2..QR6 drop sources into their directory
# without editing CMake, and keeps `cmake` green before they do.
function(qwr_auto_library target)
  set(_existing "")
  foreach(src ${ARGN})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
      list(APPEND _existing ${src})
    endif()
  endforeach()
  if(_existing)
    foreach(_qwr_src ${_existing})
      if(_qwr_src MATCHES "\\.cu$")
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/${_qwr_src}" PROPERTIES LANGUAGE HIP)
      endif()
    endforeach()
    add_library(${target} STATIC ${_existing})
    qwr_hip_target(${target})
    qwr_internal_includes(${target})
  else()
    add_library(${target} INTERFACE)
    qwr_internal_includes(${target})
    message(STATUS "qwr: ${target} is a Wave-1 stub (no sources yet)")
  endif()
endfunction()
