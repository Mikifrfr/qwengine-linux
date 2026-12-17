# src/kernels/moe -- Qwen4-35B-A3B routed-expert kernels.
# Sources: moe.h, moe_quant.h, moe_tables.h, moe_dot.cuh, moe_route.cu, moe_decode.cu, moe_prefill.cu
qwr_kernel_area(moe)

# Optional device bitcode override for non-standard ROCm layouts.
if(TARGET qwr_kernels_moe)
  get_target_property(_qwr_moe_type qwr_kernels_moe TYPE)
  if(NOT _qwr_moe_type STREQUAL "INTERFACE_LIBRARY" AND DEFINED QWR_HIP_DEVICE_LIB_DIR)
    target_compile_options(qwr_kernels_moe PRIVATE
      --rocm-device-lib-path=${QWR_HIP_DEVICE_LIB_DIR})
  endif()
endif()
