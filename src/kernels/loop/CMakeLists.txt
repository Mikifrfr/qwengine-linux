qwr_kernel_area(loop)

# The recurrent-depth loop area is opt-in (root option QWR_ENABLE_LOOP). When it is built, the QR5
# acceptance test also exercises loop_ops: the switch travels as an interface definition because
# tests/CMakeLists.txt is owned by another builder and globs test_qsa.cpp unconditionally.
if(TARGET qwr_kernels_loop)
  target_compile_definitions(qwr_kernels_loop INTERFACE QWR_TEST_LOOP_OPS=1)
endif()
