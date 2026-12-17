# src/core -- HIP device layer, arenas, graph capture, Win32 host memory, dtype/tensor views.
add_library(qwr_core STATIC
  device.cpp
  arena.cpp
  graph.cpp
  host_memory.cpp
  dtype.cpp
  tensor.cpp
  log.cpp)
qwr_hip_target(qwr_core)
qwr_internal_includes(qwr_core)
target_link_libraries(qwr_core PUBLIC qwr_hip qwr_json spdlog::spdlog)
