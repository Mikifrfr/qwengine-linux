# src/io -- GGUF v3 reader, Win32 positional I/O, IQ4_NL PLE engram store.
add_library(qwr_io STATIC
  gguf.cpp
  pread_win.cpp
  ple_store.cpp
  safetensors.cpp)
qwr_hip_target(qwr_io)
qwr_internal_includes(qwr_io)
target_link_libraries(qwr_io PUBLIC qwr_core)
