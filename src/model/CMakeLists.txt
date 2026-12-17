# src/model -- frozen split (Q4 blueprint §5.5). QR2 owns config/weights, QR6 owns the rest.
# Sources are picked up automatically as the owners land them.

qwr_auto_library(qwr_model_weights config.cpp weights.cpp exl3_weights.cpp)
qwr_link_public(qwr_model_weights qwr_core qwr_io qwr_text qwr_kernels)

qwr_auto_library(qwr_model_runtime
  state.cpp workspace.cpp forward.cpp runtime.cpp step_graph.cpp step_kernels.cu kv_cache.cpp)
qwr_link_public(qwr_model_runtime qwr_model_weights qwr_kernels)

add_library(qwr_model INTERFACE)
target_link_libraries(qwr_model INTERFACE qwr_model_weights qwr_model_runtime)
