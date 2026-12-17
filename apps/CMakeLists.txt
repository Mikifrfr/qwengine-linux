# apps -- server, benchmark and CLI helper binaries.

add_executable(qwengine-linux cli/main.cpp)
qwr_cxx_target(qwengine-linux)
qwr_internal_includes(qwengine-linux)
target_link_libraries(qwengine-linux PRIVATE qwr_io qwr_core spdlog::spdlog qwr_json)
target_compile_definitions(qwengine-linux PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")

add_executable(qwengine-linux-serve serve/main.cpp)
qwr_cxx_target(qwengine-linux-serve)
qwr_internal_includes(qwengine-linux-serve)
target_link_libraries(qwengine-linux-serve PRIVATE qwr_serve qwr_json spdlog::spdlog)
target_compile_definitions(qwengine-linux-serve PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")

if(QWR_BUILD_BENCH)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/qwengine_bench.cpp)
    add_executable(qwengine-linux-bench bench/qwengine_bench.cpp)
    qwr_cxx_target(qwengine-linux-bench)
    qwr_internal_includes(qwengine-linux-bench)
    target_link_libraries(qwengine-linux-bench PRIVATE qwr_serve_protocol qwr_model Threads::Threads)
    target_compile_definitions(qwengine-linux-bench PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")
  endif()
endif()
