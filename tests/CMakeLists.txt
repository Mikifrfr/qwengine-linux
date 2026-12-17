# tests -- unit, numerical, bit-exactness and host text/CLI suites.
set(QWR_TEST_ENV "PATH=${QWR_HIP_BIN_DIR}:$ENV{PATH}")

add_executable(test_gguf test_gguf.cpp)
qwr_cxx_target(test_gguf)
qwr_internal_includes(test_gguf)
target_link_libraries(test_gguf PRIVATE qwr_io spdlog::spdlog)
target_compile_definitions(test_gguf PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")
add_test(NAME gguf COMMAND test_gguf)
set_tests_properties(gguf PROPERTIES ENVIRONMENT "${QWR_TEST_ENV}" TIMEOUT 600)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwr_cxx_target(test_text_and_spec)
qwr_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE qwr_serve_protocol spdlog::spdlog)
target_compile_definitions(test_text_and_spec PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")
if(EXISTS ${PROJECT_SOURCE_DIR}/src/engine/speculation.h)
  target_compile_definitions(test_text_and_spec PRIVATE QWR_TEST_SPECULATION=1)
  target_link_libraries(test_text_and_spec PRIVATE qwr_engine)
endif()
add_test(NAME text_and_spec COMMAND test_text_and_spec)
set_tests_properties(text_and_spec PROPERTIES ENVIRONMENT "${QWR_TEST_ENV}" TIMEOUT 120)

# Wave-2 owners drop tests/test_*.cpp (or .cu) here and get a target + CTest entry with no CMake
# edit. Everything is linked so a test can reach any subsystem; static archives only pull what
# the test actually uses.
file(GLOB _qwr_extra_tests CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cu)
list(REMOVE_ITEM _qwr_extra_tests
  ${CMAKE_CURRENT_SOURCE_DIR}/test_gguf.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/test_text_and_spec.cpp)
foreach(_src ${_qwr_extra_tests})
  get_filename_component(_name ${_src} NAME_WE)
  add_executable(${_name} ${_src})
  if(_src MATCHES "\\.cu$")
    qwr_hip_target(${_name})
  else()
    qwr_cxx_target(${_name})
  endif()
  qwr_internal_includes(${_name})
  target_link_libraries(${_name} PRIVATE
    qwr_model qwr_kernels qwr_engine qwr_serve qwr_io qwr_text qwr_serve_protocol
    spdlog::spdlog Threads::Threads)
  target_compile_definitions(${_name} PRIVATE QWR_MODELS_DIR="${QWR_MODELS_DIR}")
  add_test(NAME ${_name} COMMAND ${_name})
  set_tests_properties(${_name} PROPERTIES ENVIRONMENT "${QWR_TEST_ENV}" TIMEOUT 600)
endforeach()
