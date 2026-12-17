# src/text -- 4,202 LOC of portable C++20, ported verbatim (namespace qwr).
#
# qwr_unicode: utf8proc-backed helpers shared with the vendored llama-jinja runtime.
add_library(qwr_unicode STATIC
  unicode.cpp
  ${QWR_THIRD_PARTY}/utf8proc/utf8proc.c)
qwr_cxx_target(qwr_unicode)
qwr_internal_includes(qwr_unicode)
target_compile_definitions(qwr_unicode PUBLIC UTF8PROC_STATIC)
target_include_directories(qwr_unicode PUBLIC ${QWR_THIRD_PARTY})

# llama-jinja (third_party target ninfer_jinja) uses text/unicode.h and nlohmann/json.hpp.
target_include_directories(ninfer_jinja PRIVATE
  ${PROJECT_SOURCE_DIR}/src ${QWR_THIRD_PARTY})
target_link_libraries(ninfer_jinja PRIVATE qwr_unicode qwr_json)
# llama-jinja is POSIX-flavoured (localtime_r); force-include the one shim it needs.
if(WIN32)
  target_compile_options(ninfer_jinja PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/win32_compat.h)
endif()

add_library(qwr_text STATIC
  jinja.cpp
  tokenizer.cpp
  chat_template.cpp
  prompt_layout.cpp
  tool_call_parser.cpp
  output_session.cpp
  prompt_lookup.cpp
  frontend.cpp)
qwr_cxx_target(qwr_text)
qwr_internal_includes(qwr_text)
target_include_directories(qwr_text PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${QWR_THIRD_PARTY})
target_link_libraries(qwr_text PUBLIC qwr_unicode ninfer_jinja qwr_json Threads::Threads)
