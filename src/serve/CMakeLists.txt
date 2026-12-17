# src/serve -- OpenAI-compatible wire protocol over the Engine. 96% portable; only the socket
# keep-alive block differs on Win32 (http_transport_win.cpp).
#
# qwr_serve_protocol is engine-independent: options, request parsing/validation, OpenAI JSON,
# translation, transport and app helpers. Tests and the stub server link it.
add_library(qwr_serve_protocol STATIC
  cli_common.cpp
  serve_options.cpp
  request_validation.cpp
  openai_common.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  translate.cpp
  generation_outcome.cpp
  http_transport_win.cpp
  app_support.cpp)
qwr_cxx_target(qwr_serve_protocol)
qwr_internal_includes(qwr_serve_protocol)
target_include_directories(qwr_serve_protocol PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${QWR_THIRD_PARTY})
target_link_libraries(qwr_serve_protocol
  PUBLIC qwr_text Threads::Threads qwr_json qwr_httplib spdlog::spdlog)
if(WIN32)
  target_link_libraries(qwr_serve_protocol PUBLIC ws2_32)
endif()

# qwr_serve: HTTP server + generation service over the real Engine. The static archive builds even
# while qwr_engine is a Wave-1 placeholder (archives do not resolve symbols); apps/serve links the
# standalone stub until QR6 attaches the Engine.
add_library(qwr_serve STATIC
  generation_service.cpp
  http_server.cpp
  openai_chat_http.cpp)
qwr_cxx_target(qwr_serve)
qwr_internal_includes(qwr_serve)
target_link_libraries(qwr_serve PUBLIC qwr_serve_protocol qwr_engine)
