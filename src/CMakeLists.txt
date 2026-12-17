# src/CMakeLists.txt -- dispatches only; every directory owns its own target list.
#
# Order matters: kernels link qwr_core, model links kernels, engine links model, serve links
# engine (when it exists).
add_subdirectory(core)
add_subdirectory(io)
add_subdirectory(text)
add_subdirectory(kernels)
add_subdirectory(model)
add_subdirectory(engine)
add_subdirectory(serve)
