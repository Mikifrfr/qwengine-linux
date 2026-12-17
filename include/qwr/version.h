#pragma once

// Single source of truth for the binary version string. The CMake project version and this
// header are kept in sync by hand (it changes rarely and vendored tools dislike generated
// headers in public include roots).
#define QWR_VERSION_MAJOR 0
#define QWR_VERSION_MINOR 1
#define QWR_VERSION_PATCH 0
#define QWR_VERSION_STRING "0.1.0"
#define QWR_TARGET_ARCH "gfx1101"
#define QWR_PRODUCT_NAME "qwengine-linux"
