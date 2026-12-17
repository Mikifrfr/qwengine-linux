// Port of ext/qwengine/src/kernels/common/memory.cuh to HIP.
//
// The CUDA original also carried cp.async, cache policies, discards and prefetches. gfx1101 has no
// cp.async equivalent, so the async surface is gone; what remains is the vector load/store pair
// every kernel uses. Routing through these two helpers keeps the 16-byte access pattern explicit.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

enum class Cache { ca, cg };

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}

template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

// Streaming load for weights read exactly once per step. The Infinity Cache cannot hold the
// stream, so the hint buys nothing on gfx11; this stays a read-only 16 B load.
template <class V, class T>
__device__ __forceinline__ V load_stream(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

// Shared-memory addressing helper. gfx11 shares one flat address space, so the generic pointer
// is already the LDS address; the helper only exists for call-site parity with the CUDA port.
__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(ptr));
}

}  // namespace qwr::kernels
