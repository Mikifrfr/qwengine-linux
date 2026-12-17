// gfx1101 replacement for ext/qwengine/src/kernels/common/l2.cuh.
//
// There is no createpolicy / cache-hint operand on RDNA3 and the Infinity Cache (64 MiB) cannot
// hold a 1.9 GiB per-token weight stream, so no weight hint can help. This header keeps the API
// of the 200+ CUDA call sites, with the policy value as an unused zero:
//   policy<E>()        -> 0
//   ld_stream<E>()     -> non-temporal 16-byte load (streaming weights)
//   cp_async16<E>()    -> plain 16-byte global load + shared store (no cp.async on RDNA3)
//   st16<E>()          -> plain vector store
//   discard_line()     -> no-op
//   prefetch<E>()      -> no-op (early explicit loads replace it)
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels::l2 {

using Vec16 = __attribute__((ext_vector_type(4))) std::uint32_t;

enum class Evict { none, first, normal, last };

template <Evict E>
inline constexpr bool hinted = false;

template <Evict E>
__device__ __forceinline__ std::uint64_t policy() {
    return 0;
}

template <Evict E>
__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    static_cast<void>(pol);
    // RDNA3 has no cache-policy operand on loads; the streaming read is a plain 16 B load.
    return *reinterpret_cast<const uint4*>(p);
}

template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, std::uint64_t pol) {
    static_cast<void>(pol);
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
}

template <Evict E>
__device__ __forceinline__ void st16(void* p, uint4 v, std::uint64_t pol) {
    static_cast<void>(pol);
    *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ void discard_line(const void* line) { static_cast<void>(line); }

template <Evict E>
__device__ __forceinline__ void prefetch(const void* p) {
    static_cast<void>(p);
}

}  // namespace qwr::kernels::l2
