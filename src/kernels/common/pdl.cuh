#pragma once
// Frozen PDL shim (Q4 blueprint §5.2). gfx1101 has no programmatic dependent launch, so the 30
// upstream pdl_* call sites compile unchanged as no-ops: ordering is already enforced by the
// stream, and the overlap is recovered with fused kernels and 2-stream event prefetch.
//
// QR2 owns every other file in this directory; this header is landed by QR1 as ABI.
namespace qwr::kernels {

__device__ __forceinline__ void pdl_trigger() {}
__device__ __forceinline__ void pdl_wait() {}

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* p) {
    return p;
}

__device__ __forceinline__ int pdl_load_settled(const int* p) {
    return *reinterpret_cast<const volatile int*>(p);
}

} // namespace qwr::kernels
