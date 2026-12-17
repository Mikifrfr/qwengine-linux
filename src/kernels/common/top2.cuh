// Greedy top-2 key shared by the lm_head chunk epilogue and the verify/accept tail.
//
// `top2_order_key(value, id)` packs an FP32 score and its vocabulary id into one u64 so that a
// plain integer max is the exact greedy argmax of step_greedy_verify_accept (highest value, ties
// to the lower id). Keeping the same key on both sides lets the head write 128-column chunk
// maxima and the verifier merge them without you ever materializing the FP32 logits row: max is
// associative, so the merged top-1/top-2 equal the full-row reduction bit for bit.
#pragma once

#include <cstdint>

namespace qwr::kernels {

__device__ __forceinline__ unsigned long long top2_order_key(float value, std::int32_t id) {
    const std::uint32_t f = __float_as_uint(value);
    const std::uint32_t o = (f & 0x80000000u) ? ~f : (f | 0x80000000u);
    return (static_cast<unsigned long long>(o) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - std::uint32_t(id));
}

__device__ __forceinline__ std::int32_t top2_key_id(unsigned long long key) {
    return std::int32_t(0xFFFFFFFFu - std::uint32_t(key & 0xFFFFFFFFu));
}

__device__ __forceinline__ float top2_key_value(unsigned long long key) {
    const std::uint32_t o = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t f = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(f);
}

// Insert `key` into a descending top-2 pair (best >= second).
__device__ __forceinline__ void top2_push(unsigned long long& best, unsigned long long& second,
                                          unsigned long long key) {
    if (key > best) {
        second = best;
        best   = key;
    } else if (key > second) {
        second = key;
    }
}

// Merge the pairs held by all 32 lanes. Every lane of the wave must call this.
__device__ __forceinline__ void top2_wave(unsigned long long& best, unsigned long long& second) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long other_best   = __shfl_xor(best, off);
        const unsigned long long other_second = __shfl_xor(second, off);
        top2_push(best, second, other_best);
        top2_push(best, second, other_second);
    }
}

}  // namespace qwr::kernels
