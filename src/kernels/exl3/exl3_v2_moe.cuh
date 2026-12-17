// EXL3 v2 half-rate (`mul1`, cb = 2) trellis lane decoder for the routed-expert kernels.
//
// A 2.5 bpw tile (KA = 2) is 16*KA + 8 = 40 uint16 = 20 uint32 words holding the 256 codebook
// states of a bit stream read MSB-first: state p is the 16-bit window that ends at bit
// (p+1)*KA + ((p+1)>>1) (see `half_tile_state` in exl3_mcg.cuh). Lane `l` of a wave owns states
// 8*l .. 8*l+7, i.e. one contiguous 34-bit field of the tile: the window ends are
// e(8*l) = 20*l + 2 and e(8*l+7) = 20*l + 20, so the field spans tile bits [20*l - 14, 20*l + 20)
// and always fits inside two adjacent tile words (the field start offset `o = (20*l - 14) & 31`
// is at most 30, and 30 + 34 = 64). That is the half-rate analogue of the integer-bitrate
// two-word field reader (`lane_field_geom` / `lane_states_pair`): two loads plus one variable
// funnel shift per tile, then constant extracts.
//
// State offsets from the field bottom (state 7 at bit 0): consecutive window ends step by
// KA, KA+1 alternating, starting with +3 between states 0->1, so from the bottom the offsets
// are {s7:0, s6:3, s5:5, s4:8, s3:10, s2:13, s1:15, s0:18}. States 1..7 fit in the field's low
// word; state 0 straddles bit 32 and takes the two top field bits from the first word. All
// eight values are bit-identical to `half_tile_state<2>`; the four decoded half2 fragments use
// `mul1_2` and keep the lane_frags fragment order ({2a,2a+1}@g, {2a+8,2a+9}@g, then @g+8).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/exl3/exl3_mcg.cuh"

namespace qwr::kernels::exl3 {

// 2.5 bpw half-rate tile: 16*KA + 8 uint16 = 4*(2*KA + 1) uint32 words (20 for KA = 2).
template <int KA>
inline constexpr std::int32_t half_tile_words_v = 4 * (2 * KA + 1);

// Word indices of the lane's 34-bit field inside its tile (wrap folded into [0, words)) and the
// right-aligning funnel shift, all loop-invariant for a given lane. Only KA = 2 is instantiated:
// it is the v2 expert bitrate, and its field is the one that provably fits a word pair.
template <int KA = 2>
__device__ __forceinline__ void half_lane_geom(std::int32_t lane, std::int32_t& i0,
                                               std::int32_t& i1, std::int32_t& sh) {
    static_assert(KA == 2, "half_lane_geom: the two-word field is proven for KA = 2 only");
    constexpr std::int32_t kWords = half_tile_words_v<KA>;
    constexpr std::int32_t kField = 34;  // (e(8l+7) - e(8l)) + 16 = 18 + 16
    const std::int32_t fs         = 20 * lane - 14;  // first field bit = e(8*lane) - 16
    const std::int32_t a          = fs >> 5;         // may be -1: the field wraps the tile
    sh                            = 64 - (fs & 31) - kField;
    i0                            = a < 0 ? a + kWords : a;
    i1                            = a + 1 >= kWords ? a + 1 - kWords : a + 1;
}

// The lane's eight `mul1` states from the two words that hold its field, as four half2 fragments
// in lane_frags order. `lo` holds field bits 0..31, `hi` only the top two (state 0's bits
// 30..31 land at field bits 32..33).
__device__ __forceinline__ void half_frags_pair(u32 w0, u32 w1, std::int32_t sh,
                                                __half2 (&f)[4]) {
    const u64 pair = (u64(w0) << 32) | u64(w1);
    const u32 lo   = u32(pair >> sh);
    const u32 hi   = w0 >> sh;  // field bits 32..33 (sh <= 30 for KA = 2)
    const u32 s0   = (lo >> 18) | (hi << 14);
    const u32 s1   = (lo >> 15) & 0xffffu;
    const u32 s2   = (lo >> 13) & 0xffffu;
    const u32 s3   = (lo >> 10) & 0xffffu;
    const u32 s4   = (lo >> 8) & 0xffffu;
    const u32 s5   = (lo >> 5) & 0xffffu;
    const u32 s6   = (lo >> 3) & 0xffffu;
    const u32 s7   = lo & 0xffffu;
    f[0]           = mul1_2(s0 & 0xffffu, s1);
    f[1]           = mul1_2(s2, s3);
    f[2]           = mul1_2(s4, s5);
    f[3]           = mul1_2(s6, s7);
}

// Integer-bitrate `mul1` twin of lane_frags_pair (bits <= 4): states from the two-word field
// reader, decoded with mul1_2 instead of mcg_2_perm. Same fragment order. Used for the MTP
// layer's bits = 4 experts.
template <int bits>
__device__ __forceinline__ void lane_frags_pair_mul1(u32 w0, u32 w1, std::int32_t sh,
                                                     __half2 (&f)[4]) {
    u32 s[8];
    lane_states_pair<bits>(w0, w1, sh, s);
    f[0] = mul1_2(s[0], s[1]);
    f[1] = mul1_2(s[2], s[3]);
    f[2] = mul1_2(s[4], s[5]);
    f[3] = mul1_2(s[6], s[7]);
}

}  // namespace qwr::kernels::exl3
