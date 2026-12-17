// EXL3 trellis strip decode -- two-window field reader (ORDER III ATOMIC, QWR_W12_OV2_TRELLIS_MOE).
//
// The canonical two-word reader (exl3_mcg.cuh: lane_states_pair / lane_frags_pair) keeps the lane's
// eight 16-bit states in one right-aligned 32-bit window `lo` (field bits 0..31) plus `hi` (field
// bits 32..), and every state whose 16-bit window crosses bit 32 pays a second funnel plus a mask:
//
//     s[j] = off + 16 <= 32 ? (lo >> off) & 0xffff
//                           : u32(((u64(hi) << 32) | u64(lo)) >> off) & 0xffff
//
// with off = (7 - j) * bits. For bits = 4 that hits j = 0, 1, 2 and for bits = 3 it hits j = 0, 1,
// which is the bulk of the per-tile VALU count the 3/4-bit expert strips spend on state extraction.
//
// This header keeps TWO overlapping right-aligned windows instead:
//
//     lo  = field bits  0..31     (the canonical window)
//     mid = field bits 16..47     (one constant-shift funnel off hi:lo)
//
// Every state then satisfies exactly one of off + 16 <= 32 (read lo) or off >= 16 (read mid), so
// state extraction is two funnels + eight constant shift+mask (v_bfe_u32) for bits 3 and 4, and
// one funnel + eight masks for bits 2 -- one window materialisation per tile instead of one funnel
// per straddling state. Values are identical to exl3_mcg.cuh field_state:
//
//     mid >> (off - 16) == field >> off        (field bits [off, off+16) all live in mid)
//     ubfe(x, o, 16)     == (x >> o) & 0xffff
//
// and the codebook (mcg_2_perm: one multiply + one v_lop3_b32 per state, one v_perm_b32 pair per
// half2, one v_pk_add_f16) is exl3_mcg.cuh's, so every decoded half2 is bit-identical to
// lane_frags_pair. Nothing here changes the trellis layout, the state order, or the fp16 add
// order, so a mixed run (fast decode for the strip bodies, canonical decode everywhere else) still
// produces the same bytes.
#pragma once

#include "kernels/exl3/exl3_mcg.cuh"

#include <cstdint>

namespace qwr::kernels::exl3 {

// Per-<bits> geometry of one lane's field inside a 16x16 tile. The strip-v1 layout puts every tile
// on a 16-byte boundary, so the lane's field (7*bits + 16 contiguous bits) is always inside two
// adjacent words of the tile, and 7*bits + 16 <= 44 for bits <= 4.
template <int bits>
struct trellis_geom {
    static_assert(bits >= 1 && bits <= 4, "ov2 trellis: the two-window reader covers 1..4 bits");
    static constexpr std::int32_t words      = 8 * bits;
    static constexpr std::int32_t field_bits = 7 * bits + 16;
    // Highest state offset is 7*bits; states at off >= 16 read the second window.
    static constexpr bool needs_mid = 7 * bits >= 16;
};

// Word indices of the lane's field inside its tile (cyclic wrap folded into [0, words)) and the
// right-aligning funnel shift. Same expressions as exl3_mcg.cuh lane_field_geom.
template <int bits>
__device__ __forceinline__ void lane_field_geom2(std::int32_t lane, std::int32_t& i0,
                                                 std::int32_t& i1, std::int32_t& sh) {
    constexpr std::int32_t kWords = trellis_geom<bits>::words;
    constexpr std::int32_t kField = trellis_geom<bits>::field_bits;
    const std::int32_t at         = lane * 8 * bits + bits - 16;  // first bit of state j = 7
    const std::int32_t a          = at >> 5;                      // may be -1: wraps into the last word
    sh                            = 64 - (at & 31) - kField;      // >= 0 for bits <= 4
    i0                            = a < 0 ? a + kWords : a;
    i1                            = a + 1 >= kWords ? a + 1 - kWords : a + 1;
}

// The lane's field as two right-aligned 32-bit windows. `mid` is only materialised when some state
// actually needs it (bits >= 3); its funnel has a constant shift of 16, so it is one v_alignbit.
template <int bits>
__device__ __forceinline__ void lane_field_windows(u32 w0, u32 w1, std::int32_t sh, u32& lo,
                                                   u32& mid) {
    constexpr std::int32_t kField = trellis_geom<bits>::field_bits;
    lo                            = u32(((u64(w0) << 32) | u64(w1)) >> sh);
    if constexpr (trellis_geom<bits>::needs_mid) {
        const u32 hi = kField > 32 ? (w0 >> sh) : 0u;  // field bits >= 32
        mid          = u32(((u64(hi) << 32) | u64(lo)) >> 16);
    } else {
        static_cast<void>(kField);
        mid = 0u;
    }
}

// State j of one lane: one constant shift + mask from whichever window holds its window. off is
// (7 - j) * bits, so the two arms are disjoint for the bitrates this reader accepts.
template <int bits, int j>
__device__ __forceinline__ u32 field_state2(u32 lo, u32 mid) {
    constexpr std::int32_t off = (7 - j) * bits;
    if constexpr (off + 16 <= 32) {
        return (lo >> off) & 0xffffu;
    } else {
        static_assert(off >= 16, "ov2 trellis: state must fit one window");
        static_assert(off + 16 <= 48, "ov2 trellis: mid covers field bits 16..47");
        return (mid >> (off - 16)) & 0xffffu;
    }
}

// The lane's eight decoded weights as the four half2 fragments lane_frags_pair produces:
// f[0] = {k 2a, 2a+1} at column g, f[1] = {2a+8, 2a+9} at g, f[2] = {2a, 2a+1} at g+8,
// f[3] = {2a+8, 2a+9} at g+8. Bit-identical to lane_frags_pair for the same (w0, w1, sh).
template <int bits>
__device__ __forceinline__ void lane_frags_fast(u32 w0, u32 w1, std::int32_t sh,
                                                __half2 (&f)[4]) {
    u32 lo, mid;
    lane_field_windows<bits>(w0, w1, sh, lo, mid);
    f[0] = mcg_2_perm(field_state2<bits, 0>(lo, mid), field_state2<bits, 1>(lo, mid));
    f[1] = mcg_2_perm(field_state2<bits, 2>(lo, mid), field_state2<bits, 3>(lo, mid));
    f[2] = mcg_2_perm(field_state2<bits, 4>(lo, mid), field_state2<bits, 5>(lo, mid));
    f[3] = mcg_2_perm(field_state2<bits, 6>(lo, mid), field_state2<bits, 7>(lo, mid));
}

// Same decode from the two windows a caller has already materialised (used when a strip body wants
// to hoist the funnels out of the dot, or to share one window between two decodes).
template <int bits>
__device__ __forceinline__ void lane_frags_fast_from(u32 lo, u32 mid, __half2 (&f)[4]) {
    f[0] = mcg_2_perm(field_state2<bits, 0>(lo, mid), field_state2<bits, 1>(lo, mid));
    f[1] = mcg_2_perm(field_state2<bits, 2>(lo, mid), field_state2<bits, 3>(lo, mid));
    f[2] = mcg_2_perm(field_state2<bits, 4>(lo, mid), field_state2<bits, 5>(lo, mid));
    f[3] = mcg_2_perm(field_state2<bits, 6>(lo, mid), field_state2<bits, 7>(lo, mid));
}

}  // namespace qwr::kernels::exl3
