// EXL3 mixture-of-experts: decode/verify (T = 1..16) and eager prefill (T <= 512).
//
// Geometry and slot layout follow kernels/moe/moe.h: 256 routed experts, top-8, hidden 2048,
// inter 512, slot s = t * top_k + k. The routing itself (router logits -> idx/wts/sh_gate) is the
// caller's, exactly as the ggml path keeps moe_route separate.
//
// Decode launches:
//   rot_up  H128(x * suh_gate) and H128(x * suh_up) per expert
//   dedup   (unique expert, slot mask) list
//   up      gate + up GEMV, in-block output transform, SwiGLU -> act
//   rot_dn  H128(act * suh_down) per expert
//   down    down GEMV, in-block output transform -> yrot
//   comb    sum_k w_k * yrot + shared expert + 4-stream GR write
//
// Decode can run up/down as a split-K pair: `up_decode_kernel` / `down_decode_kernel` cover one k
// slice per block and write fp32 partial sums, and `up_reduce_kernel` / `down_reduce_kernel` add
// the slices in a fixed order before the H128 output transform. This covers M = 1..8 (verify
// widths); at M == 1 it replaces 32 / 128 latency-bound blocks with 256 / 512 of them.
//
// Prefill replaces up/down with 16-slot expert-grouped WMMA tiles and reuses the same combine.
#include "kernels/exl3/exl3.h"

#include "kernels/common/math.cuh"
#include "kernels/common/mma_w32.cuh"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/exl3/exl3_mcg.cuh"
#include "kernels/exl3/exl3_trellis.cuh"
#include "kernels/exl3/exl3_v2_moe.cuh"
#include "kernels/moe/moe.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwr::kernels {
namespace {

using exl3::h_bits;
using exl3::u32;

// Routed-expert trellis layout published by the loader (see exl3_trellis_layout in exl3.h).
std::uint32_t g_trellis_layout = kExl3TrellisLayoutUnknown;

constexpr int kHid     = kMoeHidden;   // 2048
constexpr int kInt     = kMoeInter;    // 512
constexpr int kTopK    = kMoeTopK;     // 8
constexpr int kStreams = kMoeStreams;  // 4
constexpr int kStreamH = kMoeStreamHidden;
constexpr int kMaxPrefillTokens = 512;

constexpr int kWarps   = 8;  // one 16-column tile each -> 128 columns
constexpr int kThreads = kWarps * 32;
constexpr int kUpTiles = kInt / 128;  // 4
constexpr int kDnTiles = kHid / 128;  // 16

// Decode split-K: the k reduction of one (expert, 128-column tile) block is split into independent
// CTAs so the two kernels fill the 60 CUs instead of leaving 32 / 128 blocks of latency-bound
// work behind. The slices write fp32 partial sums (no atomics: the reduction kernel adds them in
// fixed slice order) which are summed before the H128 output transform.
//
// The partial layout is slot-addressed for every decode width: [slice][slot][col] (gate/up add a
// leading projection plane). up_part is [2][kUpSlicesMax][kPartSlots][inter] and down_part is
// [kDnSlicesMax][kPartSlots][hidden], fp32. Slot s = t * top_k + k, so kPartTokens = 8 covers the
// widest verify step whose split-K path is enabled (M <= 8); the plane strides below stay
// compile-time even though the live slice count is a runtime knob. kUpSlicesMax = 16 is the
// w6-moe-t1-bw mode-1 plane count (T = 1 grid fill); values only ever move within up_part.
constexpr int kPartTokens  = 8;                 // widest split-K verify step
constexpr int kPartSlots   = kPartTokens * kTopK;  // 64 routed slots in the partial layout
constexpr int kUpSlices    = 8;  // T == 1 default: gate/up k = 2048 -> 256 k, 16 k steps per CTA
constexpr int kDnSlices    = 4;  // T == 1 default: down k = 512 -> 128 k, 8 k steps per CTA
constexpr int kUpSlicesMax = 16;  // compile-time partial-buffer plane bound (env knob <= this;
                                  // w6-moe-t1-bw mode 1 uses all 16)
constexpr int kDnSlicesMax = 8;   // compile-time partial-buffer plane bound (env knob <= this)
constexpr int kTkUpSlices  = 4;  // M in 2..8 default: split the 128 k steps four ways
constexpr int kTkDnSlices  = 2;  // M in 2..8 default: split the 32 k steps two ways

// ------------------------------------------------- w4-moefuse-b: fused small-MoE path (M = 1..4)
// QWR_MOE_FUSE_T1 folds the tail of the split-K expert pass into the last k-slice CTA: that CTA
// sums the slice partials in the same fixed order up_reduce_kernel / down_reduce_kernel use, runs
// the H128/svh/SwiGLU epilogue with the activation still in its registers, and -- for the up pass
// -- immediately applies the down-input rotation (H128(act * suh_down)) into a dedicated fp16
// buffer. The SwiGLU activation therefore never round-trips through global memory between the
// epilogue and the rotation, and the up_reduce / rot_down / down_reduce launches disappear.
//
// The GEMV body, slot mask, slice geometry and per-lane dot order are the split kernels' code, so
// the fused result is bit-identical to the split block (tests/test_exl3.cpp [4b]). M = 5..8 joins
// the same pass only under QWR_W12_MB_MOE_DEDUP (kFuseDedupTokens below); without that flag this
// one dispatches only M <= kFuseMaxTokens and falls back to the master path for any shape it does
// not serve (bits > 4, single-slice geometry).
constexpr int kFuseMaxTokens = 4;
// QWR_W12_MB_MOE_DEDUP (default OFF): the same fused expert-coalesced pass widened to the whole
// T = 2..8 verify width. It is the identical body (uniq[] work list, one gate/up/down weight read
// per active expert, every masked token dotted in registers, last-slice winner epilogue), only the
// Tokens unroll grows to 8, so no routed slot reaches the split-K partial round trip at M = 5..8.
// kt order, the per-tile fdot2 order and the ascending-slice reduction are untouched, hence the
// output is bit-identical to the kFuseMaxTokens path. Default OFF leaves the master dispatch as is.
constexpr int kFuseDedupTokens = 8;
static_assert(kFuseDedupTokens <= kWarps, "fused winner: one warp per masked slot");
constexpr int kFuseUpCtr     = kUpTiles * kMoeSlots;                    // up counters: [y][tile]
constexpr int kFuseDnCtr     = kDnTiles * kMoeSlots;                    // down counters: [y][tile]
constexpr int kFuseCtrCount  = kFuseUpCtr + kFuseDnCtr;

// Host-side handoff from exl3_moe_up_decode to exl3_moe_down_combine_decode. The two entry points
// are always called back-to-back on one stream (model/forward.cpp), so the down call can trust the
// up call's choice; a fallback on either side keeps both sides on the master path.
bool g_fuse_up_ran = false;

// w6-moe-t1-bw: the T=1 bandwidth pass runs the up projection in exl3_moe_up_decode and the down
// projection in exl3_moe_down_combine_decode, so the down call reuses the up call's slice choice.
bool g_t1_bw_up_ran   = false;
int g_t1_bw_dn_slices = 0;

// EXL3 v2 fast MoE handoff: the fast up pass (T = 1 writes the down-input rotation into ws.xr_dn;
// the batched verify path writes ws.act and leaves the work list in ws.uniq/uniq_mask/uniq_n) so
// the down call must know to take the fast down path.
bool g_v2f_up_ran = false;
bool g_v2f_rot_dn_ran = false;

bool v2f_rot_dn_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_V2F_ROT_DN");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool fuse_t1_enabled() {
    const char* v = std::getenv("QWR_MOE_FUSE_T1");
    return v != nullptr && std::atoi(v) != 0;
}

// Task flag: true expert-coalesced T = 2..8 verify. On, the fused pass above covers every verify
// width (M = 5..8 gain the Tokens = 8 unroll) and is reachable without QWR_MOE_FUSE_T1. Off, the
// M <= 4 cap and the production launch order are exactly the master ones.
bool mb_moe_dedup_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_W12_MB_MOE_DEDUP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// W12 MTP batched verify: T = 2..4 rows are already deduplicated to one work item per active
// expert by dedup_kernel, and the fused split-K CTA keeps that expert's tile in registers while it
// dots every masked row. The remaining cost is latency, not bytes: D = 2 tiles in flight per
// projection at ~55 GB/s. This deepens only the verify stream (D = 4 at T = 2, D = 3 at T = 3..4)
// so each expert's single weight read runs closer to bandwidth. Default OFF, and the kt/fdot2
// order and the ascending slice sum are untouched, so the result is bit-identical.
bool verify_t4_deep_enabled() {
    static const bool env = [] {
        // QWR_W12_MEGAMTP implies the T = 2..4 verify stream: the MoE side of a wide MTP round is
        // latency-bound (one weight read per expert feeds 2..4 masked rows), so its deepened
        // prefetch is what makes the extra draft columns affordable. Both are default OFF.
        const char* m = std::getenv("QWR_W12_MEGAMTP");
        if (m != nullptr && m[0] != '\0' && std::atoi(m) != 0) return true;
        const char* v = std::getenv("QWR_W12_VERIFYT4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_W12_ASC_MOE_T3_FAST (default OFF): the ORDER III ATOMIC pass over the T = 2..4 verify MoE.
// The routed verify pass is issue-bound, not byte-bound (the trellis decode is ~0.8 B per warp
// instruction), so the two things that actually move it are (a) how many instructions the inner
// k step spends per active slot and (b) how many tiles are in flight behind the decode. Under the
// flag the fused up/down GEMV runs:
//   * a four-tile prefetch window (the deployed T = 2..4 stream keeps D = 3) so a warp has 4 x
//     (gate, up) = 8 tile loads outstanding instead of 6 at the same live-register cost per tile;
//   * the per-slot activation row offset hoisted into a single VGPR (slots[s] * k/2 + a) and the
//     slot loop fully unrolled with a uniform guard, so the row address is one vector add off the
//     kernel-argument base pointer instead of a 64-bit slots[s] * k multiply-add chain that the
//     runtime-bounded `for (s < ns)` loop forces through a dynamically indexed private array.
// Slot order, kt order, the per-tile fdot2 order and the ascending slice sum are untouched, so
// every partial plane and every epilogue value is bit-identical to the deployed path; only the
// prefetch distance and the address arithmetic change. Scope is exactly the fused verify kernel
// at M = 2..4, and unset/0 leaves the master dispatch byte for byte as it is.
bool asc_moe_t3_fast_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_W12_ASC_MOE_T3_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_W12_CITADEL_MTP / QWR_W12_CM1_MOE_SUB6MS (default OFF): CITADEL II pass over the T = 2..4
// verify MoE, on top of the asc_moe_t3_fast champion body. The champion left two things on the
// table that are pure scheduling, not arithmetic:
//   * the activation rows of a masked token are loaded inline at the dot, i.e. *after* the tile
//     decode, so every k tile pays an L1/L2 round trip that nothing covers. Here the N live rows
//     of the tile are staged into VGPRs *before* the decode, so the ~2 x 47 decode ALU ops sit
//     between the load and its consumer;
//   * the token loop is a `break` chain (`for s < ns`), which pins the live-slot count to a
//     runtime value: no load can be hoisted across the token guard and the compiler cannot batch
//     the row loads. Here the CTA's uniform live-slot count selects one of four branchless,
//     fully unrolled dot widths, and each width gets a prefetch window sized to the dot work it
//     leaves (a single live row leaves ~4x less dot per tile, so it wants a deeper window).
// Slot order, kt order, the per-accumulator fdot2 order and the ascending slice sum are
// untouched, so every partial plane and every winner epilogue value is bit-identical to the
// champion path. Only the T = 2..4 fused verify kernel is served; unset/0 leaves the master
// dispatch (and every other width) byte for byte as it is.
bool cm1_moe_sub6ms_enabled() {
    static const bool env = [] {
        const char* m = std::getenv("QWR_W12_CITADEL_MTP");
        if (m != nullptr && m[0] != '\0' && std::atoi(m) != 0) return true;
        const char* v = std::getenv("QWR_W12_CM1_MOE_SUB6MS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_W12_OV2_TRELLIS_MOE (default OFF): ORDER III ATOMIC pass over the T = 2..4 verify MoE on top
// of the Citadel II body (cm1_moe_sub6ms_enabled), and it also selects that body on its own so the
// flag never turns into a no-op when the Citadel flags are unset. Two things change inside the
// fused up/down GEMV, both of them instruction/schedule, never arithmetic:
//   * the per-tile trellis decode is exl3::lane_frags_fast (kernels/exl3/exl3_trellis.cuh): the
//     lane's field is materialised as two overlapping right-aligned windows (lo = field bits 0..31,
//     mid = field bits 16..47) so every one of the eight 16-bit states is a single constant
//     shift+mask. The canonical two-word form pays a second funnel (v_alignbit + mask) for each
//     state that crosses bit 32 -- three of eight at 4 bits, two of eight at 3 bits -- and it keeps
//     the eight extracted states live across the codebook pass. Same states, same mcg_2_perm
//     codebook, same fp16 add order: every half2 is bit-identical to lane_frags_pair.
//   * the refill loads of the rolling window are issued at compile-time offsets ((D + d) * S) in
//     the interior of the k loop. The Citadel II body re-derives each refill index from the clamp
//     `lim = kt_end - 1 - kt`, so a refill carries a min + imul + address add and its address hangs
//     off the loop counter instead of the strip pointer bump; here the clamped form survives only
//     for the last two windows of the slice.
// kt order, slot order, the per-accumulator fdot2 order, the prefetch depth and the ascending
// slice sum are untouched, so every partial plane and every winner epilogue value is bit-identical
// to the Citadel II path. Unset/0 leaves the master dispatch byte for byte as it is.
bool ov2_trellis_moe_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_W12_OV2_TRELLIS_MOE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_SUP_MOE_ONESHOT (default OFF): ORDER III ATOMIC pass over the T = 2..4 verify MoE. The routed
// expert GEMV is not short of arithmetic, it is short of *DRAM request efficiency*: the strip
// reader walks one 16-column tile per warp with two scalar dword loads per lane, so a warp issues
// 64 four-byte requests for the 96-192 bytes of one tile and every k tile is a separate
// narrow request stream. The expert pass therefore streams at a fraction of the dense GEMV rate in
// the very same EXL3 format. Here the CTA stops reading the strip as scattered lane fields and
// stages whole kt chunks into LDS first:
//   * for a fixed 128-column block the strip is contiguous per kt (kExl3TrellisStripTiles tiles of
//     8*bits words), so four kt tiles = one 3-8 KB contiguous span per projection. The CTA fills
//     that span with uint4 loads (16 B per lane, fully coalesced), one span per projection per
//     chunk, and double-buffers the next chunk behind the current chunk's decode+dot;
//   * decoding then reads its two field words out of LDS, where the 32 lanes of a warp hit 24-32
//     distinct words (broadcast/2-way at worst), so the per-tile decode cost is unchanged while
//     the DRAM side sees 16 B/lane bursts instead of 4 B/lane;
//   * the rolling prefetch window disappears (its 4 x D VGPRs go away), so the kernel keeps a
//     small register footprint and the staged activation rows of the Citadel II body are reused
//     verbatim (load_up_rows / moe_dot_up_batch / lane_frags_fast).
// Every partial plane, every winner epilogue value and the slice geometry are the deployed ones:
// same kt order, same slot order, same per-accumulator fdot2 order, same ascending slice sum, same
// up_s slices, so the output is bit-identical to the split/fused path. The flag also asks the down
// pass for the Citadel II staged body (bit-identical, see down_strip_cm1_dispatch), so the whole
// T = 2..4 MoE tail stays on one arithmetic path. M = 2..4 only, strip layout only, bits <= 4 only;
// unset/0 leaves every dispatch byte for byte as master has it.
bool sup_moe_oneshot_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP_MOE_ONESHOT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_SUP2_MOE_DOWN (default OFF): Same Order III ATOMIC pass as QWR_SUP_MOE_ONESHOT, extended to
// the down projection of the T = 2..4 verify MoE. Cycle 1 proved that the routed expert GEMV is
// DRAM-request-limited, not arithmetic-limited: staging a whole kt chunk of the strip into LDS with
// 16-byte per-lane loads and decoding out of LDS beat the scattered two-dword tile reader by
// ~1 ms/rd. The `down` projection (and the staged-body fallback the up flag selects) was left on
// the scalar 4-byte strip reader. Here the down CTA runs the exact same pipeline:
//   * one 8-kt chunk of the (128-column block, k slice) strip is one contiguous span; the CTA fills
//     it with uint4 loads (16 B/lane, fully coalesced) and double-buffers the next chunk behind the
//     current chunk's decode+dot;
//   * the per-tile decode is exl3::lane_frags_fast (two-window field, same eight states and same
//     mcg_2_perm codebook), fed by the staged LDS words;
//   * the activation rows are staged before the decode (load_down_rows) and dotted by the same
//     branchless N-wide moe_dot_down_batch stream, so the fdot2 order is unchanged.
// kt order, slot order, per-accumulator fdot2 order, the partial-plane layout and the ascending
// slice sum are the deployed ones (Repack + Cm1 body), so the output is bit-identical. The flag
// also selects the oneshot up pass (and the staged fallback body) on its own so it never turns
// into a no-op when the Cycle 1 flags are unset. M = 2..4, strip layout, bits <= 4 only; unset/0
// leaves every dispatch byte for byte as it is.
bool sup2_moe_down_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP2_MOE_DOWN");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_SUP9_MOE_DN_S1=1 (default OFF): 1-slice zero-fence, zero-atomic, zero-down_part MoE down
// oneshot kernel for T = 2..6 (16 colblks x ~24 unique experts = 384+ CTAs already saturate 60 CUs).
bool sup9_moe_dn_s1_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP9_MOE_DN_S1");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_W18_EXPERT=1 (default OFF): scheduling/register-pipeline pass over the horizontal
// shared+routed T=4 verify MoE (up_oneshot_horiz_kernel + down_oneshot_s1_horiz_kernel). It does
// not change any k-tile order, FMA order, slice reduction order, partial layout or fence:
//   * the shared-expert CTAs (32 up / 16 down, the only short-grid/last-block CTAs) are packed
//     into the first work slots instead of the tail wave, so they no longer extend the launch;
//   * the routed strip prefetch loads the next LDS chunk into registers before the current chunk's
//     decode+dot and stores it to LDS afterwards, so the global load no longer sits on the LDS
//     store before the current chunk can execute;
//   * the routed up epilogue drops the dead `act` store when SUP12_GR_NOWRITE is on (down reads
//     xr_dn directly).
// Same blocks, same work, same arithmetic; unset/0 leaves the master horizontal path untouched.
bool w18_expert_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_W18_EXPERT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_SUP11_MOE_UP_S1=1 (default OFF): 1-slice zero-fence, zero-atomic, zero-up_part MoE up
// oneshot kernel (4 colblks x ~25 unique experts = 100+ CTAs, 8 KB LDS via kKtc=2 + union).
bool sup11_moe_up_s1_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP11_MOE_UP_S1");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool sup12_rot_dedup_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP12_ROT_DEDUP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool sup12_combine_64_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP12_COMBINE_64");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool sup12_gr_nowrite_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP12_GR_NOWRITE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool c14_moe_regpipe_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_C14_MOE_REGPIPE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

bool c14_moe_dn4_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_C14_MOE_DN4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

__device__ __forceinline__ void moe_sh_dword_words(u32 w0, u32 w1, u32 w2, int qsh, u32 (&f)[3]) {
    const bool hi = qsh >= 32;
    const int sh  = qsh & 31;
    const u32 h0  = hi ? w0 : w1;
    const u32 l0  = hi ? w1 : w2;
    const u32 h1  = hi ? 0u : w0;
    const u32 l1  = hi ? w0 : w1;
    f[0] = __builtin_amdgcn_alignbit(h0, l0, sh);
    f[1] = __builtin_amdgcn_alignbit(h1, l1, sh);
    f[2] = hi ? 0u : (w0 >> sh);
}

template <int bits>
__device__ __forceinline__ void moe_sh_dword_frags(const u32 (&f)[3], __half2 (&h)[4]) {
    u32 s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int off = j * bits;
        u32 v;
        if (off + 16 <= 32) {
            v = (f[0] >> off) & 0xffffu;
        } else if (off < 32) {
            v = __builtin_amdgcn_alignbit(f[1], f[0], off) & 0xffffu;
        } else if (off + 16 <= 64) {
            v = (f[1] >> (off - 32)) & 0xffffu;
        } else if (off < 64) {
            v = __builtin_amdgcn_alignbit(f[2], f[1], off - 32) & 0xffffu;
        } else {
            v = (f[2] >> (off - 64)) & 0xffffu;
        }
        s[7 - j] = v;
    }
    h[0] = exl3::mcg_2_perm(s[0], s[1]);
    h[1] = exl3::mcg_2_perm(s[2], s[3]);
    h[2] = exl3::mcg_2_perm(s[4], s[5]);
    h[3] = exl3::mcg_2_perm(s[6], s[7]);
}

__device__ __forceinline__ std::uint32_t moe_sh_pack2(std::uint16_t lo, std::uint16_t hi) {
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

bool c14_moe_prefill_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_C14_MOE_PREFILL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// ------------------------------------------------------- w6-moe-t1-bw: bandwidth-first T=1 pass
// QWR_MOE_T1_BW (default off, T = 1 only) replaces rot_up + up_fused_decode_kernel with one pass
// whose grid is one CTA per (unique expert, 128-column block, k slice) and whose k range is a
// single contiguous strip range with a compile-time tile count:
//
//   * the CTA's H128(x * suh_gate) and H128(x * suh_up) chunk is computed in-block (one warp per
//     projection/chunk, `rotate_chunk`) into LDS, so the rot_up launch, its 64 KB xr write and the
//     four redundant xr reads per chunk disappear; the GEMV activation reads become LDS reads;
//   * the k loop is the same rolling four-tile window as up_strip_loop but with the per-tile
//     clamp peeled (Kt is a template constant) and the four refill loads of a window issued as one
//     vmcnt batch before the first decode that can consume them;
//   * the last-arrival window (one atomicInc per (expert, column block)) still sums the k-slice
//     partials in ascending slice order and keeps the SwiGLU activation in registers for the
//     down-input rotation, so the epilogue is bit-identical to the fused path for the same
//     slice geometry.
//
// Mode 1 (QWR_MOE_T1_BW=1) uses 16 up / 8 down slices: 512 / 1024 CTAs instead of 256 / 512
// (the T=1 up grid only covers ~2.1 CTA waves at 122 VGPR, so filling the wave slots is the
// measured lever), at +2 MiB of up_part planes. The FP32 slice regroup is deterministic but not
// bit-identical to the deployed 8/4 geometry. Mode 2 (QWR_MOE_T1_BW=2) keeps 8 / 4 slices and
// therefore reproduces the deployed path bit for bit, so a zero-token-drift A/B is available.
constexpr int kT1BwUpSlicesFast  = 16;  // 128 k tiles / 16 = 8 tiles per CTA (one 128-k chunk)
constexpr int kT1BwUpSlicesExact = 8;   // 128 k tiles / 8 = 16 tiles per CTA (two chunks)
constexpr int kT1BwDnSlicesFast  = 8;   // 32 k tiles / 8 = 4 tiles per CTA
constexpr int kT1BwDnSlicesExact = 4;   // 32 k tiles / 4 = 8 tiles per CTA
constexpr int kT1BwUpKtFast      = 128 / kT1BwUpSlicesFast;   // 8
constexpr int kT1BwUpKtExact     = 128 / kT1BwUpSlicesExact;  // 16
constexpr int kT1BwDnKtFast      = 32 / kT1BwDnSlicesFast;    // 4
constexpr int kT1BwDnKtExact     = 32 / kT1BwDnSlicesExact;   // 8
static_assert(kT1BwUpKtFast % 4 == 0 && kT1BwUpKtExact % 4 == 0, "t1 bw: rolling window of 4");
static_assert(kT1BwDnKtFast % 4 == 0 && kT1BwDnKtExact % 4 == 0, "t1 bw: rolling window of 4");

// Read per call (not cached) so tests and A/B drivers can toggle it between launches.
int t1_bw_mode() {
    const char* v = std::getenv("QWR_MOE_T1_BW");
    if (v == nullptr || *v == '\0') return 0;
    const int m = std::atoi(v);
    return (m == 1 || m == 2) ? m : 0;
}

bool fuse_t1_shape_ok(const Exl3Experts& ex, std::int32_t M) {
    // QWR_W12_MB_MOE_DEDUP raises the fused width to 8; without it the cap stays 4 so the
    // production M = 5..8 split-K path is untouched.
    const int max_m = mb_moe_dedup_enabled() ? kFuseDedupTokens : kFuseMaxTokens;
    return M >= 1 && M <= max_m && ex.gate.k_bits <= 4 && ex.down.k_bits <= 4;
}


// ---------------------------------------------------------------------------------- shared pieces
// H128 of one 128-chunk of a bf16 row, pre-scaled by an fp16 vector -> fp16 destination.
__device__ __forceinline__ void rotate_chunk(const Bf16* __restrict__ src,
                                             const __half* __restrict__ pre,
                                             __half* __restrict__ dst, std::int32_t lane) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        v[i]          = bf16_to_float_d(src[idx]) * __half2float(pre[idx]);
    }
    exl3::had128_wave_scaled(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __float2half_rn(v[i]);
}

// One 8-bit token byte out of an expert-major slot mask (`kMoeMaskWords` uint64 words).
__device__ __forceinline__ u32 mask_byte(const std::uint64_t* __restrict__ mask, int t) {
    return u32((mask[t >> 3] >> (8 * (t & 7))) & 0xffu);
}

// Trellis unpack for one 16-column tile: `Lean` selects the single-window form for bits <= 3,
// the generic lane_states form otherwise. Both produce the same eight weights.
template <int bits, bool Lean>
__device__ __forceinline__ void decode_frags(const u32* __restrict__ tile, std::int32_t lane,
                                             __half2 (&f)[4]) {
    if constexpr (Lean && bits <= 3) {
        exl3::lane_frags_window<bits>(tile, lane, f);
    } else {
        exl3::lane_frags<bits>(tile, lane, f);
    }
}

// One k step of the gate+up dot, shared by the strip pipeline. The legacy loop below keeps its own
// copy so the default (flag-off) instruction stream is unchanged.
template <int Tokens>
__device__ __forceinline__ void moe_dot_up_step(const __half2 (&fg)[4], const __half2 (&fu)[4],
                                                const __half* __restrict__ xg,
                                                const __half* __restrict__ xu,
                                                const std::int32_t (&slots)[Tokens], int ns, int k,
                                                int kbase, int a,
                                                float (&acc_g)[Tokens][2],
                                                float (&acc_u)[Tokens][2]) {
    for (int s = 0; s < ns; ++s) {
        const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase + 2 * a;
        const __half2 ga     = *reinterpret_cast<const __half2*>(xg + at);
        const __half2 gb     = *reinterpret_cast<const __half2*>(xg + at + 8);
        const __half2 ua     = *reinterpret_cast<const __half2*>(xu + at);
        const __half2 ub     = *reinterpret_cast<const __half2*>(xu + at + 8);
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[s][0], false);
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[s][0], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[s][1], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[s][1], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[s][0], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[s][0], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[s][1], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[s][1], false);
    }
}

// Same 4 + 4 fdot2 body, but the row base is a loop-invariant half2 offset from the activation
// pointer (QWR_W12_ASC_MOE_T3_FAST). `roff[s] = slots[s] * (k/2) + a`, `step` is the k tile's
// half2 index, so the four fragment loads are one vector add off the kernel's base pointer. The
// per-accumulator fdot2 order is identical to moe_dot_up_step.
template <int Tokens>
__device__ __forceinline__ void moe_dot_up_rows(const __half2 (&fg)[4], const __half2 (&fu)[4],
                                                const __half2* __restrict__ xg,
                                                const __half2* __restrict__ xu,
                                                const std::int32_t (&roff)[Tokens], int ns, int step,
                                                float (&acc_g)[Tokens][2],
                                                float (&acc_u)[Tokens][2]) {
#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        if (s >= ns) break;
        const __half2* pg = xg + roff[s] + step;
        const __half2* pu = xu + roff[s] + step;
        const __half2 ga = pg[0];
        const __half2 gb = pg[4];
        const __half2 ua = pu[0];
        const __half2 ub = pu[4];
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[s][0], false);
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[s][0], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[s][1], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[s][1], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[s][0], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[s][0], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[s][1], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[s][1], false);
    }
}

// ------------------------------------------------------- strip reader (QWR_TRELLIS_REPACK=1)
// `pg` / `pu` point at the (col-block, kt_begin, warp) tiles of the gate/up strip. One strip step
// is exactly one 128-column k step, so the next tile is a constant `S`-word pointer bump: no
// kt*ntiles multiply, no per-iteration wrap select, and a CTA's whole k loop walks one contiguous
// dwordx4-aligned strip.
//
// Software pipeline: the loads of tile kt+D-1 are issued before tile kt is decoded, so a warp has
// D tiles in flight per projection (D = 4 at T = 1, where there is little work between loads; 2
// otherwise; the QWR_W12_VERIFYT4 batch-verify path raises the T = 2..4 depth to 4 / 3). bits <= 4
// uses the two-word field form, so a tile is two dword loads per lane.
template <int bits, int Tokens, int Depth, bool Fast = false>
__device__ __forceinline__ void up_strip_loop(const std::uint32_t* __restrict__ pg,
                                              const std::uint32_t* __restrict__ pu,
                                              const __half* __restrict__ xg,
                                              const __half* __restrict__ xu, int k,
                                              const std::int32_t (&slots)[Tokens], int ns,
                                              int kt_begin, int kt_end, int lane,
                                              float (&acc_g)[Tokens][2],
                                              float (&acc_u)[Tokens][2]) {
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    if constexpr (bits <= 4 && Fast) {
        // QWR_W12_ASC_MOE_T3_FAST: four tiles in flight, row offsets hoisted to one VGPR.
        constexpr int D = 4;
        std::int32_t i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        std::int32_t roff[Tokens];
#pragma unroll
        for (int s = 0; s < Tokens; ++s) {
            if (s >= ns) break;
            roff[s] = slots[s] * (k >> 1) + a;
        }
        const __half2* xg2 = reinterpret_cast<const __half2*>(xg);
        const __half2* xu2 = reinterpret_cast<const __half2*>(xu);
        const std::uint32_t* p0g = pg + i0;
        const std::uint32_t* p1g = pg + i1;
        const std::uint32_t* p0u = pu + i0;
        const std::uint32_t* p1u = pu + i1;
        u32 cg0[D], cg1[D], cu0[D], cu1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd        = d < avail ? d : avail - 1;
            const std::size_t o = static_cast<std::size_t>(kd) * S;
            cg0[d]              = p0g[o];
            cg1[d]              = p1g[o];
            cu0[d]              = p0u[o];
            cu1[d]              = p1u[o];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd        = (D + d) <= lim ? (D + d) : lim;
                const std::size_t o = static_cast<std::size_t>(pd) * S;
                const u32 ng0       = p0g[o];
                const u32 ng1       = p1g[o];
                const u32 nu0       = p0u[o];
                const u32 nu1       = p1u[o];
                __half2 fg[4], fu[4];
                exl3::lane_frags_pair<bits>(cg0[d], cg1[d], sh, fg);
                exl3::lane_frags_pair<bits>(cu0[d], cu1[d], sh, fu);
                moe_dot_up_rows<Tokens>(fg, fu, xg2, xu2, roff, ns, (kt + d) * 8, acc_g, acc_u);
                cg0[d] = ng0;
                cg1[d] = ng1;
                cu0[d] = nu0;
                cu1[d] = nu1;
            }
            p0g += D * S;
            p1g += D * S;
            p0u += D * S;
            p1u += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 fg[4], fu[4];
            exl3::lane_frags_pair<bits>(p0g[0], p1g[0], sh, fg);
            exl3::lane_frags_pair<bits>(p0u[0], p1u[0], sh, fu);
            moe_dot_up_rows<Tokens>(fg, fu, xg2, xu2, roff, ns, kt * 8, acc_g, acc_u);
            p0g += S;
            p1g += S;
            p0u += S;
            p1u += S;
        }
        return;
    }
    if constexpr (bits <= 4) {
        constexpr int D = Depth;
        std::int32_t i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const std::uint32_t* p0g = pg + i0;
        const std::uint32_t* p1g = pg + i1;
        const std::uint32_t* p0u = pu + i0;
        const std::uint32_t* p1u = pu + i1;
        u32 cg0[D], cg1[D], cu0[D], cu1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd         = d < avail ? d : avail - 1;
            const std::size_t o  = static_cast<std::size_t>(kd) * S;
            cg0[d]               = p0g[o];
            cg1[d]               = p1g[o];
            cu0[d]               = p0u[o];
            cu1[d]               = p1u[o];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;  // >= D-1 inside the main loop
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd        = (D + d) <= lim ? (D + d) : lim;
                const std::size_t o = static_cast<std::size_t>(pd) * S;
                const u32 ng0       = p0g[o];
                const u32 ng1       = p1g[o];
                const u32 nu0       = p0u[o];
                const u32 nu1       = p1u[o];
                __half2 fg[4], fu[4];
                exl3::lane_frags_pair<bits>(cg0[d], cg1[d], sh, fg);
                exl3::lane_frags_pair<bits>(cu0[d], cu1[d], sh, fu);
                moe_dot_up_step<Tokens>(fg, fu, xg, xu, slots, ns, k, (kt + d) * 16, a, acc_g,
                                        acc_u);
                cg0[d] = ng0;
                cg1[d] = ng1;
                cu0[d] = nu0;
                cu1[d] = nu1;
            }
            p0g += D * S;
            p1g += D * S;
            p0u += D * S;
            p1u += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 fg[4], fu[4];
            exl3::lane_frags_pair<bits>(p0g[0], p1g[0], sh, fg);
            exl3::lane_frags_pair<bits>(p0u[0], p1u[0], sh, fu);
            moe_dot_up_step<Tokens>(fg, fu, xg, xu, slots, ns, k, kt * 16, a, acc_g, acc_u);
            p0g += S;
            p1g += S;
            p0u += S;
            p1u += S;
        }
    } else {
        constexpr int D = 2;
        std::int32_t wi[4], o0;
        exl3::lane_window<bits>(lane, wi, o0);
        const std::uint32_t* pgc = pg;
        const std::uint32_t* puc = pu;
        uint4 cg[D], cu[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd = d < avail ? d : avail - 1;
            cg[d]        = exl3::lane_words(pgc + static_cast<std::size_t>(kd) * S, wi);
            cu[d]        = exl3::lane_words(puc + static_cast<std::size_t>(kd) * S, wi);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd = (D + d) <= lim ? (D + d) : lim;
                const uint4 ng = exl3::lane_words(pgc + static_cast<std::size_t>(pd) * S, wi);
                const uint4 nu = exl3::lane_words(puc + static_cast<std::size_t>(pd) * S, wi);
                __half2 fg[4], fu[4];
                exl3::lane_frags_from4<bits>(cg[d], o0, fg);
                exl3::lane_frags_from4<bits>(cu[d], o0, fu);
                moe_dot_up_step<Tokens>(fg, fu, xg, xu, slots, ns, k, (kt + d) * 16, a, acc_g,
                                        acc_u);
                cg[d] = ng;
                cu[d] = nu;
            }
            pgc += D * S;
            puc += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 fg[4], fu[4];
            exl3::lane_frags_from4<bits>(exl3::lane_words(pgc, wi), o0, fg);
            exl3::lane_frags_from4<bits>(exl3::lane_words(puc, wi), o0, fu);
            moe_dot_up_step<Tokens>(fg, fu, xg, xu, slots, ns, k, kt * 16, a, acc_g, acc_u);
            pgc += S;
            puc += S;
        }
    }
}

template <int Tokens>
__device__ __forceinline__ void moe_dot_down_step(const __half2 (&f)[4],
                                                  const __half* __restrict__ xd,
                                                  const std::int32_t (&slots)[Tokens], int ns,
                                                  int k, int kbase, int a,
                                                  float (&acc)[Tokens][2]) {
    for (int s = 0; s < ns; ++s) {
        const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase + 2 * a;
        const __half2 xa     = *reinterpret_cast<const __half2*>(xd + at);
        const __half2 xb     = *reinterpret_cast<const __half2*>(xd + at + 8);
        acc[s][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[s][0], false);
        acc[s][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[s][0], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[s][1], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[s][1], false);
    }
}

// Row-offset form of moe_dot_down_step (QWR_W12_ASC_MOE_T3_FAST), same fdot2 order.
template <int Tokens>
__device__ __forceinline__ void moe_dot_down_rows(const __half2 (&f)[4],
                                                  const __half2* __restrict__ xd,
                                                  const std::int32_t (&roff)[Tokens], int ns,
                                                  int step, float (&acc)[Tokens][2]) {
#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        if (s >= ns) break;
        const __half2* p = xd + roff[s] + step;
        const __half2 xa = p[0];
        const __half2 xb = p[4];
        acc[s][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[s][0], false);
        acc[s][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[s][0], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[s][1], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[s][1], false);
    }
}

template <int bits, int Tokens, int Depth, bool Fast = false>
__device__ __forceinline__ void down_strip_loop(const std::uint32_t* __restrict__ pd,
                                                const __half* __restrict__ xd, int k,
                                                const std::int32_t (&slots)[Tokens], int ns,
                                                int kt_begin, int kt_end, int lane,
                                                float (&acc)[Tokens][2]) {
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    if constexpr (bits <= 4 && Fast) {
        // QWR_W12_ASC_MOE_T3_FAST: four tiles in flight, row offsets hoisted to one VGPR.
        constexpr int D = 4;
        std::int32_t i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        std::int32_t roff[Tokens];
#pragma unroll
        for (int s = 0; s < Tokens; ++s) {
            if (s >= ns) break;
            roff[s] = slots[s] * (k >> 1) + a;
        }
        const __half2* xd2 = reinterpret_cast<const __half2*>(xd);
        const std::uint32_t* p0 = pd + i0;
        const std::uint32_t* p1 = pd + i1;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd        = d < avail ? d : avail - 1;
            const std::size_t o = static_cast<std::size_t>(kd) * S;
            c0[d]               = p0[o];
            c1[d]               = p1[o];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pf        = (D + d) <= lim ? (D + d) : lim;
                const std::size_t o = static_cast<std::size_t>(pf) * S;
                const u32 n0        = p0[o];
                const u32 n1        = p1[o];
                __half2 f[4];
                exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
                moe_dot_down_rows<Tokens>(f, xd2, roff, ns, (kt + d) * 8, acc);
                c0[d] = n0;
                c1[d] = n1;
            }
            p0 += D * S;
            p1 += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            exl3::lane_frags_pair<bits>(p0[0], p1[0], sh, f);
            moe_dot_down_rows<Tokens>(f, xd2, roff, ns, kt * 8, acc);
            p0 += S;
            p1 += S;
        }
        return;
    }
    if constexpr (bits <= 4) {
        constexpr int D = Depth;
        std::int32_t i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const std::uint32_t* p0 = pd + i0;
        const std::uint32_t* p1 = pd + i1;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd        = d < avail ? d : avail - 1;
            const std::size_t o = static_cast<std::size_t>(kd) * S;
            c0[d]               = p0[o];
            c1[d]               = p1[o];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pf        = (D + d) <= lim ? (D + d) : lim;
                const std::size_t o = static_cast<std::size_t>(pf) * S;
                const u32 n0        = p0[o];
                const u32 n1        = p1[o];
                __half2 f[4];
                exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
                moe_dot_down_step<Tokens>(f, xd, slots, ns, k, (kt + d) * 16, a, acc);
                c0[d] = n0;
                c1[d] = n1;
            }
            p0 += D * S;
            p1 += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            exl3::lane_frags_pair<bits>(p0[0], p1[0], sh, f);
            moe_dot_down_step<Tokens>(f, xd, slots, ns, k, kt * 16, a, acc);
            p0 += S;
            p1 += S;
        }
    } else {
        constexpr int D = 2;
        std::int32_t wi[4], o0;
        exl3::lane_window<bits>(lane, wi, o0);
        const std::uint32_t* pc = pd;
        uint4 c[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kd = d < avail ? d : avail - 1;
            c[d]         = exl3::lane_words(pc + static_cast<std::size_t>(kd) * S, wi);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pf = (D + d) <= lim ? (D + d) : lim;
                const uint4 n = exl3::lane_words(pc + static_cast<std::size_t>(pf) * S, wi);
                __half2 f[4];
                exl3::lane_frags_from4<bits>(c[d], o0, f);
                moe_dot_down_step<Tokens>(f, xd, slots, ns, k, (kt + d) * 16, a, acc);
                c[d] = n;
            }
            pc += D * S;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            exl3::lane_frags_from4<bits>(exl3::lane_words(pc, wi), o0, f);
            moe_dot_down_step<Tokens>(f, xd, slots, ns, k, kt * 16, a, acc);
            pc += S;
        }
    }
}


// ------------------------------------- cm1 sub-6ms: staged activation rows (QWR_W12_CITADEL_MTP)
// The deployed T = 2..4 body reads each masked token's activation pair immediately before the
// fdot2 that consumes it, inside a `for (s < ns) { ... }` chain, so the row load cannot be hoisted
// above the tile decode and the dot stalls on it once per k tile. These helpers split the row load
// out of the dot: the strip body stages the N live rows of tile kt into VGPRs first, then decodes
// the tile, then runs a branchless 8 x N fdot2 stream. N is the CTA's uniform live-slot count.
template <int N>
__device__ __forceinline__ void load_up_rows(const __half2* __restrict__ xg,
                                             const __half2* __restrict__ xu,
                                             const std::int32_t (&roff)[N], int step,
                                             __half2 (&ga)[N], __half2 (&gb)[N],
                                             __half2 (&ua)[N], __half2 (&ub)[N]) {
#pragma unroll
    for (int s = 0; s < N; ++s) {
        const __half2* pg = xg + roff[s] + step;
        const __half2* pu = xu + roff[s] + step;
        ga[s]             = pg[0];
        gb[s]             = pg[4];
        ua[s]             = pu[0];
        ub[s]             = pu[4];
    }
}

template <int Tokens, int N>
__device__ __forceinline__ void moe_dot_up_batch(const __half2 (&fg)[4], const __half2 (&fu)[4],
                                                 const __half2 (&ga)[N], const __half2 (&gb)[N],
                                                 const __half2 (&ua)[N], const __half2 (&ub)[N],
                                                 float (&acc_g)[Tokens][2],
                                                 float (&acc_u)[Tokens][2]) {
#pragma unroll
    for (int s = 0; s < N; ++s) {
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[0], ga[s], acc_g[s][0], false);
        acc_g[s][0] = __builtin_amdgcn_fdot2(fg[1], gb[s], acc_g[s][0], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[2], ga[s], acc_g[s][1], false);
        acc_g[s][1] = __builtin_amdgcn_fdot2(fg[3], gb[s], acc_g[s][1], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[0], ua[s], acc_u[s][0], false);
        acc_u[s][0] = __builtin_amdgcn_fdot2(fu[1], ub[s], acc_u[s][0], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[2], ua[s], acc_u[s][1], false);
        acc_u[s][1] = __builtin_amdgcn_fdot2(fu[3], ub[s], acc_u[s][1], false);
    }
}

template <int N>
__device__ __forceinline__ void load_down_rows(const __half2* __restrict__ xd,
                                               const std::int32_t (&roff)[N], int step,
                                               __half2 (&xa)[N], __half2 (&xb)[N]) {
#pragma unroll
    for (int s = 0; s < N; ++s) {
        const __half2* p = xd + roff[s] + step;
        xa[s]            = p[0];
        xb[s]            = p[4];
    }
}

template <int Tokens, int N>
__device__ __forceinline__ void moe_dot_down_batch(const __half2 (&f)[4], const __half2 (&xa)[N],
                                                   const __half2 (&xb)[N], float (&acc)[Tokens][2]) {
#pragma unroll
    for (int s = 0; s < N; ++s) {
        acc[s][0] = __builtin_amdgcn_fdot2(f[0], xa[s], acc[s][0], false);
        acc[s][0] = __builtin_amdgcn_fdot2(f[1], xb[s], acc[s][0], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[2], xa[s], acc[s][1], false);
        acc[s][1] = __builtin_amdgcn_fdot2(f[3], xb[s], acc[s][1], false);
    }
}

// Strip body with the staged rows (same strip addressing, same rolling window, same kt order as
// the champion `Fast` arm; only the position of the row load and the dot width change).
template <int bits, int Tokens, int N, int Depth>
__device__ __forceinline__ void up_strip_cm1(const std::uint32_t* __restrict__ pg,
                                             const std::uint32_t* __restrict__ pu,
                                             const __half* __restrict__ xg,
                                             const __half* __restrict__ xu, int k,
                                             const std::int32_t (&slots)[Tokens], int kt_begin,
                                             int kt_end, int lane, float (&acc_g)[Tokens][2],
                                             float (&acc_u)[Tokens][2]) {
    static_assert(bits <= 4, "cm1 strip: two-word field form only");
    static_assert(N >= 1 && N <= Tokens, "cm1 strip: dot width must fit the slot array");
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    constexpr int D = Depth;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom<bits>(lane, i0, i1, sh);
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
    const __half2* xg2       = reinterpret_cast<const __half2*>(xg);
    const __half2* xu2       = reinterpret_cast<const __half2*>(xu);
    const std::uint32_t* p0g = pg + i0;
    const std::uint32_t* p1g = pg + i1;
    const std::uint32_t* p0u = pu + i0;
    const std::uint32_t* p1u = pu + i1;
    u32 cg0[D], cg1[D], cu0[D], cu1[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kd        = d < avail ? d : avail - 1;
        const std::size_t o = static_cast<std::size_t>(kd) * S;
        cg0[d]              = p0g[o];
        cg1[d]              = p1g[o];
        cu0[d]              = p0u[o];
        cu1[d]              = p1u[o];
    }
    int kt = kt_begin;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 ga[N], gb[N], ua[N], ub[N];
            load_up_rows(xg2, xu2, roff, (kt + d) * 8, ga, gb, ua, ub);
            const int pd        = (D + d) <= lim ? (D + d) : lim;
            const std::size_t o = static_cast<std::size_t>(pd) * S;
            const u32 ng0       = p0g[o];
            const u32 ng1       = p1g[o];
            const u32 nu0       = p0u[o];
            const u32 nu1       = p1u[o];
            __half2 fg[4], fu[4];
            exl3::lane_frags_pair<bits>(cg0[d], cg1[d], sh, fg);
            exl3::lane_frags_pair<bits>(cu0[d], cu1[d], sh, fu);
            moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
            cg0[d] = ng0;
            cg1[d] = ng1;
            cu0[d] = nu0;
            cu1[d] = nu1;
        }
        p0g += D * S;
        p1g += D * S;
        p0u += D * S;
        p1u += D * S;
    }
    for (; kt < kt_end; ++kt) {
        __half2 ga[N], gb[N], ua[N], ub[N];
        load_up_rows(xg2, xu2, roff, kt * 8, ga, gb, ua, ub);
        __half2 fg[4], fu[4];
        exl3::lane_frags_pair<bits>(p0g[0], p1g[0], sh, fg);
        exl3::lane_frags_pair<bits>(p0u[0], p1u[0], sh, fu);
        moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
        p0g += S;
        p1g += S;
        p0u += S;
        p1u += S;
    }
}

template <int bits, int Tokens, int N, int Depth>
__device__ __forceinline__ void down_strip_cm1(const std::uint32_t* __restrict__ pd,
                                               const __half* __restrict__ xd, int k,
                                               const std::int32_t (&slots)[Tokens], int kt_begin,
                                               int kt_end, int lane, float (&acc)[Tokens][2]) {
    static_assert(bits <= 4, "cm1 strip: two-word field form only");
    static_assert(N >= 1 && N <= Tokens, "cm1 strip: dot width must fit the slot array");
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    constexpr int D = Depth;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom<bits>(lane, i0, i1, sh);
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
    const __half2* xd2       = reinterpret_cast<const __half2*>(xd);
    const std::uint32_t* p0  = pd + i0;
    const std::uint32_t* p1  = pd + i1;
    u32 c0[D], c1[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kd        = d < avail ? d : avail - 1;
        const std::size_t o = static_cast<std::size_t>(kd) * S;
        c0[d]               = p0[o];
        c1[d]               = p1[o];
    }
    int kt = kt_begin;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 xa[N], xb[N];
            load_down_rows(xd2, roff, (kt + d) * 8, xa, xb);
            const int pf        = (D + d) <= lim ? (D + d) : lim;
            const std::size_t o = static_cast<std::size_t>(pf) * S;
            const u32 n0        = p0[o];
            const u32 n1        = p1[o];
            __half2 f[4];
            exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
            moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
            c0[d] = n0;
            c1[d] = n1;
        }
        p0 += D * S;
        p1 += D * S;
    }
    for (; kt < kt_end; ++kt) {
        __half2 xa[N], xb[N];
        load_down_rows(xd2, roff, kt * 8, xa, xb);
        __half2 f[4];
        exl3::lane_frags_pair<bits>(p0[0], p1[0], sh, f);
        moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
        p0 += S;
        p1 += S;
    }
}

// The CTA's live-slot count is uniform, so one arm is picked per CTA and the dot loop it runs is
// fully unrolled and branchless. Depth shrinks as the number of dotted rows grows: a single live
// row leaves ~4x less dot per decoded tile, so it needs the wider window to keep the stream full.
template <int bits, int Tokens>
__device__ __forceinline__ void up_strip_cm1_dispatch(const std::uint32_t* __restrict__ pg,
                                                      const std::uint32_t* __restrict__ pu,
                                                      const __half* __restrict__ xg,
                                                      const __half* __restrict__ xu, int k,
                                                      const std::int32_t (&slots)[Tokens], int ns,
                                                      int kt_begin, int kt_end, int lane,
                                                      float (&acc_g)[Tokens][2],
                                                      float (&acc_u)[Tokens][2]) {
    static_assert(Tokens >= 2, "cm1 dispatch: T = 2..4 only");
    if constexpr (Tokens == 2) {
        if (ns <= 1) {
            up_strip_cm1<bits, Tokens, 1, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane,
                                             acc_g, acc_u);
        } else {
            up_strip_cm1<bits, Tokens, 2, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane,
                                             acc_g, acc_u);
        }
    } else if (ns <= 1) {
        up_strip_cm1<bits, Tokens, 1, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else if (ns == 2) {
        up_strip_cm1<bits, Tokens, 2, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else if (ns == 3) {
        up_strip_cm1<bits, Tokens, 3, 4>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else {
        up_strip_cm1<bits, Tokens, 4, 4>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    }
}

template <int bits, int Tokens>
__device__ __forceinline__ void down_strip_cm1_dispatch(const std::uint32_t* __restrict__ pd,
                                                        const __half* __restrict__ xd, int k,
                                                        const std::int32_t (&slots)[Tokens], int ns,
                                                        int kt_begin, int kt_end, int lane,
                                                        float (&acc)[Tokens][2]) {
    static_assert(Tokens >= 2, "cm1 dispatch: T = 2..4 only");
    if constexpr (Tokens == 2) {
        if (ns <= 1) {
            down_strip_cm1<bits, Tokens, 1, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
        } else {
            down_strip_cm1<bits, Tokens, 2, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
        }
    } else if (ns <= 1) {
        down_strip_cm1<bits, Tokens, 1, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else if (ns == 2) {
        down_strip_cm1<bits, Tokens, 2, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else if (ns == 3) {
        down_strip_cm1<bits, Tokens, 3, 4>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else {
        down_strip_cm1<bits, Tokens, 4, 4>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    }
}

// --------------------------- ov2: two-window decode + constant-offset refills (QWR_W12_OV2_TRELLIS_MOE)
// Same staged-row schedule, rolling window, kt order, slot order, fdot2 order and prefetch depth as
// the Citadel II bodies above; only the per-tile decode and the refill addressing change (see
// ov2_trellis_moe_enabled). The interior of the k loop is peeled so its refill indices are
// compile-time constants: with `kt + 2 * D <= kt_end`, every refill (kt + D + d, d < D) is still
// inside the slice, so the clamped form is only needed for the last two windows.
template <int bits, int Tokens, int N, int Depth>
__device__ __forceinline__ void up_strip_ov2(const std::uint32_t* __restrict__ pg,
                                             const std::uint32_t* __restrict__ pu,
                                             const __half* __restrict__ xg,
                                             const __half* __restrict__ xu, int k,
                                             const std::int32_t (&slots)[Tokens], int kt_begin,
                                             int kt_end, int lane, float (&acc_g)[Tokens][2],
                                             float (&acc_u)[Tokens][2]) {
    static_assert(bits <= 4, "ov2 strip: two-word field form only");
    static_assert(N >= 1 && N <= Tokens, "ov2 strip: dot width must fit the slot array");
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    constexpr int D = Depth;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
    const __half2* xg2       = reinterpret_cast<const __half2*>(xg);
    const __half2* xu2       = reinterpret_cast<const __half2*>(xu);
    const std::uint32_t* p0g = pg + i0;
    const std::uint32_t* p1g = pg + i1;
    const std::uint32_t* p0u = pu + i0;
    const std::uint32_t* p1u = pu + i1;
    u32 cg0[D], cg1[D], cu0[D], cu1[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kd        = d < avail ? d : avail - 1;
        const std::size_t o = static_cast<std::size_t>(kd) * S;
        cg0[d]              = p0g[o];
        cg1[d]              = p1g[o];
        cu0[d]              = p0u[o];
        cu1[d]              = p1u[o];
    }
    int kt = kt_begin;
    for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 ga[N], gb[N], ua[N], ub[N];
            load_up_rows(xg2, xu2, roff, (kt + d) * 8, ga, gb, ua, ub);
            const u32 ng0 = p0g[(D + d) * S];
            const u32 ng1 = p1g[(D + d) * S];
            const u32 nu0 = p0u[(D + d) * S];
            const u32 nu1 = p1u[(D + d) * S];
            __half2 fg[4], fu[4];
            exl3::lane_frags_fast<bits>(cg0[d], cg1[d], sh, fg);
            exl3::lane_frags_fast<bits>(cu0[d], cu1[d], sh, fu);
            moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
            cg0[d] = ng0;
            cg1[d] = ng1;
            cu0[d] = nu0;
            cu1[d] = nu1;
        }
        p0g += D * S;
        p1g += D * S;
        p0u += D * S;
        p1u += D * S;
    }
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 ga[N], gb[N], ua[N], ub[N];
            load_up_rows(xg2, xu2, roff, (kt + d) * 8, ga, gb, ua, ub);
            const int pd        = (D + d) <= lim ? (D + d) : lim;
            const std::size_t o = static_cast<std::size_t>(pd) * S;
            const u32 ng0       = p0g[o];
            const u32 ng1       = p1g[o];
            const u32 nu0       = p0u[o];
            const u32 nu1       = p1u[o];
            __half2 fg[4], fu[4];
            exl3::lane_frags_fast<bits>(cg0[d], cg1[d], sh, fg);
            exl3::lane_frags_fast<bits>(cu0[d], cu1[d], sh, fu);
            moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
            cg0[d] = ng0;
            cg1[d] = ng1;
            cu0[d] = nu0;
            cu1[d] = nu1;
        }
        p0g += D * S;
        p1g += D * S;
        p0u += D * S;
        p1u += D * S;
    }
    for (; kt < kt_end; ++kt) {
        __half2 ga[N], gb[N], ua[N], ub[N];
        load_up_rows(xg2, xu2, roff, kt * 8, ga, gb, ua, ub);
        __half2 fg[4], fu[4];
        exl3::lane_frags_fast<bits>(p0g[0], p1g[0], sh, fg);
        exl3::lane_frags_fast<bits>(p0u[0], p1u[0], sh, fu);
        moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
        p0g += S;
        p1g += S;
        p0u += S;
        p1u += S;
    }
}

template <int bits, int Tokens, int N, int Depth>
__device__ __forceinline__ void down_strip_ov2(const std::uint32_t* __restrict__ pd,
                                               const __half* __restrict__ xd, int k,
                                               const std::int32_t (&slots)[Tokens], int kt_begin,
                                               int kt_end, int lane, float (&acc)[Tokens][2]) {
    static_assert(bits <= 4, "ov2 strip: two-word field form only");
    static_assert(N >= 1 && N <= Tokens, "ov2 strip: dot width must fit the slot array");
    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    constexpr int D = Depth;
    const int a     = lane & 3;
    const int avail = kt_end - kt_begin;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
    const __half2* xd2      = reinterpret_cast<const __half2*>(xd);
    const std::uint32_t* p0 = pd + i0;
    const std::uint32_t* p1 = pd + i1;
    u32 c0[D], c1[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kd        = d < avail ? d : avail - 1;
        const std::size_t o = static_cast<std::size_t>(kd) * S;
        c0[d]               = p0[o];
        c1[d]               = p1[o];
    }
    int kt = kt_begin;
    for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 xa[N], xb[N];
            load_down_rows(xd2, roff, (kt + d) * 8, xa, xb);
            const u32 n0 = p0[(D + d) * S];
            const u32 n1 = p1[(D + d) * S];
            __half2 f[4];
            exl3::lane_frags_fast<bits>(c0[d], c1[d], sh, f);
            moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
            c0[d] = n0;
            c1[d] = n1;
        }
        p0 += D * S;
        p1 += D * S;
    }
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 xa[N], xb[N];
            load_down_rows(xd2, roff, (kt + d) * 8, xa, xb);
            const int pf        = (D + d) <= lim ? (D + d) : lim;
            const std::size_t o = static_cast<std::size_t>(pf) * S;
            const u32 n0        = p0[o];
            const u32 n1        = p1[o];
            __half2 f[4];
            exl3::lane_frags_fast<bits>(c0[d], c1[d], sh, f);
            moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
            c0[d] = n0;
            c1[d] = n1;
        }
        p0 += D * S;
        p1 += D * S;
    }
    for (; kt < kt_end; ++kt) {
        __half2 xa[N], xb[N];
        load_down_rows(xd2, roff, kt * 8, xa, xb);
        __half2 f[4];
        exl3::lane_frags_fast<bits>(p0[0], p1[0], sh, f);
        moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
        p0 += S;
        p1 += S;
    }
}

// Same live-slot arms and the same depths as the Citadel II dispatch (a single live row leaves
// ~4x less dot per decoded tile, so it keeps the wider window).
template <int bits, int Tokens>
__device__ __forceinline__ void up_strip_ov2_dispatch(const std::uint32_t* __restrict__ pg,
                                                      const std::uint32_t* __restrict__ pu,
                                                      const __half* __restrict__ xg,
                                                      const __half* __restrict__ xu, int k,
                                                      const std::int32_t (&slots)[Tokens], int ns,
                                                      int kt_begin, int kt_end, int lane,
                                                      float (&acc_g)[Tokens][2],
                                                      float (&acc_u)[Tokens][2]) {
    static_assert(Tokens >= 2, "ov2 dispatch: T = 2..4 only");
    if constexpr (Tokens == 2) {
        if (ns <= 1) {
            up_strip_ov2<bits, Tokens, 1, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane,
                                             acc_g, acc_u);
        } else {
            up_strip_ov2<bits, Tokens, 2, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane,
                                             acc_g, acc_u);
        }
    } else if (ns <= 1) {
        up_strip_ov2<bits, Tokens, 1, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else if (ns == 2) {
        up_strip_ov2<bits, Tokens, 2, 8>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else if (ns == 3) {
        up_strip_ov2<bits, Tokens, 3, 4>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    } else {
        up_strip_ov2<bits, Tokens, 4, 4>(pg, pu, xg, xu, k, slots, kt_begin, kt_end, lane, acc_g,
                                         acc_u);
    }
}

template <int bits, int Tokens>
__device__ __forceinline__ void down_strip_ov2_dispatch(const std::uint32_t* __restrict__ pd,
                                                        const __half* __restrict__ xd, int k,
                                                        const std::int32_t (&slots)[Tokens], int ns,
                                                        int kt_begin, int kt_end, int lane,
                                                        float (&acc)[Tokens][2]) {
    static_assert(Tokens >= 2, "ov2 dispatch: T = 2..4 only");
    if constexpr (Tokens == 2) {
        if (ns <= 1) {
            down_strip_ov2<bits, Tokens, 1, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
        } else {
            down_strip_ov2<bits, Tokens, 2, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
        }
    } else if (ns <= 1) {
        down_strip_ov2<bits, Tokens, 1, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else if (ns == 2) {
        down_strip_ov2<bits, Tokens, 2, 8>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else if (ns == 3) {
        down_strip_ov2<bits, Tokens, 3, 4>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    } else {
        down_strip_ov2<bits, Tokens, 4, 4>(pd, xd, k, slots, kt_begin, kt_end, lane, acc);
    }
}

// The masked slots of one unique expert, in token order (top-k never repeats an expert).
template <int Tokens>
__device__ __forceinline__ int mask_slots(const std::uint64_t* __restrict__ mask,
                                          std::int32_t (&slots)[Tokens]) {
    if constexpr (Tokens == 1) {
        // One token: the slot mask has a single live byte, so the scan collapses to one word.
        const u32 km = mask_byte(mask, 0);
        if (km == 0u) return 0;
        slots[0] = __ffs(static_cast<int>(km)) - 1;
        return 1;
    } else {
        int n = 0;
        for (int t = 0; t < Tokens; ++t) {
            const u32 km = mask_byte(mask, t);
            if (km != 0u) {
                const int k = __ffs(static_cast<int>(km)) - 1;
                slots[n++]  = t * kTopK + k;
            }
        }
        return n;
    }
}

// --------------------------------------------------------------------------------------- dedup
// Builds the (unique expert, slot-mask) list for up to kMoeSlots = 128 routed slots. One warp:
// lane holds slots {lane, lane+32, lane+64, lane+96}; four ballots form the two 64-bit mask
// words. A slot is emitted when it is the first set bit across both words, so the work list is
// deterministic and in ascending first-occurrence order (identical to the old serial loop for
// T <= 8).
static_assert(kMoeSlots <= 128, "dedup: the 4-ballot mask covers at most 128 slots");
__global__ void __launch_bounds__(32) dedup_kernel(const std::int32_t* __restrict__ idx,
                                                   std::int32_t nslots,
                                                   std::int32_t* __restrict__ uniq,
                                                   std::uint64_t* __restrict__ mask,
                                                   std::int32_t* __restrict__ uniq_n) {
    const int lane = static_cast<int>(threadIdx.x);
    const std::int32_t v0 = lane < nslots ? idx[lane] : -1;
    const std::int32_t v1 = lane + 32 < nslots ? idx[lane + 32] : -1;
    const std::int32_t v2 = lane + 64 < nslots ? idx[lane + 64] : -1;
    const std::int32_t v3 = lane + 96 < nslots ? idx[lane + 96] : -1;
    int n = 0;
    for (int s = 0; s < nslots; ++s) {
        const std::int32_t e =
            __shfl(s < 32 ? v0 : s < 64 ? v1 : s < 96 ? v2 : v3, s & 31);
        if (e < 0) continue;
        const std::uint64_t w0 = static_cast<std::uint64_t>(__ballot(v0 == e)) |
                                 (static_cast<std::uint64_t>(__ballot(v1 == e)) << 32);
        const std::uint64_t w1 = static_cast<std::uint64_t>(__ballot(v2 == e)) |
                                 (static_cast<std::uint64_t>(__ballot(v3 == e)) << 32);
        const int first = w0 != 0 ? __ffsll(static_cast<long long>(w0)) - 1
                          : w1 != 0 ? 64 + __ffsll(static_cast<long long>(w1)) - 1
                                    : -1;
        if (first != s) continue;
        if (lane == 0) {
            uniq[n]              = e;
            mask[kMoeMaskWords * n]     = w0;
            mask[kMoeMaskWords * n + 1] = w1;
        }
        ++n;
    }
    if (lane == 0) *uniq_n = n;
}

// ------------------------------------------------------------------------------- rotate per expert
// One wave per slot: xr[mat][slot][chunk] = H128(x[t] * suh_mat[e]) (mat 0 = gate, 1 = up).
__global__ void __launch_bounds__(256) rot_up_kernel(const Bf16* __restrict__ x,
                                                     const Exl3Experts ex,
                                                     const std::int32_t* __restrict__ idx,
                                                     std::uint16_t* __restrict__ xr,
                                                     std::int32_t nslots) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int slot  = static_cast<int>(blockIdx.y) * kWarps + warp;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    const std::int32_t t = slot / kTopK;
    const Bf16* src      = x + static_cast<std::size_t>(t) * ex.gate.k + chunk;
    auto* row0 = reinterpret_cast<__half*>(xr + static_cast<std::size_t>(slot) * ex.gate.k + chunk);
    auto* row1 = reinterpret_cast<__half*>(
        xr + (static_cast<std::size_t>(nslots + 1) + slot) * ex.gate.k + chunk);
    const __half* sg =
        ex.gate.suh + static_cast<std::size_t>(e) * ex.gate_suh_stride + chunk;
    const __half* su = ex.up.suh + static_cast<std::size_t>(e) * ex.up_suh_stride + chunk;
    rotate_chunk(src, sg, row0, lane);
    rotate_chunk(src, su, row1, lane);
}

// QWR_SUP12_ROT_DEDUP=1: fuses the 1-warp dedup_kernel into CTA (0,0) warp 0 of rot_up_kernel
// (-40 launches/rd, zero fences, 100% bit-identical work list).
__global__ void __launch_bounds__(256) rot_up_dedup_kernel(
    const Bf16* __restrict__ x, const Exl3Experts ex, const std::int32_t* __restrict__ idx,
    std::uint16_t* __restrict__ xr, std::int32_t nslots, std::int32_t* __restrict__ uniq,
    std::uint64_t* __restrict__ mask, std::int32_t* __restrict__ uniq_n) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int slot  = static_cast<int>(blockIdx.y) * kWarps + warp;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (slot < nslots) {
        const std::int32_t e = idx[slot];
        if (e >= 0) {
        const std::int32_t t = slot / kTopK;
        const Bf16* src      = x + static_cast<std::size_t>(t) * ex.gate.k + chunk;
        auto* row0 = reinterpret_cast<__half*>(xr + static_cast<std::size_t>(slot) * ex.gate.k + chunk);
        auto* row1 = reinterpret_cast<__half*>(
            xr + (static_cast<std::size_t>(nslots + 1) + slot) * ex.gate.k + chunk);
        const __half* sg =
            ex.gate.suh + static_cast<std::size_t>(e) * ex.gate_suh_stride + chunk;
        const __half* su = ex.up.suh + static_cast<std::size_t>(e) * ex.up_suh_stride + chunk;
        rotate_chunk(src, sg, row0, lane);
        rotate_chunk(src, su, row1, lane);
        }
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && warp == 0) {
        const std::int32_t v0 = lane < nslots ? idx[lane] : -1;
        const std::int32_t v1 = lane + 32 < nslots ? idx[lane + 32] : -1;
        const std::int32_t v2 = lane + 64 < nslots ? idx[lane + 64] : -1;
        const std::int32_t v3 = lane + 96 < nslots ? idx[lane + 96] : -1;
        int n = 0;
        for (int s = 0; s < nslots; ++s) {
            const std::int32_t e =
                __shfl(s < 32 ? v0 : s < 64 ? v1 : s < 96 ? v2 : v3, s & 31);
            if (e < 0) continue;
            const std::uint64_t w0 = static_cast<std::uint64_t>(__ballot(v0 == e)) |
                                     (static_cast<std::uint64_t>(__ballot(v1 == e)) << 32);
            const std::uint64_t w1 = static_cast<std::uint64_t>(__ballot(v2 == e)) |
                                     (static_cast<std::uint64_t>(__ballot(v3 == e)) << 32);
            const int first = w0 != 0 ? __ffsll(static_cast<long long>(w0)) - 1
                              : w1 != 0 ? 64 + __ffsll(static_cast<long long>(w1)) - 1
                                        : -1;
            if (first != s) continue;
            if (lane == 0) {
                uniq[n]                     = e;
                mask[kMoeMaskWords * n]     = w0;
                mask[kMoeMaskWords * n + 1] = w1;
            }
            ++n;
        }
        if (lane == 0) *uniq_n = n;
    }
}

// xr[0][slot][chunk] = H128(act[slot] * suh_down[e])
__global__ void __launch_bounds__(256) rot_down_kernel(const std::uint16_t* __restrict__ act,
                                                       const Exl3Experts ex,
                                                       const std::int32_t* __restrict__ idx,
                                                       std::uint16_t* __restrict__ xr,
                                                       std::int32_t nslots) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int slot  = static_cast<int>(blockIdx.y) * kWarps + warp;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    const Bf16* src      = reinterpret_cast<const Bf16*>(act) +
                           static_cast<std::size_t>(slot) * ex.down.k + chunk;
    auto* dst =
        reinterpret_cast<__half*>(xr + static_cast<std::size_t>(slot) * ex.down.k + chunk);
    const __half* su = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + chunk;
    rotate_chunk(src, su, dst, lane);
}

// --------------------------------------------------------------------------------- gate/up decode
// One block: 128 output columns of one unique expert. Each wave owns one 16-column tile, decodes
// the gate and up tiles once and dots them against every masked slot of the expert.
//
// `Tokens` is the widest token count the step can have. At Tokens == 1 the slot mask holds a single
// slot (top-k is over distinct experts), so the accumulator arrays collapse from 16 x 2 x 2 floats
// to 2 x 2, the init / lane-reduce / staging loops collapse to one slot and the sY staging drops
// from 16 KB to 1 KB, which is what lifts the occupancy of the latency-bound k loop.
//
// `Partial` selects the split-K form: the block owns one k slice of the reduction (blockIdx.z) and
// writes its fp32 partial sums to `part` for every masked slot of the expert; up_reduce_kernel adds
// the slices in order and runs the H128 / svh / SwiGLU epilogue. The k reduction is linear, so
// summing partials before the in-block transform is the same quantity as the fused form (fp32
// summation regroup only).
template <int bits, int Tokens, bool Partial, bool Lean, bool Repack>
__global__ __launch_bounds__(kThreads) void up_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    float* __restrict__ part, std::int32_t kt_per_slice) {
    static_assert(!Partial || Tokens <= kPartTokens,
                  "up_decode: the split-K form covers verify widths up to kPartTokens");
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ float sY[2][Tokens][128];

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k      = ex.gate.k;
    const int ntiles = ex.gate.n >> 4;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const __half* xg        = reinterpret_cast<const __half*>(xr);
    const __half* xu = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(nslots + 1) * k;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    float acc_g[Tokens][2];
    float acc_u[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        acc_g[i][0] = acc_g[i][1] = acc_u[i][0] = acc_u[i][1] = 0.0f;
    }

    const int kt_total = k / 16;
    const int slice    = Partial ? static_cast<int>(blockIdx.z) : 0;
    const int kt_begin = Partial ? slice * kt_per_slice : 0;
    const int kt_end   = Partial ? std::min(kt_total, kt_begin + kt_per_slice) : kt_total;
    if (kt_begin >= kt_end) return;
    // Every masked slot of this expert is accumulated: one slot at M == 1, up to M * top_k at M > 1.
    const int ns = cnt;

    const int ntile = (col0 >> 4) + warp;
    if constexpr (Repack) {
        // strip-v1: one 128-column CTA block owns a contiguous [colblock][kt][warp] strip.
        constexpr int W    = 8 * bits;
        constexpr int S    = kExl3TrellisStripTiles * W;
        const int colblk   = col0 >> 7;
        const std::size_t b =
            (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
            static_cast<std::size_t>(warp) * W;
        up_strip_loop<bits, Tokens, (Tokens == 1 ? 4 : 2)>(
            reinterpret_cast<const u32*>(tg) + b, reinterpret_cast<const u32*>(tu) + b, xg, xu, k,
            slots, ns, kt_begin, kt_end, lane, acc_g, acc_u);
    } else {
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const std::size_t off = (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
        __half2 fg[4];
        __half2 fu[4];
        decode_frags<bits, Lean>(reinterpret_cast<const u32*>(tg) + off, lane, fg);
        decode_frags<bits, Lean>(reinterpret_cast<const u32*>(tu) + off, lane, fu);
        const int kbase = kt * 16 + 2 * a;
        for (int s = 0; s < ns; ++s) {
            const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase;
            const __half2 ga = *reinterpret_cast<const __half2*>(xg + at);
            const __half2 gb = *reinterpret_cast<const __half2*>(xg + at + 8);
            const __half2 ua = *reinterpret_cast<const __half2*>(xu + at);
            const __half2 ub = *reinterpret_cast<const __half2*>(xu + at + 8);
            acc_g[s][0] = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[s][0], false);
            acc_g[s][0] = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[s][0], false);
            acc_g[s][1] = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[s][1], false);
            acc_g[s][1] = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[s][1], false);
            acc_u[s][0] = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[s][0], false);
            acc_u[s][0] = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[s][0], false);
            acc_u[s][1] = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[s][1], false);
            acc_u[s][1] = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[s][1], false);
        }
    }
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 1);
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 2);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 1);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 2);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 1);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 2);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 1);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 2);
    }
    if constexpr (Partial) {
        // part[proj][slice][slot][col]: gate in the first plane, up in the second. The plane
        // stride is the compile-time maximum so the layout does not move with the runtime knob.
        if (a != 0) return;
        const std::int32_t n    = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col = ntile * 16 + g;
        for (int s = 0; s < cnt; ++s) {
            float* pg = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        col;
            pg[0] = acc_g[s][0];
            pg[8] = acc_g[s][1];
            pg += plane_stride;
            pg[0] = acc_u[s][0];
            pg[8] = acc_u[s][1];
        }
        return;
    }
    if (a == 0) {
        for (int s = 0; s < cnt; ++s) {
            sY[0][s][warp * 16 + g]     = acc_g[s][0];
            sY[0][s][warp * 16 + g + 8] = acc_g[s][1];
            sY[1][s][warp * 16 + g]     = acc_u[s][0];
            sY[1][s][warp * 16 + g + 8] = acc_u[s][1];
        }
    }
    __syncthreads();

    const __half* svg =
        ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    // One warp per masked slot was an 8-slot limit: an expert shared by more than 8 tokens
    // dropped slots 8..15. Stride the epilogue over all masked slots instead.
    for (int s = warp; s < cnt; s += kWarps) {
        float vg[4], vu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = sY[0][s][lane * 4 + i];
            vu[i] = sY[1][s][lane * 4 + i];
        }
        exl3::had128_wave_scaled(vg, lane);
        exl3::had128_wave_scaled(vu, lane);
        std::uint16_t* row = act + static_cast<std::size_t>(slots[s]) * ex.gate.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c    = lane * 4 + i;
            const float gv = vg[i] * __half2float(svg[c]);
            const float uv = vu[i] * __half2float(svu[c]);
            row[c]         = bf16_bits_of(silu(gv) * uv);
        }
    }
}

// ------------------------------------------------------------------------------------ down decode
// `Tokens` / `Partial` mean the same as in up_decode_kernel: the T == 1 form keeps one slot's
// accumulators in 2+2 floats and 1 KB of sY, and the split-K form writes one k slice's fp32
// partials for down_reduce_kernel to add in slice order before the H128 / svh epilogue.
template <int bits, int Tokens, bool Partial, bool Lean, bool Repack>
__global__ __launch_bounds__(kThreads) void down_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, float* __restrict__ yrot,
    float* __restrict__ part, std::int32_t kt_per_slice) {
    static_assert(!Partial || Tokens <= kPartTokens,
                  "down_decode: the split-K form covers verify widths up to kPartTokens");
    [[maybe_unused]] constexpr int kT4Depth = (Tokens == 1 ? 4 : 2);
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ float sY[Tokens][128];

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k      = ex.down.k;
    const int ntiles = ex.down.n >> 4;
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half* xd = reinterpret_cast<const __half*>(xr);
    const int g      = lane >> 2;
    const int a      = lane & 3;
    (void)nslots;

    float acc[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) acc[i][0] = acc[i][1] = 0.0f;

    const int kt_total = k / 16;
    const int slice    = Partial ? static_cast<int>(blockIdx.z) : 0;
    const int kt_begin = Partial ? slice * kt_per_slice : 0;
    const int kt_end   = Partial ? std::min(kt_total, kt_begin + kt_per_slice) : kt_total;
    if (kt_begin >= kt_end) return;
    // Every masked slot of this expert is accumulated: one slot at M == 1, up to M * top_k at M > 1.
    const int ns = cnt;

    const int ntile = (col0 >> 4) + warp;
    if constexpr (Repack) {
        constexpr int W  = 8 * bits;
        constexpr int S  = kExl3TrellisStripTiles * W;
        const int colblk = col0 >> 7;
        const std::size_t b =
            (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
            static_cast<std::size_t>(warp) * W;
        down_strip_loop<bits, Tokens, kT4Depth>(reinterpret_cast<const u32*>(td) + b, xd, k,
                                                slots, ns, kt_begin, kt_end, lane, acc);
    } else {
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const std::size_t off = (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
        __half2 f[4];
        decode_frags<bits, Lean>(reinterpret_cast<const u32*>(td) + off, lane, f);
        const int kbase = kt * 16 + 2 * a;
        for (int s = 0; s < ns; ++s) {
            const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
            const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
            acc[s][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[s][0], false);
            acc[s][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[s][0], false);
            acc[s][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[s][1], false);
            acc[s][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[s][1], false);
        }
    }
    }
#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc[s][0] += __shfl_xor(acc[s][0], 1);
        acc[s][0] += __shfl_xor(acc[s][0], 2);
        acc[s][1] += __shfl_xor(acc[s][1], 1);
        acc[s][1] += __shfl_xor(acc[s][1], 2);
    }
    if constexpr (Partial) {
        // part[slice][slot][col]: one plane, the down projection only.
        if (a != 0) return;
        const std::int32_t n = ex.down.n;
        for (int s = 0; s < cnt; ++s) {
            float* pd = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        ntile * 16 + g;
            pd[0] = acc[s][0];
            pd[8] = acc[s][1];
        }
        return;
    }
    if (a == 0) {
        for (int s = 0; s < cnt; ++s) {
            sY[s][warp * 16 + g]     = acc[s][0];
            sY[s][warp * 16 + g + 8] = acc[s][1];
        }
    }
    __syncthreads();

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    for (int s = warp; s < cnt; s += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[s][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        float* dst = yrot + static_cast<std::size_t>(slots[s]) * ex.down.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
    }
}

// ------------------------------------------------------------------ fused small-MoE (M = 1..4)
// `up_fused_decode_kernel` is up_decode_kernel<..., Partial=true> with the epilogue moved into the
// last-arriving k-slice CTA. Every CTA still writes its slice partials exactly like the split
// kernel; after the write, one atomicInc per (expert-list index, 128-column tile) elects the
// winner. The winner sums the `slices` partial planes in ascending slice order (the same order
// up_reduce_kernel uses), runs H128 / svh / SwiGLU, writes the bf16 act value the split path
// writes, then keeps that value in registers for the down-input rotation and writes the fp16
// rotation xr_dn[slot][col]. No act is read back from global memory.
template <int bits, int Tokens, bool Repack, bool Deep, bool Fast, bool Cm1 = false, bool Ov2 = false>
__global__ __launch_bounds__(kThreads) void up_fused_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    float* __restrict__ part, std::int32_t kt_per_slice, std::uint32_t* __restrict__ ctr,
    std::uint16_t* __restrict__ xr_dn, std::int32_t slices) {
    static_assert(Tokens <= kFuseDedupTokens, "up_fused: M <= 8");
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ std::int32_t sSlot[kWarps];
    __shared__ std::int32_t sCnt;
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k      = ex.gate.k;
    const int ntiles = ex.gate.n >> 4;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const __half* xg        = reinterpret_cast<const __half*>(xr);
    const __half* xu = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(nslots + 1) * k;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    float acc_g[Tokens][2];
    float acc_u[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        acc_g[i][0] = acc_g[i][1] = acc_u[i][0] = acc_u[i][1] = 0.0f;
    }

    const int kt_total = k / 16;
    const int slice    = static_cast<int>(blockIdx.z);
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;
    const int ns = cnt;

    const int ntile = (col0 >> 4) + warp;
    if constexpr (Repack) {
        // strip-v1: the same GEMV body as the split-K strip path, so the fused partials and the
        // winner's epilogue are bit-identical to the legacy-address run (same kt / slot order).
        constexpr int W  = 8 * bits;
        constexpr int S  = kExl3TrellisStripTiles * W;
        const int colblk = col0 >> 7;
        const std::size_t b =
            (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
            static_cast<std::size_t>(warp) * W;
        if constexpr ((Cm1 || Ov2) && bits <= 4 && Tokens >= 2) {
            // QWR_W12_CITADEL_MTP: live-slot-specialised, load-staged strip body (see
            // up_strip_cm1_dispatch). The partial planes and the winner's sums are unchanged.
            // QWR_W12_OV2_TRELLIS_MOE: the same body with the two-window decode and constant-offset
            // refills (see up_strip_ov2_dispatch).
            if constexpr (Ov2) {
                up_strip_ov2_dispatch<bits, Tokens>(
                    reinterpret_cast<const u32*>(tg) + b, reinterpret_cast<const u32*>(tu) + b, xg,
                    xu, k, slots, ns, kt_begin, kt_end, lane, acc_g, acc_u);
            } else {
                up_strip_cm1_dispatch<bits, Tokens>(
                    reinterpret_cast<const u32*>(tg) + b, reinterpret_cast<const u32*>(tu) + b, xg,
                    xu, k, slots, ns, kt_begin, kt_end, lane, acc_g, acc_u);
            }
        } else {
            up_strip_loop<bits, Tokens, (Deep ? (Tokens <= 2 ? 4 : 3) : (Tokens == 1 ? 4 : 2)), Fast>(
                reinterpret_cast<const u32*>(tg) + b, reinterpret_cast<const u32*>(tu) + b, xg, xu, k,
                slots, ns, kt_begin, kt_end, lane, acc_g, acc_u);
        }
    } else {
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const std::size_t off = (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
        __half2 fg[4];
        __half2 fu[4];
        decode_frags<bits, true>(reinterpret_cast<const u32*>(tg) + off, lane, fg);
        decode_frags<bits, true>(reinterpret_cast<const u32*>(tu) + off, lane, fu);
        const int kbase = kt * 16 + 2 * a;
        for (int s = 0; s < ns; ++s) {
            const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase;
            const __half2 ga = *reinterpret_cast<const __half2*>(xg + at);
            const __half2 gb = *reinterpret_cast<const __half2*>(xg + at + 8);
            const __half2 ua = *reinterpret_cast<const __half2*>(xu + at);
            const __half2 ub = *reinterpret_cast<const __half2*>(xu + at + 8);
            acc_g[s][0] = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[s][0], false);
            acc_g[s][0] = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[s][0], false);
            acc_g[s][1] = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[s][1], false);
            acc_g[s][1] = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[s][1], false);
            acc_u[s][0] = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[s][0], false);
            acc_u[s][0] = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[s][0], false);
            acc_u[s][1] = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[s][1], false);
            acc_u[s][1] = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[s][1], false);
        }
    }
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 1);
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 2);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 1);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 2);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 1);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 2);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 1);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 2);
    }
    // part[proj][slice][slot][col]: same layout and stores as the split kernel. All lanes stay
    // alive (the winner's H128 needs the full wave), unlike the split kernel which returns here.
    if (a == 0) {
        const std::int32_t n    = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col = ntile * 16 + g;
        for (int s = 0; s < cnt; ++s) {
            float* pg = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        col;
            pg[0] = acc_g[s][0];
            pg[8] = acc_g[s][1];
            pg += plane_stride;
            pg[0] = acc_u[s][0];
            pg[8] = acc_u[s][1];
        }
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        const unsigned old  = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                                           static_cast<std::size_t>(blockIdx.y) * kUpTiles +
                                           static_cast<std::size_t>(blockIdx.x),
                                       last);
        sWin = old == last ? 1 : 0;
        std::int32_t n = 0;
        if (sWin) {
            for (int t = 0; t < Tokens; ++t) {
                const u32 km = mask_byte(mask, t);
                if (km != 0u) sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
            }
        }
        sCnt = n;
    }
    // Publish the winner flag to the block and make every lane's subsequent partial reads an
    // acquire (the device-scope fence invalidates the L1, so the winner cannot observe a stale
    // line written by another slice CTA).
    if constexpr (Cm1) {
        // The barrier alone publishes sWin (block-scope LDS ordering); the acquire fence is only
        // needed by the CTA that reads another slice's partials, and only once it knows it won, so
        // the `slices - 1` losing CTAs of every group skip the device-scope invalidate.
        __syncthreads();
        if (!sWin || warp >= sCnt) return;
        __threadfence();
    } else {
        __threadfence();
        __syncthreads();
        if (!sWin || warp >= sCnt) return;
    }

    const std::int32_t slot = sSlot[warp];
    const std::int32_t n    = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
    for (int s = 0; s < slices; ++s) {
        const float* gs = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* us = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += gs[i];
            vu[i] += us[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c      = lane * 4 + i;
        const float gv   = vg[i] * __half2float(svg[c]);
        const float uv   = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        if (act != nullptr) row[c] = act_bits;
        vr[i]            = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}



// down_decode_kernel<..., Partial=true> with the reduce folded into the last k-slice CTA. The
// winner sums the `slices` planes in ascending order and runs the same H128 / svh epilogue
// down_reduce_kernel runs, writing yrot[slot][col].
template <int bits, int Tokens, bool Repack, bool Deep, bool Fast, bool Cm1 = false, bool Ov2 = false>
__global__ __launch_bounds__(kThreads) void down_fused_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot,
    float* __restrict__ part, std::int32_t kt_per_slice, std::uint32_t* __restrict__ ctr,
    std::int32_t slices) {
    static_assert(Tokens <= kFuseDedupTokens, "down_fused: M <= 8");
    [[maybe_unused]] constexpr int kT4Depth =
        (Deep ? (Tokens <= 2 ? 4 : 3) : (Tokens == 1 ? 4 : 2));
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ std::int32_t sSlot[kWarps];
    __shared__ std::int32_t sCnt;
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k      = ex.down.k;
    const int ntiles = ex.down.n >> 4;
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half* xd = reinterpret_cast<const __half*>(xr);
    const int g      = lane >> 2;
    const int a      = lane & 3;

    float acc[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) acc[i][0] = acc[i][1] = 0.0f;

    const int kt_total = k / 16;
    const int slice    = static_cast<int>(blockIdx.z);
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;
    const int ns = cnt;

    const int ntile = (col0 >> 4) + warp;
    if constexpr (Repack) {
        constexpr int W  = 8 * bits;
        constexpr int S  = kExl3TrellisStripTiles * W;
        const int colblk = col0 >> 7;
        const std::size_t b =
            (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
            static_cast<std::size_t>(warp) * W;
        if constexpr ((Cm1 || Ov2) && bits <= 4 && Tokens >= 2) {
            // QWR_W12_CITADEL_MTP: live-slot-specialised, load-staged strip body (see
            // down_strip_cm1_dispatch). The partial planes and the winner's sums are unchanged.
            // QWR_W12_OV2_TRELLIS_MOE: the same body with the two-window decode and constant-offset
            // refills (see down_strip_ov2_dispatch).
            if constexpr (Ov2) {
                down_strip_ov2_dispatch<bits, Tokens>(reinterpret_cast<const u32*>(td) + b, xd, k,
                                                     slots, ns, kt_begin, kt_end, lane, acc);
            } else {
                down_strip_cm1_dispatch<bits, Tokens>(reinterpret_cast<const u32*>(td) + b, xd, k,
                                                     slots, ns, kt_begin, kt_end, lane, acc);
            }
        } else {
            down_strip_loop<bits, Tokens, kT4Depth, Fast>(reinterpret_cast<const u32*>(td) + b, xd,
                                                         k, slots, ns, kt_begin, kt_end, lane,
                                                         acc);
        }
    } else {
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const std::size_t off = (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
        __half2 f[4];
        decode_frags<bits, true>(reinterpret_cast<const u32*>(td) + off, lane, f);
        const int kbase = kt * 16 + 2 * a;
        for (int s = 0; s < ns; ++s) {
            const std::size_t at = static_cast<std::size_t>(slots[s]) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
            const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
            acc[s][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[s][0], false);
            acc[s][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[s][0], false);
            acc[s][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[s][1], false);
            acc[s][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[s][1], false);
        }
    }
    }
#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc[s][0] += __shfl_xor(acc[s][0], 1);
        acc[s][0] += __shfl_xor(acc[s][0], 2);
        acc[s][1] += __shfl_xor(acc[s][1], 1);
        acc[s][1] += __shfl_xor(acc[s][1], 2);
    }
    if (a == 0) {
        const std::int32_t n = ex.down.n;
        for (int s = 0; s < cnt; ++s) {
            float* pd = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        ntile * 16 + g;
            pd[0] = acc[s][0];
            pd[8] = acc[s][1];
        }
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        const unsigned old  = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                                           static_cast<std::size_t>(blockIdx.y) * kDnTiles +
                                           static_cast<std::size_t>(blockIdx.x),
                                       last);
        sWin = old == last ? 1 : 0;
        std::int32_t n = 0;
        if (sWin) {
            for (int t = 0; t < Tokens; ++t) {
                const u32 km = mask_byte(mask, t);
                if (km != 0u) sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
            }
        }
        sCnt = n;
    }
    // Publish the winner flag to the block and make every lane's subsequent partial reads an
    // acquire (the device-scope fence invalidates the L1, so the winner cannot observe a stale
    // line written by another slice CTA).
    if constexpr (Cm1) {
        __syncthreads();
        if (!sWin || warp >= sCnt) return;
        __threadfence();
    } else {
        __threadfence();
        __syncthreads();
        if (!sWin || warp >= sCnt) return;
    }

    const std::int32_t slot = sSlot[warp];
    const std::int32_t n    = ex.down.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* p = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}


// ------------------------------------- sup oneshot: LDS-staged wide-load strip (QWR_SUP_MOE_ONESHOT)
// One kt chunk is kSupChunkKt consecutive k tiles of the 128-column block: their strip words are
// contiguous (kExl3TrellisStripTiles * 8 * bits per kt), so the CTA fetches the span with uint4
// loads and decodes the eight warp tiles out of LDS. Same decode (lane_frags_fast), same staged
// activation rows and same fdot2 order as the Citadel II body, so every partial is bit-identical.
constexpr int kSupChunkKt = 4;
constexpr int kSupStripWords(int bits) { return kExl3TrellisStripTiles * 8 * bits; }

// Copy one chunk of the gate/up strip (kSupChunkKt kt tiles = contiguous kSupChunkKt * kS words
// from each projection) into the staged LDS buffer with 16-byte per-lane loads. Every tile of the
// strip layout sits on a 16-byte boundary (exl3_trellis.cuh) and a chunk span is a whole number of
// tiles, so the uint4 form is naturally aligned.
template <int bits>
__device__ __forceinline__ void up_oneshot_fetch(std::uint32_t (&sdst_gate)[kSupChunkKt][kSupStripWords(bits)],
                                                 std::uint32_t (&sdst_up)[kSupChunkKt][kSupStripWords(bits)],
                                                 const std::uint32_t* __restrict__ gs,
                                                 const std::uint32_t* __restrict__ us, int tid) {
    constexpr int kS   = kSupStripWords(bits);
    constexpr int kVec = (kSupChunkKt * kS) / 4;
    static_assert((kSupChunkKt * kS) % 4 == 0, "up_oneshot: uint4 fill");
    uint4* gd = reinterpret_cast<uint4*>(&sdst_gate[0][0]);
    uint4* ud = reinterpret_cast<uint4*>(&sdst_up[0][0]);
    for (int i = tid; i < kVec; i += kThreads) {
        gd[i] = reinterpret_cast<const uint4*>(gs)[i];
        ud[i] = reinterpret_cast<const uint4*>(us)[i];
    }
}

template <int bits, int Tokens, int N>
__device__ __forceinline__ void up_oneshot_arm(const std::uint32_t (&sg)[kSupChunkKt][kSupStripWords(bits)],
                                               const std::uint32_t (&su)[kSupChunkKt][kSupStripWords(bits)],
                                               int wofs, const __half2* __restrict__ xg2,
                                               const __half2* __restrict__ xu2,
                                               const std::int32_t (&slots)[Tokens], int k, int a,
                                               int i0, int i1, int sh, int step0,
                                               float (&acc_g)[Tokens][2],
                                               float (&acc_u)[Tokens][2]) {
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
#pragma unroll
    for (int t = 0; t < kSupChunkKt; ++t) {
        __half2 ga[N], gb[N], ua[N], ub[N];
        load_up_rows(xg2, xu2, roff, step0 + t * 8, ga, gb, ua, ub);
        __half2 fg[4], fu[4];
        exl3::lane_frags_fast<bits>(sg[t][wofs + i0], sg[t][wofs + i1], sh, fg);
        exl3::lane_frags_fast<bits>(su[t][wofs + i0], su[t][wofs + i1], sh, fu);
        moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
    }
}

// up_fused_decode_kernel with the strip reader replaced by the LDS-staged wide-load pipeline. The
// partial planes, the last-arrival counter and the winner epilogue are the deployed code.
template <int bits, int Tokens, bool RegPipe = false>
__global__ __launch_bounds__(kThreads) void up_oneshot_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    float* __restrict__ part, std::int32_t kt_per_slice, std::uint32_t* __restrict__ ctr,
    std::uint16_t* __restrict__ xr_dn, std::int32_t slices) {
    static_assert(Tokens <= kFuseDedupTokens, "up_oneshot: M <= 8");
    static_assert(bits >= 1 && bits <= 4, "up_oneshot: strip-v1 field reader only");
    constexpr int kS   = kSupStripWords(bits);
    constexpr int kKtc = kSupChunkKt;
    __shared__ std::uint32_t sT[2][2][kKtc][kS];  // [gate|up][buffer][kt in chunk][strip words]
    __shared__ std::int32_t sSlot[kWarps];
    __shared__ std::int32_t sCnt;
    __shared__ std::int32_t sWin;

    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.gate.k;
    const int kt_total = k / 16;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const __half* xg        = reinterpret_cast<const __half*>(xr);
    const __half* xu = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(nslots + 1) * k;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    const int slice    = static_cast<int>(blockIdx.z);
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;
    const int ns = cnt;

    float acc_g[Tokens][2];
    float acc_u[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        acc_g[i][0] = acc_g[i][1] = acc_u[i][0] = acc_u[i][1] = 0.0f;
    }

    const int colblk         = col0 >> 7;
    const std::uint32_t* tgu = reinterpret_cast<const std::uint32_t*>(tg);
    const std::uint32_t* tuu = reinterpret_cast<const std::uint32_t*>(tu);
    const std::size_t sbase = static_cast<std::size_t>(colblk) *
                              static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    const __half2* xg2 = reinterpret_cast<const __half2*>(xg);
    const __half2* xu2 = reinterpret_cast<const __half2*>(xu);
    constexpr int W    = 8 * bits;

    int kt  = kt_begin;
    int buf = 0;
    up_oneshot_fetch<bits>(sT[0][0], sT[1][0],
                           tgu + sbase + static_cast<std::size_t>(kt_begin) * kS,
                           tuu + sbase + static_cast<std::size_t>(kt_begin) * kS, tid);
    __syncthreads();
    const int wofs = warp * W;
    constexpr int kUpVec = (kSupChunkKt * kS) / 4;
    static_assert(kUpVec <= kThreads, "up_oneshot_regpipe: 1 uint4/thread max");
    for (;;) {
        const int nxt   = kt + kKtc;
        const bool more = nxt < kt_end;
        uint4 rg{}, ru{};
        if constexpr (RegPipe) {
            if (more && tid < kUpVec) {
                rg = reinterpret_cast<const uint4*>(tgu + sbase + static_cast<std::size_t>(nxt) * kS)[tid];
                ru = reinterpret_cast<const uint4*>(tuu + sbase + static_cast<std::size_t>(nxt) * kS)[tid];
            }
        } else {
            if (more) {
                up_oneshot_fetch<bits>(sT[0][buf ^ 1], sT[1][buf ^ 1],
                                       tgu + sbase + static_cast<std::size_t>(nxt) * kS,
                                       tuu + sbase + static_cast<std::size_t>(nxt) * kS, tid);
            }
        }
        if (ns <= 1) {
            up_oneshot_arm<bits, Tokens, 1>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k, a, i0,
                                            i1, sh, kt * 8, acc_g, acc_u);
        } else if (ns == 2) {
            up_oneshot_arm<bits, Tokens, 2>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k, a, i0,
                                            i1, sh, kt * 8, acc_g, acc_u);
        } else if constexpr (Tokens >= 6) {
            if (ns == 3) {
                up_oneshot_arm<bits, Tokens, 3>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 4) {
                up_oneshot_arm<bits, Tokens, 4>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 5) {
                up_oneshot_arm<bits, Tokens, 5>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_arm<bits, Tokens, 6>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        } else if constexpr (Tokens >= 4) {
            if (ns == 3) {
                up_oneshot_arm<bits, Tokens, 3>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_arm<bits, Tokens, 4>(sT[0][buf], sT[1][buf], wofs, xg2, xu2, slots, k,
                                                a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        }
        if (!more) break;
        if constexpr (RegPipe) {
            if (tid < kUpVec) {
                reinterpret_cast<uint4*>(&sT[0][buf ^ 1][0][0])[tid] = rg;
                reinterpret_cast<uint4*>(&sT[1][buf ^ 1][0][0])[tid] = ru;
            }
        }
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 1);
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 2);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 1);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 2);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 1);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 2);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 1);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 2);
    }
    if (a == 0) {
        const std::int32_t n = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col                  = (col0 >> 4) * 16 + warp * 16 + g;
        for (int s = 0; s < cnt; ++s) {
            float* pg = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        col;
            pg[0] = acc_g[s][0];
            pg[8] = acc_g[s][1];
            pg += plane_stride;
            pg[0] = acc_u[s][0];
            pg[8] = acc_u[s][1];
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        const unsigned old  = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                                           static_cast<std::size_t>(blockIdx.y) * kUpTiles +
                                           static_cast<std::size_t>(blockIdx.x),
                                       last);
        sWin = old == last ? 1 : 0;
        std::int32_t n = 0;
        if (sWin) {
            for (int t = 0; t < Tokens; ++t) {
                const u32 km = mask_byte(mask, t);
                if (km != 0u) sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
            }
        }
        sCnt = n;
    }
    // Same winner publication as the Citadel II body: the barrier publishes sWin, and only the CTA
    // that actually won pays the device-scope invalidate before reading another slice's plane.
    __syncthreads();
    if (!sWin || warp >= sCnt) return;
    __threadfence();

    const std::int32_t slot = sSlot[warp];
    const std::int32_t n    = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
    for (int s = 0; s < slices; ++s) {
        const float* gs = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* us = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += gs[i];
            vu[i] += us[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c      = lane * 4 + i;
        const float gv   = vg[i] * __half2float(svg[c]);
        const float uv   = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        if (act != nullptr) row[c] = act_bits;
        vr[i]            = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}

// QWR_SUP11_MOE_UP_S1=1: 1-slice zero-fence, zero-atomic, zero-up_part MoE up oneshot kernel.
constexpr int kSupUpS1ChunkKt = 2;

template <int bits>
__device__ __forceinline__ void up_oneshot_s1_fetch(
    std::uint32_t (&sdst_gate)[kSupUpS1ChunkKt][kSupStripWords(bits)],
    std::uint32_t (&sdst_up)[kSupUpS1ChunkKt][kSupStripWords(bits)],
    const std::uint32_t* __restrict__ gs, const std::uint32_t* __restrict__ us, int tid) {
    constexpr int kS   = kSupStripWords(bits);
    constexpr int kVec = (kSupUpS1ChunkKt * kS) / 4;
    static_assert((kSupUpS1ChunkKt * kS) % 4 == 0, "up_oneshot_s1: uint4 fill");
    uint4* gd = reinterpret_cast<uint4*>(&sdst_gate[0][0]);
    uint4* ud = reinterpret_cast<uint4*>(&sdst_up[0][0]);
    for (int i = tid; i < kVec; i += kThreads) {
        gd[i] = reinterpret_cast<const uint4*>(gs)[i];
        ud[i] = reinterpret_cast<const uint4*>(us)[i];
    }
}

template <int bits, int Tokens, int N>
__device__ __forceinline__ void up_oneshot_s1_arm(
    const std::uint32_t (&sg)[kSupUpS1ChunkKt][kSupStripWords(bits)],
    const std::uint32_t (&su)[kSupUpS1ChunkKt][kSupStripWords(bits)], int wofs,
    const __half2* __restrict__ xg2, const __half2* __restrict__ xu2,
    const std::int32_t (&slots)[Tokens], int k, int a, int i0, int i1, int sh, int step0,
    float (&acc_g)[Tokens][2], float (&acc_u)[Tokens][2]) {
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
#pragma unroll
    for (int t = 0; t < kSupUpS1ChunkKt; ++t) {
        __half2 ga[N], gb[N], ua[N], ub[N];
        load_up_rows(xg2, xu2, roff, step0 + t * 8, ga, gb, ua, ub);
        __half2 fg[4], fu[4];
        exl3::lane_frags_fast<bits>(sg[t][wofs + i0], sg[t][wofs + i1], sh, fg);
        exl3::lane_frags_fast<bits>(su[t][wofs + i0], su[t][wofs + i1], sh, fu);
        moe_dot_up_batch<Tokens, N>(fg, fu, ga, gb, ua, ub, acc_g, acc_u);
    }
}

template <int bits, int Tokens>
__global__ __launch_bounds__(kThreads) void up_oneshot_s1_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    std::uint16_t* __restrict__ xr_dn) {
    static_assert(Tokens <= kFuseDedupTokens, "up_oneshot_s1: M <= 8");
    static_assert(bits >= 1 && bits <= 4, "up_oneshot_s1: strip-v1 field reader only");
    constexpr int kS = kSupStripWords(bits);
    union SharedUpS1 {
        std::uint32_t sT[2][2][kSupUpS1ChunkKt][kS];
        struct {
            float sG[Tokens][128];
            float sU[Tokens][128];
        } y;
    };
    __shared__ __align__(16) SharedUpS1 sm;

    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.gate.k;
    const int kt_total = k / 16;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const __half* xg        = reinterpret_cast<const __half*>(xr);
    const __half* xu = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(nslots + 1) * k;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ns     = cnt;

    float acc_g[Tokens][2];
    float acc_u[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        acc_g[i][0] = acc_g[i][1] = acc_u[i][0] = acc_u[i][1] = 0.0f;
    }

    const int colblk         = col0 >> 7;
    const std::uint32_t* tgu = reinterpret_cast<const std::uint32_t*>(tg);
    const std::uint32_t* tuu = reinterpret_cast<const std::uint32_t*>(tu);
    const std::size_t sbase = static_cast<std::size_t>(colblk) *
                              static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    const __half2* xg2 = reinterpret_cast<const __half2*>(xg);
    const __half2* xu2 = reinterpret_cast<const __half2*>(xu);
    constexpr int W    = 8 * bits;
    const int wofs     = warp * W;

    int kt  = 0;
    int buf = 0;
    up_oneshot_s1_fetch<bits>(sm.sT[0][0], sm.sT[1][0], tgu + sbase, tuu + sbase, tid);
    __syncthreads();
    for (;;) {
        const int nxt   = kt + kSupUpS1ChunkKt;
        const bool more = nxt < kt_total;
        if (more) {
            up_oneshot_s1_fetch<bits>(sm.sT[0][buf ^ 1], sm.sT[1][buf ^ 1],
                                      tgu + sbase + static_cast<std::size_t>(nxt) * kS,
                                      tuu + sbase + static_cast<std::size_t>(nxt) * kS, tid);
        }
        if (ns <= 1) {
            up_oneshot_s1_arm<bits, Tokens, 1>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2, slots,
                                               k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
        } else if (ns == 2) {
            up_oneshot_s1_arm<bits, Tokens, 2>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2, slots,
                                               k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
        } else if constexpr (Tokens >= 6) {
            if (ns == 3) {
                up_oneshot_s1_arm<bits, Tokens, 3>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 4) {
                up_oneshot_s1_arm<bits, Tokens, 4>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 5) {
                up_oneshot_s1_arm<bits, Tokens, 5>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_s1_arm<bits, Tokens, 6>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        } else if constexpr (Tokens >= 4) {
            if (ns == 3) {
                up_oneshot_s1_arm<bits, Tokens, 3>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_s1_arm<bits, Tokens, 4>(sm.sT[0][buf], sm.sT[1][buf], wofs, xg2, xu2,
                                                   slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        }
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

    __syncthreads();
    for (int s = 0; s < cnt; ++s) {
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 1);
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 2);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 1);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 2);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 1);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 2);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 1);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 2);
        if (a == 0) {
            sm.y.sG[s][warp * 16 + g]     = acc_g[s][0];
            sm.y.sG[s][warp * 16 + g + 8] = acc_g[s][1];
            sm.y.sU[s][warp * 16 + g]     = acc_u[s][0];
            sm.y.sU[s][warp * 16 + g + 8] = acc_u[s][1];
        }
    }
    __syncthreads();
    if (warp >= cnt) return;

    const std::int32_t slot = slots[warp];
    const std::int32_t n    = ex.gate.n;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vg[i] = sm.y.sG[warp][lane * 4 + i];
        vu[i] = sm.y.sU[warp][lane * 4 + i];
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg  = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu  = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud  = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c      = lane * 4 + i;
        const float gv   = vg[i] * __half2float(svg[c]);
        const float uv   = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        if (act != nullptr) row[c] = act_bits;
        vr[i]            = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}

// ------------------------------- sup2 down oneshot: LDS-staged wide-load strip (QWR_SUP2_MOE_DOWN)
// Same staged pipeline as the up oneshot body, one projection instead of two: an 8-kt chunk of the
// down strip is contiguous, so the CTA fetches kSupDnChunkKt * kSupStripWords(bits) words with uint4
// loads into LDS and double-buffers the next chunk. Decode is lane_frags_fast, the dot is the
// staged-row load_down_rows / moe_dot_down_batch body, and the partial / winner epilogue is the
// deployed down_fused body verbatim, so every partial and every output is bit-identical.
constexpr int kSupDnChunkKt = 8;

template <int bits, int ChunkKt = kSupDnChunkKt>
__device__ __forceinline__ void down_oneshot_fetch(
    std::uint32_t (&sdst)[ChunkKt][kSupStripWords(bits)],
    const std::uint32_t* __restrict__ ds, int tid) {
    constexpr int kS   = kSupStripWords(bits);
    constexpr int kVec = (ChunkKt * kS) / 4;
    static_assert((ChunkKt * kS) % 4 == 0, "down_oneshot: uint4 fill");
    uint4* dd = reinterpret_cast<uint4*>(&sdst[0][0]);
    for (int i = tid; i < kVec; i += kThreads) {
        dd[i] = reinterpret_cast<const uint4*>(ds)[i];
    }
}

template <int bits, int Tokens, int N, int ChunkKt = kSupDnChunkKt>
__device__ __forceinline__ void down_oneshot_arm(
    const std::uint32_t (&sd)[ChunkKt][kSupStripWords(bits)], int wofs,
    const __half2* __restrict__ xd2, const std::int32_t (&slots)[Tokens], int k, int a, int i0,
    int i1, int sh, int step0, float (&acc)[Tokens][2]) {
    std::int32_t roff[N];
#pragma unroll
    for (int s = 0; s < N; ++s) roff[s] = slots[s] * (k >> 1) + a;
#pragma unroll
    for (int t = 0; t < ChunkKt; ++t) {
        __half2 xa[N], xb[N];
        load_down_rows(xd2, roff, step0 + t * 8, xa, xb);
        __half2 f[4];
        exl3::lane_frags_fast<bits>(sd[t][wofs + i0], sd[t][wofs + i1], sh, f);
        moe_dot_down_batch<Tokens, N>(f, xa, xb, acc);
    }
}

// down_fused_decode_kernel (Repack + Cm1 body) with the strip reader replaced by the staged
// wide-load pipeline. Partial planes, last-arrival counter and winner epilogue are the deployed
// code, so the output is bit-identical.
template <int bits, int Tokens>
__global__ __launch_bounds__(kThreads) void down_oneshot_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot, float* __restrict__ part,
    std::int32_t kt_per_slice, std::uint32_t* __restrict__ ctr, std::int32_t slices) {
    static_assert(Tokens <= kFuseDedupTokens, "down_oneshot: M <= 8");
    static_assert(bits >= 1 && bits <= 4, "down_oneshot: strip-v1 field reader only");
    constexpr int kS = kSupStripWords(bits);
    __shared__ __align__(16) std::uint32_t sD[2][kSupDnChunkKt][kS];  // [buffer][kt][words]
    __shared__ std::int32_t sSlot[kWarps];
    __shared__ std::int32_t sCnt;
    __shared__ std::int32_t sWin;

    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.down.k;
    const int kt_total = k / 16;
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half2* xd2 = reinterpret_cast<const __half2*>(xr);
    const int g        = lane >> 2;
    const int a        = lane & 3;

    float acc[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) acc[i][0] = acc[i][1] = 0.0f;

    const int slice    = static_cast<int>(blockIdx.z);
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;
    const int ns = cnt;

    const int colblk         = col0 >> 7;
    const std::uint32_t* tdu = reinterpret_cast<const std::uint32_t*>(td);
    const std::size_t sbase = static_cast<std::size_t>(colblk) *
                              static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    constexpr int W = 8 * bits;
    const int wofs  = warp * W;

    int kt  = kt_begin;
    int buf = 0;
    down_oneshot_fetch<bits>(sD[0], tdu + sbase + static_cast<std::size_t>(kt_begin) * kS, tid);
    __syncthreads();
    for (;;) {
        const int nxt   = kt + kSupDnChunkKt;
        const bool more = nxt < kt_end;
        if (more) {
            down_oneshot_fetch<bits>(sD[buf ^ 1],
                                     tdu + sbase + static_cast<std::size_t>(nxt) * kS, tid);
        }
        if (ns <= 1) {
            down_oneshot_arm<bits, Tokens, 1>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh, kt * 8,
                                              acc);
        } else if (ns == 2) {
            down_oneshot_arm<bits, Tokens, 2>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh, kt * 8,
                                              acc);
        } else if constexpr (Tokens >= 4) {
            if (ns == 3) {
                down_oneshot_arm<bits, Tokens, 3>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh,
                                                  kt * 8, acc);
            } else {
                down_oneshot_arm<bits, Tokens, 4>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh,
                                                  kt * 8, acc);
            }
        }
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc[s][0] += __shfl_xor(acc[s][0], 1);
        acc[s][0] += __shfl_xor(acc[s][0], 2);
        acc[s][1] += __shfl_xor(acc[s][1], 1);
        acc[s][1] += __shfl_xor(acc[s][1], 2);
    }
    if (a == 0) {
        const std::int32_t n = ex.down.n;
        const int ntile      = (col0 >> 4) + warp;
        for (int s = 0; s < cnt; ++s) {
            float* pd = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        ntile * 16 + g;
            pd[0] = acc[s][0];
            pd[8] = acc[s][1];
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        const unsigned old  = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                                           static_cast<std::size_t>(blockIdx.y) * kDnTiles +
                                           static_cast<std::size_t>(blockIdx.x),
                                       last);
        sWin = old == last ? 1 : 0;
        std::int32_t n = 0;
        if (sWin) {
            for (int t = 0; t < Tokens; ++t) {
                const u32 km = mask_byte(mask, t);
                if (km != 0u) sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
            }
        }
        sCnt = n;
    }
    __syncthreads();
    if (!sWin || warp >= sCnt) return;
    __threadfence();

    const std::int32_t slot = sSlot[warp];
    const std::int32_t n    = ex.down.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* p = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}

// QWR_SUP9_MOE_DN_S1=1: 1-slice zero-fence, zero-atomic, zero-down_part down oneshot kernel.
// All 32 k-tiles run in one CTA (16 colblks x ~24 unique experts = 384+ CTAs), then H128*svh
// runs directly out of LDS without global DRAM partial writes/reads or __threadfence().
template <int bits, int Tokens, bool RegPipe = false, int ChunkKt = kSupDnChunkKt>
__global__ __launch_bounds__(kThreads) void down_oneshot_s1_decode_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot) {
    static_assert(Tokens <= kFuseDedupTokens, "down_oneshot_s1: M <= 8");
    static_assert(bits >= 1 && bits <= 4, "down_oneshot_s1: strip-v1 field reader only");
    constexpr int kS = kSupStripWords(bits);
    __shared__ __align__(16) std::uint32_t sD[2][ChunkKt][kS];
    __shared__ float sY[Tokens][128];

    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.down.k;
    const int kt_total = k / 16;  // 32
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half2* xd2 = reinterpret_cast<const __half2*>(xr);
    const int g        = lane >> 2;
    const int a        = lane & 3;

    float acc[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) acc[i][0] = acc[i][1] = 0.0f;

    const int ns     = cnt;
    const int colblk = col0 >> 7;
    const std::uint32_t* tdu = reinterpret_cast<const std::uint32_t*>(td);
    const std::size_t sbase = static_cast<std::size_t>(colblk) *
                              static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    constexpr int W = 8 * bits;
    const int wofs  = warp * W;

    int kt  = 0;
    int buf = 0;
    constexpr int kDnVec  = (ChunkKt * kS) / 4;
    constexpr int kDnPerT = (kDnVec + kThreads - 1) / kThreads;
    down_oneshot_fetch<bits, ChunkKt>(sD[0], tdu + sbase, tid);
    __syncthreads();
    for (;;) {
        const int nxt   = kt + ChunkKt;
        const bool more = nxt < kt_total;
        uint4 rd[kDnPerT];
        if constexpr (RegPipe) {
            if (more) {
                const uint4* src4 =
                    reinterpret_cast<const uint4*>(tdu + sbase + static_cast<std::size_t>(nxt) * kS);
#pragma unroll
                for (int r = 0; r < kDnPerT; ++r) {
                    const int idx = tid + r * kThreads;
                    if (idx < kDnVec) rd[r] = src4[idx];
                }
            }
        } else {
            if (more) {
                down_oneshot_fetch<bits, ChunkKt>(sD[buf ^ 1],
                                                  tdu + sbase + static_cast<std::size_t>(nxt) * kS,
                                                  tid);
            }
        }
        if (ns <= 1) {
            down_oneshot_arm<bits, Tokens, 1, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh,
                                                       kt * 8, acc);
        } else if (ns == 2) {
            down_oneshot_arm<bits, Tokens, 2, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1, sh,
                                                       kt * 8, acc);
        } else if constexpr (Tokens >= 6) {
            if (ns == 3) {
                down_oneshot_arm<bits, Tokens, 3, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            } else if (ns == 4) {
                down_oneshot_arm<bits, Tokens, 4, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            } else if (ns == 5) {
                down_oneshot_arm<bits, Tokens, 5, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            } else {
                down_oneshot_arm<bits, Tokens, 6, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            }
        } else if constexpr (Tokens >= 4) {
            if (ns == 3) {
                down_oneshot_arm<bits, Tokens, 3, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            } else {
                down_oneshot_arm<bits, Tokens, 4, ChunkKt>(sD[buf], wofs, xd2, slots, k, a, i0, i1,
                                                           sh, kt * 8, acc);
            }
        }
        if (!more) break;
        if constexpr (RegPipe) {
            uint4* dst4 = reinterpret_cast<uint4*>(&sD[buf ^ 1][0][0]);
#pragma unroll
            for (int r = 0; r < kDnPerT; ++r) {
                const int idx = tid + r * kThreads;
                if (idx < kDnVec) dst4[idx] = rd[r];
            }
        }
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

    for (int s = 0; s < cnt; ++s) {
        acc[s][0] += __shfl_xor(acc[s][0], 1);
        acc[s][0] += __shfl_xor(acc[s][0], 2);
        acc[s][1] += __shfl_xor(acc[s][1], 1);
        acc[s][1] += __shfl_xor(acc[s][1], 2);
        if (a == 0) {
            sY[s][warp * 16 + g]     = acc[s][0];
            sY[s][warp * 16 + g + 8] = acc[s][1];
        }
    }
    __syncthreads();
    if (warp >= cnt) return;

    const std::int32_t slot = slots[warp];
    const std::int32_t n    = ex.down.n;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = sY[warp][lane * 4 + i];
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}

// QWR_C14_MOE_HORIZ=1: Horizontal Shared+Routed up kernel (T = 4, sh_bits = 6).
template <int bits, int ShBits, int Tokens, bool W18 = false>
__global__ __launch_bounds__(kThreads) void up_oneshot_horiz_kernel(
    const Bf16* __restrict__ x_bf16, const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    float* __restrict__ part, std::int32_t kt_per_slice, std::uint32_t* __restrict__ ctr,
    std::uint16_t* __restrict__ xr_dn, std::int32_t slices, const Exl3Weight sh_gate,
    const Exl3Weight sh_up, float* __restrict__ sh_part_gu, std::uint32_t* __restrict__ sh_ctr,
    Bf16* __restrict__ sh_act_bf16) {
    static_assert(Tokens == 4 || Tokens == 6, "up_oneshot_horiz: T == 4 or 6");
    static_assert(bits >= 1 && bits <= 4 && ShBits >= 5);
    constexpr int kS        = kSupStripWords(bits);
    constexpr int kKtc      = kSupChunkKt;
    // Shared gate/up slice geometry: T=4 keeps the horizontal 4 x 32-kt form; T=6 uses the
    // deployed sup6 geometry (8 x 16-kt) so the fp32 partial grouping is bit-identical.
    constexpr int kShSlices = (Tokens == 6) ? 8 : 4;
    constexpr int kShKtPer  = 128 / kShSlices;          // 32 or 16
    constexpr int kShChunks = (kShKtPer * 16) / 128;    // 4 or 2
    constexpr int kShTasks  = kShSlices * 2;
    __shared__ union {
        struct {
            std::uint32_t sT[2][2][kKtc][kS];
            std::int32_t sSlot[kWarps];
            std::int32_t sCnt;
            std::int32_t sWin;
        } r;
        struct {
            std::uint32_t s_xu[Tokens][256];
            float s_u[Tokens][128];
            std::int32_t sWin;
        } sh;
    } sm;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int tid    = static_cast<int>(threadIdx.x);
    const int colblk = static_cast<int>(blockIdx.x);
    const int col0   = colblk * 128;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    int sched_w = 0;
    bool is_shared = false;
    if constexpr (W18) {
        // Pack all shared (slice, projection) tasks into the first work slots so they enter the
        // grid first instead of trailing the routed slices.
        sched_w   = static_cast<int>(blockIdx.y) +
                    static_cast<int>(gridDim.y) * static_cast<int>(blockIdx.z);
        is_shared = sched_w < kShTasks;
    } else {
        is_shared = static_cast<int>(blockIdx.y) >= nslots;
    }
    if (is_shared) {
        int sh_slice;
        bool is_up;
        if constexpr (W18) {
            sh_slice = sched_w >> 1;
            is_up    = (sched_w & 1) != 0;
        } else {
            if (blockIdx.z >= 2u) return;
            sh_slice = static_cast<int>(blockIdx.y) - nslots;
            if (sh_slice < 0 || sh_slice >= kShSlices) return;
            is_up    = (blockIdx.z != 0);
        }
        constexpr int kWords    = 8 * ShBits;
        constexpr int D         = 2;
        const int kt_begin      = sh_slice * kShKtPer;
        const int n             = sh_gate.n;  // 512
        const int k             = sh_gate.k;  // 2048
        const int ntiles        = n >> 4;
        const int ntile         = colblk * kWarps + warp;
        const __half* suh       = is_up ? sh_up.suh : sh_gate.suh;
        const u32* tbase        = reinterpret_cast<const u32*>(is_up ? sh_up.trellis : sh_gate.trellis);

        if (warp < kShChunks) {
            const int kbase = kt_begin * 16 + warp * 128;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const Bf16* src  = x_bf16 + static_cast<std::size_t>(t) * k + kbase;
                const __half* su = suh + kbase;
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = lane * 4 + i;
                    v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
                }
                exl3::had128_wave_scaled(v, lane);
                std::uint32_t* p = &sm.sh.s_xu[t][warp * 64 + lane * 2];
                p[0] = moe_sh_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
                p[1] = moe_sh_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
            }
        }
        __syncthreads();

        float acc[Tokens][2];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

        const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
        const u32* tp   = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
        const u32* last = tp + static_cast<std::size_t>(kShKtPer - 1) * tile_stride;
        const int at    = lane * 8 * ShBits + ShBits - 16;
        const int r0    = at >> 5;
        const int o0    = at & 31;
        int p           = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * ShBits;

        auto load = [&](const u32* tptr, uint2& av, uint2& bv) {
            av = *reinterpret_cast<const uint2*>(tptr + p);
            bv = *reinterpret_cast<const uint2*>(tptr + q);
        };
        auto dot = [&](int ktl, const uint2& av, const uint2& bv) {
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            __half2 f[4];
            moe_sh_dword_words(w0, w1, w2, qsh, fw);
            moe_sh_dword_frags<ShBits>(fw, f);
            const int off = ktl * 8 + a;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const std::uint32_t* xp = &sm.sh.s_xu[t][off];
                const __half2 xa = *reinterpret_cast<const __half2*>(xp);
                const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
                acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
            }
        };

        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) load(tp + static_cast<std::size_t>(d) * tile_stride, A[d], B[d]);
        for (int ktl = 0; ktl < kShKtPer; ktl += D) {
            const int lim = kShKtPer - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                if (src > last) src = last;
                uint2 An, Bn;
                load(src, An, Bn);
                dot(ktl + d, A[d], B[d]);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            acc[t][0] += __shfl_xor(acc[t][0], 1);
            acc[t][0] += __shfl_xor(acc[t][0], 2);
            acc[t][1] += __shfl_xor(acc[t][1], 1);
            acc[t][1] += __shfl_xor(acc[t][1], 2);
        }
        const std::size_t plane = static_cast<std::size_t>(kShSlices) * Tokens * n;
        float* part_base        = is_up ? (sh_part_gu + plane) : sh_part_gu;
        if (a == 0) {
            const int col = ntile * 16 + g;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float* dst = part_base + (static_cast<std::size_t>(sh_slice) * Tokens + t) * n + col;
                dst[0]     = acc[t][0];
                dst[8]     = acc[t][1];
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned old = atomicInc(sh_ctr + colblk, static_cast<unsigned>(kShSlices * 2 - 1));
            sm.sh.sWin         = (old == static_cast<unsigned>(kShSlices * 2 - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm.sh.sWin) return;
        __threadfence();

        if constexpr (Tokens == 4) {
            const bool w_up = (warp >= Tokens);
            const int wt    = w_up ? (warp - Tokens) : warp;
            const float* pb = w_up ? (sh_part_gu + plane) : sh_part_gu;
            float v[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < kShSlices; ++s) {
                const volatile float* ps =
                    pb + (static_cast<std::size_t>(s) * Tokens + wt) * n + col0 + lane * 4;
                v[0] += ps[0];
                v[1] += ps[1];
                v[2] += ps[2];
                v[3] += ps[3];
            }
            exl3::had128_wave_scaled(v, lane);
            const __half* sv = (w_up ? sh_up.svh : sh_gate.svh) + col0;
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float raw = v[i] * __half2float(sv[lane * 4 + i]);
                y[i]            = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(raw)));
            }
            if (w_up) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sm.sh.s_u[wt][lane * 4 + i] = y[i];
            }
            __syncthreads();
            if (!w_up) {
                auto* dst = reinterpret_cast<std::uint16_t*>(sh_act_bf16) +
                            static_cast<std::size_t>(wt) * n + col0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = lane * 4 + i;
                    dst[c] = bf16_bits_of(y[i] / (1.0f + __expf(-y[i])) * sm.sh.s_u[wt][c]);
                }
            }
        } else {
            // Tokens == 6: 12 projection-token reductions over kWarps == 8 warps. Stage the up rows
            // first, then run the gate rows through the same BF16 rounding and SwiGLU expression.
            const float* pb = sh_part_gu + plane;
            for (int wt = warp; wt < Tokens; wt += kWarps) {
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < kShSlices; ++s) {
                    const volatile float* ps =
                        pb + (static_cast<std::size_t>(s) * Tokens + wt) * n + col0 + lane * 4;
                    v[0] += ps[0];
                    v[1] += ps[1];
                    v[2] += ps[2];
                    v[3] += ps[3];
                }
                exl3::had128_wave_scaled(v, lane);
                const __half* sv = sh_up.svh + col0;
                float y[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float raw = v[i] * __half2float(sv[lane * 4 + i]);
                    y[i]            = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(raw)));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) sm.sh.s_u[wt][lane * 4 + i] = y[i];
            }
            __syncthreads();
            for (int wt = warp; wt < Tokens; wt += kWarps) {
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < kShSlices; ++s) {
                    const volatile float* ps =
                        sh_part_gu + (static_cast<std::size_t>(s) * Tokens + wt) * n + col0 + lane * 4;
                    v[0] += ps[0];
                    v[1] += ps[1];
                    v[2] += ps[2];
                    v[3] += ps[3];
                }
                exl3::had128_wave_scaled(v, lane);
                const __half* sv = sh_gate.svh + col0;
                float y[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float raw = v[i] * __half2float(sv[lane * 4 + i]);
                    y[i]            = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(raw)));
                }
                auto* dst = reinterpret_cast<std::uint16_t*>(sh_act_bf16) +
                            static_cast<std::size_t>(wt) * n + col0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = lane * 4 + i;
                    dst[c] = bf16_bits_of(y[i] / (1.0f + __expf(-y[i])) * sm.sh.s_u[wt][c]);
                }
            }
        }
        return;
    }

    int rtask_y = 0;
    int slice   = 0;
    if constexpr (W18) {
        const int rtask = sched_w - kShTasks;
        if (rtask < 0 || rtask >= nslots * slices) return;
        rtask_y = rtask % nslots;
        slice   = rtask / nslots;
    } else {
        rtask_y = static_cast<int>(blockIdx.y);
        slice   = static_cast<int>(blockIdx.z);
    }
    if (rtask_y >= *uniq_n) return;
    const std::int32_t e = uniq[rtask_y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(rtask_y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.gate.k;
    const int kt_total = k / 16;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const __half* xg        = reinterpret_cast<const __half*>(xr);
    const __half* xu = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(nslots + 1) * k;

    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;
    const int ns = cnt;

    float acc_g[Tokens][2];
    float acc_u[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        acc_g[i][0] = acc_g[i][1] = acc_u[i][0] = acc_u[i][1] = 0.0f;
    }

    const std::uint32_t* tgu = reinterpret_cast<const std::uint32_t*>(tg);
    const std::uint32_t* tuu = reinterpret_cast<const std::uint32_t*>(tu);
    const std::size_t sbase  = static_cast<std::size_t>(colblk) *
                               static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    const __half2* xg2 = reinterpret_cast<const __half2*>(xg);
    const __half2* xu2 = reinterpret_cast<const __half2*>(xu);
    constexpr int W    = 8 * bits;
    constexpr int kUpVec = (kKtc * kS) / 4;
    static_assert(kUpVec <= kThreads, "up_oneshot_horiz: 1 uint4/thread max");

    int kt  = kt_begin;
    int buf = 0;
    up_oneshot_fetch<bits>(sm.r.sT[0][0], sm.r.sT[1][0],
                           tgu + sbase + static_cast<std::size_t>(kt_begin) * kS,
                           tuu + sbase + static_cast<std::size_t>(kt_begin) * kS, tid);
    __syncthreads();
    const int wofs = warp * W;
    for (;;) {
        const int nxt   = kt + kKtc;
        const bool more = nxt < kt_end;
        [[maybe_unused]] uint4 rg{}, ru{};
        if constexpr (W18) {
            if (more && tid < kUpVec) {
                rg = reinterpret_cast<const uint4*>(
                         tgu + sbase + static_cast<std::size_t>(nxt) * kS)[tid];
                ru = reinterpret_cast<const uint4*>(
                         tuu + sbase + static_cast<std::size_t>(nxt) * kS)[tid];
            }
        } else if (more) {
            up_oneshot_fetch<bits>(sm.r.sT[0][buf ^ 1], sm.r.sT[1][buf ^ 1],
                                   tgu + sbase + static_cast<std::size_t>(nxt) * kS,
                                   tuu + sbase + static_cast<std::size_t>(nxt) * kS, tid);
        }
        if constexpr (Tokens == 4) {
            if (ns <= 1) {
                up_oneshot_arm<bits, Tokens, 1>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 2) {
                up_oneshot_arm<bits, Tokens, 2>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 3) {
                up_oneshot_arm<bits, Tokens, 3>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_arm<bits, Tokens, 4>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        } else {
            // Tokens == 6: one arm per live-slot count, same fdot2 order as up_oneshot_decode_kernel.
            if (ns <= 1) {
                up_oneshot_arm<bits, Tokens, 1>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 2) {
                up_oneshot_arm<bits, Tokens, 2>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 3) {
                up_oneshot_arm<bits, Tokens, 3>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 4) {
                up_oneshot_arm<bits, Tokens, 4>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else if (ns == 5) {
                up_oneshot_arm<bits, Tokens, 5>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            } else {
                up_oneshot_arm<bits, Tokens, 6>(sm.r.sT[0][buf], sm.r.sT[1][buf], wofs, xg2, xu2,
                                                slots, k, a, i0, i1, sh, kt * 8, acc_g, acc_u);
            }
        }
        if (!more) break;
        if constexpr (W18) {
            if (tid < kUpVec) {
                reinterpret_cast<uint4*>(&sm.r.sT[0][buf ^ 1][0][0])[tid] = rg;
                reinterpret_cast<uint4*>(&sm.r.sT[1][buf ^ 1][0][0])[tid] = ru;
            }
        }
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 1);
        acc_g[s][0] += __shfl_xor(acc_g[s][0], 2);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 1);
        acc_g[s][1] += __shfl_xor(acc_g[s][1], 2);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 1);
        acc_u[s][0] += __shfl_xor(acc_u[s][0], 2);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 1);
        acc_u[s][1] += __shfl_xor(acc_u[s][1], 2);
    }
    if (a == 0) {
        const std::int32_t n = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col                  = (col0 >> 4) * 16 + warp * 16 + g;
        for (int s = 0; s < cnt; ++s) {
            float* pg = part +
                        (static_cast<std::size_t>(slice) * kPartSlots +
                         static_cast<std::size_t>(slots[s])) *
                            static_cast<std::size_t>(n) +
                        col;
            pg[0] = acc_g[s][0];
            pg[8] = acc_g[s][1];
            pg += plane_stride;
            pg[0] = acc_u[s][0];
            pg[8] = acc_u[s][1];
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        const unsigned old  = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                                           static_cast<std::size_t>(rtask_y) * kUpTiles +
                                           static_cast<std::size_t>(blockIdx.x),
                                       last);
        sm.r.sWin = old == last ? 1 : 0;
        std::int32_t n = 0;
        if (sm.r.sWin) {
            for (int t = 0; t < Tokens; ++t) {
                const u32 km = mask_byte(mask, t);
                if (km != 0u) sm.r.sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
            }
        }
        sm.r.sCnt = n;
    }
    __syncthreads();
    if (!sm.r.sWin || warp >= sm.r.sCnt) return;
    __threadfence();

    const std::int32_t slot = sm.r.sSlot[warp];
    const std::int32_t n    = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
    for (int s = 0; s < slices; ++s) {
        const float* gs = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* us = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += gs[i];
            vu[i] += us[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg  = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu  = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud  = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act ? act + static_cast<std::size_t>(slot) * n + col0 : nullptr;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c                  = lane * 4 + i;
        const float gv               = vg[i] * __half2float(svg[c]);
        const float uv               = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        if (act != nullptr) row[c]   = act_bits;
        vr[i]                        = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}

// QWR_C14_MOE_HORIZ=1: Horizontal Shared+Routed down_oneshot_s1 kernel (T = 4, sh_bits = 6).
template <int bits, int ShBits, int Tokens, int ChunkKt = kSupDnChunkKt, bool W18 = false>
__global__ __launch_bounds__(kThreads) void down_oneshot_s1_horiz_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, float* __restrict__ yrot,
    const Bf16* __restrict__ sh_act_bf16, const Exl3Weight sh_down,
    float* __restrict__ sh_part_down) {
    static_assert(Tokens == 4 || Tokens == 6, "down_oneshot_s1_horiz: T == 4 or 6");
    static_assert(bits >= 1 && bits <= 4 && ShBits >= 5);
    constexpr int kS = kSupStripWords(bits);
    // Shared down slice geometry: T=4 keeps the horizontal single 32-kt slice; T=6 uses the
    // deployed sup6 gemv_sup geometry (2 x 16-kt slices) so its fp32 grouping is bit-identical.
    constexpr int kShDnSlices = (Tokens == 6) ? 2 : 1;
    constexpr int kShKt       = 32 / kShDnSlices;  // 32 or 16
    constexpr int kShChunks   = kShKt / 8;         // 4 or 2 (128 k per staged chunk)
    __shared__ union {
        struct {
            std::uint32_t sD[2][ChunkKt][kS];
            float sY[Tokens][128];
        } r;
        struct {
            std::uint32_t s_xu[Tokens][256];
        } sh;
    } sm;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int tid    = static_cast<int>(threadIdx.x);
    const int colblk = static_cast<int>(blockIdx.x);
    const int col0   = colblk * 128;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    bool is_shared = false;
    int routed_y   = 0;
    int sh_slice   = 0;
    if constexpr (W18) {
        is_shared = static_cast<int>(blockIdx.y) < kShDnSlices;
        sh_slice  = static_cast<int>(blockIdx.y);
        routed_y  = static_cast<int>(blockIdx.y) - kShDnSlices;
    } else {
        is_shared = static_cast<int>(blockIdx.y) >= nslots;
        sh_slice  = static_cast<int>(blockIdx.y) - nslots;
        routed_y  = static_cast<int>(blockIdx.y);
    }
    if (is_shared) {
        if (sh_slice < 0 || sh_slice >= kShDnSlices) return;
        constexpr int kWords = 8 * ShBits;
        constexpr int D      = 2;
        const int n          = sh_down.n;  // 2048
        const int k          = sh_down.k;  // 512
        const int ntiles     = n >> 4;
        const int ntile      = colblk * kWarps + warp;
        const int kt_begin   = sh_slice * kShKt;

        if (warp < kShChunks) {
            const int kbase = kt_begin * 16 + warp * 128;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const Bf16* src  = sh_act_bf16 + static_cast<std::size_t>(t) * k + kbase;
                const __half* su = sh_down.suh + kbase;
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = lane * 4 + i;
                    v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
                }
                exl3::had128_wave_scaled(v, lane);
                std::uint32_t* p = &sm.sh.s_xu[t][warp * 64 + lane * 2];
                p[0] = moe_sh_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
                p[1] = moe_sh_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
            }
        }
        __syncthreads();

        float acc[Tokens][2];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

        const u32* tbase              = reinterpret_cast<const u32*>(sh_down.trellis);
        const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
        const u32* tp                 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
        const u32* last               = tp + static_cast<std::size_t>(kShKt - 1) * tile_stride;
        const int at                  = lane * 8 * ShBits + ShBits - 16;
        const int r0                  = at >> 5;
        const int o0                  = at & 31;
        int p                         = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * ShBits;

        auto load = [&](const u32* tptr, uint2& av, uint2& bv) {
            av = *reinterpret_cast<const uint2*>(tptr + p);
            bv = *reinterpret_cast<const uint2*>(tptr + q);
        };
        auto dot = [&](int ktl, const uint2& av, const uint2& bv) {
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            __half2 f[4];
            moe_sh_dword_words(w0, w1, w2, qsh, fw);
            moe_sh_dword_frags<ShBits>(fw, f);
            const int off = ktl * 8 + a;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const std::uint32_t* xp = &sm.sh.s_xu[t][off];
                const __half2 xa = *reinterpret_cast<const __half2*>(xp);
                const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
                acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
            }
        };

        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) load(tp + static_cast<std::size_t>(d) * tile_stride, A[d], B[d]);
        for (int ktl = 0; ktl < kShKt; ktl += D) {
            const int lim = kShKt - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                if (src > last) src = last;
                uint2 An, Bn;
                load(src, An, Bn);
                dot(ktl + d, A[d], B[d]);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            acc[t][0] += __shfl_xor(acc[t][0], 1);
            acc[t][0] += __shfl_xor(acc[t][0], 2);
            acc[t][1] += __shfl_xor(acc[t][1], 1);
            acc[t][1] += __shfl_xor(acc[t][1], 2);
        }
        if (a == 0) {
            const int col = ntile * 16 + g;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float* dst = sh_part_down +
                             (static_cast<std::size_t>(sh_slice) * Tokens + t) * n + col;
                dst[0]     = acc[t][0];
                dst[8]     = acc[t][1];
            }
        }
        return;
    }

    if (routed_y < 0 || routed_y >= *uniq_n) return;
    const std::int32_t e = uniq[routed_y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(routed_y) * kMoeMaskWords;
    std::int32_t slots[Tokens];
    const int cnt = mask_slots<Tokens>(mask, slots);
    if (cnt == 0) return;

    const int k        = ex.down.k;
    const int kt_total = k / 16;  // 32
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half2* xd2 = reinterpret_cast<const __half2*>(xr);

    float acc[Tokens][2];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) acc[i][0] = acc[i][1] = 0.0f;

    const int ns             = cnt;
    const std::uint32_t* tdu = reinterpret_cast<const std::uint32_t*>(td);
    const std::size_t sbase  = static_cast<std::size_t>(colblk) *
                               static_cast<std::size_t>(kt_total) * static_cast<std::size_t>(kS);
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom2<bits>(lane, i0, i1, sh);
    constexpr int W = 8 * bits;
    const int wofs  = warp * W;

    int kt  = 0;
    int buf = 0;
    constexpr int kDnVec  = (ChunkKt * kS) / 4;
    constexpr int kDnPerT = (kDnVec + kThreads - 1) / kThreads;
    down_oneshot_fetch<bits, ChunkKt>(sm.r.sD[0], tdu + sbase, tid);
    __syncthreads();
    for (;;) {
        const int nxt   = kt + ChunkKt;
        const bool more = nxt < kt_total;
        [[maybe_unused]] uint4 rd[kDnPerT];
        if constexpr (W18) {
            if (more) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    tdu + sbase + static_cast<std::size_t>(nxt) * kS);
#pragma unroll
                for (int r = 0; r < kDnPerT; ++r) {
                    const int idx = tid + r * kThreads;
                    if (idx < kDnVec) rd[r] = src4[idx];
                }
            }
        } else if (more) {
            down_oneshot_fetch<bits, ChunkKt>(sm.r.sD[buf ^ 1],
                                              tdu + sbase + static_cast<std::size_t>(nxt) * kS, tid);
        }
        if constexpr (Tokens == 4) {
            if (ns <= 1) {
                down_oneshot_arm<bits, Tokens, 1, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 2) {
                down_oneshot_arm<bits, Tokens, 2, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 3) {
                down_oneshot_arm<bits, Tokens, 3, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else {
                down_oneshot_arm<bits, Tokens, 4, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            }
        } else {
            // Tokens == 6: one arm per live-slot count, same fdot2 order as down_oneshot_s1_decode.
            if (ns <= 1) {
                down_oneshot_arm<bits, Tokens, 1, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 2) {
                down_oneshot_arm<bits, Tokens, 2, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 3) {
                down_oneshot_arm<bits, Tokens, 3, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 4) {
                down_oneshot_arm<bits, Tokens, 4, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else if (ns == 5) {
                down_oneshot_arm<bits, Tokens, 5, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            } else {
                down_oneshot_arm<bits, Tokens, 6, ChunkKt>(sm.r.sD[buf], wofs, xd2, slots, k, a, i0,
                                                           i1, sh, kt * 8, acc);
            }
        }
        if (!more) break;
        if constexpr (W18) {
            uint4* dst4 = reinterpret_cast<uint4*>(&sm.r.sD[buf ^ 1][0][0]);
#pragma unroll
            for (int r = 0; r < kDnPerT; ++r) {
                const int idx = tid + r * kThreads;
                if (idx < kDnVec) dst4[idx] = rd[r];
            }
        }
        __syncthreads();
        buf ^= 1;
        kt = nxt;
    }

    for (int s = 0; s < cnt; ++s) {
        acc[s][0] += __shfl_xor(acc[s][0], 1);
        acc[s][0] += __shfl_xor(acc[s][0], 2);
        acc[s][1] += __shfl_xor(acc[s][1], 1);
        acc[s][1] += __shfl_xor(acc[s][1], 2);
        if (a == 0) {
            sm.r.sY[s][warp * 16 + g]     = acc[s][0];
            sm.r.sY[s][warp * 16 + g + 8] = acc[s][1];
        }
    }
    __syncthreads();
    if (warp >= cnt) return;

    const std::int32_t slot = slots[warp];
    const std::int32_t n    = ex.down.n;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = sm.r.sY[warp][lane * 4 + i];
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}

// ------------------------------------------------------- w6-moe-t1-bw: T = 1 bandwidth-first pass
// The gate/up dot against the in-block rotated activation chunk (the split kernel's per-lane dot
// order verbatim, so the partials are bit-identical for the same slice geometry).
template <int Kt>
__device__ __forceinline__ void moe_dot_up_lds(const __half2 (&fg)[4], const __half2 (&fu)[4],
                                               const __half (&sxr)[2][Kt * 16], int kt, int a,
                                               float (&acc_g)[2], float (&acc_u)[2]) {
    const int at     = kt * 16 + 2 * a;
    const __half2 ga = *reinterpret_cast<const __half2*>(&sxr[0][at]);
    const __half2 gb = *reinterpret_cast<const __half2*>(&sxr[0][at + 8]);
    const __half2 ua = *reinterpret_cast<const __half2*>(&sxr[1][at]);
    const __half2 ub = *reinterpret_cast<const __half2*>(&sxr[1][at + 8]);
    acc_g[0]         = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[0], false);
    acc_g[0]         = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[0], false);
    acc_g[1]         = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[1], false);
    acc_g[1]         = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[1], false);
    acc_u[0]         = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[0], false);
    acc_u[0]         = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[0], false);
    acc_u[1]         = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[1], false);
    acc_u[1]         = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[1], false);
}

// One CTA per (unique expert, 128-column block, k slice) at T = 1. `Kt` k tiles per CTA:
// Kt = 8 (16 slices, one 128-k chunk) or Kt = 16 (8 slices, two chunks). The slot mask of a T = 1
// step has one live bit, exactly like the deployed T = 1 split/fused kernel (mask_slots<1>).
template <int bits, int Kt>
__global__ __launch_bounds__(kThreads) void up_t1_bw_kernel(
    const Bf16* __restrict__ x, const Exl3Experts ex, const std::int32_t* __restrict__ uniq,
    const std::uint64_t* __restrict__ uniq_mask, const std::int32_t* __restrict__ uniq_n,
    std::uint16_t* __restrict__ act, float* __restrict__ part, std::uint32_t* __restrict__ ctr,
    std::uint16_t* __restrict__ xr_dn, std::int32_t slices) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    // 2 projections x Kt*16 rotated k values (128 B / 512 B), plus the winner flag.
    __shared__ __half sXr[2][Kt * 16];
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const int slice      = static_cast<int>(blockIdx.z);
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    const u32 km = mask_byte(mask, 0);
    if (km == 0u) return;
    // T = 1: top-k is over distinct experts, so one masked slot per unique expert.
    const std::int32_t slot = __ffs(static_cast<int>(km)) - 1;

    const int k        = ex.gate.k;  // 2048
    const int kt_total = k / 16;     // 128
    const int kt_begin = slice * Kt;
    const int chunk    = kt_begin * 16;

    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    const std::uint16_t* tg =
        ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const int colblk = col0 >> 7;
    const std::size_t b =
        (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
        static_cast<std::size_t>(warp) * W;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom<bits>(lane, i0, i1, sh);
    const std::uint32_t* p0g = reinterpret_cast<const std::uint32_t*>(tg) + b + i0;
    const std::uint32_t* p1g = reinterpret_cast<const std::uint32_t*>(tg) + b + i1;
    const std::uint32_t* p0u = reinterpret_cast<const std::uint32_t*>(tu) + b + i0;
    const std::uint32_t* p1u = reinterpret_cast<const std::uint32_t*>(tu) + b + i1;

    const int a = lane & 3;
    const int g = lane >> 2;
    float acc_g[2] = {0.0f, 0.0f};
    float acc_u[2] = {0.0f, 0.0f};

    // Issue the first four tiles of both projections before the rotation: the trellis stream and
    // the H128 of the activation chunk are independent, so the CTA's prologue costs one latency
    // instead of the rotation plus the load wait.
    u32 cg0[4], cg1[4], cu0[4], cu1[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const std::size_t o = static_cast<std::size_t>(d) * S;
        cg0[d]              = p0g[o];
        cg1[d]              = p1g[o];
        cu0[d]              = p0u[o];
        cu1[d]              = p1u[o];
    }

    // One warp per (projection, 128-k chunk): H128(x[t] * suh) into LDS. The CTA's k range is
    // Kt*16 wide, so Kt/8 chunks per projection; the same rotate_chunk rot_up_kernel runs.
    constexpr int kChunks   = Kt / 8;
    constexpr int kRotWarps = 2 * kChunks;
    if (warp < kRotWarps) {
        const int proj = warp / kChunks;
        const int j    = warp % kChunks;
        const Bf16* src =
            x + static_cast<std::size_t>(slot / kTopK) * k + chunk + j * 128;
        const __half* pre = (proj == 0 ? ex.gate.suh + static_cast<std::size_t>(e) * ex.gate_suh_stride
                                      : ex.up.suh + static_cast<std::size_t>(e) * ex.up_suh_stride) +
                            chunk + j * 128;
        rotate_chunk(src, pre, &sXr[proj][j * 128], lane);
    }
    __syncthreads();

    // Peeled rolling window: every refill is the tile four steps ahead, so the whole `Kt` range is
    // walked with compile-time byte offsets and one load batch per four tiles.
#pragma unroll
    for (int base = 0; base + 4 < Kt; base += 4) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int kt        = base + d;
            const std::size_t o = static_cast<std::size_t>(kt + 4) * S;
            const u32 ng0       = p0g[o];
            const u32 ng1       = p1g[o];
            const u32 nu0       = p0u[o];
            const u32 nu1       = p1u[o];
            __half2 fg[4], fu[4];
            exl3::lane_frags_pair<bits>(cg0[d], cg1[d], sh, fg);
            exl3::lane_frags_pair<bits>(cu0[d], cu1[d], sh, fu);
            moe_dot_up_lds<Kt>(fg, fu, sXr, kt, a, acc_g, acc_u);
            cg0[d] = ng0;
            cg1[d] = ng1;
            cu0[d] = nu0;
            cu1[d] = nu1;
        }
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int kt = Kt - 4 + d;
        __half2 fg[4], fu[4];
        exl3::lane_frags_pair<bits>(cg0[d], cg1[d], sh, fg);
        exl3::lane_frags_pair<bits>(cu0[d], cu1[d], sh, fu);
        moe_dot_up_lds<Kt>(fg, fu, sXr, kt, a, acc_g, acc_u);
    }

    acc_g[0] += __shfl_xor(acc_g[0], 1);
    acc_g[0] += __shfl_xor(acc_g[0], 2);
    acc_g[1] += __shfl_xor(acc_g[1], 1);
    acc_g[1] += __shfl_xor(acc_g[1], 2);
    acc_u[0] += __shfl_xor(acc_u[0], 1);
    acc_u[0] += __shfl_xor(acc_u[0], 2);
    acc_u[1] += __shfl_xor(acc_u[1], 1);
    acc_u[1] += __shfl_xor(acc_u[1], 2);
    // Same partial layout and stores as the fused/split kernels: gate plane, then up plane.
    if (a == 0) {
        const std::int32_t n = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col = ((col0 >> 4) + warp) * 16 + g;
        float* pg = part +
                    (static_cast<std::size_t>(slice) * kPartSlots +
                     static_cast<std::size_t>(slot)) *
                        static_cast<std::size_t>(n) +
                    col;
        pg[0] = acc_g[0];
        pg[8] = acc_g[1];
        pg += plane_stride;
        pg[0] = acc_u[0];
        pg[8] = acc_u[1];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        sWin = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                             static_cast<std::size_t>(blockIdx.y) * kUpTiles +
                             static_cast<std::size_t>(blockIdx.x),
                         last) == last
                   ? 1
                   : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin || warp != 0) return;

    const std::int32_t n = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* gs = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* us = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += gs[i];
            vu[i] += us[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c                = lane * 4 + i;
        const float gv             = vg[i] * __half2float(svg[c]);
        const float uv             = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        row[c]                     = act_bits;
        vr[i] = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}



// One CTA per (unique expert, 128-column block, k slice) of the down projection at T = 1. `Kt` k
// tiles per CTA: Kt = 4 (8 slices) or Kt = 8 (4 slices). The activation is the fp16 rotation the
// up winner already wrote (xr_dn), so there is no rot_down launch; the last-arrival winner runs the
// down_reduce_kernel epilogue in fixed slice order.
template <int bits, int Kt>
__global__ __launch_bounds__(kThreads) void down_t1_bw_kernel(
    const std::uint16_t* __restrict__ xr_dn, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot, float* __restrict__ part,
    std::uint32_t* __restrict__ ctr, std::int32_t slices) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const int slice      = static_cast<int>(blockIdx.z);
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    const u32 km = mask_byte(mask, 0);
    if (km == 0u) return;
    const std::int32_t slot = __ffs(static_cast<int>(km)) - 1;

    const int k        = ex.down.k;  // 512
    const int kt_total = k / 16;     // 32
    const int kt_begin = slice * Kt;

    constexpr int W = 8 * bits;
    constexpr int S = kExl3TrellisStripTiles * W;
    const std::uint16_t* td =
        ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const int colblk = col0 >> 7;
    const std::size_t b =
        (static_cast<std::size_t>(colblk) * static_cast<std::size_t>(kt_total) + kt_begin) * S +
        static_cast<std::size_t>(warp) * W;
    std::int32_t i0, i1, sh;
    exl3::lane_field_geom<bits>(lane, i0, i1, sh);
    const std::uint32_t* p0 = reinterpret_cast<const std::uint32_t*>(td) + b + i0;
    const std::uint32_t* p1 = reinterpret_cast<const std::uint32_t*>(td) + b + i1;
    const __half* xd        = reinterpret_cast<const __half*>(xr_dn) +
                       static_cast<std::size_t>(slot) * k;

    const int a = lane & 3;
    const int g = lane >> 2;
    float acc[2] = {0.0f, 0.0f};

    u32 c0[4], c1[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const std::size_t o = static_cast<std::size_t>(d) * S;
        c0[d]               = p0[o];
        c1[d]               = p1[o];
    }
#pragma unroll
    for (int base = 0; base + 4 < Kt; base += 4) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int kt        = base + d;
            const std::size_t o = static_cast<std::size_t>(kt + 4) * S;
            const u32 n0        = p0[o];
            const u32 n1        = p1[o];
            __half2 f[4];
            exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
            const int at  = (kt_begin + kt) * 16 + 2 * a;
            const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
            const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
            acc[0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0], false);
            acc[0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0], false);
            acc[1] = __builtin_amdgcn_fdot2(f[2], xa, acc[1], false);
            acc[1] = __builtin_amdgcn_fdot2(f[3], xb, acc[1], false);
            c0[d] = n0;
            c1[d] = n1;
        }
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int kt = Kt - 4 + d;
        __half2 f[4];
        exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
        const int at     = (kt_begin + kt) * 16 + 2 * a;
        const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
        const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
        acc[0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0], false);
        acc[0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0], false);
        acc[1] = __builtin_amdgcn_fdot2(f[2], xa, acc[1], false);
        acc[1] = __builtin_amdgcn_fdot2(f[3], xb, acc[1], false);
    }

    acc[0] += __shfl_xor(acc[0], 1);
    acc[0] += __shfl_xor(acc[0], 2);
    acc[1] += __shfl_xor(acc[1], 1);
    acc[1] += __shfl_xor(acc[1], 2);
    if (a == 0) {
        const std::int32_t n = ex.down.n;
        float* pd = part +
                    (static_cast<std::size_t>(slice) * kPartSlots +
                     static_cast<std::size_t>(slot)) *
                        static_cast<std::size_t>(n) +
                    ((col0 >> 4) + warp) * 16 + g;
        pd[0] = acc[0];
        pd[8] = acc[1];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        sWin = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                             static_cast<std::size_t>(blockIdx.y) * kDnTiles +
                             static_cast<std::size_t>(blockIdx.x),
                         last) == last
                   ? 1
                   : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin || warp != 0) return;

    const std::int32_t n = ex.down.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* p = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    float v[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}


// ------------------------------------------------------------------ verify-width WMMA (A3)
// QWR_MOE_WMMA_VERIFY=1 replaces the per-lane fdot2 verify stream with wave32 16x16x16 WMMA.
//
// Geometry is the prefill expert tile at the verify width: one CTA per (unique expert, 128-column
// output tile), 8 warps x one 16-column n-tile, M = 16 rows padded out of the expert's masked
// slots (a token routes to an expert at most once, so cnt <= top_k * Tokens <= 16 and the mask
// list always fits the tile). The trellis decode, the fp16 weight scatter sB[warp][16][24] and the
// wmma::mma_f32 / ldmatrix calls are the same code up_prefill_kernel runs, so a WMMA verify row is
// bit-identical to the same row of the same expert through the prefill tile (the decode is exact;
// only the fp32 accumulation order inside one 16-k MMA differs from the fdot2 chain).
//
// What changes against up_decode_kernel / down_decode_kernel:
//   * one MMA per (k tile, projection) replaces the per-slot fdot2 / accumulator / shfl reduce
//     stream, so the k loop no longer grows with the slot count and the accumulator set is 2 x 8
//     floats instead of 2 x Tokens x 2 floats. Measured on the gfx1101 build, the fdot2 verify
//     body is 186 slot-independent + 54 * cnt instructions per 16-k step, the WMMA prefill body is
//     199 for the same two tiles: 17% fewer at cnt = 1.14, 32% fewer at cnt = 2.
//   * the freed VGPRs keep the next trellis tile (`kDepth` tiles per projection, 16 VGPR) in
//     flight while the current tile is decoded and MMA'd. The fdot2 GEMV has one 16 B tile per
//     warp in flight, which is why the expert pass sits at ~170 GB/s of the 624 GB/s ceiling
//     (logs/LATENCY_MODEL.md: throughput = bytes-in-flight / latency).
//   * the H128 / svh / SwiGLU epilogue is fused (up) and the H128 / svh epilogue is fused (down),
//     so the verify step needs no up_part / down_part round trip and no up_reduce / down_reduce
//     launch.
//
// Rows past `cnt` are zero in the activation stage and their columns are never read back, so the
// 16-row padding costs MMA issue slots only. Nothing here allocates, so the kernels stay
// hipGraph-capture safe.
constexpr int kVerifyRows  = 16;   // WMMA M (padded verify width)
constexpr int kVerifyPitch = 136;  // activation LDS pitch: 16 B aligned, bank-conflict padding
constexpr int kVerifySb    = 24;   // per-warp weight tile pitch, identical to the prefill kernels
constexpr int kVerifyDepth = 2;    // trellis tiles in flight per projection (16 VGPR, no moves)

static_assert(kMoeMaxTokens == kVerifyRows, "verify WMMA: one MMA row per masked slot");
static_assert(kVerifyDepth == 2, "verify WMMA: the k pipeline is the 2-deep ping-pong below");

// store_c with the row bound the verify width needs: rows >= `rows` keep whatever the previous
// union member left there, and the epilogue never reads them.
__device__ __forceinline__ void store_c_rows(float* dst, int dst_stride, const wmma::FragmentC& d,
                                             int lane, int rows) {
    const int row = wmma::c_row(lane);
    if (row >= rows) return;
    float* base = dst + static_cast<std::int64_t>(row) * dst_stride;
#pragma unroll
    for (int l = 0; l < 8; ++l) base[wmma::c_col(l, lane)] = d.x[l];
}

// Masked slots of one unique expert into LDS, in token order (same list mask_slots<> produces).
// One lane does the 16-iteration scan, so the slot array never lands in private scratch.
__device__ __forceinline__ void mask_slots_to_lds(const std::uint64_t* __restrict__ mask,
                                                  std::int32_t* __restrict__ sSlot,
                                                  std::int32_t* __restrict__ sRows) {
    if (threadIdx.x == 0) {
        int n = 0;
        for (int t = 0; t < kMoeMaxTokens; ++t) {
            const u32 km = mask_byte(mask, t);
            if (km != 0u) sSlot[n++] = t * kTopK + (__ffs(static_cast<int>(km)) - 1);
        }
        *sRows = n;
    }
}

// The prefill weight tile, one projection: the lane's four half2 fragments scatter into
// sB[warp][n][k] (four 32-bit LDS stores: {2a,2a+1} at n=g and n=g+8, then {2a+8,2a+9}), then one
// ldmatrix + one wave32 16x16x16 f16 MMA against the activation tile.
__device__ __forceinline__ void verify_mma1(const __half2 (&f)[4], __half* sBwarp,
                                           const __half* sAproj, wmma::FragmentC& acc, int g,
                                           int a) {
    constexpr int kSbW = kVerifySb / 2;  // dwords per weight-tile row
    auto* sb           = reinterpret_cast<u32*>(sBwarp);
    sb[g * kSbW + a]           = exl3::h2_bits(f[0]);
    sb[g * kSbW + a + 4]       = exl3::h2_bits(f[1]);
    sb[(g + 8) * kSbW + a]     = exl3::h2_bits(f[2]);
    sb[(g + 8) * kSbW + a + 4] = exl3::h2_bits(f[3]);
    __syncwarp();
    wmma::FragmentAB<_Float16> fa;
    wmma::FragmentAB<_Float16> fb;
    wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(sBwarp), kVerifySb);
    wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(sAproj), kVerifyPitch);
    wmma::mma_f32(acc, fa, fb);
    __syncwarp();
}

// gate + up: one MMA each, the up projection scatters over the gate's weight tile.
__device__ __forceinline__ void verify_mma2(const __half2 (&fg)[4], const __half2 (&fu)[4],
                                            __half* sBwarp, const __half* sAgate,
                                            const __half* sAup, wmma::FragmentC& acc_g,
                                            wmma::FragmentC& acc_u, int g, int a) {
    verify_mma1(fg, sBwarp, sAgate, acc_g, g, a);
    verify_mma1(fu, sBwarp, sAup, acc_u, g, a);
}

// One CTA per (unique expert, 128-column tile) at the verify width: gate+up+SwiGLU.
template <int bits>
__global__ __launch_bounds__(kThreads) void up_verify_wmma_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    // The mask list lives inside the k stage so the union below stays exactly 16 KB (the
    // 4-blocks/CU target); the epilogue hoists the two slot ids it needs before sY overwrites it.
    struct KStage {
        __half sA[2][kVerifyRows][kVerifyPitch];
        __half sB[kWarps][16][kVerifySb];
        std::int32_t sSlot[kVerifyRows];
        std::int32_t sRows;
    };
    // sA/sB are dead before the output transform: sY aliases them exactly as in the prefill
    // kernels (16 KB, which is what the 4-blocks/CU target needs).
    __shared__ __align__(16) union {
        KStage k;
        float sY[2][kVerifyRows][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sSlot = sm.k.sSlot;
    auto& sRows = sm.k.sRows;
    auto& sY = sm.sY;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const int e    = uniq[blockIdx.y];
    const std::uint64_t* mask = uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    mask_slots_to_lds(mask, sSlot, &sRows);
    __syncthreads();
    const int cnt = sRows;
    if (cnt == 0) return;

    const int k          = ex.gate.k;     // 2048
    const int ntiles     = ex.gate.n >> 4;  // 32 n-tiles per projection
    const int kt_total   = k / 16;        // 128
    const int kb_total   = kt_total / 8;  // 16 blocks of 128 k
    const int ntile      = (col0 >> 4) + warp;
    // strip-v1 QWR_TRELLIS_REPACK: the eight warp tiles of one k step are contiguous, so the
    // k-step stride is the strip width and the base carries the col-block/warp offset.
    const bool strip     = layout == kExl3TrellisLayoutStrip;
    const int tadv       = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff       = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : ntile) *
                           (8 * bits);
    const __half* xg     = reinterpret_cast<const __half*>(xr);
    const __half* xu     = xg + static_cast<std::size_t>(nslots + 1) * k;
    const std::uint32_t* tgw =
        reinterpret_cast<const std::uint32_t*>(ex.gate.trellis +
                                               static_cast<std::size_t>(e) * ex.gate_trellis_stride) +
        static_cast<std::size_t>(toff);
    const std::uint32_t* tuw =
        reinterpret_cast<const std::uint32_t*>(ex.up.trellis +
                                               static_cast<std::size_t>(e) * ex.up_trellis_stride) +
        static_cast<std::size_t>(toff);
    const int g = lane >> 2;
    const int a = lane & 3;
    std::int32_t wi[4];
    std::int32_t o0 = 0;
    exl3::lane_window<bits>(lane, wi, o0);

    // Zero the padded rows once; the k loop only rewrites rows < cnt.
    for (int i = static_cast<int>(threadIdx.x); i < kVerifyRows * (128 / 8); i += kThreads) {
        const int r = i >> 4;
        const int c = (i & 15) * 8;
        *reinterpret_cast<uint4*>(&sA[0][r][c]) = uint4{};
        *reinterpret_cast<uint4*>(&sA[1][r][c]) = uint4{};
    }
    // One uint4 per projection per thread: 16 rows x 16 vectors = 256 = kThreads.
    const int sr = static_cast<int>(threadIdx.x) >> 4;
    const int sc = (static_cast<int>(threadIdx.x) & 15) * 8;
    __syncthreads();

    wmma::FragmentC acc_g{};
    wmma::FragmentC acc_u{};
    uint4 ag = exl3::lane_words(tgw, wi);
    uint4 au = exl3::lane_words(tuw, wi);
    uint4 bg = exl3::lane_words(tgw + tadv, wi);
    uint4 bu = exl3::lane_words(tuw + tadv, wi);

    // One barrier pair per 128-k block; the kk steps inside are unrolled and the ping-pong keeps the
    // trellis loads of the next block in flight across the sync, so the outer loop stays rolled.
#pragma unroll 1
    for (int kb = 0; kb < kb_total; ++kb) {
        if (sr < cnt) {
            const std::size_t at = static_cast<std::size_t>(sSlot[sr]) * k + kb * 128 + sc;
            *reinterpret_cast<uint4*>(&sA[0][sr][sc]) = *reinterpret_cast<const uint4*>(xg + at);
            *reinterpret_cast<uint4*>(&sA[1][sr][sc]) = *reinterpret_cast<const uint4*>(xu + at);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            __half2 fg[4], fu[4];
            // ping: consume kt, refill with kt + 2 (same registers, no moves)
            const int kt0 = kb * 8 + kk;
            exl3::lane_frags_from4<bits>(ag, o0, fg);
            exl3::lane_frags_from4<bits>(au, o0, fu);
            {
                const int nkt = std::min(kt0 + 2, kt_total - 1);
                ag = exl3::lane_words(tgw + static_cast<std::size_t>(nkt) * tadv, wi);
                au = exl3::lane_words(tuw + static_cast<std::size_t>(nkt) * tadv, wi);
            }
            verify_mma2(fg, fu, &sB[warp][0][0], &sA[0][0][kk * 16], &sA[1][0][kk * 16], acc_g,
                        acc_u, g, a);
            // pong: consume kt + 1, refill with kt + 3
            exl3::lane_frags_from4<bits>(bg, o0, fg);
            exl3::lane_frags_from4<bits>(bu, o0, fu);
            {
                const int nkt = std::min(kt0 + 3, kt_total - 1);
                bg = exl3::lane_words(tgw + static_cast<std::size_t>(nkt) * tadv, wi);
                bu = exl3::lane_words(tuw + static_cast<std::size_t>(nkt) * tadv, wi);
            }
            verify_mma2(fg, fu, &sB[warp][0][0], &sA[0][0][(kk + 1) * 16], &sA[1][0][(kk + 1) * 16],
                        acc_g, acc_u, g, a);
        }
        __syncthreads();
    }

    // sY aliases the k stage, mask list included: take the two slot ids this warp owns first.
    const std::int32_t slot0 = sSlot[warp * 2];
    const std::int32_t slot1 = sSlot[warp * 2 + 1];
    __syncthreads();
    store_c_rows(&sY[0][0][warp * 16], 128, acc_g, lane, cnt);
    store_c_rows(&sY[1][0][warp * 16], 128, acc_u, lane, cnt);
    __syncthreads();
    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (r >= cnt) continue;
        float vg[4], vu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = sY[0][r][lane * 4 + i];
            vu[i] = sY[1][r][lane * 4 + i];
        }
        exl3::had128_wave_scaled(vg, lane);
        exl3::had128_wave_scaled(vu, lane);
        std::uint16_t* row =
            act + static_cast<std::size_t>(rr == 0 ? slot0 : slot1) * ex.gate.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c    = lane * 4 + i;
            const float gv = vg[i] * __half2float(svg[c]);
            const float uv = vu[i] * __half2float(svu[c]);
            row[c]         = bf16_bits_of(silu(gv) * uv);
        }
    }
}

// One CTA per (unique expert, 128-column tile) at the verify width: down + H128/svh -> yrot.
// The activation plane is the rotated SwiGLU output rot_down_kernel already wrote, so this is the
// prefill down tile with the mask-driven row list.
template <int bits>
__global__ __launch_bounds__(kThreads) void down_verify_wmma_kernel(
    const std::uint16_t* __restrict__ xr_rot, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot, std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    struct KStage {
        __half sA[kVerifyRows][kVerifyPitch];
        __half sB[kWarps][16][kVerifySb];
        std::int32_t sSlot[kVerifyRows];
        std::int32_t sRows;
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[kVerifyRows][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sSlot = sm.k.sSlot;
    auto& sRows = sm.k.sRows;
    auto& sY = sm.sY;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col0 = static_cast<int>(blockIdx.x) * 128;
    const int e    = uniq[blockIdx.y];
    const std::uint64_t* mask = uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    mask_slots_to_lds(mask, sSlot, &sRows);
    __syncthreads();
    const int cnt = sRows;
    if (cnt == 0) return;

    const int k        = ex.down.k;         // 512
    const int ntiles   = ex.down.n >> 4;    // 128 n-tiles
    const int kt_total = k / 16;            // 32
    const int kb_total = kt_total / 8;      // 4 blocks of 128 k
    const int ntile    = (col0 >> 4) + warp;
    const bool strip   = layout == kExl3TrellisLayoutStrip;
    const int tadv     = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff     = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : ntile) *
                         (8 * bits);
    const __half* xd   = reinterpret_cast<const __half*>(xr_rot);
    const std::uint32_t* tdw =
        reinterpret_cast<const std::uint32_t*>(ex.down.trellis +
                                               static_cast<std::size_t>(e) * ex.down_trellis_stride) +
        static_cast<std::size_t>(toff);
    const int g = lane >> 2;
    const int a = lane & 3;
    std::int32_t wi[4];
    std::int32_t o0 = 0;
    exl3::lane_window<bits>(lane, wi, o0);

    for (int i = static_cast<int>(threadIdx.x); i < kVerifyRows * (128 / 8); i += kThreads) {
        const int r = i >> 4;
        const int c = (i & 15) * 8;
        *reinterpret_cast<uint4*>(&sA[r][c]) = uint4{};
    }
    const int sr = static_cast<int>(threadIdx.x) >> 4;
    const int sc = (static_cast<int>(threadIdx.x) & 15) * 8;
    __syncthreads();

    wmma::FragmentC acc{};
    uint4 ad = exl3::lane_words(tdw, wi);
    uint4 bd = exl3::lane_words(tdw + tadv, wi);

    // One barrier pair per 128-k block; the kk steps inside are unrolled and the ping-pong keeps the
    // trellis loads of the next block in flight across the sync, so the outer loop stays rolled.
#pragma unroll 1
    for (int kb = 0; kb < kb_total; ++kb) {
        if (sr < cnt) {
            const std::size_t at = static_cast<std::size_t>(sSlot[sr]) * k + kb * 128 + sc;
            *reinterpret_cast<uint4*>(&sA[sr][sc]) = *reinterpret_cast<const uint4*>(xd + at);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            __half2 f[4];
            const int kt0 = kb * 8 + kk;
            exl3::lane_frags_from4<bits>(ad, o0, f);
            {
                const int nkt = std::min(kt0 + 2, kt_total - 1);
                ad = exl3::lane_words(tdw + static_cast<std::size_t>(nkt) * tadv, wi);
            }
            verify_mma1(f, &sB[warp][0][0], &sA[0][kk * 16], acc, g, a);
            exl3::lane_frags_from4<bits>(bd, o0, f);
            {
                const int nkt = std::min(kt0 + 3, kt_total - 1);
                bd = exl3::lane_words(tdw + static_cast<std::size_t>(nkt) * tadv, wi);
            }
            verify_mma1(f, &sB[warp][0][0], &sA[0][(kk + 1) * 16], acc, g, a);
        }
        __syncthreads();
    }

    // sY aliases the k stage, mask list included: take the two slot ids this warp owns first.
    const std::int32_t slot0 = sSlot[warp * 2];
    const std::int32_t slot1 = sSlot[warp * 2 + 1];
    __syncthreads();
    store_c_rows(&sY[0][warp * 16], 128, acc, lane, cnt);
    __syncthreads();

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (r >= cnt) continue;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        float* dst = yrot + static_cast<std::size_t>(rr == 0 ? slot0 : slot1) * ex.down.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
    }
}

// --------------------------------------------------------- split-K reduction + output transform

// One wave per (slot, 128-column tile): add the k-slice partials in fixed slice order, then run
// the same H128 / svh epilogue the fused kernel runs in-block. H128 is linear, so summing the
// slices before the transform is the same quantity as the fused accumulation (fp32 regroup only)
// and the fixed order keeps the result deterministic (no atomics). Blocks are addressed by routed
// slot (s = t * top_k + k), so one launch covers every slot of the verify step; the expert scale
// vector comes from idx[slot]. This is identical to the old mask lookup at M == 1.
__global__ __launch_bounds__(32) void up_reduce_kernel(const float* __restrict__ part,
                                                       const Exl3Experts ex,
                                                       const std::int32_t* __restrict__ idx,
                                                       std::uint16_t* __restrict__ act,
                                                       std::int32_t slices) {
    const int lane       = static_cast<int>(threadIdx.x);
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t slot = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t e    = idx[slot];
    if (e < 0) return;

    const std::int32_t n = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
    for (int s = 0; s < slices; ++s) {
        const float* g = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* u = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += g[i];
            vu[i] += u[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c    = lane * 4 + i;
        const float gv = vg[i] * __half2float(svg[c]);
        const float uv = vu[i] * __half2float(svu[c]);
        row[c]         = bf16_bits_of(silu(gv) * uv);
    }
}

__global__ __launch_bounds__(32) void down_reduce_kernel(const float* __restrict__ part,
                                                         const Exl3Experts ex,
                                                         const std::int32_t* __restrict__ idx,
                                                         float* __restrict__ yrot,
                                                         std::int32_t slices) {
    const int lane       = static_cast<int>(threadIdx.x);
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const std::int32_t slot = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t e    = idx[slot];
    if (e < 0) return;

    const std::int32_t n = ex.down.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* p = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}


// ---------------------------------------------------------------------------------------- combine
// y[t][c] = sum_k wts[t][k] * yrot[slot(t,k)][c] + sigmoid(sh_gate) * y_shared, then the 4-stream
// GR residual write. One wave per (token, 128-column chunk); the shared expert and X are FP32.
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ yrot,
                                                     const float* __restrict__ wts,
                                                     const float* __restrict__ y_shared,
                                                     const float* __restrict__ sh_gate,
                                                     const float* __restrict__ inj,
                                                     float* __restrict__ X, std::int32_t n,
                                                     std::int32_t rows) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.y) * kWarps + warp;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (row >= rows) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < kTopK; ++k) {
        const std::int32_t slot = row * kTopK + k;
        const float w           = wts[slot];
        if (w == 0.0f) continue;
        const float* src        = yrot + static_cast<std::size_t>(slot) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(w, src[i], acc[i]);
    }
    if (y_shared != nullptr) {
        const float g   = sh_gate != nullptr ? sh_gate[row] : 1.0f;
        const float* sh = y_shared + static_cast<std::size_t>(row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(g, sh[i], acc[i]);
    }
    float* xb       = X + static_cast<std::size_t>(row) * kStreamH + chunk + lane * 4;
    const float* ib = inj + static_cast<std::size_t>(row) * kStreams;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::size_t at = static_cast<std::size_t>(s) * kHid + c;
            xb[at]               = __fmaf_rn(ib[s], acc[c], xb[at]);
        }
    }
}

// QWR_SHEXP_BW: combine_kernel with the shared-expert down epilogue folded in. `part` is the
// split-K partial layout [slices][rows][n]; the ascending slice sum, H128 and svh multiply are
// out_had_kernel's arithmetic, and the result is added to the routed sum with the same fmaf the
// default path applies to the materialized y_shared row. `y_shared` is still written for debug
// parity with the unfused path.
__global__ void __launch_bounds__(256) combine_shared_kernel(
    const float* __restrict__ yrot, const float* __restrict__ wts, const float* __restrict__ part,
    std::int32_t slices, const __half* __restrict__ svh, float* __restrict__ y_shared,
    const float* __restrict__ sh_gate, const float* __restrict__ inj, float* __restrict__ X,
    std::int32_t n, std::int32_t rows) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.y) * kWarps + warp;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (row >= rows) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < kTopK; ++k) {
        const std::int32_t slot = row * kTopK + k;
        const float w           = wts[slot];
        if (w == 0.0f) continue;
        const float* src        = yrot + static_cast<std::size_t>(slot) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(w, src[i], acc[i]);
    }

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* p =
        part + static_cast<std::size_t>(row) * n + chunk + lane * 4;
    const std::size_t row_stride = static_cast<std::size_t>(rows) * n;
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * row_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const float g     = sh_gate != nullptr ? sh_gate[row] : 1.0f;
    const __half* sv  = svh + chunk;
    float* sh_out     = y_shared + static_cast<std::size_t>(row) * n + chunk + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sh = v[i] * __half2float(sv[lane * 4 + i]);
        sh_out[i]      = sh;
        acc[i]         = __fmaf_rn(g, sh, acc[i]);
    }

    float* xb       = X + static_cast<std::size_t>(row) * kStreamH + chunk + lane * 4;
    const float* ib = inj + static_cast<std::size_t>(row) * kStreams;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::size_t at = static_cast<std::size_t>(s) * kHid + c;
            xb[at]               = __fmaf_rn(ib[s], acc[c], xb[at]);
        }
    }
}

// QWR_SUP12_COMBINE_64=1: 1-warp-per-CTA combine_shared_kernel -> grid(16, rows) = 64 CTAs on
// 60 CUs at T=4 (vs 16 CTAs / 44 idle CUs), float4 vectorized loads, skips dead y_shared store.
__global__ void __launch_bounds__(32) combine_shared_64_kernel(
    const float* __restrict__ yrot, const float* __restrict__ wts, const float* __restrict__ part,
    std::int32_t slices, const __half* __restrict__ svh, const float* __restrict__ sh_gate,
    const float* __restrict__ inj, float* __restrict__ X, std::int32_t n, std::int32_t rows) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int row   = static_cast<int>(blockIdx.y);
    if (row >= rows) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < kTopK; ++k) {
        const std::int32_t slot = row * kTopK + k;
        const float w           = wts[slot];
        if (w == 0.0f) continue;
        const float4 s4 =
            *reinterpret_cast<const float4*>(yrot + static_cast<std::size_t>(slot) * n + chunk + lane * 4);
        acc[0] = __fmaf_rn(w, s4.x, acc[0]);
        acc[1] = __fmaf_rn(w, s4.y, acc[1]);
        acc[2] = __fmaf_rn(w, s4.z, acc[2]);
        acc[3] = __fmaf_rn(w, s4.w, acc[3]);
    }

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* p               = part + static_cast<std::size_t>(row) * n + chunk + lane * 4;
    const std::size_t row_stride = static_cast<std::size_t>(rows) * n;
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float4 q4 = *reinterpret_cast<const float4*>(p + static_cast<std::size_t>(s) * row_stride);
        v[0] += q4.x;
        v[1] += q4.y;
        v[2] += q4.z;
        v[3] += q4.w;
    }
    exl3::had128_wave_scaled(v, lane);

    const float g    = sh_gate != nullptr ? sh_gate[row] : 1.0f;
    const __half* sv = svh + chunk + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sh = v[i] * __half2float(sv[i]);
        acc[i]         = __fmaf_rn(g, sh, acc[i]);
    }

    float* xb       = X + static_cast<std::size_t>(row) * kStreamH + chunk + lane * 4;
    const float4 ib = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(row) * kStreams);
    const float iv[4] = {ib.x, ib.y, ib.z, ib.w};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp = xb + static_cast<std::size_t>(s) * kHid;
        float4 x4 = *reinterpret_cast<const float4*>(xp);
        x4.x = __fmaf_rn(iv[s], acc[0], x4.x);
        x4.y = __fmaf_rn(iv[s], acc[1], x4.y);
        x4.z = __fmaf_rn(iv[s], acc[2], x4.z);
        x4.w = __fmaf_rn(iv[s], acc[3], x4.w);
        *reinterpret_cast<float4*>(xp) = x4;
    }
}

// ------------------------------------------------------------------------------- prefill work list
__global__ void count_kernel(const std::int32_t* __restrict__ idx, std::int32_t nslots,
                             std::int32_t* __restrict__ counts) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i < nslots && idx[i] >= 0) atomicAdd(counts + idx[i], 1);
}

constexpr int kPreTile = 16;
// Hot experts (count >= hot_min) get 64-slot tiles: the trellis decode is amortised over four
// 16-slot MMA groups, and any remainder stays on the 16-slot cold path.
constexpr int kHotTile   = 64;
constexpr int kHotGroups = kHotTile / kPreTile;
constexpr int kHotMin    = 64;
// A 33..63-slot remainder normally costs 3 or 4 separate tile decodes.
// The grouped path already zero-pads its input, and masks all output writes.
// Size the work list and grids from the same lower bound as the planner.
int astra_group_min() {
    static const int threshold = [] {
        const char* s = std::getenv("QWR_ASTRA_GROUP_MIN");
        const int n = s ? std::atoi(s) : 0;
        return n > kPreTile && n < kHotTile ? n : kHotMin;
    }();
    return threshold;
}
constexpr int kHotK      = 128; // k values staged per LDS block in the hot-expert kernels
constexpr int kHotBlocks = 2;   // hot-expert CTAs/CU the 23 KB KStage leaves room for

__global__ void build_tiles_kernel(const std::int32_t* __restrict__ idx, std::int32_t nslots,
                                   std::int32_t* __restrict__ counts, std::int32_t* __restrict__ fill,
                                   int4* __restrict__ tiles, std::int32_t* __restrict__ tiles_n,
                                   int4* __restrict__ hot_tiles,
                                   std::int32_t* __restrict__ hot_tiles_n, std::int32_t hot_min,
                                   std::int32_t* __restrict__ slot_list) {
    __shared__ std::int32_t slot_off[kMoeExperts];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        std::int32_t o  = 0;
        std::int32_t tl = 0;
        std::int32_t hl = 0;
        for (int e = 0; e < kMoeExperts; ++e) {
            slot_off[e] = o;
            const std::int32_t c = counts[e];
            if (hot_min > 0 && c >= hot_min) {
                const std::int32_t hg = (c + kHotTile - hot_min) / kHotTile;
                const std::int32_t rm = std::max(0, c - hg * kHotTile);
                hl += hg;
                tl += (rm + kPreTile - 1) / kPreTile;
            } else {
                tl += (c + kPreTile - 1) / kPreTile;
            }
            o += c;
        }
        *tiles_n     = tl;
        *hot_tiles_n = hl;
        tl           = 0;
        hl           = 0;
        for (int e = 0; e < kMoeExperts; ++e) {
            const std::int32_t c = counts[e];
            if (hot_min > 0 && c >= hot_min) {
                const std::int32_t hg  = (c + kHotTile - hot_min) / kHotTile;
                const std::int32_t rem = std::max(0, c - hg * kHotTile);
                for (int i = 0; i < hg; ++i) {
                    hot_tiles[hl + i] =
                        make_int4(e, slot_off[e] + i * kHotTile, std::min(kHotTile, c - i * kHotTile), 0);
                }
                hl += hg;
                const std::int32_t nt = (rem + kPreTile - 1) / kPreTile;
                for (int i = 0; i < nt; ++i) {
                    tiles[tl + i] = make_int4(e, slot_off[e] + hg * kHotTile + i * kPreTile,
                                              std::min(kPreTile, rem - i * kPreTile), 0);
                }
                tl += nt;
            } else {
                const std::int32_t nt = (c + kPreTile - 1) / kPreTile;
                for (int i = 0; i < nt; ++i) {
                    tiles[tl + i] = make_int4(e, slot_off[e] + i * kPreTile,
                                              std::min(kPreTile, c - i * kPreTile), 0);
                }
                tl += nt;
            }
        }
    }
    __syncthreads();
    for (int s = tid; s < nslots; s += static_cast<int>(blockDim.x)) {
        const std::int32_t e   = idx[s];
        if (e < 0) continue;
        const std::int32_t pos = slot_off[e] + atomicAdd(fill + e, 1);
        slot_list[pos]         = s;
    }
}

// ----------------------------------------------------------------------------------- prefill gemm
// One block: 16 slots of one expert x 128 output columns. The gate and up A tiles are staged in
// LDS per 128-wide k block (fp16, rows past the tile's count zeroed).
template <int bits, bool Fast = false>
__global__ __launch_bounds__(kThreads) void up_prefill_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    std::int32_t nslots, std::uint16_t* __restrict__ act, std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    // sA/sB are dead before the output transform, so sY aliases them: 28.7 KB -> 21 KB, which
    // takes the up kernel from 2 to 3 blocks/CU (the 136/24 pitches are bank-conflict padding).
    struct KStage {
        __half sA[2][16][136];
        __half sB[kWarps][16][24];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[2][16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int k           = ex.gate.k;
    const int ntiles      = ex.gate.n >> 4;
    const int kblocks     = k / 128;
    const int kt_total    = k / 16;
    const bool strip      = layout == kExl3TrellisLayoutStrip;
    const int tadv        = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff =
        (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : (col0 >> 4) + warp) *
        (8 * bits);

    const std::uint16_t* tg = ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride;
    const std::uint16_t* tu = ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride;
    const std::size_t xu_off = static_cast<std::size_t>(nslots + 1) * k;

    wmma::FragmentC acc_g{};
    wmma::FragmentC acc_u{};

    const __half* xg_h = reinterpret_cast<const __half*>(xr);
    const __half* xu_h = xg_h + xu_off;
    const int g_lane   = lane >> 2;
    const int a_lane   = lane & 3;
    std::int32_t fi0 = 0, fi1 = 0, fsh = 0;
    if constexpr (Fast && bits <= 4) {
        exl3::lane_field_geom2<bits>(lane, fi0, fi1, fsh);
    }

    for (int kb = 0; kb < kblocks; ++kb) {
        if constexpr (Fast) {
            // 16 rows x 16 uint4s/row = 256 uint4s -> 1 uint4/thread (8x fewer loads!).
            const int tid = static_cast<int>(threadIdx.x);
            const int r   = tid >> 4;
            const int c8  = (tid & 15) * 8;
            uint4 vg{}, vu{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                const std::size_t at    = static_cast<std::size_t>(slot) * k + kb * 128 + c8;
                vg = *reinterpret_cast<const uint4*>(xg_h + at);
                vu = *reinterpret_cast<const uint4*>(xu_h + at);
            }
            *reinterpret_cast<uint4*>(&sA[0][r][c8]) = vg;
            *reinterpret_cast<uint4*>(&sA[1][r][c8]) = vu;
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < 16 * 128; i += kThreads) {
                const int r = i >> 7;
                const int c = i & 127;
                __half g    = __float2half_rn(0.0f);
                __half u    = __float2half_rn(0.0f);
                if (r < cnt) {
                    const std::int32_t slot = slot_list[sb + r];
                    g = exl3::h_from_bits(
                        xr[static_cast<std::size_t>(slot) * k + kb * 128 + c]);
                    u = exl3::h_from_bits(
                        xr[xu_off + static_cast<std::size_t>(slot) * k + kb * 128 + c]);
                }
                sA[0][r][c] = g;
                sA[1][r][c] = u;
            }
        }
        __syncthreads();

        if constexpr (Fast && bits <= 4) {
            const u32* tg0 = reinterpret_cast<const u32*>(tg) + toff + static_cast<std::size_t>(kb * 8) * tadv;
            const u32* tu0 = reinterpret_cast<const u32*>(tu) + toff + static_cast<std::size_t>(kb * 8) * tadv;
            u32 g0 = tg0[fi0], g1 = tg0[fi1];
            u32 u0 = tu0[fi0], u1 = tu0[fi1];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                u32 ng0 = 0, ng1 = 0, nu0 = 0, nu1 = 0;
                if (kk + 1 < 8) {
                    const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                    ng0 = tg0[noff + fi0];
                    ng1 = tg0[noff + fi1];
                    nu0 = tu0[noff + fi0];
                    nu1 = tu0[noff + fi1];
                }
                __half2 fg[4], fu[4];
                exl3::lane_frags_fast<bits>(g0, g1, fsh, fg);
                exl3::lane_frags_fast<bits>(u0, u1, fsh, fu);
                wmma::FragmentAB<_Float16> fa, fb;
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[0][0][kk * 16]), 136);
                __half* dstB = &sB[warp][0][0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = fg[0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = fg[1];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = fg[2];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = fg[3];
                __syncwarp();
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
                wmma::mma_f32(acc_g, fa, fb);
                __syncwarp();

                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[1][0][kk * 16]), 136);
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = fu[0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = fu[1];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = fu[2];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = fu[3];
                __syncwarp();
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
                wmma::mma_f32(acc_u, fa, fb);
                __syncwarp();
                g0 = ng0; g1 = ng1; u0 = nu0; u1 = nu1;
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                const std::size_t off = static_cast<std::size_t>(kb * 8 + kk) * tadv;
                __half2 fg[4];
                __half2 fu[4];
                exl3::lane_frags<bits>(reinterpret_cast<const u32*>(tg) + toff + off, lane, fg);
                exl3::lane_frags<bits>(reinterpret_cast<const u32*>(tu) + toff + off, lane, fu);

                // A = the weight tile as [n][k] (wave32 WMMA A is [n][k] row-major), B = the
                // activation tile [slot][k]; D[c_row = slot][c_col = n].
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[0][0][kk * 16]), 136);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hg = fg[j >> 1];
                    sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                        (j & 1) ? __high2half(hg) : __low2half(hg);
                }
                __syncwarp();
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 24);
                wmma::mma_f32(acc_g, fa, fb);
                __syncwarp();

                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[1][0][kk * 16]), 136);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hu = fu[j >> 1];
                    sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                        (j & 1) ? __high2half(hu) : __low2half(hu);
                }
                __syncwarp();
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 24);
                wmma::mma_f32(acc_u, fa, fb);
                __syncwarp();
            }
        }
        __syncthreads();
    }

    wmma::store_c(&sY[0][0][warp * 16], 128, acc_g, lane);
    wmma::store_c(&sY[1][0][warp * 16], 128, acc_u, lane);
    __syncthreads();

    const __half* svg =
        ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (r >= cnt) continue;
        float vg[4], vu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = sY[0][r][lane * 4 + i];
            vu[i] = sY[1][r][lane * 4 + i];
        }
        exl3::had128_wave_scaled(vg, lane);
        exl3::had128_wave_scaled(vu, lane);
        std::uint16_t* row = act + static_cast<std::size_t>(slot_list[sb + r]) * ex.gate.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c    = lane * 4 + i;
            const float gv = vg[i] * __half2float(svg[c]);
            const float uv = vu[i] * __half2float(svu[c]);
            row[c]         = bf16_bits_of(silu(gv) * uv);
        }
    }
}

// One block: 64 slots of one expert x 128 output columns, one projection per launch. The weight
// tile is decoded once per k step and applied to four 16-slot groups, so the trellis decode is
// amortised over 64 slots. Gate and up run as separate passes (the gate output goes to the fp32
// gscratch): staging only one projection keeps the KStage union at 23 KB (the 136/24 pitches match
// the cold kernels), so two CTAs fit per CU. `GatePass` stores H128(gate)*svh; otherwise the up
// pass reads it back and applies SwiGLU.
template <int bits, bool GatePass, bool Fast = false>
__global__ __launch_bounds__(kThreads, kHotBlocks) void up_prefill_hot_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    std::int32_t nslots, float* __restrict__ gscratch, std::uint16_t* __restrict__ act,
    std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    struct KStage {
        __half sA[kHotTile][kHotK + 8];
        __half sB[kWarps][16][24];
    };
    // sA/sB are dead before the output transform, so sY aliases them (same trick as the cold
    // kernels). 64 slots x 128 k: 17 KB + 6 KB = 23 KB, sY is 8 KB.
    __shared__ __align__(16) union {
        KStage k;
        float sY[16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;

    const Exl3Weight& w = GatePass ? ex.gate : ex.up;
    const std::size_t trellis_stride =
        GatePass ? ex.gate_trellis_stride : ex.up_trellis_stride;
    const std::size_t svh_stride = GatePass ? ex.gate_svh_stride : ex.up_svh_stride;
    const int k                  = w.k;
    const int ntiles             = w.n >> 4;
    const int kblocks            = k / kHotK;
    const int kt_total           = k / 16;
    const bool strip             = layout == kExl3TrellisLayoutStrip;
    const int tadv               = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff =
        (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : (col0 >> 4) + warp) *
        (8 * bits);

    const std::uint16_t* tw = w.trellis + static_cast<std::size_t>(e) * trellis_stride;
    const __half* xw = reinterpret_cast<const __half*>(xr) +
                       (GatePass ? 0 : static_cast<std::size_t>(nslots + 1) * k);
    const int g_lane = lane >> 2;
    const int a_lane = lane & 3;
    std::int32_t fi0 = 0, fi1 = 0, fsh = 0;
    if constexpr (Fast && bits <= 4) {
        exl3::lane_field_geom2<bits>(lane, fi0, fi1, fsh);
    }

    wmma::FragmentC acc[kHotGroups];
#pragma unroll
    for (int g = 0; g < kHotGroups; ++g) acc[g] = {};

    for (int kb = 0; kb < kblocks; ++kb) {
        constexpr int kVecsPerRow = kHotK / 8;
        for (int i = static_cast<int>(threadIdx.x); i < kHotTile * kVecsPerRow; i += kThreads) {
            const int r = i / kVecsPerRow;
            const int c = (i % kVecsPerRow) * 8;
            uint4 v{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                const std::size_t at =
                    static_cast<std::size_t>(slot) * k + kb * kHotK + c;
                v = *reinterpret_cast<const uint4*>(xw + at);
            }
            *reinterpret_cast<uint4*>(&sA[r][c]) = v;
        }
        __syncthreads();

        if constexpr (Fast && bits <= 4) {
            constexpr int kSteps = kHotK / 16;
            const u32* tw0 = reinterpret_cast<const u32*>(tw) + toff +
                             static_cast<std::size_t>(kb * kSteps) * tadv;
            u32 w0 = tw0[fi0], w1 = tw0[fi1];
#pragma unroll
            for (int kk = 0; kk < kSteps; ++kk) {
                u32 nw0 = 0, nw1 = 0;
                if (kk + 1 < kSteps) {
                    const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                    nw0 = tw0[noff + fi0];
                    nw1 = tw0[noff + fi1];
                }
                __half2 f[4];
                exl3::lane_frags_fast<bits>(w0, w1, fsh, f);
                __half* dstB = &sB[warp][0][0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = f[0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = f[1];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = f[2];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = f[3];
                __syncwarp();
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
#pragma unroll
                for (int g = 0; g < kHotGroups; ++g) {
                    wmma::load_ldmatrix(
                        fb, reinterpret_cast<const _Float16*>(&sA[g * kPreTile][kk * 16]),
                        kHotK + 8);
                    wmma::mma_f32(acc[g], fa, fb);
                }
                __syncwarp();
                w0 = nw0;
                w1 = nw1;
            }
        } else {
            for (int kk = 0; kk < kHotK / 16; ++kk) {
                const std::size_t off = static_cast<std::size_t>(kb * (kHotK / 16) + kk) * tadv;
                __half2 f[4];
                exl3::lane_frags<bits>(reinterpret_cast<const u32*>(tw) + toff + off, lane, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hv = f[j >> 1];
                    sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                        (j & 1) ? __high2half(hv) : __low2half(hv);
                }
                __syncwarp();
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 24);
#pragma unroll
                for (int g = 0; g < kHotGroups; ++g) {
                    wmma::load_ldmatrix(
                        fb, reinterpret_cast<const _Float16*>(&sA[g * kPreTile][kk * 16]),
                        kHotK + 8);
                    wmma::mma_f32(acc[g], fa, fb);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const __half* sv = w.svh + static_cast<std::size_t>(e) * svh_stride + col0;
#pragma unroll
    for (int g = 0; g < kHotGroups; ++g) {
        wmma::store_c(&sY[0][warp * 16], 128, acc[g], lane);
        __syncthreads();
        const int rows = std::min(kPreTile, cnt - g * kPreTile);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 2 + rr;
            if (r >= rows) continue;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
            exl3::had128_wave_scaled(v, lane);
            const std::int32_t slot = slot_list[sb + g * kPreTile + r];
            std::uint16_t* row =
                act + static_cast<std::size_t>(slot) * ex.gate.n + col0;
            float* gp = gscratch + static_cast<std::size_t>(slot) * kInt + col0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c   = lane * 4 + i;
                const float u = v[i] * __half2float(sv[c]);
                if constexpr (GatePass) {
                    gp[c] = u;
                } else {
                    row[c] = bf16_bits_of(silu(gp[c]) * u);
                }
            }
        }
        __syncthreads();
    }
}

template <int bits, bool Fast = false>
__global__ __launch_bounds__(kThreads) void down_prefill_kernel(
    const std::uint16_t* __restrict__ xr_rot, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    float* __restrict__ yrot, std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    struct KStage {
        __half sA[16][136];
        __half sB[kWarps][16][24];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int k           = ex.down.k;
    const int ntiles      = ex.down.n >> 4;
    const int kblocks     = k / 128;
    const int kt_total    = k / 16;
    const bool strip      = layout == kExl3TrellisLayoutStrip;
    const int tadv        = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff =
        (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : (col0 >> 4) + warp) *
        (8 * bits);

    const std::uint16_t* td = ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half* xd_h = reinterpret_cast<const __half*>(xr_rot);
    const int g_lane   = lane >> 2;
    const int a_lane   = lane & 3;
    std::int32_t fi0 = 0, fi1 = 0, fsh = 0;
    if constexpr (Fast && bits <= 4) {
        exl3::lane_field_geom2<bits>(lane, fi0, fi1, fsh);
    }

    wmma::FragmentC acc{};
    for (int kb = 0; kb < kblocks; ++kb) {
        if constexpr (Fast) {
            const int tid = static_cast<int>(threadIdx.x);
            const int r   = tid >> 4;
            const int c8  = (tid & 15) * 8;
            uint4 vv{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                vv = *reinterpret_cast<const uint4*>(xd_h + static_cast<std::size_t>(slot) * k + kb * 128 + c8);
            }
            *reinterpret_cast<uint4*>(&sA[r][c8]) = vv;
        } else {
            // The down input was rotated once per slot by the up epilogue; this is a plain stage.
            for (int i = static_cast<int>(threadIdx.x); i < 16 * 128; i += kThreads) {
                const int r = i >> 7;
                const int c = i & 127;
                __half v    = __float2half_rn(0.0f);
                if (r < cnt) {
                    const std::int32_t slot = slot_list[sb + r];
                    v = exl3::h_from_bits(xr_rot[static_cast<std::size_t>(slot) * k + kb * 128 + c]);
                }
                sA[r][c] = v;
            }
        }
        __syncthreads();

        if constexpr (Fast && bits <= 4) {
            const u32* td0 = reinterpret_cast<const u32*>(td) + toff + static_cast<std::size_t>(kb * 8) * tadv;
            u32 d0 = td0[fi0], d1 = td0[fi1];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                u32 nd0 = 0, nd1 = 0;
                if (kk + 1 < 8) {
                    const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                    nd0 = td0[noff + fi0];
                    nd1 = td0[noff + fi1];
                }
                __half2 f[4];
                exl3::lane_frags_fast<bits>(d0, d1, fsh, f);
                __half* dstB = &sB[warp][0][0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = f[0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = f[1];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = f[2];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = f[3];
                __syncwarp();
                wmma::FragmentAB<_Float16> fa, fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[0][kk * 16]), 136);
                wmma::mma_f32(acc, fa, fb);
                __syncwarp();
                d0 = nd0; d1 = nd1;
            }
        } else {
            for (int kk = 0; kk < 8; ++kk) {
                const std::size_t off = static_cast<std::size_t>(kb * 8 + kk) * tadv;
                __half2 f[4];
                exl3::lane_frags<bits>(reinterpret_cast<const u32*>(td) + toff + off, lane, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hv = f[j >> 1];
                    sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                        (j & 1) ? __high2half(hv) : __low2half(hv);
                }
                __syncwarp();
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 24);
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sA[0][kk * 16]), 136);
                wmma::mma_f32(acc, fa, fb);
                __syncwarp();
            }
        }
        __syncthreads();
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (r >= cnt) continue;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        float* dst = yrot + static_cast<std::size_t>(slot_list[sb + r]) * ex.down.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
    }
}

// One block: 64 slots of one expert x 128 output columns for the down projection. Same 64-slot
// decode amortisation; KStage + sY alias into 23 KB, two CTAs/CU.
template <int bits, bool Fast = false>
__global__ __launch_bounds__(kThreads, kHotBlocks) void down_prefill_hot_kernel(
    const std::uint16_t* __restrict__ xr_rot, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    float* __restrict__ yrot, std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    struct KStage {
        __half sA[kHotTile][kHotK + 8];
        __half sB[kWarps][16][24];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int k           = ex.down.k;
    const int ntiles      = ex.down.n >> 4;
    const int kblocks     = k / kHotK;
    const int kt_total    = k / 16;
    const bool strip      = layout == kExl3TrellisLayoutStrip;
    const int tadv        = (strip ? kExl3TrellisStripTiles : ntiles) * (8 * bits);
    const int toff =
        (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : (col0 >> 4) + warp) *
        (8 * bits);

    const std::uint16_t* td = ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride;
    const __half* xd        = reinterpret_cast<const __half*>(xr_rot);
    const int g_lane        = lane >> 2;
    const int a_lane        = lane & 3;
    std::int32_t fi0 = 0, fi1 = 0, fsh = 0;
    if constexpr (Fast && bits <= 4) {
        exl3::lane_field_geom2<bits>(lane, fi0, fi1, fsh);
    }

    wmma::FragmentC acc[kHotGroups];
#pragma unroll
    for (int g = 0; g < kHotGroups; ++g) acc[g] = {};

    for (int kb = 0; kb < kblocks; ++kb) {
        constexpr int kVecsPerRow = kHotK / 8;
        for (int i = static_cast<int>(threadIdx.x); i < kHotTile * kVecsPerRow; i += kThreads) {
            const int r = i / kVecsPerRow;
            const int c = (i % kVecsPerRow) * 8;
            uint4 v{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                const std::size_t at =
                    static_cast<std::size_t>(slot) * k + kb * kHotK + c;
                v = *reinterpret_cast<const uint4*>(xd + at);
            }
            *reinterpret_cast<uint4*>(&sA[r][c]) = v;
        }
        __syncthreads();

        if constexpr (Fast && bits <= 4) {
            constexpr int kSteps = kHotK / 16;
            const u32* td0 = reinterpret_cast<const u32*>(td) + toff +
                             static_cast<std::size_t>(kb * kSteps) * tadv;
            u32 d0 = td0[fi0], d1 = td0[fi1];
#pragma unroll
            for (int kk = 0; kk < kSteps; ++kk) {
                u32 nd0 = 0, nd1 = 0;
                if (kk + 1 < kSteps) {
                    const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                    nd0 = td0[noff + fi0];
                    nd1 = td0[noff + fi1];
                }
                __half2 f[4];
                exl3::lane_frags_fast<bits>(d0, d1, fsh, f);
                __half* dstB = &sB[warp][0][0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = f[0];
                *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = f[1];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = f[2];
                *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = f[3];
                __syncwarp();
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
#pragma unroll
                for (int g = 0; g < kHotGroups; ++g) {
                    wmma::load_ldmatrix(
                        fb, reinterpret_cast<const _Float16*>(&sA[g * kPreTile][kk * 16]),
                        kHotK + 8);
                    wmma::mma_f32(acc[g], fa, fb);
                }
                __syncwarp();
                d0 = nd0;
                d1 = nd1;
            }
        } else {
            for (int kk = 0; kk < kHotK / 16; ++kk) {
                const std::size_t off = static_cast<std::size_t>(kb * (kHotK / 16) + kk) * tadv;
                __half2 f[4];
                exl3::lane_frags<bits>(reinterpret_cast<const u32*>(td) + toff + off, lane, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hv = f[j >> 1];
                    sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                        (j & 1) ? __high2half(hv) : __low2half(hv);
                }
                __syncwarp();
                wmma::FragmentAB<_Float16> fa;
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 24);
#pragma unroll
                for (int g = 0; g < kHotGroups; ++g) {
                    wmma::load_ldmatrix(
                        fb, reinterpret_cast<const _Float16*>(&sA[g * kPreTile][kk * 16]),
                        kHotK + 8);
                    wmma::mma_f32(acc[g], fa, fb);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
#pragma unroll
    for (int g = 0; g < kHotGroups; ++g) {
        wmma::store_c(&sY[0][warp * 16], 128, acc[g], lane);
        __syncthreads();
        const int rows = std::min(kPreTile, cnt - g * kPreTile);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 2 + rr;
            if (r >= rows) continue;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
            exl3::had128_wave_scaled(v, lane);
            float* dst = yrot +
                         static_cast<std::size_t>(slot_list[sb + g * kPreTile + r]) * ex.down.n +
                         col0;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------- host helpers
std::size_t align256(std::size_t v) { return (v + 255) & ~static_cast<std::size_t>(255); }

constexpr std::int32_t prefill_max_tiles(std::int32_t max_tokens) {
    return kMoeExperts + (max_tokens * kMoeTopK + kPreTile - 1) / kPreTile + 1;
}

// Every grouped tile consumes at least astra_group_min() input slots.
std::int32_t prefill_max_hot_tiles(std::int32_t max_tokens) {
    return (max_tokens * kMoeTopK) / astra_group_min() + 1;
}

// Runtime split-K geometry. QWR_MOE_UP_SLICES / QWR_MOE_DN_SLICES pick the live slice count for
// every decode width; unset, non-numeric, out-of-range or non-dividing values fall back to the
// per-width default. A count of 1 selects the fused kernel (a one-slice reduce pass is pure
// overhead), so the knob doubles as the split-K off switch.
int slice_env(const char* name, int max_slices) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return -1;
    char* end    = nullptr;
    const long s = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || s <= 0 || s > max_slices) return -1;
    return static_cast<int>(s);
}

int up_env_slices() {
    static const int s = slice_env("QWR_MOE_UP_SLICES", kUpSlicesMax);
    return s;
}

int dn_env_slices() {
    static const int s = slice_env("QWR_MOE_DN_SLICES", kDnSlicesMax);
    return s;
}

int choose_slices(int kt_total, int fallback, int env) {
    if (env > 1 && kt_total % env == 0) return env;
    if (fallback > 1 && kt_total % fallback == 0) return fallback;
    return 1;
}

bool tk_split_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_MOE_TK_SPLIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// A3: verify-width WMMA expert tiles (opt-in, default off). On: M >= 2 runs one CTA per
// (unique expert, 128-column tile) with the masked slots as 16 padded MMA rows and a fused
// H128/svh/SwiGLU epilogue, replacing both the split-K partial pass and its reduce launch.
bool wmma_verify_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_MOE_WMMA_VERIFY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// Dispatch helpers keep the per-width template instantiations out of the launch sites. Verify
// widths are bucketed (1/2/4/8/16) so M = 3..8 does not carry kMoeMaxTokens-wide accumulator
// arrays; the mask bytes above M are zero, so the wider bucket reads are safe.
//
// `lean` selects the single-window trellis unpack (bits <= 3) for the verify widths 2..8; the
// T == 1 and prefill forms keep the generic unpack, and QWR_MOE_LEAN=0 pins every bucket back to
// it. The lean form is bit-identical (see exl3_mcg.cuh), so only the ISA changes.
template <int bits, int Tokens, bool Partial>
void launch_up_bucket(const dim3& g, bool lean, bool repack, const std::uint16_t* xr,
                      const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                      float* part, std::int32_t kt_per_slice, hipStream_t stream) {
    if (repack) {
        // strip-v1 reader for the QWR_TRELLIS_REPACK=1 load layout (bits 1..8; bits <= 4 use the
        // two-word field form and the deeper pipeline inside the kernel).
        up_decode_kernel<bits, Tokens, Partial, false, true><<<g, kThreads, 0, stream>>>(
            xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, part, kt_per_slice);
        return;
    }
    if constexpr (bits <= 3 && Tokens >= 2 && Tokens <= kPartTokens) {
        if (lean) {
            up_decode_kernel<bits, Tokens, Partial, true, false><<<g, kThreads, 0, stream>>>(
                xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, part, kt_per_slice);
            return;
        }
    }
    up_decode_kernel<bits, Tokens, Partial, false, false><<<g, kThreads, 0, stream>>>(
        xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, part, kt_per_slice);
}

template <int bits>
void launch_up_fused(std::int32_t tokens, bool lean, bool repack, const std::uint16_t* xr,
                     const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                     hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots));
    if (tokens <= 1) {
        launch_up_bucket<bits, 1, false>(g, false, repack, xr, ex, ws, nslots, nullptr, 0, stream);
    } else if (tokens <= 2) {
        launch_up_bucket<bits, 2, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0, stream);
    } else if (tokens <= 4) {
        launch_up_bucket<bits, 4, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0, stream);
    } else if (tokens <= 8) {
        launch_up_bucket<bits, 8, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0, stream);
    } else {
        launch_up_bucket<bits, kMoeMaxTokens, false>(g, false, repack, xr, ex, ws, nslots, nullptr,
                                                     0, stream);
    }
}

template <int bits>
void launch_up_partial(std::int32_t tokens, int slices, std::int32_t kt_per_slice, bool lean,
                       bool repack, const std::uint16_t* xr, const Exl3Experts& ex,
                       const Exl3MoeWorkspace& ws, std::int32_t nslots, hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (tokens <= 1) {
        launch_up_bucket<bits, 1, true>(g, false, repack, xr, ex, ws, nslots, ws.up_part,
                                        kt_per_slice, stream);
    } else if (tokens <= 2) {
        launch_up_bucket<bits, 2, true>(g, lean, repack, xr, ex, ws, nslots, ws.up_part,
                                        kt_per_slice, stream);
    } else if (tokens <= 4) {
        launch_up_bucket<bits, 4, true>(g, lean, repack, xr, ex, ws, nslots, ws.up_part,
                                        kt_per_slice, stream);
    } else {
        launch_up_bucket<bits, 8, true>(g, lean, repack, xr, ex, ws, nslots, ws.up_part,
                                        kt_per_slice, stream);
    }
}

template <int bits, int Tokens, bool Partial>
void launch_down_bucket(const dim3& g, bool lean, bool repack, const std::uint16_t* xr,
                        const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                        float* part, std::int32_t kt_per_slice, hipStream_t stream) {
    if (repack) {
        down_decode_kernel<bits, Tokens, Partial, false, true><<<g, kThreads, 0, stream>>>(
            xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.yrot, part, kt_per_slice);
        return;
    }
    if constexpr (bits <= 3 && Tokens >= 2 && Tokens <= kPartTokens) {
        if (lean) {
            down_decode_kernel<bits, Tokens, Partial, true, false><<<g, kThreads, 0, stream>>>(
                xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.yrot, part, kt_per_slice);
            return;
        }
    }
    down_decode_kernel<bits, Tokens, Partial, false, false><<<g, kThreads, 0, stream>>>(
        xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.yrot, part, kt_per_slice);
}

template <int bits>
void launch_down_fused(std::int32_t tokens, bool lean, bool repack, const std::uint16_t* xr,
                       const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                       hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots));
    if (tokens <= 1) {
        launch_down_bucket<bits, 1, false>(g, false, repack, xr, ex, ws, nslots, nullptr, 0,
                                           stream);
    } else if (tokens <= 2) {
        launch_down_bucket<bits, 2, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0,
                                           stream);
    } else if (tokens <= 4) {
        launch_down_bucket<bits, 4, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0,
                                           stream);
    } else if (tokens <= 8) {
        launch_down_bucket<bits, 8, false>(g, lean, repack, xr, ex, ws, nslots, nullptr, 0,
                                           stream);
    } else {
        launch_down_bucket<bits, kMoeMaxTokens, false>(g, false, repack, xr, ex, ws, nslots,
                                                       nullptr, 0, stream);
    }
}

template <int bits>
void launch_down_partial(std::int32_t tokens, int slices, std::int32_t kt_per_slice, bool lean,
                         bool repack, const std::uint16_t* xr, const Exl3Experts& ex,
                         const Exl3MoeWorkspace& ws, std::int32_t nslots, hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (tokens <= 1) {
        launch_down_bucket<bits, 1, true>(g, false, repack, xr, ex, ws, nslots, ws.down_part,
                                          kt_per_slice, stream);
    } else if (tokens <= 2) {
        launch_down_bucket<bits, 2, true>(g, lean, repack, xr, ex, ws, nslots, ws.down_part,
                                          kt_per_slice, stream);
    } else if (tokens <= 4) {
        launch_down_bucket<bits, 4, true>(g, lean, repack, xr, ex, ws, nslots, ws.down_part,
                                          kt_per_slice, stream);
    } else {
        launch_down_bucket<bits, 8, true>(g, lean, repack, xr, ex, ws, nslots, ws.down_part,
                                          kt_per_slice, stream);
    }
}

// Fused small-MoE (QWR_MOE_FUSE_T1) launchers. The grid is the split kernel's grid, so the GEMV
// occupancy and slice cover are unchanged; only the reduce/epilogue moved into the kernel.
template <int bits, int Tokens, bool Deep, bool Fast = false, bool Cm1 = false, bool Ov2 = false>
void launch_up_fused_small(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                           std::int32_t slices, std::int32_t kt_per_slice, bool repack,
                           hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (repack) {
        up_fused_decode_kernel<bits, Tokens, true, Deep, Fast, Cm1, Ov2>
            <<<g, kThreads, 0, stream>>>(ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots,
                                         ws.act, ws.up_part, kt_per_slice, ws.fuse_ctr, ws.xr_dn,
                                         slices);
        return;
    }
    up_fused_decode_kernel<bits, Tokens, false, Deep, Fast, Cm1, Ov2>
        <<<g, kThreads, 0, stream>>>(ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act,
                                     ws.up_part, kt_per_slice, ws.fuse_ctr, ws.xr_dn, slices);
}

template <int bits>
void launch_up_fused_dispatch(std::int32_t tokens, std::int32_t slices,
                              std::int32_t kt_per_slice, bool repack, const Exl3Experts& ex,
                              const Exl3MoeWorkspace& ws, std::int32_t nslots,
                              hipStream_t stream) {
    // QWR_W12_MB_MOE_DEDUP: Tokens = 8 is the expert-coalesced M = 5..8 body; without the flag
    // the dispatch never reaches it (fuse_t1_shape_ok caps M at 4). The deepened 3/4-tile pipeline
    // is enabled for every verify width under the flag; it only changes the prefetch distance,
    // never the kt/fdot2/reduction order.
    const bool deep = tokens >= 2 && tokens <= 4 &&
                      (mb_moe_dedup_enabled() || verify_t4_deep_enabled());
    // QWR_W12_ASC_MOE_T3_FAST: the T = 2..4 verify stream with the row-offset dot and the
    // four-tile window. Default OFF, so the arms below are unreachable without the flag.
    const bool fast = asc_moe_t3_fast_enabled() && tokens >= 2 && tokens <= 4;
    // QWR_W12_CITADEL_MTP: live-slot-specialised staged-row body (see up_strip_cm1_dispatch).
    // It owns the same grid and the same partial layout, so only the loop body changes.
    // QWR_W12_OV2_TRELLIS_MOE selects that body on its own and swaps its decode for the
    // two-window reader (see up_strip_ov2_dispatch), so the flag is never a no-op when the
    // Citadel flags are unset.
    const bool ov2 = ov2_trellis_moe_enabled() && tokens >= 2 && tokens <= 4;
    // QWR_SUP_MOE_ONESHOT also selects the Citadel II staged body, so the projection the oneshot
    // up pass does not own (the down half, and the up fallback) still runs the deep-window staged
    // strip instead of the two-tile master window. The body is bit-identical (same kt/slot/fdot2
    // and ascending-slice order), so this cannot move a single partial plane.
    const bool cm1 = (cm1_moe_sub6ms_enabled() || ov2 || sup_moe_oneshot_enabled() ||
                      sup2_moe_down_enabled()) &&
                     tokens >= 2 && tokens <= 4;
    if (tokens <= 1) {
        launch_up_fused_small<bits, 1, false>(ex, ws, nslots, slices, kt_per_slice, repack, stream);
    } else if (tokens <= 2) {
        if (cm1) {
            if (ov2) {
                launch_up_fused_small<bits, 2, true, false, true, true>(
                    ex, ws, nslots, slices, kt_per_slice, repack, stream);
            } else {
                launch_up_fused_small<bits, 2, true, false, true>(ex, ws, nslots, slices,
                                                                 kt_per_slice, repack, stream);
            }
        } else if (fast) {
            launch_up_fused_small<bits, 2, true, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                       stream);
        } else if (deep) {
            launch_up_fused_small<bits, 2, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                 stream);
        } else {
            launch_up_fused_small<bits, 2, false>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                  stream);
        }
    } else if (tokens <= 4) {
        if (cm1) {
            if (ov2) {
                launch_up_fused_small<bits, 4, true, false, true, true>(
                    ex, ws, nslots, slices, kt_per_slice, repack, stream);
            } else {
                launch_up_fused_small<bits, 4, true, false, true>(ex, ws, nslots, slices,
                                                                 kt_per_slice, repack, stream);
            }
        } else if (fast) {
            launch_up_fused_small<bits, 4, true, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                       stream);
        } else if (deep) {
            launch_up_fused_small<bits, 4, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                 stream);
        } else {
            launch_up_fused_small<bits, 4, false>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                  stream);
        }
    } else {
        // tokens = 5..8, only reachable with QWR_W12_MB_MOE_DEDUP.
        launch_up_fused_small<bits, kFuseDedupTokens, true>(ex, ws, nslots, slices, kt_per_slice,
                                                            repack, stream);
    }
}

// QWR_SUP_MOE_ONESHOT launcher: same grid and slice geometry as the fused verify pass, only the
// strip reader changes (LDS-staged wide loads). kt_per_slice must be a multiple of the chunk so no
// CTA leaves a partially staged tail behind; the host guard enforces it.
template <int bits, int Tokens>
void launch_up_oneshot(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                       std::int32_t slices, std::int32_t kt_per_slice, hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (c14_moe_regpipe_enabled()) {
        up_oneshot_decode_kernel<bits, Tokens, true><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots,
            sup12_gr_nowrite_enabled() ? nullptr : ws.act, ws.up_part, kt_per_slice,
            ws.fuse_ctr, ws.xr_dn, slices);
    } else {
        up_oneshot_decode_kernel<bits, Tokens, false><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots,
            sup12_gr_nowrite_enabled() ? nullptr : ws.act, ws.up_part, kt_per_slice,
            ws.fuse_ctr, ws.xr_dn, slices);
    }
}

template <int bits>
void launch_up_oneshot_dispatch(std::int32_t tokens, std::int32_t slices,
                                std::int32_t kt_per_slice, const Exl3Experts& ex,
                                const Exl3MoeWorkspace& ws, std::int32_t nslots,
                                hipStream_t stream) {
    if (tokens <= 2) {
        launch_up_oneshot<bits, 2>(ex, ws, nslots, slices, kt_per_slice, stream);
    } else if (tokens <= 4) {
        launch_up_oneshot<bits, 4>(ex, ws, nslots, slices, kt_per_slice, stream);
    } else if (tokens <= 6) {
        launch_up_oneshot<bits, 6>(ex, ws, nslots, slices, kt_per_slice, stream);
    } else {
        launch_up_oneshot<bits, 8>(ex, ws, nslots, slices, kt_per_slice, stream);
    }
}

template <int bits>
void launch_up_oneshot_s1_dispatch(std::int32_t tokens, const Exl3Experts& ex,
                                   const Exl3MoeWorkspace& ws, std::int32_t nslots,
                                   hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots), 1u);
    if (tokens <= 2) {
        up_oneshot_s1_decode_kernel<bits, 2><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, ws.xr_dn);
    } else if (tokens <= 4) {
        up_oneshot_s1_decode_kernel<bits, 4><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, ws.xr_dn);
    } else {
        up_oneshot_s1_decode_kernel<bits, 6><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, ws.xr_dn);
    }
}

template <int bits>
void launch_down_oneshot_s1_dispatch(std::int32_t tokens, const Exl3Experts& ex,
                                     const Exl3MoeWorkspace& ws, std::int32_t nslots,
                                     hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots), 1u);
    const bool rp  = c14_moe_regpipe_enabled();
    const bool dn4 = c14_moe_dn4_enabled();
#define QWR_DN_S1_L(Tok)                                                                         \
    do {                                                                                         \
        if (dn4) {                                                                               \
            down_oneshot_s1_decode_kernel<bits, Tok, false, 4><<<g, kThreads, 0, stream>>>(      \
                ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot);                        \
        } else if (rp) {                                                                         \
            down_oneshot_s1_decode_kernel<bits, Tok, true, 8><<<g, kThreads, 0, stream>>>(       \
                ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot);                        \
        } else {                                                                                 \
            down_oneshot_s1_decode_kernel<bits, Tok, false, 8><<<g, kThreads, 0, stream>>>(      \
                ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot);                        \
        }                                                                                        \
    } while (0)
    if (tokens <= 2) {
        QWR_DN_S1_L(2);
    } else if (tokens <= 4) {
        QWR_DN_S1_L(4);
    } else if (tokens <= 6) {
        QWR_DN_S1_L(6);
    } else {
        QWR_DN_S1_L(8);
    }
#undef QWR_DN_S1_L
}

// QWR_SUP2_MOE_DOWN launcher: same grid, slice geometry and partial planes as the fused down pass,
// only the strip reader changes (LDS-staged uint4 chunk loads). kt_per_slice must be a whole number
// of chunks so no CTA leaves a partially staged tail; the host guard enforces it.
template <int bits, int Tokens>
void launch_down_oneshot(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                         std::int32_t slices, std::int32_t kt_per_slice, hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    down_oneshot_decode_kernel<bits, Tokens><<<g, kThreads, 0, stream>>>(
        ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot, ws.down_part, kt_per_slice,
        ws.fuse_ctr + kFuseUpCtr, slices);
}

template <int bits>
void launch_down_oneshot_dispatch(std::int32_t tokens, std::int32_t slices,
                                  std::int32_t kt_per_slice, const Exl3Experts& ex,
                                  const Exl3MoeWorkspace& ws, std::int32_t nslots,
                                  hipStream_t stream) {
    if (tokens <= 2) {
        launch_down_oneshot<bits, 2>(ex, ws, nslots, slices, kt_per_slice, stream);
    } else {
        launch_down_oneshot<bits, 4>(ex, ws, nslots, slices, kt_per_slice, stream);
    }
}

template <int bits, int Tokens, bool Deep, bool Fast = false, bool Cm1 = false, bool Ov2 = false>
void launch_down_fused_small(const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                             std::int32_t nslots, std::int32_t slices, std::int32_t kt_per_slice,
                             bool repack, hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (repack) {
        down_fused_decode_kernel<bits, Tokens, true, Deep, Fast, Cm1, Ov2>
            <<<g, kThreads, 0, stream>>>(ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
                                         ws.down_part, kt_per_slice, ws.fuse_ctr + kFuseUpCtr,
                                         slices);
        return;
    }
    down_fused_decode_kernel<bits, Tokens, false, Deep, Fast, Cm1, Ov2>
        <<<g, kThreads, 0, stream>>>(ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
                                     ws.down_part, kt_per_slice, ws.fuse_ctr + kFuseUpCtr, slices);
}

template <int bits>
void launch_down_fused_dispatch(std::int32_t tokens, std::int32_t slices,
                                std::int32_t kt_per_slice, bool repack, const Exl3Experts& ex,
                                const Exl3MoeWorkspace& ws, std::int32_t nslots,
                                hipStream_t stream) {
    const bool deep = tokens >= 2 && tokens <= 4 &&
                      (mb_moe_dedup_enabled() || verify_t4_deep_enabled());
    const bool fast = asc_moe_t3_fast_enabled() && tokens >= 2 && tokens <= 4;
    // QWR_W12_OV2_TRELLIS_MOE selects the Citadel II staged body on its own and swaps its decode
    // for the two-window reader (see down_strip_ov2_dispatch).
    const bool ov2  = ov2_trellis_moe_enabled() && tokens >= 2 && tokens <= 4;
    // QWR_SUP_MOE_ONESHOT selects the same staged body for the down projection (bit-identical
    // kt/slot/fdot2 and ascending-slice order), so the MoE tail runs one arithmetic path.
    const bool cm1  = (cm1_moe_sub6ms_enabled() || ov2 || sup_moe_oneshot_enabled() ||
                      sup2_moe_down_enabled()) &&
                     tokens >= 2 && tokens <= 4;
    // QWR_SUP2_MOE_DOWN: LDS-staged uint4 strip reader for the down projection (see
    // down_oneshot_decode_kernel). Same grid/partials; only the reader changes, so bit-identical.
    [[maybe_unused]] const bool sup_dn =
        sup2_moe_down_enabled() && tokens >= 2 && tokens <= 4 && repack &&
        kt_per_slice >= kSupDnChunkKt && (kt_per_slice % kSupDnChunkKt) == 0;
    if constexpr (bits <= 4) {
        if (sup_dn) {
            launch_down_oneshot_dispatch<bits>(tokens, slices, kt_per_slice, ex, ws, nslots,
                                               stream);
            return;
        }
    }
    if (tokens <= 1) {
        launch_down_fused_small<bits, 1, false>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                stream);
    } else if (tokens <= 2) {
        if (cm1) {
            if (ov2) {
                launch_down_fused_small<bits, 2, true, false, true, true>(
                    ex, ws, nslots, slices, kt_per_slice, repack, stream);
            } else {
                launch_down_fused_small<bits, 2, true, false, true>(ex, ws, nslots, slices,
                                                                    kt_per_slice,
                                                                repack, stream);
            }
        } else if (fast) {
            launch_down_fused_small<bits, 2, true, true>(ex, ws, nslots, slices, kt_per_slice,
                                                         repack, stream);
        } else if (deep) {
            launch_down_fused_small<bits, 2, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                   stream);
        } else {
            launch_down_fused_small<bits, 2, false>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                    stream);
        }
    } else if (tokens <= 4) {
        if (cm1) {
            if (ov2) {
                launch_down_fused_small<bits, 4, true, false, true, true>(
                    ex, ws, nslots, slices, kt_per_slice, repack, stream);
            } else {
                launch_down_fused_small<bits, 4, true, false, true>(ex, ws, nslots, slices,
                                                                    kt_per_slice,
                                                                repack, stream);
            }
        } else if (fast) {
            launch_down_fused_small<bits, 4, true, true>(ex, ws, nslots, slices, kt_per_slice,
                                                         repack, stream);
        } else if (deep) {
            launch_down_fused_small<bits, 4, true>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                   stream);
        } else {
            launch_down_fused_small<bits, 4, false>(ex, ws, nslots, slices, kt_per_slice, repack,
                                                    stream);
        }
    } else {
        // tokens = 5..8, only reachable with QWR_W12_MB_MOE_DEDUP (deepened 3-tile pipeline).
        launch_down_fused_small<bits, kFuseDedupTokens, true>(ex, ws, nslots, slices, kt_per_slice,
                                                              repack, stream);
    }
}

// w6-moe-t1-bw launchers. The two slice choices are compile-time tile counts, so the k loop never
// carries a clamp or a runtime quotient; the grid is (128-column blocks, slots, slices).
template <int bits>
void launch_up_t1_bw(const Bf16* x, const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                     std::int32_t nslots, int slices, hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (slices == kT1BwUpSlicesFast) {
        up_t1_bw_kernel<bits, kT1BwUpKtFast><<<g, kThreads, 0, stream>>>(
            x, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.act, ws.up_part, ws.fuse_ctr, ws.xr_dn,
            slices);
    } else {
        up_t1_bw_kernel<bits, kT1BwUpKtExact><<<g, kThreads, 0, stream>>>(
            x, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.act, ws.up_part, ws.fuse_ctr, ws.xr_dn,
            slices);
    }
}

template <int bits>
void launch_down_t1_bw(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                       int slices, hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots), static_cast<unsigned>(slices));
    if (slices == kT1BwDnSlicesFast) {
        down_t1_bw_kernel<bits, kT1BwDnKtFast><<<g, kThreads, 0, stream>>>(
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot, ws.down_part,
            ws.fuse_ctr + kFuseUpCtr, slices);
    } else {
        down_t1_bw_kernel<bits, kT1BwDnKtExact><<<g, kThreads, 0, stream>>>(
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot, ws.down_part,
            ws.fuse_ctr + kFuseUpCtr, slices);
    }
}

// A3 verify-width WMMA launches: same grid shape as the fused fdot2 kernels (tile x slot), so the
// only thing an A/B changes is the kernel body. Both need `uniq`/`uniq_mask` from dedup_kernel.
template <int bits>
void launch_up_verify_wmma(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                           std::int32_t layout, hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots));
    up_verify_wmma_kernel<bits><<<g, kThreads, 0, stream>>>(ws.xr, ex, ws.uniq, ws.uniq_mask,
                                                            ws.uniq_n, nslots, ws.act, layout);
}

template <int bits>
void launch_down_verify_wmma(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                             std::int32_t layout, hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots));
    down_verify_wmma_kernel<bits><<<g, kThreads, 0, stream>>>(ws.xr, ex, ws.uniq, ws.uniq_mask,
                                                              ws.uniq_n, ws.yrot, layout);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("exl3_moe: ") + what);
}

void check_experts(const Exl3Experts& ex, const char* what) {
    (void)what;
    require(ex.experts > 0 && ex.experts <= kMoeExperts, "expert count out of range");
    require(ex.gate.k == kHid && ex.gate.n == kInt, "gate geometry must be [hidden][inter]");
    require(ex.up.k == kHid && ex.up.n == kInt, "up geometry must be [hidden][inter]");
    require(ex.down.k == kInt && ex.down.n == kHid, "down geometry must be [inter][hidden]");
    for (const Exl3Weight* t : {&ex.gate, &ex.up, &ex.down}) {
        require(t->valid(), "invalid expert weight view");
        if (t->mul1 || t->half_k) {
            throw std::runtime_error(std::string(what) +
                                     ": EXL3 v2 mul1 codebook / half-integer (2.5 bpw) GPU "
                                     "decode is not implemented in this build");
        }
    }
    require(ex.gate_trellis_stride >= exl3_trellis_elems(ex.gate), "gate trellis stride");
    require(ex.up_trellis_stride >= exl3_trellis_elems(ex.up), "up trellis stride");
    require(ex.down_trellis_stride >= exl3_trellis_elems(ex.down), "down trellis stride");
    require(ex.gate_suh_stride >= static_cast<std::size_t>(ex.gate.k), "gate suh stride");
    require(ex.up_suh_stride >= static_cast<std::size_t>(ex.up.k), "up suh stride");
    require(ex.down_suh_stride >= static_cast<std::size_t>(ex.down.k), "down suh stride");
    require(ex.gate_svh_stride >= static_cast<std::size_t>(ex.gate.n), "gate svh stride");
    require(ex.up_svh_stride >= static_cast<std::size_t>(ex.up.n), "up svh stride");
    require(ex.down_svh_stride >= static_cast<std::size_t>(ex.down.n), "down svh stride");
}

// ------------------------------------------------------------- strip-v1 reader self-test kernel
// One block per (expert, k tile, n tile); lane = wave lane. Writes the legacy reader's eight
// states and four fragments next to the strip reader's, so the host can bit-compare them.
__global__ void repack_selftest_kernel(const std::uint32_t* __restrict__ legacy,
                                       const std::uint32_t* __restrict__ strip,
                                       std::int32_t stride_words, std::int32_t kt_total,
                                       std::int32_t nt_total, std::int32_t bits,
                                       std::uint32_t* __restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x);
    const int nt   = static_cast<int>(blockIdx.x);
    const int kt   = static_cast<int>(blockIdx.y);
    const int e    = static_cast<int>(blockIdx.z);
    const std::uint32_t* lt = legacy + static_cast<std::size_t>(e) * stride_words +
                              (static_cast<std::size_t>(kt) * nt_total + nt) * (8u * bits);
    // strip-v1 index (kept inline: exl3.h's helper is a host-only inline function)
    const std::size_t si =
        ((static_cast<std::size_t>(nt / kExl3TrellisStripTiles) * kt_total + kt) *
             kExl3TrellisStripTiles +
         (nt % kExl3TrellisStripTiles)) *
        (8u * bits);
    const std::uint32_t* st = strip + static_cast<std::size_t>(e) * stride_words + si;
    std::uint32_t* o = out + (((static_cast<std::size_t>(e) * kt_total + kt) * nt_total + nt) * 32 +
                              lane) *
                                24;

    u32 sl[8], ss[8];
    __half2 fl[4], fs[4];
#define QWR_REPACK_SELFTEST_BODY(B)                                                              \
    exl3::lane_states<B>(lt, lane, sl);                                                          \
    exl3::lane_frags<B>(lt, lane, fl);                                                           \
    if constexpr ((B) <= 4) {                                                                    \
        std::int32_t i0, i1, sh;                                                                 \
        exl3::lane_field_geom<B>(lane, i0, i1, sh);                                              \
        exl3::lane_states_pair<B>(st[i0], st[i1], sh, ss);                                       \
        exl3::lane_frags_pair<B>(st[i0], st[i1], sh, fs);                                        \
    } else {                                                                                     \
        std::int32_t wi[4], o0;                                                                  \
        exl3::lane_window<B>(lane, wi, o0);                                                      \
        const uint4 w = exl3::lane_words(st, wi);                                                \
        const u32 ww[4] = {w.x, w.y, w.z, w.w};                                                  \
        exl3::lane_states_words<B>(ww, lane, ss);                                                \
        exl3::lane_frags_from4<B>(w, o0, fs);                                                    \
    }
    switch (bits) {
    case 1: QWR_REPACK_SELFTEST_BODY(1); break;
    case 2: QWR_REPACK_SELFTEST_BODY(2); break;
    case 3: QWR_REPACK_SELFTEST_BODY(3); break;
    case 4: QWR_REPACK_SELFTEST_BODY(4); break;
    case 5: QWR_REPACK_SELFTEST_BODY(5); break;
    case 6: QWR_REPACK_SELFTEST_BODY(6); break;
    case 7: QWR_REPACK_SELFTEST_BODY(7); break;
    default: QWR_REPACK_SELFTEST_BODY(8); break;
    }
#undef QWR_REPACK_SELFTEST_BODY
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j]      = sl[j];
        o[8 + j]  = ss[j];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[16 + j] = exl3::h2_bits(fl[j]);
        o[20 + j] = exl3::h2_bits(fs[j]);
    }
}

}  // namespace

// ------------------------------------------------------------------------ trellis layout state
// Published by the model loader (model/exl3_weights.cpp) after its per-weight audit; lazily
// initialised from QWR_TRELLIS_REPACK so a test or tool that never loads a checkpoint sees a
// deterministic default (legacy when the variable is unset).
std::uint32_t exl3_trellis_layout() {
    if (g_trellis_layout == kExl3TrellisLayoutUnknown) {
        const char* v = std::getenv("QWR_TRELLIS_REPACK");
        g_trellis_layout = (v != nullptr && std::atoi(v) != 0) ? kExl3TrellisLayoutStrip
                                                               : kExl3TrellisLayoutLegacy;
    }
    return g_trellis_layout;
}

void exl3_trellis_set_layout(std::uint32_t layout) { g_trellis_layout = layout; }

int exl3_moe_repack_selftest() {
    // Every bitrate 1..8, 4x16 tiles (two strips, so the strip index really permutes), three
    // experts on a padded slab stride; the per-expert pad exercises the stride arithmetic the
    // loader's [expert][gate|up|down] slab relies on.
    constexpr std::int32_t kKb   = 4;   // k tiles (k = 64)
    constexpr std::int32_t kNb   = 16;  // n tiles (n = 256, two 8-tile strips)
    constexpr std::int32_t kExp  = 3;
    constexpr std::int32_t kPad  = 32;  // u32 words per expert
    constexpr std::int32_t kLanes = 32;
    int failures = 0;
    int compared = 0;
    for (std::int32_t bits = 1; bits <= 8; ++bits) {
        const std::int32_t tile_words = 8 * bits;
        const std::int32_t stride     = kKb * kNb * tile_words + kPad;
        const std::size_t slab        = static_cast<std::size_t>(kExp) * stride;
        std::vector<std::uint32_t> legacy(slab, 0), strip(slab, 0), out(static_cast<std::size_t>(
                                                                           kExp) * kKb * kNb * kLanes * 24, 0);
        std::uint32_t seed = 0x12345678u + static_cast<std::uint32_t>(bits);
        for (std::int32_t e = 0; e < kExp; ++e) {
            std::uint32_t* lt = legacy.data() + static_cast<std::size_t>(e) * stride;
            for (std::int32_t i = 0; i < kKb * kNb * tile_words; ++i) {
                seed = seed * 1664525u + 1013904223u;
                lt[i] = seed;
            }
            auto* stb = reinterpret_cast<std::uint8_t*>(strip.data() +
                                                        static_cast<std::size_t>(e) * stride);
            exl3_trellis_strip_permute(stb, lt, kKb * 16, kNb * 16, bits);
        }
        std::uint32_t* dleg = nullptr;
        std::uint32_t* dst  = nullptr;
        std::uint32_t* dout = nullptr;
        const std::size_t bytes = slab * sizeof(std::uint32_t);
        if (hipMalloc(reinterpret_cast<void**>(&dleg), bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dst), bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dout), out.size() * 4) != hipSuccess) {
            std::printf("[exl3 repack selftest] hipMalloc failed at bits %d\n", bits);
            if (dleg != nullptr) (void)hipFree(dleg);
            if (dst != nullptr) (void)hipFree(dst);
            if (dout != nullptr) (void)hipFree(dout);
            return -1;
        }
        (void)hipMemcpy(dleg, legacy.data(), bytes, hipMemcpyHostToDevice);
        (void)hipMemcpy(dst, strip.data(), bytes, hipMemcpyHostToDevice);
        const dim3 grid(static_cast<unsigned>(kNb), static_cast<unsigned>(kKb),
                        static_cast<unsigned>(kExp));
        repack_selftest_kernel<<<grid, kLanes>>>(dleg, dst, stride, kKb, kNb, bits, dout);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost);
        (void)hipFree(dleg);
        (void)hipFree(dst);
        (void)hipFree(dout);
        for (std::size_t i = 0; i < out.size(); i += 24) {
            for (int j = 0; j < 8; ++j) {
                ++compared;
                if (out[i + j] != out[i + 8 + j]) ++failures;
            }
            for (int j = 0; j < 4; ++j) {
                ++compared;
                if (out[i + 16 + j] != out[i + 20 + j]) ++failures;
            }
        }
    }
    std::printf("[exl3 repack selftest] strip-v1 vs legacy: %d/%d differing values (bits 1..8, "
                "experts %d, tiles %dx%d, lanes %d)\n",
                failures, compared, kExp, kKb, kNb, kLanes);
    return failures;
}

// -------------------------------------------------------------------------------------- workspace
std::size_t exl3_moe_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t slots = static_cast<std::size_t>(max_tokens) * kMoeTopK;
    // Fused-path down-input rotation: sized for the widest fused width the workspace's M can
    // reach (M <= 4 by default, M <= 8 under QWR_W12_MB_MOE_DEDUP). Capped by the step's slots.
    const std::size_t xr_dn_slots =
        slots < static_cast<std::size_t>(kFuseDedupTokens) * kTopK
            ? slots
            : static_cast<std::size_t>(kFuseDedupTokens) * kTopK;
    std::size_t bytes       = 0;
    bytes += align256(sizeof(std::int32_t) * slots);                   // idx
    bytes += align256(sizeof(float) * slots);                          // wts
    bytes += align256(sizeof(float) * max_tokens);                     // sh_gate
    bytes += align256(sizeof(std::uint16_t) * slots * kInt);           // act
    bytes += align256(sizeof(std::uint16_t) * 2 * (slots + 1) * kHid); // xr (gate + up)
    bytes += align256(sizeof(float) * slots * kHid);                   // yrot
    bytes += align256(sizeof(float) * slots * kInt);                   // gscratch (hot up)
    bytes += align256(sizeof(std::int32_t) * slots);                   // uniq
    bytes += align256(sizeof(std::uint64_t) * slots * kMoeMaskWords);  // uniq_mask
    bytes += 256;                                                      // uniq_n
    bytes += align256(sizeof(std::int32_t) * kMoeExperts);             // counts
    bytes += align256(sizeof(std::int32_t) * kMoeExperts);             // fill
    bytes += 256;                                                      // tiles_n
    bytes += align256(sizeof(int4) * prefill_max_tiles(max_tokens));
    bytes += 256;                                                      // hot_tiles_n
    bytes += align256(sizeof(int4) * prefill_max_hot_tiles(max_tokens));
    bytes += align256(sizeof(std::int32_t) * slots);  // slot_list
    // Decode split-K partials: laid out for the widest split-K verify step (kPartSlots), so any
    // enabled width M <= kPartTokens fits without reallocation.
    bytes += align256(sizeof(float) * 2 * kUpSlicesMax * kPartSlots * kInt);   // up_part
    bytes += align256(sizeof(float) * kDnSlicesMax * kPartSlots * kHid);       // down_part
    // Fused small-MoE path (QWR_MOE_FUSE_T1 / QWR_W12_MB_MOE_DEDUP): down-input rotation +
    // last-arrival counters.
    bytes += align256(sizeof(std::uint16_t) * xr_dn_slots * kInt);  // xr_dn (fused)
    bytes += align256(sizeof(std::uint32_t) * kFuseCtrCount);                  // fuse_ctr
    return bytes;
}

Exl3MoeWorkspace make_exl3_moe_workspace(void* base, std::int32_t max_tokens) {
    require(max_tokens > 0, "workspace needs max_tokens >= 1");
    const std::size_t slots = static_cast<std::size_t>(max_tokens) * kMoeTopK;
    const std::size_t xr_dn_slots =
        slots < static_cast<std::size_t>(kFuseDedupTokens) * kTopK
            ? slots
            : static_cast<std::size_t>(kFuseDedupTokens) * kTopK;
    auto* p                 = static_cast<std::uint8_t*>(base);
    std::size_t off         = 0;
    Exl3MoeWorkspace ws{};
    auto take = [&](std::size_t bytes) {
        void* r = p + off;
        off += align256(bytes);
        return r;
    };
    ws.idx       = static_cast<std::int32_t*>(take(sizeof(std::int32_t) * slots));
    ws.wts       = static_cast<float*>(take(sizeof(float) * slots));
    ws.sh_gate   = static_cast<float*>(take(sizeof(float) * max_tokens));
    ws.act       = static_cast<std::uint16_t*>(take(sizeof(std::uint16_t) * slots * kInt));
    ws.xr        = static_cast<std::uint16_t*>(take(sizeof(std::uint16_t) * 2 * (slots + 1) * kHid));
    ws.yrot      = static_cast<float*>(take(sizeof(float) * slots * kHid));
    ws.gscratch  = static_cast<float*>(take(sizeof(float) * slots * kInt));
    ws.uniq      = static_cast<std::int32_t*>(take(sizeof(std::int32_t) * slots));
    ws.uniq_mask =
        static_cast<std::uint64_t*>(take(sizeof(std::uint64_t) * slots * kMoeMaskWords));
    ws.uniq_n    = static_cast<std::int32_t*>(take(256));
    ws.counts    = static_cast<std::int32_t*>(take(sizeof(std::int32_t) * kMoeExperts));
    ws.fill      = static_cast<std::int32_t*>(take(sizeof(std::int32_t) * kMoeExperts));
    ws.tiles_n   = static_cast<std::int32_t*>(take(256));
    ws.tiles     = static_cast<int4*>(take(sizeof(int4) * prefill_max_tiles(max_tokens)));
    ws.hot_tiles_n = static_cast<std::int32_t*>(take(256));
    ws.hot_tiles   = static_cast<int4*>(take(sizeof(int4) * prefill_max_hot_tiles(max_tokens)));
    ws.slot_list = static_cast<std::int32_t*>(take(sizeof(std::int32_t) * slots));
    ws.up_part   = static_cast<float*>(take(sizeof(float) * 2 * kUpSlicesMax * kPartSlots * kInt));
    ws.down_part = static_cast<float*>(take(sizeof(float) * kDnSlicesMax * kPartSlots * kHid));
    ws.xr_dn     = static_cast<std::uint16_t*>(
        take(sizeof(std::uint16_t) * xr_dn_slots * kInt));
    ws.fuse_ctr  = static_cast<std::uint32_t*>(take(sizeof(std::uint32_t) * kFuseCtrCount));
    // atomicInc wraps a counter back to 0 on every winner, so creation-time zero is the only
    // initialisation the fused path needs. One 10 KB memset at model load.
    if (ws.fuse_ctr != nullptr) {
        (void)hipMemset(ws.fuse_ctr, 0, sizeof(std::uint32_t) * kFuseCtrCount);
    }
    ws.hot_min   = astra_group_min();
    ws.max_tokens = max_tokens;
    return ws;
}

// --------------------------------------------------------------------------- QWR_EXL3_V2 MoE
// Self-contained 2.5 bpw half-rate `mul1` codebook path (experts: k_bits=2, half_k=1, tile = 40
// u16 / 20 u32, state p window ends at bit (p+1)*2 + ((p+1)>>1)). One 256-thread CTA per
// (slot, 16-col tile); thread p=0..255 holds state p and the LDS tile is shared by all threads.
// Designed for correctness first; it reuses the existing rot_up/rot_down/combine kernels, which
// are codebook-agnostic (they only touch suh/svh/activations).
namespace v2m {

__global__ __launch_bounds__(256) void up_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ idx, float* __restrict__ scratch, std::int32_t nslots) {
    constexpr int kWords = 20;  // 2.5 bpw: 16*2+8 u16 = 40 u16 = 20 u32
    __shared__ __align__(16) u32 sg[kWords];
    __shared__ __align__(16) u32 su[kWords];
    __shared__ float s_red[2][256];
    const int tid = static_cast<int>(threadIdx.x);
    const int nt  = static_cast<int>(blockIdx.x);  // 0..31 (512/16)
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    const int p    = tid;
    const int lane = p >> 3;
    const int j    = p & 7;
    const int r    = exl3::tile_row(lane, j);
    const int c    = exl3::tile_col(lane, j);
    const int k    = ex.gate.k;   // 2048
    const int n    = ex.gate.n;   // 512
    const int kb   = k >> 4;      // 128
    const int nb   = n >> 4;      // 32
    const u32* tg0 = reinterpret_cast<const u32*>(ex.gate.trellis +
                                                  static_cast<std::size_t>(e) * ex.gate_trellis_stride);
    const u32* tu0 = reinterpret_cast<const u32*>(ex.up.trellis +
                                                  static_cast<std::size_t>(e) * ex.up_trellis_stride);
    const int xr_G = slot * k;
    const int xr_U = (nslots + 1 + slot) * k;
    float ag = 0.0f, au = 0.0f;
    for (int kt = 0; kt < kb; ++kt) {
        const u32* tg = tg0 + (static_cast<std::size_t>(kt) * nb + nt) * kWords;
        const u32* tu = tu0 + (static_cast<std::size_t>(kt) * nb + nt) * kWords;
        if (tid < kWords) {
            sg[tid] = tg[tid];
            su[tid] = tu[tid];
        }
        __syncthreads();
        const u32 s_g = exl3::half_tile_state<2>(sg, p);
        const u32 s_u = exl3::half_tile_state<2>(su, p);
        const float wg = __half2float(exl3::mul1_1(s_g));
        const float wu = __half2float(exl3::mul1_1(s_u));
        const int krow = kt * 16 + r;
        const float xg = __half2float(exl3::h_from_bits(xr[xr_G + krow]));
        const float xu = __half2float(exl3::h_from_bits(xr[xr_U + krow]));
        ag = fmaf(xg, wg, ag);
        au = fmaf(xu, wu, au);
        __syncthreads();
    }
    s_red[0][c * 16 + r] = ag;
    s_red[1][c * 16 + r] = au;
    __syncthreads();
    if (tid < 16) {
        float gs = 0.0f, us = 0.0f;
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
            gs += s_red[0][tid * 16 + rr];
            us += s_red[1][tid * 16 + rr];
        }
        const int col = nt * 16 + tid;
        scratch[static_cast<std::size_t>(slot) * 2048 + col]       = gs;
        scratch[static_cast<std::size_t>(slot) * 2048 + 512 + col] = us;
    }
}

__global__ __launch_bounds__(32) void up_finalize_kernel(
    const float* __restrict__ scratch, const Exl3Experts ex, const std::int32_t* __restrict__ idx,
    std::uint16_t* __restrict__ act, std::int32_t nslots) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int slot  = static_cast<int>(blockIdx.y);
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    const float* pg = scratch + static_cast<std::size_t>(slot) * 2048 + chunk + lane * 4;
    const float* pu = scratch + static_cast<std::size_t>(slot) * 2048 + 512 + chunk + lane * 4;
    float vg[4] = {pg[0], pg[1], pg[2], pg[3]};
    float vu[4] = {pu[0], pu[1], pu[2], pu[3]};
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);
    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + chunk;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + chunk;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * 512 + chunk;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int cc = lane * 4 + i;
        const float gv = vg[i] * __half2float(svg[cc]);
        const float uv = vu[i] * __half2float(svu[cc]);
        row[cc] = bf16_bits_of(silu(gv) * uv);
    }
}

__global__ __launch_bounds__(256) void down_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ idx, float* __restrict__ yrot, std::int32_t nslots) {
    constexpr int kWords = 20;
    __shared__ __align__(16) u32 sd[kWords];
    __shared__ float s_red[256];
    const int tid  = static_cast<int>(threadIdx.x);
    const int nt   = static_cast<int>(blockIdx.x);  // 0..127 (2048/16)
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    const int p    = tid;
    const int lane = p >> 3;
    const int j    = p & 7;
    const int r    = exl3::tile_row(lane, j);
    const int c    = exl3::tile_col(lane, j);
    const int k    = ex.down.k;   // 512
    const int n    = ex.down.n;   // 2048
    const int kb   = k >> 4;      // 32
    const int nb   = n >> 4;      // 128
    const u32* t0  = reinterpret_cast<const u32*>(ex.down.trellis +
                                                  static_cast<std::size_t>(e) * ex.down_trellis_stride);
    const int xr_base = slot * k;
    float acc = 0.0f;
    for (int kt = 0; kt < kb; ++kt) {
        const u32* td = t0 + (static_cast<std::size_t>(kt) * nb + nt) * kWords;
        if (tid < kWords) sd[tid] = td[tid];
        __syncthreads();
        const u32 st = exl3::half_tile_state<2>(sd, p);
        const float w = __half2float(exl3::mul1_1(st));
        const int krow = kt * 16 + r;
        const float xv = __half2float(exl3::h_from_bits(xr[xr_base + krow]));
        acc = fmaf(xv, w, acc);
        __syncthreads();
    }
    s_red[c * 16 + r] = acc;
    __syncthreads();
    if (tid < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) sum += s_red[tid * 16 + rr];
        yrot[static_cast<std::size_t>(slot) * 2048 + nt * 16 + tid] = sum;
    }
}

__global__ __launch_bounds__(32) void down_out_had_kernel(
    float* __restrict__ yrot, const Exl3Experts ex, const std::int32_t* __restrict__ idx,
    std::int32_t nslots) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int slot  = static_cast<int>(blockIdx.y);
    if (slot >= nslots) return;
    const std::int32_t e = idx[slot];
    if (e < 0) return;
    float* p = yrot + static_cast<std::size_t>(slot) * 2048 + chunk + lane * 4;
    float v[4] = {p[0], p[1], p[2], p[3]};
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + chunk;
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = v[i] * __half2float(sv[lane * 4 + i]);
}

void up_impl(const Bf16* x, std::int32_t M, const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
             hipStream_t stream) {
    require(ex.gate.half_k && ex.gate.k_bits == 2 && ex.up.half_k && ex.down.half_k,
            "v2 moe: expects 2.5 bpw half-rate experts");
    const std::int32_t nslots = M * kTopK;
    rot_up_kernel<<<dim3(static_cast<unsigned>(kHid / 128),
                         static_cast<unsigned>((nslots + kWarps - 1) / kWarps)),
                    kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
    up_kernel<<<dim3(static_cast<unsigned>(kInt / 16), static_cast<unsigned>(nslots)), 256, 0,
                stream>>>(ws.xr, ex, ws.idx, ws.yrot, nslots);
    up_finalize_kernel<<<dim3(static_cast<unsigned>(kInt / 128), static_cast<unsigned>(nslots)),
                         32, 0, stream>>>(ws.yrot, ex, ws.idx, ws.act, nslots);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("v2 moe up: launch failed");
}

void down_impl(std::int32_t M, const Exl3Experts& ex, float* y_shared, const float* inj, float* X,
               const Exl3MoeWorkspace& ws, hipStream_t stream, const float* dn_part,
               std::int32_t dn_slices, const __half* dn_svh) {
    const std::int32_t nslots = M * kTopK;
    rot_down_kernel<<<dim3(static_cast<unsigned>(kInt / 128),
                           static_cast<unsigned>((nslots + kWarps - 1) / kWarps)),
                      kThreads, 0, stream>>>(ws.act, ex, ws.idx, ws.xr, nslots);
    down_kernel<<<dim3(static_cast<unsigned>(kHid / 16), static_cast<unsigned>(nslots)), 256, 0,
                 stream>>>(ws.xr, ex, ws.idx, ws.yrot, nslots);
    down_out_had_kernel<<<dim3(static_cast<unsigned>(kHid / 128), static_cast<unsigned>(nslots)),
                          32, 0, stream>>>(ws.yrot, ex, ws.idx, nslots);
    const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
    if (dn_part != nullptr) {
        combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
            ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
            y_shared, ws.sh_gate, inj, X, kHid, M);
    } else {
        combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate, inj,
                                                       X, kHid, M);
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("v2 moe down: launch failed");
}

}  // namespace v2m

// --------------------------------------------------------------------------- QWR_EXL3_V2 fast MoE
// Bandwidth-first decode (T = 1) and expert-grouped WMMA prefill for the 2.5 bpw half-rate
// `mul1` experts, mirroring the tuned mcg kernels (up_t1_bw_kernel / down_t1_bw_kernel and the
// up/down prefill pair) with the half-rate lane decoder from exl3_v2_moe.cuh. The v2m path above
// stays as the fallback for M > 1 decode steps and any shape/workspace this fast path does not
// serve; both paths produce the same act / yrot layouts (and the fast up also writes the rotated
// down input), so a fast up pass can still be finished by the slow down pass. QWR_MOE_V2_SLOW=1
// pins everything back to v2m.
namespace v2f {

constexpr int kTw       = 20;  // uint32 words per 2.5 bpw half-rate tile
// Tile words and lane decode for the two expert formats this path serves: half-rate KA = 2
// (20 words) and integer-bit `mul1` (8*bits words, bits 1..4; the MTP experts are bits = 4).
template <int Bits, bool Half>
constexpr int kTileWords_v = Half ? 20 : 8 * Bits;

template <int Bits, bool Half>
__device__ __forceinline__ void lane_geom(std::int32_t lane, std::int32_t& i0, std::int32_t& i1,
                                          std::int32_t& sh) {
    if constexpr (Half) {
        exl3::half_lane_geom<2>(lane, i0, i1, sh);
    } else {
        exl3::lane_field_geom<Bits>(lane, i0, i1, sh);
    }
}

template <int Bits, bool Half>
__device__ __forceinline__ void lane_frags(u32 w0, u32 w1, std::int32_t sh, __half2 (&f)[4]) {
    if constexpr (Half) {
        exl3::half_frags_pair(w0, w1, sh, f);
    } else {
        exl3::lane_frags_pair_mul1<Bits>(w0, w1, sh, f);
    }
}
constexpr int kUpSlices = 16;  // gate/up decode: Kt = 8 k tiles per CTA (128 k)
constexpr int kUpKt     = 8;
constexpr int kDnSlices = 8;   // down decode: Kt = 4 k tiles per CTA (64 k)
constexpr int kDnKt     = 4;

bool enabled() {
    static const bool slow = [] {
        const char* v = std::getenv("QWR_MOE_V2_SLOW");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return !slow;
}

bool decode_enabled() {
    static const bool off = [] {
        const char* v = std::getenv("QWR_MOE_V2F_DECODE");
        return v != nullptr && std::atoi(v) == 0;
    }();
    return enabled() && !off;
}

bool prefill_enabled() {
    static const bool off = [] {
        const char* v = std::getenv("QWR_MOE_V2F_PREFILL");
        return v != nullptr && std::atoi(v) == 0;
    }();
    return enabled() && !off;
}

// Batched M = 2..8 verify: one cross-token dedup + WMMA verify kernels, default ON. The escape
// QWR_MOE_V2F_VERIFY=0 pins M = 2..8 back to the per-token up_t1/down_t1 loop for A/B.
bool verify_enabled() {
    static const bool off = [] {
        const char* v = std::getenv("QWR_MOE_V2F_VERIFY");
        return v != nullptr && std::atoi(v) == 0;
    }();
    return enabled() && !off;
}

bool geom_ok(const Exl3Experts& ex) {
    return ex.gate.k == kHid && ex.gate.n == kInt && ex.up.k == kHid && ex.up.n == kInt &&
           ex.down.k == kInt && ex.down.n == kHid;
}

// Main-layer experts: 2.5 bpw half-rate `mul1` (KA = 2).
bool shape_ok_half(const Exl3Experts& ex) {
    return ex.gate.half_k && ex.up.half_k && ex.down.half_k && ex.gate.mul1 && ex.up.mul1 &&
           ex.down.mul1 && ex.gate.k_bits == 2 && ex.up.k_bits == 2 && ex.down.k_bits == 2 &&
           geom_ok(ex);
}

// Integer-bit `mul1` experts (the MTP layer: bits = 4), same geometry, one bitrate for all three
// projections so a single template instantiation serves gate/up/down.
bool shape_ok_int(const Exl3Experts& ex) {
    return ex.gate.mul1 && ex.up.mul1 && ex.down.mul1 && !ex.gate.half_k && !ex.up.half_k &&
           !ex.down.half_k && ex.gate.k_bits >= 1 && ex.gate.k_bits <= 4 &&
           ex.gate.k_bits == ex.up.k_bits && ex.gate.k_bits == ex.down.k_bits && geom_ok(ex);
}

bool shape_ok(const Exl3Experts& ex) {
    return shape_ok_half(ex) || shape_ok_int(ex);
}

bool decode_buffers_ok(const Exl3MoeWorkspace& ws) {
    return ws.uniq != nullptr && ws.uniq_mask != nullptr && ws.uniq_n != nullptr &&
           ws.up_part != nullptr && ws.down_part != nullptr && ws.xr_dn != nullptr &&
           ws.fuse_ctr != nullptr;
}

// One CTA per (unique expert, 128-column block, k slice) at T = 1, the up_t1_bw geometry with the
// half-rate lane decoder: the CTA's H128(x*suh) chunk is rotated in-block into LDS, four tiles
// per projection are in flight, and the last-arriving slice folds the partials, runs H128/svh,
// writes the SwiGLU activation and the rotated down input. Partial layout and slice-sum order
// are the split-K path's, so the result matches v2m's up_kernel up to fp32 regroup only.
template <int Bits, int Kt, bool Half, bool Strip>
__global__ __launch_bounds__(kThreads) void up_t1_kernel(
    const Bf16* __restrict__ x, const Exl3Experts ex, const std::int32_t* __restrict__ uniq,
    const std::uint64_t* __restrict__ uniq_mask, const std::int32_t* __restrict__ uniq_n,
    std::uint16_t* __restrict__ act, float* __restrict__ part, std::uint32_t* __restrict__ ctr,
    std::uint16_t* __restrict__ xr_dn, std::int32_t slices) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ __half sXr[2][Kt * 16];
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const int slice      = static_cast<int>(blockIdx.z);
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    const u32 km = mask_byte(mask, 0);
    if (km == 0u) return;
    const std::int32_t slot = __ffs(static_cast<int>(km)) - 1;

    const int k        = ex.gate.k;  // 2048
    const int kt_total = k / 16;     // 128
    const int nb       = ex.gate.n / 16;  // 32
    const int kt_begin = slice * Kt;
    const int chunk    = kt_begin * 16;
    const int step     = Strip ? kExl3TrellisStripTiles * kTileWords_v<Bits, Half> : nb * kTileWords_v<Bits, Half>;
    const std::size_t base =
        Strip ? ((static_cast<std::size_t>(col0 >> 7) * kt_total + kt_begin) *
                     kExl3TrellisStripTiles +
                 warp) *
                    kTileWords_v<Bits, Half>
              : (static_cast<std::size_t>(kt_begin * nb + (col0 >> 4) + warp)) * kTileWords_v<Bits, Half>;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);
    const u32* p0g = reinterpret_cast<const u32*>(
                         ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride) +
                     base + i0;
    const u32* p1g = reinterpret_cast<const u32*>(
                         ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride) +
                     base + i1;
    const u32* p0u = reinterpret_cast<const u32*>(
                         ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride) +
                     base + i0;
    const u32* p1u = reinterpret_cast<const u32*>(
                         ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride) +
                     base + i1;

    const int a = lane & 3;
    const int g = lane >> 2;
    float acc_g[2] = {0.0f, 0.0f};
    float acc_u[2] = {0.0f, 0.0f};

    u32 cg0[4], cg1[4], cu0[4], cu1[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const std::size_t o = static_cast<std::size_t>(d) * step;
        cg0[d]              = p0g[o];
        cg1[d]              = p1g[o];
        cu0[d]              = p0u[o];
        cu1[d]              = p1u[o];
    }

    constexpr int kChunks   = Kt / 8;
    constexpr int kRotWarps = 2 * kChunks;
    if (warp < kRotWarps) {
        const int proj = warp / kChunks;
        const int j    = warp % kChunks;
        const Bf16* src =
            x + static_cast<std::size_t>(slot / kTopK) * k + chunk + j * 128;
        const __half* pre = (proj == 0 ? ex.gate.suh + static_cast<std::size_t>(e) * ex.gate_suh_stride
                                      : ex.up.suh + static_cast<std::size_t>(e) * ex.up_suh_stride) +
                            chunk + j * 128;
        rotate_chunk(src, pre, &sXr[proj][j * 128], lane);
    }
    __syncthreads();

#pragma unroll
    for (int base_i = 0; base_i + 4 < Kt; base_i += 4) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int kt        = base_i + d;
            const std::size_t o = static_cast<std::size_t>(kt + 4) * step;
            const u32 ng0       = p0g[o];
            const u32 ng1       = p1g[o];
            const u32 nu0       = p0u[o];
            const u32 nu1       = p1u[o];
            __half2 fg[4], fu[4];
            lane_frags<Bits, Half>(cg0[d], cg1[d], sh, fg);
            lane_frags<Bits, Half>(cu0[d], cu1[d], sh, fu);
            moe_dot_up_lds<Kt>(fg, fu, sXr, kt, a, acc_g, acc_u);
            cg0[d] = ng0;
            cg1[d] = ng1;
            cu0[d] = nu0;
            cu1[d] = nu1;
        }
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int kt = Kt - 4 + d;
        __half2 fg[4], fu[4];
        lane_frags<Bits, Half>(cg0[d], cg1[d], sh, fg);
        lane_frags<Bits, Half>(cu0[d], cu1[d], sh, fu);
        moe_dot_up_lds<Kt>(fg, fu, sXr, kt, a, acc_g, acc_u);
    }

    acc_g[0] += __shfl_xor(acc_g[0], 1);
    acc_g[0] += __shfl_xor(acc_g[0], 2);
    acc_g[1] += __shfl_xor(acc_g[1], 1);
    acc_g[1] += __shfl_xor(acc_g[1], 2);
    acc_u[0] += __shfl_xor(acc_u[0], 1);
    acc_u[0] += __shfl_xor(acc_u[0], 2);
    acc_u[1] += __shfl_xor(acc_u[1], 1);
    acc_u[1] += __shfl_xor(acc_u[1], 2);
    if (a == 0) {
        const std::int32_t n = ex.gate.n;
        const std::size_t slice_stride =
            static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
        const std::size_t plane_stride = static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
        const int col = ((col0 >> 4) + warp) * 16 + g;
        float* pg = part +
                    (static_cast<std::size_t>(slice) * kPartSlots +
                     static_cast<std::size_t>(slot)) *
                        static_cast<std::size_t>(n) +
                    col;
        pg[0] = acc_g[0];
        pg[8] = acc_g[1];
        pg += plane_stride;
        pg[0] = acc_u[0];
        pg[8] = acc_u[1];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        sWin = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                             static_cast<std::size_t>(blockIdx.y) * kUpTiles +
                             static_cast<std::size_t>(blockIdx.x),
                         last) == last
                   ? 1
                   : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin || warp != 0) return;

    const std::int32_t n = ex.gate.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* pg = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    const float* pu = pg + static_cast<std::size_t>(kUpSlicesMax) * slice_stride;
    float vg[4], vu[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vg[i] = vu[i] = 0.0f;
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* gs = pg + static_cast<std::size_t>(s) * slice_stride;
        const float* us = pu + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += gs[i];
            vu[i] += us[i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);

    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    const __half* sud = ex.down.suh + static_cast<std::size_t>(e) * ex.down_suh_stride + col0;
    std::uint16_t* row = act + static_cast<std::size_t>(slot) * n + col0;
    __half* xd         = reinterpret_cast<__half*>(xr_dn +
                                           static_cast<std::size_t>(slot) * ex.down.k + col0);
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c                  = lane * 4 + i;
        const float gv               = vg[i] * __half2float(svg[c]);
        const float uv               = vu[i] * __half2float(svu[c]);
        const std::uint16_t act_bits = bf16_bits_of(silu(gv) * uv);
        row[c]                       = act_bits;
        vr[i] = bf16_to_float_d(bf16_dev_from_bits(act_bits)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xd[lane * 4 + i] = __float2half_rn(vr[i]);
}

// One CTA per (unique expert, 128-column block, k slice) of the down projection at T = 1. The
// activation is the fp16 rotation the up winner already wrote (xr_dn); the last-arriving slice
// folds the partials and runs the down out_had epilogue into yrot, exactly as down_t1_bw_kernel.
template <int Bits, int Kt, bool Half, bool Strip>
__global__ __launch_bounds__(kThreads) void down_t1_kernel(
    const std::uint16_t* __restrict__ xr_dn, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot, float* __restrict__ part,
    std::uint32_t* __restrict__ ctr, std::int32_t slices) {
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    __shared__ std::int32_t sWin;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int col0       = static_cast<int>(blockIdx.x) * 128;
    const int slice      = static_cast<int>(blockIdx.z);
    const std::int32_t e = uniq[blockIdx.y];
    const std::uint64_t* mask =
        uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    const u32 km = mask_byte(mask, 0);
    if (km == 0u) return;
    const std::int32_t slot = __ffs(static_cast<int>(km)) - 1;

    const int k        = ex.down.k;  // 512
    const int kt_total = k / 16;     // 32
    const int nb       = ex.down.n / 16;  // 128
    const int kt_begin = slice * Kt;
    const int step     = Strip ? kExl3TrellisStripTiles * kTileWords_v<Bits, Half> : nb * kTileWords_v<Bits, Half>;
    const std::size_t base =
        Strip ? ((static_cast<std::size_t>(col0 >> 7) * kt_total + kt_begin) *
                     kExl3TrellisStripTiles +
                 warp) *
                    kTileWords_v<Bits, Half>
              : (static_cast<std::size_t>(kt_begin * nb + (col0 >> 4) + warp)) * kTileWords_v<Bits, Half>;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);
    const u32* base_w = reinterpret_cast<const u32*>(
                            ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride) +
                        base;
    const u32* p0 = base_w + i0;
    const u32* p1 = base_w + i1;
    const __half* xd = reinterpret_cast<const __half*>(xr_dn) +
                       static_cast<std::size_t>(slot) * k;

    const int a = lane & 3;
    const int g = lane >> 2;
    float acc[2] = {0.0f, 0.0f};

    u32 c0[4], c1[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const std::size_t o = static_cast<std::size_t>(d) * step;
        c0[d]               = p0[o];
        c1[d]               = p1[o];
    }
#pragma unroll
    for (int base_i = 0; base_i + 4 < Kt; base_i += 4) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int kt        = base_i + d;
            const std::size_t o = static_cast<std::size_t>(kt + 4) * step;
            const u32 n0        = p0[o];
            const u32 n1        = p1[o];
            __half2 f[4];
            lane_frags<Bits, Half>(c0[d], c1[d], sh, f);
            const int at  = (kt_begin + kt) * 16 + 2 * a;
            const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
            const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
            acc[0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0], false);
            acc[0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0], false);
            acc[1] = __builtin_amdgcn_fdot2(f[2], xa, acc[1], false);
            acc[1] = __builtin_amdgcn_fdot2(f[3], xb, acc[1], false);
            c0[d] = n0;
            c1[d] = n1;
        }
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int kt = Kt - 4 + d;
        __half2 f[4];
        lane_frags<Bits, Half>(c0[d], c1[d], sh, f);
        const int at     = (kt_begin + kt) * 16 + 2 * a;
        const __half2 xa = *reinterpret_cast<const __half2*>(xd + at);
        const __half2 xb = *reinterpret_cast<const __half2*>(xd + at + 8);
        acc[0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0], false);
        acc[0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0], false);
        acc[1] = __builtin_amdgcn_fdot2(f[2], xa, acc[1], false);
        acc[1] = __builtin_amdgcn_fdot2(f[3], xb, acc[1], false);
    }

    acc[0] += __shfl_xor(acc[0], 1);
    acc[0] += __shfl_xor(acc[0], 2);
    acc[1] += __shfl_xor(acc[1], 1);
    acc[1] += __shfl_xor(acc[1], 2);
    if (a == 0) {
        const std::int32_t n = ex.down.n;
        float* pd = part +
                    (static_cast<std::size_t>(slice) * kPartSlots +
                     static_cast<std::size_t>(slot)) *
                        static_cast<std::size_t>(n) +
                    ((col0 >> 4) + warp) * 16 + g;
        pd[0] = acc[0];
        pd[8] = acc[1];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(slices) - 1u;
        sWin = atomicInc(reinterpret_cast<unsigned*>(ctr) +
                             static_cast<std::size_t>(blockIdx.y) * kDnTiles +
                             static_cast<std::size_t>(blockIdx.x),
                         last) == last
                   ? 1
                   : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin || warp != 0) return;

    const std::int32_t n = ex.down.n;
    const std::size_t slice_stride =
        static_cast<std::size_t>(kPartSlots) * static_cast<std::size_t>(n);
    const float* p = part + static_cast<std::size_t>(slot) * n + col0 + lane * 4;
    float v[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* q = p + static_cast<std::size_t>(s) * slice_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += q[i];
    }
    exl3::had128_wave_scaled(v, lane);

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
    float* dst       = yrot + static_cast<std::size_t>(slot) * n + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
}

// ------------------------------------------------------------------ verify (WMMA, M = 2..8)
// Cross-token dedup: dedup_kernel(M * kTopK slots) leaves one work item per unique expert with a
// mask of every token that selected it. One CTA per (unique expert, 128-column tile) reads that
// expert's trellis tile once and MMAs it against all masked rows (<= kMoeMaxTokens = 16 padded
// MMA rows), mirroring the mcg up_verify_wmma_kernel / down_verify_wmma_kernel pair but with the
// v2 two-word-field decoders (half-rate KA = 2 or integer-bit mul1). The input rotation is the
// same rot_up_kernel / rot_down_kernel the mcg verify path uses, so every masked slot rotates
// `x + slot / kTopK * kHidden` with its expert's gate/up/down suh. The epilogues are the fused
// H128 / svh / SwiGLU (up) and H128 / svh (down) transforms, writing ws.act and ws.yrot per slot;
// combine_kernel then sums all kTopK slots with ws.wts exactly as in the decode path.
//
// Coalesced tile load + warp-shuffle word fetch for the v2f verify/prefill decoders: the tile's
// kWords unique dwords (20 for half-rate, 8*Bits for integer mul1) are loaded as adjacent uint2
// pairs by lanes 0..kWords/2-1 (one contiguous 80-128 B transaction) instead of 32 lanes each
// re-reading two overlapping words; pair_words reconstructs each lane's (i0, i1) words.
template <int Bits, bool Half>
__device__ __forceinline__ uint2 verify_tile_pair(const u32* __restrict__ t, int lane) {
    constexpr int kWords = kTileWords_v<Bits, Half>;
    constexpr int kPairs = kWords / 2;
    uint2 v = make_uint2(0u, 0u);
    if (lane < kPairs) v = *reinterpret_cast<const uint2*>(t + 2 * lane);
    return v;
}
__device__ __forceinline__ void verify_pair_words(u32 ox, u32 oy, int i0, int i1, u32& w0,
                                                  u32& w1) {
    const int a = i0 >> 1, b = i1 >> 1;
    const u32 x0 = __shfl(ox, a), y0 = __shfl(oy, a);
    const u32 x1 = __shfl(ox, b), y1 = __shfl(oy, b);
    w0 = (i0 & 1) ? y0 : x0;
    w1 = (i1 & 1) ? y1 : x1;
}

// Shared-expert horizontal verify helpers: exact copies of the dense scorer's 5-bit CB=2 reader
// primitives (exl3_linear.cu anonymous namespace), used only when QWR_C26_SHARED_VERIFY_FUSE=1.
__device__ __forceinline__ float shv_dpp_xor1(float v) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
    return __builtin_amdgcn_mov_dpp(v, 0xB1u, 0xFu, 0xFu, false);
#else
    return __shfl_xor(v, 1);
#endif
}
__device__ __forceinline__ float shv_dpp_xor2(float v) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
    return __builtin_amdgcn_mov_dpp(v, 0x4Eu, 0xFu, 0xFu, false);
#else
    return __shfl_xor(v, 2);
#endif
}
__device__ __forceinline__ void shv_dword_field_words(u32 w0, u32 w1, u32 w2, int qsh,
                                                      u32 (&f)[3]) {
    const bool hi = qsh >= 32;
    const int sh  = qsh & 31;
    const u32 h0  = hi ? w0 : w1;
    const u32 l0  = hi ? w1 : w2;
    const u32 h1  = hi ? 0u : w0;
    const u32 l1  = hi ? w0 : w1;
    f[0]          = __builtin_amdgcn_alignbit(h0, l0, sh);
    f[1]          = __builtin_amdgcn_alignbit(h1, l1, sh);
    f[2]          = hi ? 0u : (w0 >> sh);
}
template <int bits>
__device__ __forceinline__ void shv_dword_field_states(const u32 (&f)[3], u32 (&s)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int off = j * bits;
        u32 v;
        if (off + 16 <= 32) {
            v = (f[0] >> off) & 0xffffu;
        } else if (off < 32) {
            v = __builtin_amdgcn_alignbit(f[1], f[0], off) & 0xffffu;
        } else if (off + 16 <= 64) {
            v = (f[1] >> (off - 32)) & 0xffffu;
        } else if (off < 64) {
            v = __builtin_amdgcn_alignbit(f[2], f[1], off - 32) & 0xffffu;
        } else {
            v = (f[2] >> (off - 64)) & 0xffffu;
        }
        s[7 - j] = v;
    }
}
template <int bits, int CB>
__device__ __forceinline__ void shv_dword_field_frags(const u32 (&f)[3], __half2 (&h)[4]) {
    u32 s[8];
    shv_dword_field_states<bits>(f, s);
    if constexpr (CB == 2) {
        h[0] = exl3::mul1_2(s[0], s[1]);
        h[1] = exl3::mul1_2(s[2], s[3]);
        h[2] = exl3::mul1_2(s[4], s[5]);
        h[3] = exl3::mul1_2(s[6], s[7]);
    } else {
        h[0] = exl3::mcg_2_perm(s[0], s[1]);
        h[1] = exl3::mcg_2_perm(s[2], s[3]);
        h[2] = exl3::mcg_2_perm(s[4], s[5]);
        h[3] = exl3::mcg_2_perm(s[6], s[7]);
    }
}
__device__ __forceinline__ std::uint32_t shv_pack2(std::uint16_t lo, std::uint16_t hi) {
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

// Numerics: the WMMA 16-k fp32 accumulation order differs from the scalar fdot2 chain of
// up_t1_kernel / down_t1_kernel, so act/yrot/X are close to the slow path (same fp32 precision
// class, not bit-exact; bf16 act roundings may differ on a few elements) rather than bit-equal.
// Acceptance vs the per-token/slow path is the usual verify tolerance: rel_rms <= 1e-3 for act,
// yrot and X (per-row bound 1e-2), matching the mcg verify WMMA path; over many layers the fp32
// regroup can still flip occasional bf16 roundings and diverge from the scalar reference.
template <int Bits, bool Half, bool SharedFuse = false, bool Direct = false,
          bool SplitProj = false>
__global__ __launch_bounds__((SplitProj ? (kThreads * 2) : kThreads), (SplitProj ? 2 : 0))
void up_verify_wmma_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, std::int32_t nslots, std::uint16_t* __restrict__ act,
    std::int32_t layout, const Bf16* __restrict__ sh_x, Exl3Weight sh_gate, Exl3Weight sh_up,
    float* __restrict__ sh_part_gu, std::uint32_t* __restrict__ sh_ctr,
    Bf16* __restrict__ sh_act, std::uint16_t* __restrict__ xr_dn) {
    constexpr int kStageWarps = SplitProj ? (kWarps * 2) : kWarps;
    struct KStage {
        __half sA[2][kVerifyRows][kVerifyPitch];
        __half sB[kStageWarps][16][kVerifySb];
        std::int32_t sSlot[kVerifyRows];
        std::int32_t sRows;
    };
    struct SharedXu {
        std::uint32_t x[4][128];
    };
    struct SharedEpi {
        float g[4][128];
        float u[4][128];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[2][kVerifyRows][128];
        SharedXu shx;
        SharedEpi she;
    } sm;
    __shared__ int s_sh_win;
    auto& sA    = sm.k.sA;
    auto& sB    = sm.k.sB;
    auto& sSlot = sm.k.sSlot;
    auto& sRows = sm.k.sRows;
    auto& sY    = sm.sY;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col0 = static_cast<int>(blockIdx.x) * 128;

    if constexpr (SharedFuse) {
        if (static_cast<int>(blockIdx.y) >= nslots) {
            const int sy       = static_cast<int>(blockIdx.y) - nslots;  // 0..15
            const int sh_slice = sy & 7;
            const bool sh_is_up = sy >= 8;
            const __half* sh_suh = sh_is_up ? sh_up.suh : sh_gate.suh;
            const std::uint16_t* sh_trellis = sh_is_up ? sh_up.trellis : sh_gate.trellis;
            const __half* sh_svh = sh_is_up ? sh_up.svh : sh_gate.svh;
            const int g_sh = lane >> 2;
            const int a_sh = lane & 3;
            const int kt_begin = sh_slice * 16;
            const int avail    = 16;
            const int nchunk   = 2;
            const int ntiles   = 32;
            constexpr int kWords = 40;
            constexpr int kTokens = 4;
            constexpr int kShN = 512;
            constexpr int kSlices = 8;
            const std::size_t plane = static_cast<std::size_t>(kSlices) * kTokens * kShN;

            for (int c = warp; c < nchunk; c += kWarps) {
                const int kbase = kt_begin * 16 + c * 128;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    const Bf16* src  = sh_x + static_cast<std::size_t>(t) * kHid + kbase;
                    const __half* su = sh_suh + kbase;
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int idx = lane * 4 + i;
                        v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
                    }
                    exl3::had128_wave_scaled(v, lane);
                    auto* p = reinterpret_cast<std::uint32_t*>(&sm.shx.x[t][c * 64]) + lane * 2;
                    p[0]    = shv_pack2(h_bits(__float2half_rn(v[0])),
                                        h_bits(__float2half_rn(v[1])));
                    p[1]    = shv_pack2(h_bits(__float2half_rn(v[2])),
                                        h_bits(__float2half_rn(v[3])));
                }
            }
            __syncthreads();

            if (!SplitProj || warp < kWarps) {
            float acc[kTokens][2];
#pragma unroll
            for (int t = 0; t < kTokens; ++t) acc[t][0] = acc[t][1] = 0.0f;
            auto dot = [&](int ktl, const __half2 (&f)[4]) {
                const int off = ktl * 8 + a_sh;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    const std::uint32_t* xp = &sm.shx.x[t][off];
                    const __half2 xa = *reinterpret_cast<const __half2*>(xp);
                    const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
                    acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                    acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                    acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                    acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
                }
            };
            const u32* tbase = reinterpret_cast<const u32*>(sh_trellis);
            const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
            const int ntile_sh = (col0 >> 4) + warp;
            const u32* tile0 =
                tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile_sh) * kWords;
            const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;
            const int at = lane * 8 * 5 + 5 - 16;
            const int r0 = at >> 5;
            const int o0 = at & 31;
            int p = r0 & ~1;
            if (p < 0) p += kWords;
            int q = p + 2;
            if (q >= kWords) q -= kWords;
            const bool odd = (r0 & 1) != 0;
            const int qsh  = 80 - o0 - 7 * 5;
            auto load = [&](const u32* t, uint2& av, uint2& bv) {
                av = *reinterpret_cast<const uint2*>(t + p);
                bv = *reinterpret_cast<const uint2*>(t + q);
            };
            auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
                const u32 w0 = odd ? av.y : av.x;
                const u32 w1 = odd ? bv.x : av.y;
                const u32 w2 = odd ? bv.y : bv.x;
                u32 fw[3];
                shv_dword_field_words(w0, w1, w2, qsh, fw);
                shv_dword_field_frags<5, 2>(fw, f);
            };
            const u32* tp = tile0;
            if constexpr (SplitProj) {
                // Single-buffered shared decode keeps the 16-warp kernel's VGPR count low enough
                // for 2 CTAs/CU; ktl/fragment/token order and fdot2 chain are unchanged.
                for (int ktl = 0; ktl < avail; ++ktl) {
                    uint2 Av, Bv;
                    load(tp, Av, Bv);
                    __half2 f[4];
                    frags(Av, Bv, f);
                    dot(ktl, f);
                    tp += tile_stride;
                }
            } else {
                uint2 A[2], B[2];
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
                    if (src > last) src = last;
                    load(src, A[d], B[d]);
                }
                int ktl = 0;
                for (; ktl + 2 <= avail; ktl += 2) {
                    const int lim = avail - 1 - ktl;
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        const int pd = (2 + d) <= lim ? (2 + d) : lim;
                        const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                        uint2 An, Bn;
                        load(src, An, Bn);
                        __half2 f[4];
                        frags(A[d], B[d], f);
                        dot(ktl + d, f);
                        A[d] = An;
                        B[d] = Bn;
                    }
                    tp += static_cast<std::size_t>(2) * tile_stride;
                }
                for (; ktl < avail; ++ktl) {
                    uint2 Av, Bv;
                    load(tp, Av, Bv);
                    __half2 f[4];
                    frags(Av, Bv, f);
                    dot(ktl, f);
                    tp += tile_stride;
                }
            }
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                acc[t][0] += shv_dpp_xor1(acc[t][0]);
                acc[t][0] += shv_dpp_xor2(acc[t][0]);
                acc[t][1] += shv_dpp_xor1(acc[t][1]);
                acc[t][1] += shv_dpp_xor2(acc[t][1]);
            }
            if (a_sh == 0) {
                const int col = ntile_sh * 16 + g_sh;
                float* part_base = sh_is_up ? (sh_part_gu + plane) : sh_part_gu;
                float* part_slice =
                    part_base + static_cast<std::size_t>(sh_slice) * kTokens * kShN;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    float* dst = part_slice + static_cast<std::size_t>(t) * kShN + col;
                    dst[0]     = acc[t][0];
                    dst[8]     = acc[t][1];
                }
            }
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                s_sh_win = (atomicInc(reinterpret_cast<unsigned*>(sh_ctr + (col0 >> 7)), 15u) ==
                            15u)
                               ? 1
                               : 0;
            }
            __syncthreads();
            if (!s_sh_win) return;
            __threadfence();
            {
                if (!SplitProj || warp < kWarps) {
                const int row     = warp & 3;
                const bool is_up  = warp >= 4;
                const float* pbase = is_up ? (sh_part_gu + plane) : sh_part_gu;
                const __half* sv  = (is_up ? sh_up.svh : sh_gate.svh) + col0;
                float v[4]        = {0.0f, 0.0f, 0.0f, 0.0f};
                const float* p    = pbase + static_cast<std::size_t>(row) * kShN + col0 +
                                 lane * 4;
#pragma unroll 4
                for (int s = 0; s < kSlices; ++s) {
                    const float* q = p + static_cast<std::size_t>(s) * kTokens * kShN;
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] += q[i];
                }
                exl3::had128_wave_scaled(v, lane);
                float y[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float raw = v[i] * __half2float(sv[lane * 4 + i]);
                    y[i] = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(raw)));
                }
                if (is_up) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sm.she.u[row][lane * 4 + i] = y[i];
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sm.she.g[row][lane * 4 + i] = y[i];
                }
                }
                __syncthreads();
                if (warp < 4) {
                    auto* dst = reinterpret_cast<std::uint16_t*>(sh_act) +
                                static_cast<std::size_t>(warp) * kShN + col0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c   = lane * 4 + i;
                        const float g = sm.she.g[warp][c];
                        dst[c]        = bf16_bits_of(g / (1.0f + __expf(-g)) * sm.she.u[warp][c]);
                    }
                }
            }
            return;
        }
    }
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int e = uniq[blockIdx.y];
    const std::uint64_t* mask = uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    mask_slots_to_lds(mask, sSlot, &sRows);
    __syncthreads();
    const int cnt = sRows;
    if (cnt == 0) return;

    const int k        = ex.gate.k;         // 2048
    const int ntiles   = ex.gate.n >> 4;    // 32 n-tiles per projection
    const int kt_total = k / 16;            // 128
    const int kb_total = kt_total / 8;      // 16 blocks of 128 k
    const int proj     = SplitProj ? (warp >> 3) : 0;       // SplitProj: 0 gate, 1 up
    const int nt_warp  = SplitProj ? (warp & 7) : warp;     // 16-col tile within this 128-col block
    const int ntile    = (col0 >> 4) + nt_warp;
    const bool strip   = layout == kExl3TrellisLayoutStrip;
    constexpr int kWords = kTileWords_v<Bits, Half>;
    const int tadv = (strip ? kExl3TrellisStripTiles : ntiles) * kWords;
    const int toff = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + nt_warp : ntile) * kWords;
    const __half* xg = reinterpret_cast<const __half*>(xr);
    const __half* xu = xg + static_cast<std::size_t>(nslots + 1) * k;
    const u32* tgw = reinterpret_cast<const u32*>(
                         ex.gate.trellis + static_cast<std::size_t>(e) * ex.gate_trellis_stride) +
                     toff;
    const u32* tuw = reinterpret_cast<const u32*>(
                         ex.up.trellis + static_cast<std::size_t>(e) * ex.up_trellis_stride) +
                     toff;
    const int g = lane >> 2;
    const int a = lane & 3;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);

    // Zero the padded rows once; the k loop only rewrites rows < cnt.
    for (int i = static_cast<int>(threadIdx.x); i < kVerifyRows * (128 / 8); i += kThreads) {
        const int r = i >> 4;
        const int c = (i & 15) * 8;
        *reinterpret_cast<uint4*>(&sA[0][r][c]) = uint4{};
        *reinterpret_cast<uint4*>(&sA[1][r][c]) = uint4{};
    }
    const int sr = static_cast<int>(threadIdx.x) >> 4;
    const int sc = (static_cast<int>(threadIdx.x) & 15) * 8;
    __syncthreads();

    wmma::FragmentC acc_g{};
    wmma::FragmentC acc_u{};
    const u32* tw = SplitProj ? (proj ? tuw : tgw) : nullptr;

    // Two tiles in flight per projection, same ping-pong schedule as the mcg verify kernel.
    const std::size_t d1 = static_cast<std::size_t>(tadv);
    uint2 cgp{}, cup{}, dgp{}, dup{};
    u32 cg0 = 0, cg1 = 0, cu0 = 0, cu1 = 0, dg0 = 0, dg1 = 0, du0 = 0, du1 = 0;
    const u32* q0 = nullptr;
    const u32* q1 = nullptr;
    if constexpr (SplitProj) {
        // Rolling direct loads (two 64-bit pointers advanced by tadv) avoid the per-tile
        // shuffle/select stream while keeping address state well below the old two-projection
        // kernel's footprint (same values, same kt/prefetch order).
        cg0 = tw[i0]; cg1 = tw[i1];
        dg0 = tw[d1 + i0]; dg1 = tw[d1 + i1];
        q0 = tw + i0 + 2 * d1;
        q1 = tw + i1 + 2 * d1;
    } else if constexpr (!Direct) {
        cgp = verify_tile_pair<Bits, Half>(tgw, lane);
        cup = verify_tile_pair<Bits, Half>(tuw, lane);
        dgp = verify_tile_pair<Bits, Half>(tgw + d1, lane);
        dup = verify_tile_pair<Bits, Half>(tuw + d1, lane);
    } else {
        cg0 = tgw[i0]; cg1 = tgw[i1];
        cu0 = tuw[i0]; cu1 = tuw[i1];
        dg0 = tgw[d1 + i0]; dg1 = tgw[d1 + i1];
        du0 = tuw[d1 + i0]; du1 = tuw[d1 + i1];
    }

#pragma unroll 1
    for (int kb = 0; kb < kb_total; ++kb) {
        if (sr < cnt) {
            const std::size_t at = static_cast<std::size_t>(sSlot[sr]) * k + kb * 128 + sc;
            *reinterpret_cast<uint4*>(&sA[0][sr][sc]) = *reinterpret_cast<const uint4*>(xg + at);
            *reinterpret_cast<uint4*>(&sA[1][sr][sc]) = *reinterpret_cast<const uint4*>(xu + at);
        }
        __syncthreads();

        if constexpr (SplitProj) {
#pragma unroll 1
            for (int kk = 0; kk < 8; kk += 2) {
                __half2 fg[4];
                const bool last_pair = (kb == kb_total - 1 && kk == 6);
                lane_frags<Bits, Half>(cg0, cg1, sh, fg);
                if (!last_pair) {
                    cg0 = *q0;
                    cg1 = *q1;
                    q0 += d1;
                    q1 += d1;
                }
                verify_mma1(fg, &sB[warp][0][0], &sA[proj][0][kk * 16], acc_g, g, a);
                lane_frags<Bits, Half>(dg0, dg1, sh, fg);
                if (!last_pair) {
                    dg0 = *q0;
                    dg1 = *q1;
                    q0 += d1;
                    q1 += d1;
                }
                verify_mma1(fg, &sB[warp][0][0], &sA[proj][0][(kk + 1) * 16], acc_g, g, a);
            }
        } else {
#pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            __half2 fg[4], fu[4];
            const int kt0 = kb * 8 + kk;
            if constexpr (!Direct) {
                verify_pair_words(cgp.x, cgp.y, i0, i1, cg0, cg1);
                verify_pair_words(cup.x, cup.y, i0, i1, cu0, cu1);
            }
            lane_frags<Bits, Half>(cg0, cg1, sh, fg);
            lane_frags<Bits, Half>(cu0, cu1, sh, fu);
            {
                const std::size_t noff =
                    static_cast<std::size_t>(std::min(kt0 + 2, kt_total - 1)) * tadv;
                if constexpr (!Direct) {
                    cgp = verify_tile_pair<Bits, Half>(tgw + noff, lane);
                    cup = verify_tile_pair<Bits, Half>(tuw + noff, lane);
                } else {
                    cg0 = tgw[noff + i0]; cg1 = tgw[noff + i1];
                    cu0 = tuw[noff + i0]; cu1 = tuw[noff + i1];
                }
            }
            verify_mma2(fg, fu, &sB[warp][0][0], &sA[0][0][kk * 16], &sA[1][0][kk * 16], acc_g,
                        acc_u, g, a);
            if constexpr (!Direct) {
                verify_pair_words(dgp.x, dgp.y, i0, i1, dg0, dg1);
                verify_pair_words(dup.x, dup.y, i0, i1, du0, du1);
            }
            lane_frags<Bits, Half>(dg0, dg1, sh, fg);
            lane_frags<Bits, Half>(du0, du1, sh, fu);
            {
                const std::size_t noff =
                    static_cast<std::size_t>(std::min(kt0 + 3, kt_total - 1)) * tadv;
                if constexpr (!Direct) {
                    dgp = verify_tile_pair<Bits, Half>(tgw + noff, lane);
                    dup = verify_tile_pair<Bits, Half>(tuw + noff, lane);
                } else {
                    dg0 = tgw[noff + i0]; dg1 = tgw[noff + i1];
                    du0 = tuw[noff + i0]; du1 = tuw[noff + i1];
                }
            }
            verify_mma2(fg, fu, &sB[warp][0][0],
                        &sA[0][0][(kk + 1) * 16], &sA[1][0][(kk + 1) * 16],
                        acc_g, acc_u, g, a);
        }
        }
        __syncthreads();
    }

    // sY aliases the k stage, mask list included: take the slot ids this warp owns first.
    std::int32_t slot0 = 0, slot1 = 0, slot_my = 0;
    if constexpr (SplitProj) {
        if (warp < kVerifyRows) slot_my = sSlot[warp];
    } else {
        slot0 = sSlot[warp * 2];
        slot1 = sSlot[warp * 2 + 1];
    }
    __syncthreads();
    if constexpr (SplitProj) {
        store_c_rows(&sY[proj][0][nt_warp * 16], 128, acc_g, lane, cnt);
    } else {
        store_c_rows(&sY[0][0][warp * 16], 128, acc_g, lane, cnt);
        store_c_rows(&sY[1][0][warp * 16], 128, acc_u, lane, cnt);
    }
    __syncthreads();
    const __half* svg = ex.gate.svh + static_cast<std::size_t>(e) * ex.gate_svh_stride + col0;
    const __half* svu = ex.up.svh + static_cast<std::size_t>(e) * ex.up_svh_stride + col0;
    constexpr int kEpiRows = SplitProj ? 1 : 2;
#pragma unroll
    for (int rr = 0; rr < kEpiRows; ++rr) {
        const int r = SplitProj ? warp : warp * 2 + rr;
        if (r >= cnt) continue;
        float vg[4], vu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = sY[0][r][lane * 4 + i];
            vu[i] = sY[1][r][lane * 4 + i];
        }
        exl3::had128_wave_scaled(vg, lane);
        exl3::had128_wave_scaled(vu, lane);
        const std::int32_t slot_id =
            SplitProj ? slot_my : (rr == 0 ? slot0 : slot1);
        std::uint16_t* row = act + static_cast<std::size_t>(slot_id) * ex.gate.n + col0;
        float vr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c    = lane * 4 + i;
            const float gv = vg[i] * __half2float(svg[c]);
            const float uv = vu[i] * __half2float(svu[c]);
            const std::uint16_t ab = bf16_bits_of(silu(gv) * uv);
            row[c]         = ab;
            if (xr_dn != nullptr)
                vr[i] = bf16_to_float_d(bf16_dev_from_bits(ab)) *
                        __half2float(ex.down.suh[static_cast<std::size_t>(e) * ex.down_suh_stride +
                                                  col0 + c]);
        }
        if (xr_dn != nullptr) {
            exl3::had128_wave_scaled(vr, lane);
            __half* dst = reinterpret_cast<__half*>(
                xr_dn + static_cast<std::size_t>(slot_id) * ex.down.k + col0);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __float2half_rn(vr[i]);
        }
    }
}

template <int Bits, bool Half, bool SharedFuse = false, bool Direct = false>
__global__ __launch_bounds__(kThreads, 4) void down_verify_wmma_kernel(
    const std::uint16_t* __restrict__ xr_rot, const Exl3Experts ex,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n, float* __restrict__ yrot, std::int32_t layout,
    std::int32_t nslots, const Bf16* __restrict__ sh_act, Exl3Weight sh_down,
    float* __restrict__ sh_part_down) {
    struct KStage {
        __half sA[kVerifyRows][kVerifyPitch];
        __half sB[kWarps][16][kVerifySb];
        std::int32_t sSlot[kVerifyRows];
        std::int32_t sRows;
    };
    struct SharedXu {
        std::uint32_t x[4][128];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[kVerifyRows][128];
        SharedXu shx;
    } sm;
    auto& sA    = sm.k.sA;
    auto& sB    = sm.k.sB;
    auto& sSlot = sm.k.sSlot;
    auto& sRows = sm.k.sRows;
    auto& sY    = sm.sY;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col0 = static_cast<int>(blockIdx.x) * 128;

    if constexpr (SharedFuse) {
        if (static_cast<int>(blockIdx.y) >= nslots) {
            const int sh_slice = static_cast<int>(blockIdx.y) - nslots;  // 0..1
            const __half* sh_suh = sh_down.suh;
            const std::uint16_t* sh_trellis = sh_down.trellis;
            const int g_sh = lane >> 2;
            const int a_sh = lane & 3;
            const int kt_begin = sh_slice * 16;
            const int avail    = 16;
            const int nchunk   = 2;
            const int ntiles   = 128;
            constexpr int kWords = 40;
            constexpr int kTokens = 4;
            constexpr int kShK = 512;
            constexpr int kShN = 2048;

            for (int c = warp; c < nchunk; c += kWarps) {
                const int kbase = kt_begin * 16 + c * 128;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    const Bf16* src  = sh_act + static_cast<std::size_t>(t) * kShK + kbase;
                    const __half* su = sh_suh + kbase;
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int idx = lane * 4 + i;
                        v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
                    }
                    exl3::had128_wave_scaled(v, lane);
                    auto* p = reinterpret_cast<std::uint32_t*>(&sm.shx.x[t][c * 64]) + lane * 2;
                    p[0]    = shv_pack2(h_bits(__float2half_rn(v[0])),
                                        h_bits(__float2half_rn(v[1])));
                    p[1]    = shv_pack2(h_bits(__float2half_rn(v[2])),
                                        h_bits(__float2half_rn(v[3])));
                }
            }
            __syncthreads();

            float acc[kTokens][2];
#pragma unroll
            for (int t = 0; t < kTokens; ++t) acc[t][0] = acc[t][1] = 0.0f;
            auto dot = [&](int ktl, const __half2 (&f)[4]) {
                const int off = ktl * 8 + a_sh;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    const std::uint32_t* xp = &sm.shx.x[t][off];
                    const __half2 xa = *reinterpret_cast<const __half2*>(xp);
                    const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
                    acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                    acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                    acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                    acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
                }
            };
            const u32* tbase = reinterpret_cast<const u32*>(sh_trellis);
            const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
            const int ntile_sh = (col0 >> 4) + warp;
            const u32* tile0 =
                tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile_sh) * kWords;
            const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;
            const int at = lane * 8 * 5 + 5 - 16;
            const int r0 = at >> 5;
            const int o0 = at & 31;
            int p = r0 & ~1;
            if (p < 0) p += kWords;
            int q = p + 2;
            if (q >= kWords) q -= kWords;
            const bool odd = (r0 & 1) != 0;
            const int qsh  = 80 - o0 - 7 * 5;
            auto load = [&](const u32* t, uint2& av, uint2& bv) {
                av = *reinterpret_cast<const uint2*>(t + p);
                bv = *reinterpret_cast<const uint2*>(t + q);
            };
            auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
                const u32 w0 = odd ? av.y : av.x;
                const u32 w1 = odd ? bv.x : av.y;
                const u32 w2 = odd ? bv.y : bv.x;
                u32 fw[3];
                shv_dword_field_words(w0, w1, w2, qsh, fw);
                shv_dword_field_frags<5, 2>(fw, f);
            };
            const u32* tp = tile0;
            uint2 A[2], B[2];
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
                if (src > last) src = last;
                load(src, A[d], B[d]);
            }
            int ktl = 0;
            for (; ktl + 2 <= avail; ktl += 2) {
                const int lim = avail - 1 - ktl;
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    const int pd = (2 + d) <= lim ? (2 + d) : lim;
                    const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                    uint2 An, Bn;
                    load(src, An, Bn);
                    __half2 f[4];
                    frags(A[d], B[d], f);
                    dot(ktl + d, f);
                    A[d] = An;
                    B[d] = Bn;
                }
                tp += static_cast<std::size_t>(2) * tile_stride;
            }
            for (; ktl < avail; ++ktl) {
                uint2 Av, Bv;
                load(tp, Av, Bv);
                __half2 f[4];
                frags(Av, Bv, f);
                dot(ktl, f);
                tp += tile_stride;
            }
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                acc[t][0] += shv_dpp_xor1(acc[t][0]);
                acc[t][0] += shv_dpp_xor2(acc[t][0]);
                acc[t][1] += shv_dpp_xor1(acc[t][1]);
                acc[t][1] += shv_dpp_xor2(acc[t][1]);
            }
            if (a_sh == 0) {
                const int col = ntile_sh * 16 + g_sh;
                float* part_slice =
                    sh_part_down + static_cast<std::size_t>(sh_slice) * kTokens * kShN;
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    float* dst = part_slice + static_cast<std::size_t>(t) * kShN + col;
                    dst[0]     = acc[t][0];
                    dst[8]     = acc[t][1];
                }
            }
            return;
        }
    }
    if (static_cast<int>(blockIdx.y) >= *uniq_n) return;
    const int e = uniq[blockIdx.y];
    const std::uint64_t* mask = uniq_mask + static_cast<std::size_t>(blockIdx.y) * kMoeMaskWords;
    mask_slots_to_lds(mask, sSlot, &sRows);
    __syncthreads();
    const int cnt = sRows;
    if (cnt == 0) return;

    const int k        = ex.down.k;         // 512
    const int ntiles   = ex.down.n >> 4;    // 128 n-tiles
    const int kt_total = k / 16;            // 32
    const int kb_total = kt_total / 8;      // 4 blocks of 128 k
    const int ntile    = (col0 >> 4) + warp;
    const bool strip   = layout == kExl3TrellisLayoutStrip;
    constexpr int kWords = kTileWords_v<Bits, Half>;
    const int tadv = (strip ? kExl3TrellisStripTiles : ntiles) * kWords;
    const int toff = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp : ntile) * kWords;
    const __half* xd = reinterpret_cast<const __half*>(xr_rot);
    const u32* tdw = reinterpret_cast<const u32*>(
                         ex.down.trellis + static_cast<std::size_t>(e) * ex.down_trellis_stride) +
                     toff;
    const int g = lane >> 2;
    const int a = lane & 3;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);

    for (int i = static_cast<int>(threadIdx.x); i < kVerifyRows * (128 / 8); i += kThreads) {
        const int r = i >> 4;
        const int c = (i & 15) * 8;
        *reinterpret_cast<uint4*>(&sA[r][c]) = uint4{};
    }
    const int sr = static_cast<int>(threadIdx.x) >> 4;
    const int sc = (static_cast<int>(threadIdx.x) & 15) * 8;
    __syncthreads();

    wmma::FragmentC acc{};
    const std::size_t d1 = static_cast<std::size_t>(tadv);
    uint2 vp{}, vp2{};
    u32 c0 = 0, c1 = 0, d0 = 0, d1w = 0;
    if constexpr (!Direct) {
        vp = verify_tile_pair<Bits, Half>(tdw, lane);
        vp2 = verify_tile_pair<Bits, Half>(tdw + d1, lane);
    } else {
        c0 = tdw[i0]; c1 = tdw[i1];
        d0 = tdw[d1 + i0]; d1w = tdw[d1 + i1];
    }

#pragma unroll 1
    for (int kb = 0; kb < kb_total; ++kb) {
        if (sr < cnt) {
            const std::size_t at = static_cast<std::size_t>(sSlot[sr]) * k + kb * 128 + sc;
            *reinterpret_cast<uint4*>(&sA[sr][sc]) = *reinterpret_cast<const uint4*>(xd + at);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 8; kk += 2) {
            __half2 f[4];
            const int kt0 = kb * 8 + kk;
            if constexpr (!Direct) verify_pair_words(vp.x, vp.y, i0, i1, c0, c1);
            lane_frags<Bits, Half>(c0, c1, sh, f);
            {
                const std::size_t noff =
                    static_cast<std::size_t>(std::min(kt0 + 2, kt_total - 1)) * tadv;
                if constexpr (!Direct) vp = verify_tile_pair<Bits, Half>(tdw + noff, lane);
                else { c0 = tdw[noff + i0]; c1 = tdw[noff + i1]; }
            }
            verify_mma1(f, &sB[warp][0][0], &sA[0][kk * 16], acc, g, a);
            if constexpr (!Direct) verify_pair_words(vp2.x, vp2.y, i0, i1, d0, d1w);
            lane_frags<Bits, Half>(d0, d1w, sh, f);
            {
                const std::size_t noff =
                    static_cast<std::size_t>(std::min(kt0 + 3, kt_total - 1)) * tadv;
                if constexpr (!Direct) vp2 = verify_tile_pair<Bits, Half>(tdw + noff, lane);
                else { d0 = tdw[noff + i0]; d1w = tdw[noff + i1]; }
            }
            verify_mma1(f, &sB[warp][0][0], &sA[0][(kk + 1) * 16], acc, g, a);
        }
        __syncthreads();
    }

    // sY aliases the k stage, mask list included: take the two slot ids this warp owns first.
    const std::int32_t slot0 = sSlot[warp * 2];
    const std::int32_t slot1 = sSlot[warp * 2 + 1];
    __syncthreads();
    store_c_rows(&sY[0][warp * 16], 128, acc, lane, cnt);
    __syncthreads();

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (r >= cnt) continue;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        float* dst = yrot + static_cast<std::size_t>(rr == 0 ? slot0 : slot1) * ex.down.n + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
    }
}

// ------------------------------------------------------------------------------- prefill (WMMA)
// One block: 16*Groups slots of one expert x 128 output columns. Gate/up run as two passes (the
// gate epilogue writes fp32 gscratch, the up pass folds SwiGLU into act), which keeps the KStage
// at one projection's staging; Groups = 1 is the cold tile, Groups = 4 the 64-slot hot tile.
// The weight tile decode is the half_frags_pair scatter of the cold mcg kernel.
template <int Bits, int Groups, bool Half, bool GatePass>
__global__ __launch_bounds__(kThreads, 2) void up_prefill_v2_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    std::int32_t nslots, float* __restrict__ gscratch, std::uint16_t* __restrict__ act,
    std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    struct KStage {
        __half sA[16 * Groups][136];
        __half sB[kWarps][16][24];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int tid         = static_cast<int>(threadIdx.x);

    const Exl3Weight& w            = GatePass ? ex.gate : ex.up;
    const std::size_t trellis_stride =
        GatePass ? ex.gate_trellis_stride : ex.up_trellis_stride;
    const std::size_t svh_stride = GatePass ? ex.gate_svh_stride : ex.up_svh_stride;
    const int k                  = w.k;
    const int nb                 = w.n >> 4;
    const int kblocks            = k / 128;
    const int kt_total           = k / 16;
    const bool strip             = layout == kExl3TrellisLayoutStrip;
    const int tadv               = (strip ? kExl3TrellisStripTiles : nb) * kTileWords_v<Bits, Half>;
    const int toff = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp
                            : (col0 >> 4) + warp) *
                     kTileWords_v<Bits, Half>;

    const u32* tw = reinterpret_cast<const u32*>(w.trellis +
                                                 static_cast<std::size_t>(e) * trellis_stride) +
                    toff;
    const __half* xw = reinterpret_cast<const __half*>(xr) +
                       (GatePass ? 0 : static_cast<std::size_t>(nslots + 1) * k);
    const int g_lane = lane >> 2;
    const int a_lane = lane & 3;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);

    wmma::FragmentC acc[Groups];
#pragma unroll
    for (int gr = 0; gr < Groups; ++gr) acc[gr] = {};

    constexpr int kRows = 16 * Groups;
    for (int kb = 0; kb < kblocks; ++kb) {
        for (int i = tid; i < kRows * 16; i += kThreads) {
            const int r  = i >> 4;
            const int c8 = (i & 15) * 8;
            uint4 v{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                v = *reinterpret_cast<const uint4*>(xw + static_cast<std::size_t>(slot) * k +
                                                     kb * 128 + c8);
            }
            *reinterpret_cast<uint4*>(&sA[r][c8]) = v;
        }
        __syncthreads();

        const u32* tw0 = tw + static_cast<std::size_t>(kb * 8) * tadv;
        u32 cur0 = tw0[i0], cur1 = tw0[i1];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            u32 nxt0 = 0, nxt1 = 0;
            if (kk + 1 < 8) {
                const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                nxt0                   = tw0[noff + i0];
                nxt1                   = tw0[noff + i1];
            }
            __half2 f[4];
            lane_frags<Bits, Half>(cur0, cur1, sh, f);
            __half* dstB = &sB[warp][0][0];
            *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = f[0];
            *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = f[1];
            *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = f[2];
            *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = f[3];
            __syncwarp();
            wmma::FragmentAB<_Float16> fa, fb;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
#pragma unroll
            for (int gr = 0; gr < Groups; ++gr) {
                wmma::load_ldmatrix(
                    fb, reinterpret_cast<const _Float16*>(&sA[gr * kPreTile][kk * 16]), 136);
                wmma::mma_f32(acc[gr], fa, fb);
            }
            __syncwarp();
            cur0 = nxt0;
            cur1 = nxt1;
        }
        __syncthreads();
    }

    const __half* sv = w.svh + static_cast<std::size_t>(e) * svh_stride + col0;
#pragma unroll
    for (int gr = 0; gr < Groups; ++gr) {
        wmma::store_c(&sY[0][warp * 16], 128, acc[gr], lane);
        __syncthreads();
        const int rows = std::min(kPreTile, cnt - gr * kPreTile);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 2 + rr;
            if (r >= rows) continue;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
            exl3::had128_wave_scaled(v, lane);
            const std::int32_t slot = slot_list[sb + gr * kPreTile + r];
            float* gp               = gscratch + static_cast<std::size_t>(slot) * kInt + col0;
            std::uint16_t* row      = act + static_cast<std::size_t>(slot) * ex.gate.n + col0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c   = lane * 4 + i;
                const float u = v[i] * __half2float(sv[c]);
                if constexpr (GatePass) {
                    gp[c] = u;
                } else {
                    row[c] = bf16_bits_of(silu(gp[c]) * u);
                }
            }
        }
        __syncthreads();
    }
}

// One block: 16*Groups slots of one expert x 128 output columns of the down projection. The
// input is the once-rotated activation (xr[slot][k] from rot_down_kernel).
template <int Bits, int Groups, bool Half>
__global__ __launch_bounds__(kThreads, 2) void down_prefill_v2_kernel(
    const std::uint16_t* __restrict__ xr_rot, const Exl3Experts ex, const int4* __restrict__ tiles,
    const std::int32_t* __restrict__ tiles_n, const std::int32_t* __restrict__ slot_list,
    float* __restrict__ yrot, std::int32_t layout) {
    if (static_cast<int>(blockIdx.y) >= *tiles_n) return;
    struct KStage {
        __half sA[16 * Groups][136];
        __half sB[kWarps][16][24];
    };
    __shared__ __align__(16) union {
        KStage k;
        float sY[16][128];
    } sm;
    auto& sA = sm.k.sA;
    auto& sB = sm.k.sB;
    auto& sY = sm.sY;

    const int4 tile       = tiles[blockIdx.y];
    const std::int32_t e  = tile.x;
    const std::int32_t sb = tile.y;
    const int cnt         = tile.z;
    const int col0        = static_cast<int>(blockIdx.x) * 128;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int tid         = static_cast<int>(threadIdx.x);
    const int k           = ex.down.k;
    const int nb          = ex.down.n >> 4;
    const int kblocks     = k / 128;
    const int kt_total    = k / 16;
    const bool strip      = layout == kExl3TrellisLayoutStrip;
    const int tadv        = (strip ? kExl3TrellisStripTiles : nb) * kTileWords_v<Bits, Half>;
    const int toff = (strip ? (col0 >> 7) * kt_total * kExl3TrellisStripTiles + warp
                            : (col0 >> 4) + warp) *
                     kTileWords_v<Bits, Half>;

    const u32* tw = reinterpret_cast<const u32*>(ex.down.trellis +
                                                 static_cast<std::size_t>(e) * ex.down_trellis_stride) +
                    toff;
    const __half* xd_h = reinterpret_cast<const __half*>(xr_rot);
    const int g_lane   = lane >> 2;
    const int a_lane   = lane & 3;
    std::int32_t i0, i1, sh;
    lane_geom<Bits, Half>(lane, i0, i1, sh);

    wmma::FragmentC acc[Groups];
#pragma unroll
    for (int gr = 0; gr < Groups; ++gr) acc[gr] = {};

    constexpr int kRows = 16 * Groups;
    for (int kb = 0; kb < kblocks; ++kb) {
        for (int i = tid; i < kRows * 16; i += kThreads) {
            const int r  = i >> 4;
            const int c8 = (i & 15) * 8;
            uint4 v{};
            if (r < cnt) {
                const std::int32_t slot = slot_list[sb + r];
                v = *reinterpret_cast<const uint4*>(xd_h + static_cast<std::size_t>(slot) * k +
                                                     kb * 128 + c8);
            }
            *reinterpret_cast<uint4*>(&sA[r][c8]) = v;
        }
        __syncthreads();

        const u32* tw0 = tw + static_cast<std::size_t>(kb * 8) * tadv;
        u32 cur0 = tw0[i0], cur1 = tw0[i1];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            u32 nxt0 = 0, nxt1 = 0;
            if (kk + 1 < 8) {
                const std::size_t noff = static_cast<std::size_t>(kk + 1) * tadv;
                nxt0                   = tw0[noff + i0];
                nxt1                   = tw0[noff + i1];
            }
            __half2 f[4];
            lane_frags<Bits, Half>(cur0, cur1, sh, f);
            __half* dstB = &sB[warp][0][0];
            *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane)           = f[0];
            *reinterpret_cast<__half2*>(dstB + g_lane * 24 + 2 * a_lane + 8)       = f[1];
            *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane)     = f[2];
            *reinterpret_cast<__half2*>(dstB + (g_lane + 8) * 24 + 2 * a_lane + 8) = f[3];
            __syncwarp();
            wmma::FragmentAB<_Float16> fa, fb;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dstB), 24);
#pragma unroll
            for (int gr = 0; gr < Groups; ++gr) {
                wmma::load_ldmatrix(
                    fb, reinterpret_cast<const _Float16*>(&sA[gr * kPreTile][kk * 16]), 136);
                wmma::mma_f32(acc[gr], fa, fb);
            }
            __syncwarp();
            cur0 = nxt0;
            cur1 = nxt1;
        }
        __syncthreads();
    }

    const __half* sv = ex.down.svh + static_cast<std::size_t>(e) * ex.down_svh_stride + col0;
#pragma unroll
    for (int gr = 0; gr < Groups; ++gr) {
        wmma::store_c(&sY[0][warp * 16], 128, acc[gr], lane);
        __syncthreads();
        const int rows = std::min(kPreTile, cnt - gr * kPreTile);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 2 + rr;
            if (r >= rows) continue;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
            exl3::had128_wave_scaled(v, lane);
            float* dst = yrot + static_cast<std::size_t>(slot_list[sb + gr * kPreTile + r]) *
                                        ex.down.n +
                                 col0;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------- host
template <int Bits, bool Half>
void up_t1_launch(bool strip, const Bf16* x, const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                  hipStream_t stream) {
    const dim3 g(kUpTiles, static_cast<unsigned>(kTopK), kUpSlices);
    if (strip) {
        up_t1_kernel<Bits, kUpKt, Half, true><<<g, kThreads, 0, stream>>>(
            x, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.act, ws.up_part, ws.fuse_ctr, ws.xr_dn,
            kUpSlices);
    } else {
        up_t1_kernel<Bits, kUpKt, Half, false><<<g, kThreads, 0, stream>>>(
            x, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.act, ws.up_part, ws.fuse_ctr, ws.xr_dn,
            kUpSlices);
    }
}

template <int Bits, bool Half>
void down_t1_launch(bool strip, const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                    hipStream_t stream) {
    const dim3 g(kDnTiles, static_cast<unsigned>(kTopK), kDnSlices);
    if (strip) {
        down_t1_kernel<Bits, kDnKt, Half, true><<<g, kThreads, 0, stream>>>(
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot, ws.down_part,
            ws.fuse_ctr + kFuseUpCtr, kDnSlices);
    } else {
        down_t1_kernel<Bits, kDnKt, Half, false><<<g, kThreads, 0, stream>>>(
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot, ws.down_part,
            ws.fuse_ctr + kFuseUpCtr, kDnSlices);
    }
}

inline bool v2f_direct_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_V2F_DIRECT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// QWR_D18_MOE=1: split the routed T=4 up-verify CTA into 16 warps (gate warps 0..7, up warps
// 8..15) over the same 128-column block. Same per-column k/MMA accumulation order and epilogue;
// the split doubles resident warps (occupancy headroom) and halves each warp's serial work.
inline bool d18_moe_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_D18_MOE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

template <int Bits, bool Half>
void up_verify_launch(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                      std::int32_t layout, hipStream_t stream, std::uint16_t* xr_dn = nullptr) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots));
    if constexpr (Bits == 2 && Half) {
        if (d18_moe_enabled()) {
            up_verify_wmma_kernel<Bits, Half, false, false, true>
                <<<g, kThreads * 2, 0, stream>>>(
                    ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout,
                    nullptr, Exl3Weight{}, Exl3Weight{}, nullptr, nullptr, nullptr, xr_dn);
            return;
        }
    }
    if (v2f_direct_enabled()) {
        up_verify_wmma_kernel<Bits, Half, false, true><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout, nullptr,
            Exl3Weight{}, Exl3Weight{}, nullptr, nullptr, nullptr, xr_dn);
    } else {
        up_verify_wmma_kernel<Bits, Half, false, false><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout, nullptr,
            Exl3Weight{}, Exl3Weight{}, nullptr, nullptr, nullptr, xr_dn);
    }
}

template <int Bits, bool Half>
void up_verify_launch_shared(const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                             std::int32_t nslots, std::int32_t layout, const Bf16* x,
                             const Exl3SharedVerifyArgs& sv, hipStream_t stream,
                             std::uint16_t* xr_dn = nullptr) {
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots + 16));
    if constexpr (Bits == 2 && Half) {
        if (d18_moe_enabled()) {
            up_verify_wmma_kernel<Bits, Half, true, false, true>
                <<<g, kThreads * 2, 0, stream>>>(
                    ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout, x,
                    sv.gate, sv.up, sv.ws.part_gu, sv.ws.ctr, sv.act, xr_dn);
            return;
        }
    }
    if (v2f_direct_enabled()) {
        up_verify_wmma_kernel<Bits, Half, true, true><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout, x, sv.gate,
            sv.up, sv.ws.part_gu, sv.ws.ctr, sv.act, xr_dn);
    } else {
        up_verify_wmma_kernel<Bits, Half, true, false><<<g, kThreads, 0, stream>>>(
            ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, layout, x, sv.gate,
            sv.up, sv.ws.part_gu, sv.ws.ctr, sv.act, xr_dn);
    }
}

template <int Bits, bool Half>
void down_verify_launch(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                        std::int32_t layout, hipStream_t stream,
                        const std::uint16_t* xr_in = nullptr) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots));
    if (v2f_direct_enabled()) {
        down_verify_wmma_kernel<Bits, Half, false, true><<<g, kThreads, 0, stream>>>(
            xr_in != nullptr ? xr_in : ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
            layout, nslots, nullptr, Exl3Weight{}, nullptr);
    } else {
        down_verify_wmma_kernel<Bits, Half, false, false><<<g, kThreads, 0, stream>>>(
            xr_in != nullptr ? xr_in : ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
            layout, nslots, nullptr, Exl3Weight{}, nullptr);
    }
}

template <int Bits, bool Half>
void down_verify_launch_shared(const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
                               std::int32_t nslots, std::int32_t layout,
                               const Exl3SharedVerifyArgs& sv, hipStream_t stream,
                               const std::uint16_t* xr_in = nullptr) {
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots + 2));
    if (v2f_direct_enabled()) {
        down_verify_wmma_kernel<Bits, Half, true, true><<<g, kThreads, 0, stream>>>(
            xr_in != nullptr ? xr_in : ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
            layout, nslots, sv.act, sv.down, sv.ws.part_down);
    } else {
        down_verify_wmma_kernel<Bits, Half, true, false><<<g, kThreads, 0, stream>>>(
            xr_in != nullptr ? xr_in : ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.yrot,
            layout, nslots, sv.act, sv.down, sv.ws.part_down);
    }
}

template <int Bits, bool Half>
void prefill_up_launch(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t nslots,
                       std::int32_t T, std::int32_t layout, hipStream_t stream) {
    const dim3 ugrid(kUpTiles, static_cast<unsigned>(prefill_max_tiles(T)));
    const dim3 uhot_grid(kUpTiles, static_cast<unsigned>(prefill_max_hot_tiles(T)));
    up_prefill_v2_kernel<Bits, 1, Half, true><<<ugrid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, nslots, ws.gscratch, ws.act, layout);
    up_prefill_v2_kernel<Bits, 1, Half, false><<<ugrid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, nslots, ws.gscratch, ws.act, layout);
    up_prefill_v2_kernel<Bits, kHotGroups, Half, true><<<uhot_grid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch, ws.act,
        layout);
    up_prefill_v2_kernel<Bits, kHotGroups, Half, false><<<uhot_grid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch, ws.act,
        layout);
}

template <int Bits, bool Half>
void prefill_down_launch(const Exl3Experts& ex, const Exl3MoeWorkspace& ws, std::int32_t T,
                         std::int32_t layout, hipStream_t stream) {
    const dim3 dgrid(kDnTiles, static_cast<unsigned>(prefill_max_tiles(T)));
    const dim3 dhot_grid(kDnTiles, static_cast<unsigned>(prefill_max_hot_tiles(T)));
    down_prefill_v2_kernel<Bits, 1, Half><<<dgrid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, ws.yrot, layout);
    down_prefill_v2_kernel<Bits, kHotGroups, Half><<<dhot_grid, kThreads, 0, stream>>>(
        ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, ws.yrot, layout);
}

// T = 1 kernels run once per token for M > 1 decode steps: the workspace view is shifted by one
// token's slots (part planes are slot-strided, so a flat shift lands each token's partials in
// its own slot rows), and the uniq work list / arrival counters are reused sequentially.
Exl3MoeWorkspace ws_token(const Exl3MoeWorkspace& ws, std::int32_t t) {
    Exl3MoeWorkspace w = ws;
    w.idx      += t * kTopK;
    w.wts      += t * kTopK;
    w.act      += static_cast<std::size_t>(t) * kTopK * kInt;
    w.xr_dn    += static_cast<std::size_t>(t) * kTopK * kInt;
    w.up_part  += static_cast<std::size_t>(t) * kTopK * kInt;
    w.down_part += static_cast<std::size_t>(t) * kTopK * kHid;
    w.yrot     += static_cast<std::size_t>(t) * kTopK * kHid;
    return w;
}

void up_impl(const Bf16* x, std::int32_t M, const Exl3Experts& ex, const Exl3MoeWorkspace& ws,
             hipStream_t stream, const Exl3SharedVerifyArgs* shv = nullptr) {
    const bool strip = exl3_trellis_layout() == kExl3TrellisLayoutStrip;
    const std::int32_t layout = static_cast<std::int32_t>(exl3_trellis_layout());
    if (M >= 2 && verify_enabled()) {
        static const bool vprof = std::getenv("QWR_MOE_V2F_PROFILE") != nullptr;
        static hipEvent_t ev[5] = {};
        if (vprof && ev[0] == nullptr) {
            for (auto& e : ev) (void)hipEventCreate(&e);
            hipFuncAttributes a{};
            int occ = 0;
            if (hipFuncGetAttributes(&a, (const void*)up_verify_wmma_kernel<2, true, true>) ==
                hipSuccess)
                std::printf("[v2f.up.attr] regs=%d smem=%zu maxthr=%d\n", a.numRegs,
                            a.sharedSizeBytes, a.maxThreadsPerBlock);
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                    &occ, (const void*)up_verify_wmma_kernel<2, true, true>, kThreads, 0) ==
                hipSuccess)
                std::printf("[v2f.up.occ] blocks/CU=%d\n", occ);
        }
        if (vprof) (void)hipEventRecord(ev[0], stream);
        const std::int32_t nslots = M * kTopK;
        const dim3 rot_grid(static_cast<unsigned>(kHid / 128),
                            static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
        const bool rot_dedup = sup12_rot_dedup_enabled();
        if (rot_dedup) {
            // dedup is folded into rot_up: record the stage boundary before the fused launch so
            // the rot timing covers it and dedup reports 0.
            if (vprof) (void)hipEventRecord(ev[1], stream);
            rot_up_dedup_kernel<<<rot_grid, kThreads, 0, stream>>>(
                x, ex, ws.idx, ws.xr, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
        } else {
            dedup_kernel<<<1, 32, 0, stream>>>(ws.idx, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
            if (vprof) (void)hipEventRecord(ev[1], stream);
            rot_up_kernel<<<rot_grid, kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
        }
        if (vprof) (void)hipEventRecord(ev[2], stream);
        const bool fold_dn = v2f_rot_dn_enabled() && ex.gate.half_k && M == 4 &&
                             ws.xr_dn != nullptr;
        g_v2f_rot_dn_ran = fold_dn;
        if (ex.gate.half_k) {
            if (shv != nullptr && M == 4) {
                up_verify_launch_shared<2, true>(ex, ws, nslots, layout, x, *shv, stream,
                                                 fold_dn ? ws.xr_dn : nullptr);
            } else {
                up_verify_launch<2, true>(ex, ws, nslots, layout, stream,
                                          fold_dn ? ws.xr_dn : nullptr);
            }
        } else {
            switch (ex.gate.k_bits) {
            case 1: up_verify_launch<1, false>(ex, ws, nslots, layout, stream); break;
            case 2: up_verify_launch<2, false>(ex, ws, nslots, layout, stream); break;
            case 3: up_verify_launch<3, false>(ex, ws, nslots, layout, stream); break;
            default: up_verify_launch<4, false>(ex, ws, nslots, layout, stream); break;
            }
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("v2f moe up: verify launch failed");
        }
        if (vprof) {
            (void)hipEventRecord(ev[3], stream);
            (void)hipStreamSynchronize(stream);
            float t[3];
            if (rot_dedup)
                t[0] = 0.0f;
            else
                (void)hipEventElapsedTime(&t[0], ev[0], ev[1]);
            for (int i = 1; i < 3; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
            int uniq = 0;
            (void)hipMemcpy(&uniq, ws.uniq_n, 4, hipMemcpyDeviceToHost);
            int hist[5] = {0, 0, 0, 0, 0};
            if (uniq > 0 && uniq <= 128) {
                std::uint64_t masks[256];
                (void)hipMemcpy(masks, ws.uniq_mask, static_cast<std::size_t>(uniq) * 16,
                                hipMemcpyDeviceToHost);
                for (int u = 0; u < uniq; ++u) {
                    int c = __builtin_popcountll(masks[2 * u]) +
                            __builtin_popcountll(masks[2 * u + 1]);
                    hist[c < 4 ? c : 4]++;
                }
            }
            std::printf("[v2f.up] M=%d uniq=%d h1=%d h2=%d h3=%d h4+=%d dedup=%.4f rot=%.4f verify=%.4f ms\n",
                        M, uniq, hist[1], hist[2], hist[3], hist[4], t[0], t[1], t[2]);
        }
        return;
    }
    for (std::int32_t t = 0; t < M; ++t) {
        const Exl3MoeWorkspace w = ws_token(ws, t);
        dedup_kernel<<<1, 32, 0, stream>>>(w.idx, kTopK, w.uniq, w.uniq_mask, w.uniq_n);
        const Bf16* xt = x + static_cast<std::size_t>(t) * kHid;
        if (ex.gate.half_k) {
            up_t1_launch<2, true>(strip, xt, ex, w, stream);
        } else {
            switch (ex.gate.k_bits) {
            case 1: up_t1_launch<1, false>(strip, xt, ex, w, stream); break;
            case 2: up_t1_launch<2, false>(strip, xt, ex, w, stream); break;
            case 3: up_t1_launch<3, false>(strip, xt, ex, w, stream); break;
            default: up_t1_launch<4, false>(strip, xt, ex, w, stream); break;
            }
        }
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("v2f moe up: launch failed");
}

void down_impl(std::int32_t M, const Exl3Experts& ex, float* y_shared, const float* inj, float* X,
               const Exl3MoeWorkspace& ws, hipStream_t stream, const float* dn_part,
               std::int32_t dn_slices, const __half* dn_svh,
               const Exl3SharedVerifyArgs* shv = nullptr) {
    const bool strip = exl3_trellis_layout() == kExl3TrellisLayoutStrip;
    const std::int32_t layout = static_cast<std::int32_t>(exl3_trellis_layout());
    if (M >= 2 && verify_enabled()) {
        static const bool vprof = std::getenv("QWR_MOE_V2F_PROFILE") != nullptr;
        static hipEvent_t ev[5] = {};
        if (vprof && ev[0] == nullptr) {
            for (auto& e : ev) (void)hipEventCreate(&e);
            hipFuncAttributes a{};
            int occ = 0;
            if (hipFuncGetAttributes(&a, (const void*)down_verify_wmma_kernel<2, true, true>) ==
                hipSuccess)
                std::printf("[v2f.dn.attr] regs=%d smem=%zu maxthr=%d\n", a.numRegs,
                            a.sharedSizeBytes, a.maxThreadsPerBlock);
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                    &occ, (const void*)down_verify_wmma_kernel<2, true, true>, kThreads, 0) ==
                hipSuccess)
                std::printf("[v2f.dn.occ] blocks/CU=%d\n", occ);
        }
        const std::int32_t nslots = M * kTopK;
        const bool use_dn_fold = g_v2f_rot_dn_ran && M == 4 && ws.xr_dn != nullptr;
        g_v2f_rot_dn_ran = false;
        if (vprof && !use_dn_fold) (void)hipEventRecord(ev[0], stream);
        if (!use_dn_fold) {
            const dim3 rd_grid(static_cast<unsigned>(kInt / 128),
                               static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
            rot_down_kernel<<<rd_grid, kThreads, 0, stream>>>(ws.act, ex, ws.idx, ws.xr, nslots);
        }
        if (vprof) (void)hipEventRecord(ev[1], stream);
        const std::uint16_t* dn_xr = use_dn_fold ? ws.xr_dn : nullptr;
        if (ex.gate.half_k) {
            if (shv != nullptr && M == 4) {
                down_verify_launch_shared<2, true>(ex, ws, nslots, layout, *shv, stream, dn_xr);
            } else {
                down_verify_launch<2, true>(ex, ws, nslots, layout, stream, dn_xr);
            }
        } else {
            switch (ex.down.k_bits) {
            case 1: down_verify_launch<1, false>(ex, ws, nslots, layout, stream); break;
            case 2: down_verify_launch<2, false>(ex, ws, nslots, layout, stream); break;
            case 3: down_verify_launch<3, false>(ex, ws, nslots, layout, stream); break;
            default: down_verify_launch<4, false>(ex, ws, nslots, layout, stream); break;
            }
        }
        if (vprof) (void)hipEventRecord(ev[2], stream);
        const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
        if (dn_part != nullptr) {
            if (sup12_combine_64_enabled()) {
                combine_shared_64_kernel<<<dim3(kHid / 128, static_cast<unsigned>(M)), 32, 0,
                                           stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices,
                    dn_svh != nullptr ? dn_svh : ex.down.svh, ws.sh_gate, inj, X, kHid, M);
            } else {
                combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices,
                    dn_svh != nullptr ? dn_svh : ex.down.svh, y_shared, ws.sh_gate, inj, X, kHid,
                    M);
            }
        } else {
            combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate,
                                                           inj, X, kHid, M);
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("v2f moe down: verify launch failed");
        }
        if (vprof) {
            (void)hipEventRecord(ev[3], stream);
            (void)hipStreamSynchronize(stream);
            float t[3];
            if (use_dn_fold)
                t[0] = 0.0f;
            else
                (void)hipEventElapsedTime(&t[0], ev[0], ev[1]);
            for (int i = 1; i < 3; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
            std::printf("[v2f.dn] M=%d rot=%.4f verify=%.4f combine=%.4f ms\n", M, t[0], t[1], t[2]);
        }
        return;
    }
    const dim3 cgrid(kHid / 128, 1);
    for (std::int32_t t = 0; t < M; ++t) {
        const Exl3MoeWorkspace w = ws_token(ws, t);
        // The per-token fallback needs this token's work list; the up loop left the last token's.
        if (M > 1) dedup_kernel<<<1, 32, 0, stream>>>(w.idx, kTopK, w.uniq, w.uniq_mask, w.uniq_n);
        if (ex.gate.half_k) {
            down_t1_launch<2, true>(strip, ex, w, stream);
        } else {
            switch (ex.down.k_bits) {
            case 1: down_t1_launch<1, false>(strip, ex, w, stream); break;
            case 2: down_t1_launch<2, false>(strip, ex, w, stream); break;
            case 3: down_t1_launch<3, false>(strip, ex, w, stream); break;
            default: down_t1_launch<4, false>(strip, ex, w, stream); break;
            }
        }
        float* ysh = y_shared != nullptr ? y_shared + static_cast<std::size_t>(t) * kHid : nullptr;
        if (dn_part != nullptr) {
            combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
                w.yrot, w.wts, dn_part + static_cast<std::size_t>(t) * kHid, dn_slices,
                dn_svh != nullptr ? dn_svh : ex.down.svh, ysh, ws.sh_gate + t,
                inj + static_cast<std::size_t>(t) * kStreams, X + static_cast<std::size_t>(t) * kHid,
                kHid, 1);
        } else {
            combine_kernel<<<cgrid, kThreads, 0, stream>>>(
                w.yrot, w.wts, ysh, ws.sh_gate + t, inj + static_cast<std::size_t>(t) * kStreams,
                X + static_cast<std::size_t>(t) * kHid, kHid, 1);
        }
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("v2f moe down: launch failed");
}

void prefill_impl(const Bf16* x, std::int32_t T, const Exl3Experts& ex, const float* y_shared,
                  const float* inj, float* X, const Exl3MoeWorkspace& ws, hipStream_t stream) {
    static const bool prof = std::getenv("QWR_MOE_PROFILE") != nullptr;
    static hipEvent_t ev[6] = {};
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], stream); };
    mark(0);
    const std::int32_t nslots    = T * kTopK;
    const std::int32_t layout    = static_cast<std::int32_t>(exl3_trellis_layout());

    if (hipMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kMoeExperts, stream) != hipSuccess ||
        hipMemsetAsync(ws.fill, 0, sizeof(std::int32_t) * kMoeExperts, stream) != hipSuccess) {
        throw std::runtime_error("v2f moe prefill: could not clear the work list");
    }
    count_kernel<<<(nslots + 255) / 256, 256, 0, stream>>>(ws.idx, nslots, ws.counts);
    build_tiles_kernel<<<1, 256, 0, stream>>>(ws.idx, nslots, ws.counts, ws.fill, ws.tiles,
                                              ws.tiles_n, ws.hot_tiles, ws.hot_tiles_n, ws.hot_min,
                                              ws.slot_list);
    mark(1);

    const dim3 rot_grid(static_cast<unsigned>(kHid / 128),
                        static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    rot_up_kernel<<<rot_grid, kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
    mark(2);

    static const bool pre_up_off = [] {
        const char* v = std::getenv("QWR_MOE_V2F_PRE_UP");
        return v != nullptr && std::atoi(v) == 0;
    }();
    static const bool pre_dn_off = [] {
        const char* v = std::getenv("QWR_MOE_V2F_PRE_DOWN");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (pre_up_off) {
        v2m::up_impl(x, T, ex, ws, stream);
    } else if (ex.gate.half_k) {
        prefill_up_launch<2, true>(ex, ws, nslots, T, layout, stream);
    } else {
        switch (ex.gate.k_bits) {
        case 1: prefill_up_launch<1, false>(ex, ws, nslots, T, layout, stream); break;
        case 2: prefill_up_launch<2, false>(ex, ws, nslots, T, layout, stream); break;
        case 3: prefill_up_launch<3, false>(ex, ws, nslots, T, layout, stream); break;
        default: prefill_up_launch<4, false>(ex, ws, nslots, T, layout, stream); break;
        }
    }
    mark(3);

    const dim3 rd_grid(static_cast<unsigned>(kInt / 128),
                       static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    rot_down_kernel<<<rd_grid, kThreads, 0, stream>>>(ws.act, ex, ws.idx, ws.xr, nslots);

    if (pre_dn_off) {
        v2m::down_impl(T, ex, const_cast<float*>(y_shared), inj, X, ws, stream, nullptr, 0,
                       nullptr);
    } else {
    if (ex.down.half_k) {
        prefill_down_launch<2, true>(ex, ws, T, layout, stream);
    } else {
        switch (ex.down.k_bits) {
        case 1: prefill_down_launch<1, false>(ex, ws, T, layout, stream); break;
        case 2: prefill_down_launch<2, false>(ex, ws, T, layout, stream); break;
        case 3: prefill_down_launch<3, false>(ex, ws, T, layout, stream); break;
        default: prefill_down_launch<4, false>(ex, ws, T, layout, stream); break;
        }
    }
    }
    mark(4);
    // (stage-isolation envs QWR_MOE_V2F_PRE_UP / _PRE_DOWN handled above)

    if (!pre_dn_off) {
    const dim3 cgrid(kHid / 128, static_cast<unsigned>((T + kWarps - 1) / kWarps));
    combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, const_cast<float*>(y_shared),
                                                    ws.sh_gate, inj, X, kHid, T);
    }
    mark(5);
    if (prof) {
        (void)hipStreamSynchronize(stream);
        float t[5];
        for (int i = 0; i < 5; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[moe v2f] T=%d build=%.2f rotup=%.2f up=%.2f down=%.2f combine=%.2f ms\n", T,
                    t[0], t[1], t[2], t[3], t[4]);
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("v2f moe prefill: launch failed");
}

}  // namespace v2f

bool exl3_moe_shared_verify_ok(const Exl3Experts& experts, const Exl3Weight& gate,
                               const Exl3Weight& up, const Exl3Weight& down) {
    auto shp = [](const Exl3Weight& w, std::int32_t n, std::int32_t k) {
        return w.k == k && w.n == n && w.k_bits == 5 && w.mul1 && !w.half_k && w.trellis != nullptr &&
               w.suh != nullptr && w.svh != nullptr;
    };
    return v2f::decode_enabled() && v2f::verify_enabled() && v2f::shape_ok_half(experts) &&
           shp(gate, kInt, kHid) && shp(up, kInt, kHid) && shp(down, kHid, kInt);
}

// ----------------------------------------------------------------------------------------- decode
void exl3_moe_up_decode(const Bf16* x, std::int32_t M, const Exl3Experts& ex,
                        const Exl3MoeWorkspace& ws, hipStream_t stream,
                        const Exl3SharedVerifyArgs* shared_verify) {
    if (shared_verify != nullptr) {
        require(M == 4 && exl3_moe_shared_verify_ok(ex, shared_verify->gate, shared_verify->up,
                                                    shared_verify->down) &&
                    shared_verify->act != nullptr && shared_verify->ws.part_gu != nullptr &&
                    shared_verify->ws.part_down != nullptr && shared_verify->ws.ctr != nullptr,
                "moe_up_decode: shared verify fusion preconditions");
    }
    if (ex.gate.mul1 || ex.up.mul1 || ex.down.mul1 || ex.gate.half_k) {
        require(M >= 1 && M <= kMoeMaxTokens, "moe_up_decode: M must be 1..16");
        require(ws.max_tokens >= M, "moe_up_decode: workspace too small for M");
        require(x != nullptr && ws.idx != nullptr && ws.act != nullptr && ws.xr != nullptr &&
                    ws.yrot != nullptr,
                "moe_up_decode: null buffer");
        g_fuse_up_ran   = false;
        g_t1_bw_up_ran  = false;
        g_v2f_up_ran    = false;
        g_v2f_rot_dn_ran = false;
        if (v2f::decode_enabled() && M >= 1 && M <= 8 && v2f::shape_ok(ex) &&
            v2f::decode_buffers_ok(ws)) {
            v2f::up_impl(x, M, ex, ws, stream, shared_verify);
            g_v2f_up_ran = true;
            return;
        }
        v2m::up_impl(x, M, ex, ws, stream);
        return;
    }
    require(M >= 1 && M <= kMoeMaxTokens, "moe_up_decode: M must be 1..16");
    require(ws.max_tokens >= M, "moe_up_decode: workspace too small for M");
    check_experts(ex, "moe_up_decode");
    require(x != nullptr && ws.idx != nullptr && ws.act != nullptr && ws.xr != nullptr &&
                ws.uniq != nullptr && ws.uniq_mask != nullptr && ws.uniq_n != nullptr,
            "moe_up_decode: null buffer");
    const std::int32_t nslots = M * kTopK;
    g_fuse_up_ran            = false;
    // QWR_MOE_T1_SPLIT=0 pins the T == 1 step to the fused verify kernel (A/B control only).
    static const bool t1_split = [] {
        const char* v = std::getenv("QWR_MOE_T1_SPLIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // QWR_MOE_LEAN=0 pins the M = 2..8 verify step back to the generic trellis unpack. The
    // single-window form is bit-exact, so this is an A/B/ablation switch only.
    static const bool lean_env = [] {
        const char* v = std::getenv("QWR_MOE_LEAN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool lean = lean_env && M >= 2 && M <= kPartTokens;
    // QWR_TRELLIS_REPACK load layout: the expert trellis bytes are strip-v1, so every expert
    // reader takes the strip address form. The loader sets this only after auditing every
    // expert tensor; with the flag off it is Legacy and the code below is the 544e45d path.
    const std::int32_t layout = static_cast<std::int32_t>(exl3_trellis_layout());
    const bool repack         = layout == static_cast<std::int32_t>(kExl3TrellisLayoutStrip);

    // w6-moe-t1-bw: bandwidth-first T = 1 pass (QWR_MOE_T1_BW, default off). It folds rot_up into
    // the up projection: the CTA's H128(x*suh) chunk is rotated in-block into LDS, so the xr round
    // trip and the 16-CTA rot_up tail disappear. Mode 1 uses 16/8 up/down slices (512/1024 CTAs,
    // FP32 regroup), mode 2 the deployed 8/4 geometry (bit-identical). Any other shape keeps the
    // deployed path; dedup stays a separate one-warp launch because both passes consume its mask.
    const int bw_mode = (M == 1) ? t1_bw_mode() : 0;
    if (bw_mode != 0 && repack && ex.gate.k_bits <= 4 && ex.down.k_bits <= 4 &&
        ws.up_part != nullptr && ws.down_part != nullptr && ws.xr_dn != nullptr &&
        ws.fuse_ctr != nullptr) {
        dedup_kernel<<<1, 32, 0, stream>>>(ws.idx, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
        const int up_slices = bw_mode == 1 ? kT1BwUpSlicesFast : kT1BwUpSlicesExact;
        g_t1_bw_dn_slices   = bw_mode == 1 ? kT1BwDnSlicesFast : kT1BwDnSlicesExact;
#define QWR_EXL3_UPBW(B) launch_up_t1_bw<B>(x, ex, ws, nslots, up_slices, stream)
        switch (ex.gate.k_bits) {
        case 1: QWR_EXL3_UPBW(1); break;
        case 2: QWR_EXL3_UPBW(2); break;
        case 3: QWR_EXL3_UPBW(3); break;
        default: QWR_EXL3_UPBW(4); break;
        }
#undef QWR_EXL3_UPBW
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: t1 bw launch failed");
        }
        g_t1_bw_up_ran = true;
        return;
    }

    const dim3 rot_grid(static_cast<unsigned>(kHid / 128),
                        static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    if (sup12_rot_dedup_enabled()) {
        rot_up_dedup_kernel<<<rot_grid, kThreads, 0, stream>>>(
            x, ex, ws.idx, ws.xr, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
    } else {
        rot_up_kernel<<<rot_grid, kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
        dedup_kernel<<<1, 32, 0, stream>>>(ws.idx, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
    }

    // uniq_n <= nslots; dispatching by the step's slot count keeps the T=8 grid at 64 blocks
    // while covering all 128 slots (and all unique experts) at T=16.
    //
    // Split-K covers the whole verify width now: 4 x nslots x S partial blocks that each own one k
    // slice, then one slot-addressed reduce wave per (tile, slot) runs the H128 / SwiGLU epilogue.
    // At M == 1 that is the old 4 x 8 x 8 form; at M > 1 the extra parallelism is what keeps ~50
    // single-slot experts from serialising on the k loop. QWR_MOE_UP_SLICES tunes S, and
    // QWR_MOE_TK_SPLIT=0 (or S = 1) pins M > 1 back to the fused kernel.
    const std::int32_t up_kt = ex.gate.k / 16;  // 128
    const int up_s = choose_slices(up_kt, M == 1 ? kUpSlices : kTkUpSlices, up_env_slices());
    const bool split_k = up_s > 1 && (M == 1 ? t1_split : (tk_split_enabled() && M <= kPartTokens));

    // w4-moefuse-b: fused small-MoE pass (QWR_MOE_FUSE_T1). Same split-K grid and GEMV; the last
    // slice CTA of each (unique expert, 128-column tile) runs the reduce + SwiGLU + down-input
    // rotation, so no up_reduce / rot_down launch and no act read. QWR_W12_MB_MOE_DEDUP widens it
    // to M = 5..8 with the Tokens = 8 unroll. QWR_W12_CITADEL_MTP serves its own T = 2..4 body
    // inside this same fused kernel, so it also opens the pass when neither of those is set.
    const bool cm1_open = cm1_moe_sub6ms_enabled() && M >= 2 && M <= kFuseMaxTokens;
    // QWR_SUP_MOE_ONESHOT: LDS-staged wide-load oneshot up pass (see up_oneshot_decode_kernel).
    // Same grid, slice count and partial layout as the fused verify pass, so it publishes the same
    // last-arrival winners and hands the down/combine tail the same workspace (g_fuse_up_ran).
    const bool sup11_up_s1 = sup11_moe_up_s1_enabled() && M >= 2 && M <= 6 && repack &&
                             (up_kt % kSupUpS1ChunkKt) == 0 && fuse_t1_shape_ok(ex, M) &&
                             ws.xr_dn != nullptr;
    if (sup11_up_s1) {
        switch (ex.gate.k_bits) {
        case 1: launch_up_oneshot_s1_dispatch<1>(M, ex, ws, nslots, stream); break;
        case 2: launch_up_oneshot_s1_dispatch<2>(M, ex, ws, nslots, stream); break;
        case 3: launch_up_oneshot_s1_dispatch<3>(M, ex, ws, nslots, stream); break;
        default: launch_up_oneshot_s1_dispatch<4>(M, ex, ws, nslots, stream); break;
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: oneshot_s1 launch failed");
        }
        g_fuse_up_ran = true;
        return;
    }
    const bool sup_open = (sup_moe_oneshot_enabled() || sup2_moe_down_enabled()) && M >= 2 &&
                          M <= 8 && repack &&
                          (up_kt % (kSupChunkKt * up_s)) == 0 && fuse_t1_shape_ok(ex, M) &&
                          ws.up_part != nullptr && ws.xr_dn != nullptr && ws.fuse_ctr != nullptr;
    if (sup_open && split_k) {
        const std::int32_t kt_per_slice = up_kt / up_s;
        switch (ex.gate.k_bits) {
        case 1: launch_up_oneshot_dispatch<1>(M, up_s, kt_per_slice, ex, ws, nslots, stream); break;
        case 2: launch_up_oneshot_dispatch<2>(M, up_s, kt_per_slice, ex, ws, nslots, stream); break;
        case 3: launch_up_oneshot_dispatch<3>(M, up_s, kt_per_slice, ex, ws, nslots, stream); break;
        default: launch_up_oneshot_dispatch<4>(M, up_s, kt_per_slice, ex, ws, nslots, stream); break;
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: oneshot launch failed");
        }
        g_fuse_up_ran = true;
        return;
    }
    if ((fuse_t1_enabled() || mb_moe_dedup_enabled() || cm1_open) && fuse_t1_shape_ok(ex, M) &&
        split_k) {
        require(ws.up_part != nullptr && ws.xr_dn != nullptr && ws.fuse_ctr != nullptr,
                "moe_up_decode: fused path workspace missing");
        const std::int32_t kt_per_slice = up_kt / up_s;
#define QWR_EXL3_UPF(B)                                                                         \
    launch_up_fused_dispatch<B>(M, up_s, kt_per_slice, repack, ex, ws, nslots, stream)
        switch (ex.gate.k_bits) {
        case 1: QWR_EXL3_UPF(1); break;
        case 2: QWR_EXL3_UPF(2); break;
        case 3: QWR_EXL3_UPF(3); break;
        default: QWR_EXL3_UPF(4); break;
        }
#undef QWR_EXL3_UPF
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: fused launch failed");
        }
        g_fuse_up_ran = true;
        return;
    }

    // A3: verify-width WMMA (QWR_MOE_WMMA_VERIFY=1). One CTA per (unique expert, 128-column
    // tile), 16 padded MMA rows out of the expert's mask, fused H128/svh/SwiGLU: one launch
    // instead of the split-K partial pass plus up_reduce. M = 1 keeps the T = 1 split-K GEMV,
    // which is the right shape for a single row.
    if (wmma_verify_enabled() && M >= 2) {
#define QWR_EXL3_UPW(B) launch_up_verify_wmma<B>(ex, ws, nslots, layout, stream)
        switch (ex.gate.k_bits) {
        case 1: QWR_EXL3_UPW(1); break;
        case 2: QWR_EXL3_UPW(2); break;
        case 3: QWR_EXL3_UPW(3); break;
        case 4: QWR_EXL3_UPW(4); break;
        case 5: QWR_EXL3_UPW(5); break;
        case 6: QWR_EXL3_UPW(6); break;
        case 7: QWR_EXL3_UPW(7); break;
        default: QWR_EXL3_UPW(8); break;
        }
#undef QWR_EXL3_UPW
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: launch failed");
        }
        return;
    }

    if (split_k) {
        require(ws.up_part != nullptr, "moe_up_decode: null split-K workspace");
        const dim3 rgrid(kUpTiles, static_cast<unsigned>(nslots));
        const std::int32_t kt_per_slice = up_kt / up_s;
#define QWR_EXL3_UP1(B)                                                                         \
    launch_up_partial<B>(M, up_s, kt_per_slice, lean, repack, ws.xr, ex, ws, nslots, stream)
        switch (ex.gate.k_bits) {
        case 1: QWR_EXL3_UP1(1); break;
        case 2: QWR_EXL3_UP1(2); break;
        case 3: QWR_EXL3_UP1(3); break;
        case 4: QWR_EXL3_UP1(4); break;
        case 5: QWR_EXL3_UP1(5); break;
        case 6: QWR_EXL3_UP1(6); break;
        case 7: QWR_EXL3_UP1(7); break;
        default: QWR_EXL3_UP1(8); break;
        }
#undef QWR_EXL3_UP1
        up_reduce_kernel<<<rgrid, 32, 0, stream>>>(ws.up_part, ex, ws.idx, ws.act, up_s);
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_up_decode: launch failed");
        }
        return;
    }

#define QWR_EXL3_UP(B) launch_up_fused<B>(M, lean, repack, ws.xr, ex, ws, nslots, stream)
    switch (ex.gate.k_bits) {
    case 1: QWR_EXL3_UP(1); break;
    case 2: QWR_EXL3_UP(2); break;
    case 3: QWR_EXL3_UP(3); break;
    case 4: QWR_EXL3_UP(4); break;
    case 5: QWR_EXL3_UP(5); break;
    case 6: QWR_EXL3_UP(6); break;
    case 7: QWR_EXL3_UP(7); break;
    default: QWR_EXL3_UP(8); break;
    }
#undef QWR_EXL3_UP
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_moe_up_decode: launch failed");
}

void exl3_moe_down_combine_decode(std::int32_t M, const Exl3Experts& ex, float* y_shared,
                                  const float* inj, float* X, const Exl3MoeWorkspace& ws,
                                  hipStream_t stream, const float* dn_part,
                                  std::int32_t dn_slices, const __half* dn_svh,
                                  const Exl3SharedVerifyArgs* shared_verify) {
    if (shared_verify != nullptr) {
        require(M == 4 && g_v2f_up_ran &&
                    exl3_moe_shared_verify_ok(ex, shared_verify->gate, shared_verify->up,
                                              shared_verify->down) &&
                    shared_verify->act != nullptr && shared_verify->ws.part_down != nullptr &&
                    dn_part == shared_verify->ws.part_down && dn_slices == 2 &&
                    dn_svh == shared_verify->down.svh,
                "moe_down_combine_decode: shared verify fusion preconditions");
    }
    if (ex.gate.mul1 || ex.up.mul1 || ex.down.mul1 || ex.gate.half_k) {
        require(M >= 1 && M <= kMoeMaxTokens, "moe_down_combine_decode: M must be 1..16");
        require(ws.max_tokens >= M, "moe_down_combine_decode: workspace too small for M");
        require(ws.act != nullptr && ws.xr != nullptr && ws.yrot != nullptr && ws.idx != nullptr &&
                    ws.wts != nullptr && inj != nullptr && X != nullptr,
                "moe_down_combine_decode: null buffer");
        g_fuse_up_ran  = false;
        g_t1_bw_up_ran = false;
        if (g_v2f_up_ran) {
            g_v2f_up_ran = false;
            require(ws.act != nullptr && ws.yrot != nullptr && ws.wts != nullptr &&
                        ws.down_part != nullptr && ws.uniq != nullptr &&
                        ws.uniq_mask != nullptr && ws.uniq_n != nullptr && inj != nullptr &&
                        X != nullptr,
                    "moe_down_combine_decode: fast v2 down buffer");
            v2f::down_impl(M, ex, y_shared, inj, X, ws, stream, dn_part, dn_slices, dn_svh,
                           shared_verify);
            return;
        }
        require(shared_verify == nullptr,
                "moe_down_combine_decode: shared verify fusion requires v2f up handoff");
        v2m::down_impl(M, ex, y_shared, inj, X, ws, stream, dn_part, dn_slices, dn_svh);
        return;
    }
    require(M >= 1 && M <= kMoeMaxTokens, "moe_down_combine_decode: M must be 1..16");
    require(ws.max_tokens >= M, "moe_down_combine_decode: workspace too small for M");
    check_experts(ex, "moe_down_combine_decode");
    require(ws.act != nullptr && ws.xr != nullptr && ws.yrot != nullptr && ws.uniq != nullptr &&
                ws.uniq_mask != nullptr && ws.uniq_n != nullptr && ws.wts != nullptr &&
                inj != nullptr && X != nullptr,
            "moe_down_combine_decode: null buffer");
    require(dn_part == nullptr || (dn_slices >= 1 && dn_slices <= kDnSlicesMax),
            "moe_down_combine_decode: down partial slice count out of range");
    const std::int32_t nslots = M * kTopK;
    static const bool t1_split = [] {
        const char* v = std::getenv("QWR_MOE_T1_SPLIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool lean_env = [] {
        const char* v = std::getenv("QWR_MOE_LEAN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool lean = lean_env && M >= 2 && M <= kPartTokens;
    const std::int32_t layout = static_cast<std::int32_t>(exl3_trellis_layout());
    const bool repack         = layout == static_cast<std::int32_t>(kExl3TrellisLayoutStrip);

    // w6-moe-t1-bw: the up call already ran the in-block input rotation and wrote xr_dn, so this
    // path skips rot_down + the down fused pass and folds the slice reduce into the down winner.
    if (g_t1_bw_up_ran) {
        g_t1_bw_up_ran = false;
        require(ws.down_part != nullptr && ws.xr_dn != nullptr && ws.fuse_ctr != nullptr,
                "moe_down_combine_decode: t1 bw path workspace missing");
        const int dn_slices = g_t1_bw_dn_slices;
#define QWR_EXL3_DNBW(B) launch_down_t1_bw<B>(ex, ws, nslots, dn_slices, stream)
        switch (ex.down.k_bits) {
        case 1: QWR_EXL3_DNBW(1); break;
        case 2: QWR_EXL3_DNBW(2); break;
        case 3: QWR_EXL3_DNBW(3); break;
        default: QWR_EXL3_DNBW(4); break;
        }
#undef QWR_EXL3_DNBW
        const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
        if (dn_part != nullptr) {
            if (sup12_combine_64_enabled()) {
                combine_shared_64_kernel<<<dim3(kHid / 128, static_cast<unsigned>(M)), 32, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    ws.sh_gate, inj, X, kHid, M);
            } else {
                combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    y_shared, ws.sh_gate, inj, X, kHid, M);
            }
        } else {
            combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate,
                                                           inj, X, kHid, M);
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_down_combine_decode: t1 bw launch failed");
        }
        return;
    }

    // Same split-K as the gate/up pass, extended to every verify width: 16 x nslots x S partial
    // blocks, then down_reduce_kernel adds the slices in order per slot. QWR_MOE_DN_SLICES tunes S
    // and QWR_MOE_TK_SPLIT=0 / S = 1 pins M > 1 back to the fused kernel.
    const std::int32_t dn_kt = ex.down.k / 16;  // 32
    const int dn_s = choose_slices(dn_kt, M == 1 ? kDnSlices : kTkDnSlices, dn_env_slices());
    const bool split_k = dn_s > 1 && (M == 1 ? t1_split : (tk_split_enabled() && M <= kPartTokens));

    // w4-moefuse-b: fused small-MoE pass (QWR_MOE_FUSE_T1). The up call already wrote the
    // down-input rotation into ws.xr_dn (last-arrival epilogue), so this branch skips rot_down and
    // folds the reduce into the down split-K kernel; combine is unchanged. `g_fuse_up_ran` is the
    // handoff from exl3_moe_up_decode, so both entry points always agree on the path.
    const bool fuse_now = g_fuse_up_ran;
    g_fuse_up_ran       = false;
    if (sup9_moe_dn_s1_enabled() && fuse_now && M >= 2 && M <= 8 && repack &&
        ex.down.k_bits <= 4 && (dn_kt % kSupDnChunkKt) == 0 && fuse_t1_shape_ok(ex, M) &&
        ws.xr_dn != nullptr) {
        switch (ex.down.k_bits) {
        case 1: launch_down_oneshot_s1_dispatch<1>(M, ex, ws, nslots, stream); break;
        case 2: launch_down_oneshot_s1_dispatch<2>(M, ex, ws, nslots, stream); break;
        case 3: launch_down_oneshot_s1_dispatch<3>(M, ex, ws, nslots, stream); break;
        default: launch_down_oneshot_s1_dispatch<4>(M, ex, ws, nslots, stream); break;
        }
        const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
        if (dn_part != nullptr) {
            if (sup12_combine_64_enabled()) {
                combine_shared_64_kernel<<<dim3(kHid / 128, static_cast<unsigned>(M)), 32, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    ws.sh_gate, inj, X, kHid, M);
            } else {
                combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    y_shared, ws.sh_gate, inj, X, kHid, M);
            }
        } else {
            combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate,
                                                           inj, X, kHid, M);
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_down_combine_decode: s1 oneshot launch failed");
        }
        return;
    }
    if (fuse_now && fuse_t1_shape_ok(ex, M) && split_k) {
        require(ws.down_part != nullptr && ws.xr_dn != nullptr && ws.fuse_ctr != nullptr,
                "moe_down_combine_decode: fused path workspace missing");
        const std::int32_t kt_per_slice = dn_kt / dn_s;
#define QWR_EXL3_DNF(B)                                                                         \
    launch_down_fused_dispatch<B>(M, dn_s, kt_per_slice, repack, ex, ws, nslots, stream)
        switch (ex.down.k_bits) {
        case 1: QWR_EXL3_DNF(1); break;
        case 2: QWR_EXL3_DNF(2); break;
        case 3: QWR_EXL3_DNF(3); break;
        default: QWR_EXL3_DNF(4); break;
        }
#undef QWR_EXL3_DNF
        const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
        if (dn_part != nullptr) {
            if (sup12_combine_64_enabled()) {
                combine_shared_64_kernel<<<dim3(kHid / 128, static_cast<unsigned>(M)), 32, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    ws.sh_gate, inj, X, kHid, M);
            } else {
                combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
                    ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
                    y_shared, ws.sh_gate, inj, X, kHid, M);
            }
        } else {
            combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate,
                                                           inj, X, kHid, M);
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_moe_down_combine_decode: fused launch failed");
        }
        return;
    }

    const dim3 rot_grid(static_cast<unsigned>(kInt / 128),
                        static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    rot_down_kernel<<<rot_grid, kThreads, 0, stream>>>(ws.act, ex, ws.idx, ws.xr, nslots);

    if (wmma_verify_enabled() && M >= 2) {
        // A3: verify-width WMMA down tile, fused H128/svh epilogue (no down_part / down_reduce).
#define QWR_EXL3_DNW(B) launch_down_verify_wmma<B>(ex, ws, nslots, layout, stream)
        switch (ex.down.k_bits) {
        case 1: QWR_EXL3_DNW(1); break;
        case 2: QWR_EXL3_DNW(2); break;
        case 3: QWR_EXL3_DNW(3); break;
        case 4: QWR_EXL3_DNW(4); break;
        case 5: QWR_EXL3_DNW(5); break;
        case 6: QWR_EXL3_DNW(6); break;
        case 7: QWR_EXL3_DNW(7); break;
        default: QWR_EXL3_DNW(8); break;
        }
#undef QWR_EXL3_DNW
    } else if (split_k) {
        require(ws.down_part != nullptr, "moe_down_combine_decode: null split-K workspace");
        const dim3 rgrid(kDnTiles, static_cast<unsigned>(nslots));
        const std::int32_t kt_per_slice = dn_kt / dn_s;
#define QWR_EXL3_DN1(B)                                                                         \
    launch_down_partial<B>(M, dn_s, kt_per_slice, lean, repack, ws.xr, ex, ws, nslots, stream)
        switch (ex.down.k_bits) {
        case 1: QWR_EXL3_DN1(1); break;
        case 2: QWR_EXL3_DN1(2); break;
        case 3: QWR_EXL3_DN1(3); break;
        case 4: QWR_EXL3_DN1(4); break;
        case 5: QWR_EXL3_DN1(5); break;
        case 6: QWR_EXL3_DN1(6); break;
        case 7: QWR_EXL3_DN1(7); break;
        default: QWR_EXL3_DN1(8); break;
        }
#undef QWR_EXL3_DN1
        down_reduce_kernel<<<rgrid, 32, 0, stream>>>(ws.down_part, ex, ws.idx, ws.yrot, dn_s);
    } else {
#define QWR_EXL3_DN(B) launch_down_fused<B>(M, lean, repack, ws.xr, ex, ws, nslots, stream)
        switch (ex.down.k_bits) {
        case 1: QWR_EXL3_DN(1); break;
        case 2: QWR_EXL3_DN(2); break;
        case 3: QWR_EXL3_DN(3); break;
        case 4: QWR_EXL3_DN(4); break;
        case 5: QWR_EXL3_DN(5); break;
        case 6: QWR_EXL3_DN(6); break;
        case 7: QWR_EXL3_DN(7); break;
        default: QWR_EXL3_DN(8); break;
        }
#undef QWR_EXL3_DN
    }

    const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
    if (dn_part != nullptr) {
        combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
            ws.yrot, ws.wts, dn_part, dn_slices, dn_svh != nullptr ? dn_svh : ex.down.svh,
            y_shared, ws.sh_gate, inj, X, kHid, M);
    } else {
        combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate, inj,
                                                       X, kHid, M);
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_moe_down_combine_decode: launch failed");
    }
}

// ---------------------------------------------------------------------------------------- prefill
void exl3_moe_up_decode_horiz(const Bf16* x, std::int32_t M, const Exl3Experts& ex,
                              const Exl3Weight& sh_gate, const Exl3Weight& sh_up, Bf16* sh_act,
                              const Exl3SharedT1Workspace& sh_ws, const Exl3MoeWorkspace& ws,
                              hipStream_t stream) {
    require((M == 4 || M == 6) && sh_gate.k_bits == 6 && sh_up.k_bits == 6,
            "exl3_moe_up_decode_horiz: requires M==4|6 and 6-bit shared gate/up");
    const std::int32_t nslots = M * kTopK;
    const dim3 rot_grid(static_cast<unsigned>(kHid / 128),
                        static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    if (sup12_rot_dedup_enabled()) {
        rot_up_dedup_kernel<<<rot_grid, kThreads, 0, stream>>>(
            x, ex, ws.idx, ws.xr, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
    } else {
        rot_up_kernel<<<rot_grid, kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
        dedup_kernel<<<1, 32, 0, stream>>>(ws.idx, nslots, ws.uniq, ws.uniq_mask, ws.uniq_n);
    }
    const std::int32_t up_kt = ex.gate.k / 16;  // 128
    const int up_s           = choose_slices(up_kt, kTkUpSlices, up_env_slices());
    const int kt_per_slice   = up_kt / up_s;
    // T=6 packs the 8 shared gate/up slices (deployed sup6 geometry) instead of T=4's 4.
    const int sh_slices      = (M == 6) ? 8 : 4;
    const dim3 g(kUpTiles, static_cast<unsigned>(nslots + sh_slices),
                 static_cast<unsigned>(std::max(up_s, 2)));
    const bool w18 = w18_expert_enabled() &&
                     exl3_trellis_layout() == kExl3TrellisLayoutStrip && up_s >= 2 &&
                     ex.gate.k_bits >= 1 && ex.gate.k_bits <= 4 &&
                     ex.down.k_bits >= 1 && ex.down.k_bits <= 4 &&
                     ws.up_part != nullptr && ws.fuse_ctr != nullptr && ws.xr_dn != nullptr;
    if (w18) {
        std::uint16_t* act_arg = sup12_gr_nowrite_enabled() ? nullptr : ws.act;
#define QWR_UP_HORIZ_W18(B, TN)                                                                  \
    up_oneshot_horiz_kernel<B, 6, TN, true><<<g, kThreads, 0, stream>>>(                         \
        x, ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, act_arg, ws.up_part,             \
        kt_per_slice, ws.fuse_ctr, ws.xr_dn, up_s, sh_gate, sh_up, sh_ws.part_gu, sh_ws.ctr,     \
        sh_act)
        if (M == 6) {
            switch (ex.gate.k_bits) {
            case 1: QWR_UP_HORIZ_W18(1, 6); break;
            case 2: QWR_UP_HORIZ_W18(2, 6); break;
            case 3: QWR_UP_HORIZ_W18(3, 6); break;
            default: QWR_UP_HORIZ_W18(4, 6); break;
            }
        } else {
            switch (ex.gate.k_bits) {
            case 1: QWR_UP_HORIZ_W18(1, 4); break;
            case 2: QWR_UP_HORIZ_W18(2, 4); break;
            case 3: QWR_UP_HORIZ_W18(3, 4); break;
            default: QWR_UP_HORIZ_W18(4, 4); break;
            }
        }
#undef QWR_UP_HORIZ_W18
    } else {
#define QWR_UP_HORIZ(B, TN)                                                                      \
    up_oneshot_horiz_kernel<B, 6, TN><<<g, kThreads, 0, stream>>>(                               \
        x, ws.xr, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.act, ws.up_part, kt_per_slice,\
        ws.fuse_ctr, ws.xr_dn, up_s, sh_gate, sh_up, sh_ws.part_gu, sh_ws.ctr, sh_act)
        if (M == 6) {
            switch (ex.gate.k_bits) {
            case 1: QWR_UP_HORIZ(1, 6); break;
            case 2: QWR_UP_HORIZ(2, 6); break;
            case 3: QWR_UP_HORIZ(3, 6); break;
            default: QWR_UP_HORIZ(4, 6); break;
            }
        } else {
            switch (ex.gate.k_bits) {
            case 1: QWR_UP_HORIZ(1, 4); break;
            case 2: QWR_UP_HORIZ(2, 4); break;
            case 3: QWR_UP_HORIZ(3, 4); break;
            default: QWR_UP_HORIZ(4, 4); break;
            }
        }
#undef QWR_UP_HORIZ
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_moe_up_decode_horiz: launch failed");
    }
    g_fuse_up_ran = true;
}

void exl3_moe_down_combine_decode_horiz(std::int32_t M, const Exl3Experts& ex,
                                        const Exl3Weight& sh_down, const Bf16* sh_act,
                                        const Exl3SharedT1Workspace& sh_ws, float* y_shared,
                                        const float* inj, float* X, const Exl3MoeWorkspace& ws,
                                        hipStream_t stream) {
    require((M == 4 || M == 6) && sh_down.k_bits == 6,
            "exl3_moe_down_combine_decode_horiz: requires M==4|6 and 6-bit shared down");
    g_fuse_up_ran             = false;
    const std::int32_t nslots = M * kTopK;
    const int sh_dn_slices    = (M == 6) ? 2 : 1;
    const dim3 g(kDnTiles, static_cast<unsigned>(nslots + sh_dn_slices), 1u);
    const bool dn4 = c14_moe_dn4_enabled();
    const bool w18 = w18_expert_enabled() &&
                     exl3_trellis_layout() == kExl3TrellisLayoutStrip &&
                     ex.down.k_bits >= 1 && ex.down.k_bits <= 4 &&
                     ws.xr_dn != nullptr && ws.yrot != nullptr && ws.uniq != nullptr &&
                     ws.uniq_mask != nullptr && ws.uniq_n != nullptr && ws.wts != nullptr;
    if (w18) {
#define QWR_DN_HORIZ_W18(B, TN, CK)                                                              \
    do {                                                                                         \
        down_oneshot_s1_horiz_kernel<B, 6, TN, CK, true><<<g, kThreads, 0, stream>>>(           \
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.yrot, sh_act, sh_down,    \
            sh_ws.part_down);                                                                    \
    } while (0)
#define QWR_DN_HORIZ_W18_TOK(B, TN)                                                              \
    do {                                                                                         \
        if (dn4) {                                                                               \
            QWR_DN_HORIZ_W18(B, TN, 4);                                                          \
        } else {                                                                                 \
            QWR_DN_HORIZ_W18(B, TN, 8);                                                          \
        }                                                                                        \
    } while (0)
        if (M == 6) {
            switch (ex.down.k_bits) {
            case 1: QWR_DN_HORIZ_W18_TOK(1, 6); break;
            case 2: QWR_DN_HORIZ_W18_TOK(2, 6); break;
            case 3: QWR_DN_HORIZ_W18_TOK(3, 6); break;
            default: QWR_DN_HORIZ_W18_TOK(4, 6); break;
            }
        } else {
            switch (ex.down.k_bits) {
            case 1: QWR_DN_HORIZ_W18_TOK(1, 4); break;
            case 2: QWR_DN_HORIZ_W18_TOK(2, 4); break;
            case 3: QWR_DN_HORIZ_W18_TOK(3, 4); break;
            default: QWR_DN_HORIZ_W18_TOK(4, 4); break;
            }
        }
#undef QWR_DN_HORIZ_W18_TOK
#undef QWR_DN_HORIZ_W18
    } else {
#define QWR_DN_HORIZ(B, TN, CK)                                                                  \
    do {                                                                                         \
        down_oneshot_s1_horiz_kernel<B, 6, TN, CK><<<g, kThreads, 0, stream>>>(                 \
            ws.xr_dn, ex, ws.uniq, ws.uniq_mask, ws.uniq_n, nslots, ws.yrot, sh_act, sh_down,    \
            sh_ws.part_down);                                                                    \
    } while (0)
#define QWR_DN_HORIZ_TOK(B, TN)                                                                  \
    do {                                                                                         \
        if (dn4) {                                                                               \
            QWR_DN_HORIZ(B, TN, 4);                                                              \
        } else {                                                                                 \
            QWR_DN_HORIZ(B, TN, 8);                                                              \
        }                                                                                        \
    } while (0)
        if (M == 6) {
            switch (ex.down.k_bits) {
            case 1: QWR_DN_HORIZ_TOK(1, 6); break;
            case 2: QWR_DN_HORIZ_TOK(2, 6); break;
            case 3: QWR_DN_HORIZ_TOK(3, 6); break;
            default: QWR_DN_HORIZ_TOK(4, 6); break;
            }
        } else {
            switch (ex.down.k_bits) {
            case 1: QWR_DN_HORIZ_TOK(1, 4); break;
            case 2: QWR_DN_HORIZ_TOK(2, 4); break;
            case 3: QWR_DN_HORIZ_TOK(3, 4); break;
            default: QWR_DN_HORIZ_TOK(4, 4); break;
            }
        }
#undef QWR_DN_HORIZ_TOK
#undef QWR_DN_HORIZ
    }
    if (sup12_combine_64_enabled()) {
        combine_shared_64_kernel<<<dim3(kHid / 128, static_cast<unsigned>(M)), 32, 0, stream>>>(
            ws.yrot, ws.wts, sh_ws.part_down, sh_dn_slices, sh_down.svh, ws.sh_gate, inj, X, kHid,
            M);
    } else {
        const dim3 cgrid(kHid / 128, static_cast<unsigned>((M + kWarps - 1) / kWarps));
        combine_shared_kernel<<<cgrid, kThreads, 0, stream>>>(
            ws.yrot, ws.wts, sh_ws.part_down, sh_dn_slices, sh_down.svh, y_shared, ws.sh_gate, inj,
            X, kHid, M);
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_moe_down_combine_decode_horiz: launch failed");
    }
}

void exl3_moe_prefill(const Bf16* x, std::int32_t T, const Exl3Experts& ex, const float* y_shared,
                      const float* inj, float* X, const Exl3MoeWorkspace& ws, hipStream_t stream) {
    if (ex.gate.mul1 || ex.up.mul1 || ex.down.mul1 || ex.gate.half_k) {
        require(T >= 1 && T <= kMaxPrefillTokens, "moe_prefill: token count out of range");
        require(ws.max_tokens >= T, "moe_prefill: workspace too small for T");
        require(x != nullptr && ws.idx != nullptr && ws.wts != nullptr && ws.act != nullptr &&
                    ws.xr != nullptr && ws.yrot != nullptr && inj != nullptr && X != nullptr,
                "moe_prefill: null buffer");
        g_fuse_up_ran  = false;
        g_t1_bw_up_ran = false;
        g_v2f_up_ran = false;
        if (v2f::prefill_enabled() && v2f::shape_ok(ex) && ws.counts != nullptr && ws.fill != nullptr &&
            ws.tiles != nullptr && ws.tiles_n != nullptr && ws.hot_tiles != nullptr &&
            ws.hot_tiles_n != nullptr && ws.slot_list != nullptr && ws.gscratch != nullptr) {
            v2f::prefill_impl(x, T, ex, y_shared, inj, X, ws, stream);
            return;
        }
        v2m::up_impl(x, T, ex, ws, stream);
        v2m::down_impl(T, ex, const_cast<float*>(y_shared), inj, X, ws, stream, nullptr, 0,
                       nullptr);
        return;
    }
    static const int limit = [] {
        const char* v = std::getenv("QWR_ASTRA_LONG_CHUNK");
        return v && std::atoi(v) == 1 ? 2048 : kMaxPrefillTokens;
    }();
    require(T >= 1 && T <= limit, "moe_prefill: token count outside configured range");
    require(ws.max_tokens >= T, "moe_prefill: workspace too small for T");
    check_experts(ex, "moe_prefill");
    require(x != nullptr && ws.idx != nullptr && ws.wts != nullptr && ws.act != nullptr &&
                ws.xr != nullptr && ws.yrot != nullptr && ws.gscratch != nullptr &&
                ws.counts != nullptr &&
                ws.fill != nullptr && ws.tiles != nullptr && ws.tiles_n != nullptr &&
                ws.hot_tiles != nullptr && ws.hot_tiles_n != nullptr &&
                ws.slot_list != nullptr && inj != nullptr && X != nullptr,
            "moe_prefill: null buffer");
    static const bool prof = std::getenv("QWR_MOE_PROFILE") != nullptr;
    static hipEvent_t ev[6] = {};
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], stream); };
    mark(0);
    const std::int32_t nslots = T * kTopK;
    const std::int32_t max_tiles = prefill_max_tiles(T);
    const std::int32_t layout = static_cast<std::int32_t>(exl3_trellis_layout());

    if (hipMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kMoeExperts, stream) != hipSuccess ||
        hipMemsetAsync(ws.fill, 0, sizeof(std::int32_t) * kMoeExperts, stream) != hipSuccess) {
        throw std::runtime_error("exl3_moe_prefill: could not clear the work list");
    }
    count_kernel<<<(nslots + 255) / 256, 256, 0, stream>>>(ws.idx, nslots, ws.counts);
    build_tiles_kernel<<<1, 256, 0, stream>>>(ws.idx, nslots, ws.counts, ws.fill, ws.tiles,
                                              ws.tiles_n, ws.hot_tiles, ws.hot_tiles_n, ws.hot_min,
                                              ws.slot_list);
    mark(1);

    const dim3 rot_grid(static_cast<unsigned>(kHid / 128),
                        static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    rot_up_kernel<<<rot_grid, kThreads, 0, stream>>>(x, ex, ws.idx, ws.xr, nslots);
    mark(2);

    const dim3 ugrid(kUpTiles, static_cast<unsigned>(max_tiles));
    const dim3 uhot_grid(kUpTiles, static_cast<unsigned>(prefill_max_hot_tiles(T)));
    const bool fast_pre = c14_moe_prefill_enabled() && layout == kExl3TrellisLayoutStrip;
#define QWR_EXL3_PUP(B)                                                                        \
    do {                                                                                       \
        if constexpr ((B) <= 4) {                                                              \
            if (fast_pre) {                                                                    \
                up_prefill_kernel<B, true><<<ugrid, kThreads, 0, stream>>>(                    \
                    ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, nslots, ws.act, layout);    \
            } else {                                                                           \
                up_prefill_kernel<B, false><<<ugrid, kThreads, 0, stream>>>(                   \
                    ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, nslots, ws.act, layout);    \
            }                                                                                  \
        } else {                                                                               \
            up_prefill_kernel<B, false><<<ugrid, kThreads, 0, stream>>>(                       \
                ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, nslots, ws.act, layout);        \
        }                                                                                      \
    } while (0)
#define QWR_EXL3_PUPH(B)                                                                       \
    do {                                                                                       \
        if constexpr ((B) <= 4) {                                                              \
            if (fast_pre) {                                                                    \
                up_prefill_hot_kernel<B, true, true><<<uhot_grid, kThreads, 0, stream>>>(      \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,\
                    ws.act, layout);                                                           \
                up_prefill_hot_kernel<B, false, true><<<uhot_grid, kThreads, 0, stream>>>(     \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,\
                    ws.act, layout);                                                           \
            } else {                                                                           \
                up_prefill_hot_kernel<B, true, false><<<uhot_grid, kThreads, 0, stream>>>(     \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,\
                    ws.act, layout);                                                           \
                up_prefill_hot_kernel<B, false, false><<<uhot_grid, kThreads, 0, stream>>>(    \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,\
                    ws.act, layout);                                                           \
            }                                                                                  \
        } else {                                                                               \
            up_prefill_hot_kernel<B, true, false><<<uhot_grid, kThreads, 0, stream>>>(         \
                ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,    \
                ws.act, layout);                                                               \
            up_prefill_hot_kernel<B, false, false><<<uhot_grid, kThreads, 0, stream>>>(        \
                ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, nslots, ws.gscratch,    \
                ws.act, layout);                                                               \
        }                                                                                      \
    } while (0)
    switch (ex.gate.k_bits) {
    case 1: QWR_EXL3_PUP(1); QWR_EXL3_PUPH(1); break;
    case 2: QWR_EXL3_PUP(2); QWR_EXL3_PUPH(2); break;
    case 3: QWR_EXL3_PUP(3); QWR_EXL3_PUPH(3); break;
    case 4: QWR_EXL3_PUP(4); QWR_EXL3_PUPH(4); break;
    case 5: QWR_EXL3_PUP(5); QWR_EXL3_PUPH(5); break;
    case 6: QWR_EXL3_PUP(6); QWR_EXL3_PUPH(6); break;
    case 7: QWR_EXL3_PUP(7); QWR_EXL3_PUPH(7); break;
    default: QWR_EXL3_PUP(8); QWR_EXL3_PUPH(8); break;
    }
#undef QWR_EXL3_PUP
#undef QWR_EXL3_PUPH
    mark(3);

    // Down reads H128(act * suh_down) for each slot; rotating once here replaces the H128 that
    // every one of the 16 output-column blocks used to recompute.
    const dim3 rd_grid(static_cast<unsigned>(kInt / 128),
                       static_cast<unsigned>((nslots + kWarps - 1) / kWarps));
    rot_down_kernel<<<rd_grid, kThreads, 0, stream>>>(ws.act, ex, ws.idx, ws.xr, nslots);

    const dim3 dgrid(kDnTiles, static_cast<unsigned>(max_tiles));
    const dim3 dhot_grid(kDnTiles, static_cast<unsigned>(prefill_max_hot_tiles(T)));
#define QWR_EXL3_PDN(B)                                                                        \
    do {                                                                                       \
        if constexpr ((B) <= 4) {                                                              \
            if (fast_pre) {                                                                    \
                down_prefill_kernel<B, true><<<dgrid, kThreads, 0, stream>>>(                  \
                    ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, ws.yrot, layout);           \
            } else {                                                                           \
                down_prefill_kernel<B, false><<<dgrid, kThreads, 0, stream>>>(                 \
                    ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, ws.yrot, layout);           \
            }                                                                                  \
        } else {                                                                               \
            down_prefill_kernel<B, false><<<dgrid, kThreads, 0, stream>>>(                     \
                ws.xr, ex, ws.tiles, ws.tiles_n, ws.slot_list, ws.yrot, layout);               \
        }                                                                                      \
    } while (0)
#define QWR_EXL3_PDNH(B)                                                                       \
    do {                                                                                       \
        if constexpr ((B) <= 4) {                                                              \
            if (fast_pre) {                                                                    \
                down_prefill_hot_kernel<B, true><<<dhot_grid, kThreads, 0, stream>>>(          \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, ws.yrot, layout);   \
            } else {                                                                           \
                down_prefill_hot_kernel<B, false><<<dhot_grid, kThreads, 0, stream>>>(         \
                    ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, ws.yrot, layout);   \
            }                                                                                  \
        } else {                                                                               \
            down_prefill_hot_kernel<B, false><<<dhot_grid, kThreads, 0, stream>>>(             \
                ws.xr, ex, ws.hot_tiles, ws.hot_tiles_n, ws.slot_list, ws.yrot, layout);       \
        }                                                                                      \
    } while (0)
    switch (ex.down.k_bits) {
    case 1: QWR_EXL3_PDN(1); QWR_EXL3_PDNH(1); break;
    case 2: QWR_EXL3_PDN(2); QWR_EXL3_PDNH(2); break;
    case 3: QWR_EXL3_PDN(3); QWR_EXL3_PDNH(3); break;
    case 4: QWR_EXL3_PDN(4); QWR_EXL3_PDNH(4); break;
    case 5: QWR_EXL3_PDN(5); QWR_EXL3_PDNH(5); break;
    case 6: QWR_EXL3_PDN(6); QWR_EXL3_PDNH(6); break;
    case 7: QWR_EXL3_PDN(7); QWR_EXL3_PDNH(7); break;
    default: QWR_EXL3_PDN(8); QWR_EXL3_PDNH(8); break;
    }
#undef QWR_EXL3_PDN
#undef QWR_EXL3_PDNH
    mark(4);

    const dim3 cgrid(kHid / 128, static_cast<unsigned>((T + kWarps - 1) / kWarps));
    combine_kernel<<<cgrid, kThreads, 0, stream>>>(ws.yrot, ws.wts, y_shared, ws.sh_gate, inj, X,
                                                   kHid, T);
    mark(5);
    if (prof) {
        (void)hipStreamSynchronize(stream);
        float t[5];
        for (int i = 0; i < 5; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[moe] T=%d build=%.2f rotup=%.2f up=%.2f down=%.2f combine=%.2f ms\n", T,
                    t[0], t[1], t[2], t[3], t[4]);
        if (std::getenv("QWR_MOE_COUNTS") != nullptr) {
            std::int32_t hc[kMoeExperts];
            (void)hipMemcpy(hc, ws.counts, sizeof(hc), hipMemcpyDeviceToHost);
            std::int32_t mx = 0, tiles = 0, hot = 0, cold = 0;
            (void)hipMemcpy(&hot, ws.hot_tiles_n, sizeof(hot), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&cold, ws.tiles_n, sizeof(cold), hipMemcpyDeviceToHost);
            std::int32_t bucket[8] = {}, bsum[8] = {};
            for (int e = 0; e < kMoeExperts; ++e) {
                mx = std::max(mx, hc[e]);
                tiles += (hc[e] + kPreTile - 1) / kPreTile;
                const int b = hc[e] == 0 ? 0 : hc[e] <= 8 ? 1 : hc[e] <= 16 ? 2 : hc[e] <= 24 ? 3
                              : hc[e] <= 32 ? 4 : hc[e] <= 48 ? 5 : hc[e] <= 64 ? 6 : 7;
                bucket[b]++;
                bsum[b] += hc[e];
            }
            std::printf("[moe counts] max=%d tiles=%d cold=%d hot=%d hist=%d/%d/%d/%d/%d/%d/%d/%d "
                        "slots=%d/%d/%d/%d/%d/%d/%d/%d\n", mx, tiles, cold, hot, bucket[0],
                        bucket[1], bucket[2], bucket[3], bucket[4], bucket[5], bucket[6], bucket[7],
                        bsum[0], bsum[1], bsum[2], bsum[3], bsum[4], bsum[5], bsum[6], bsum[7]);
        }
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_moe_prefill: launch failed");
}

}  // namespace qwr::kernels
