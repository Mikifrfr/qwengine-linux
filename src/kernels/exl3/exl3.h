// EXL3 (mcg codebook, H128 Walsh-Hadamard rotation) inference kernels for gfx1101 / wave32.
//
// Format (bit-exact with exllamav3's `reconstruct_had_tile`, i.e. the weights the 16 GB
// Mia-AiLab/Qwen4-35B-A3B-EXL3 checkpoint was quantized to):
//
//   trellis  uint16 [k/16][n/16][16*k_bits]   one 16x16 tile per (k-block, n-block)
//   suh      fp16   [k]                       k-side sign vector
//   svh      fp16   [n]                       n-side sign vector
//
//   W = diag(suh) * H128 * W_hat * H128 * diag(svh)      (each H128 normalised by 1/sqrt(128))
//
// so for a row vector x [T][k]
//
//   y = H128( H128(x * suh) @ W_hat ) * svh
//
// H128 is the natural-order (Sylvester) Walsh-Hadamard transform of 128 contiguous values, and
// both k and n are multiples of 128 for every tensor in the checkpoint (512/2048/4096/8192/12288/
// 248320), so no padding rule is needed.
//
// The trellis stores, for each 16x16 tile, the 256 codebook states of a bit stream read MSB-first:
// state p is the 16-bit window that ends at bit (p+1)*k_bits of the tile. State p belongs to weight
// (r, c) of the tile with
//
//   lane = p >> 3, j = p & 7
//   r    = 2*(lane & 3) + (j & 1) + 8*((j >> 1) & 1)        (k within the tile)
//   c    = (lane >> 2) + 8*(j >> 2)                          (n within the tile)
//
// and the value is the `mcg` (cb = 1) decode of that 16-bit state:
//   u = state * 0xCBAC1FED; u = (u & 0x8fff8fff) ^ 0x3b603b60; w = f16(u.lo) + f16(u.hi)
//
// All kernels are deterministic (fixed reduction order, no atomics), allocate nothing and
// synchronise only inside a block, so they are HIP-graph capture safe.
//
// `Exl3Weight` is the frozen six-field layout the model loader (model/exl3_weights.h) also
// declares: trellis, suh, svh, k_bits, n, k.
#pragma once

#include "core/model_dims.h"
#include "kernels/common/gpu_types.h"
#include "kernels/linear/linear.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwr::kernels {

// One EXL3 matrix in `[k, n]` convention (k = in_features, n = out_features, both multiples of
// 128). `suh` / `svh` are the fp16 sign vectors.
struct Exl3Weight {
    const std::uint16_t* trellis = nullptr;  // [k/16][n/16][16*k_bits]
    const __half* suh            = nullptr;  // [k]
    const __half* svh            = nullptr;  // [n]
    std::int32_t k_bits          = 0;        // 1..8 (the checkpoint uses 2, 3, 4, 6, 8)
    std::int32_t n               = 0;
    std::int32_t k               = 0;
    std::uint8_t mul1            = 0;        // QWR_EXL3_V2: mul1 codebook (cb=2), else mcg
    std::uint8_t half_k          = 0;        // QWR_EXL3_V2: bitrate k_bits + 0.5

    [[nodiscard]] bool valid() const noexcept {
        return trellis != nullptr && suh != nullptr && svh != nullptr && k > 0 && n > 0 &&
               k_bits >= 1 && k_bits <= 8;
    }
};

// uint16 elements of one matrix's trellis.
[[nodiscard]] inline std::size_t exl3_trellis_elems(const Exl3Weight& w) noexcept {
    return static_cast<std::size_t>(w.k / 16) * static_cast<std::size_t>(w.n / 16) *
           (16u * static_cast<std::size_t>(w.k_bits) + (w.half_k ? 8u : 0u));
}

// ------------------------------------------------------- routed-expert trellis repack (strip-v1)
// QWR_TRELLIS_REPACK=1 moves every routed-expert trellis at load time from the canonical
// `[k/16][n/16]` tile order into one 128-column wave strip per (expert, projection):
//
//   strip-v1:  [colblock][k-tile][warp-tile][8*k_bits u32 words]
//              colblock = (n/16) / 8   (one CTA's 8 warp tiles, 128 output columns)
//
// i.e. the eight 16-column tiles a decode CTA's eight waves read at one k step are contiguous,
// so a CTA's whole k loop walks one dwordx4-aligned strip sequentially instead of striding by
// `n/16 * 32*k_bits` bytes per step. Tile order is a pure permutation: the layout is **size
// neutral (1.000x)**, every 16x16 tile keeps its 32*k_bits-byte span and its 16-byte boundary
// (all legal bitrates 32..256 B are multiples of 16), and decoding is bit-identical because the
// same words are read, only at a different address.
//
// The old layout stays the default and the fallback: with the flag off the loader uploads the
// canonical bytes unchanged and every kernel uses the legacy index below (bit-identical to
// 544e45d). `Exl3LoadStats::trellis_layout_version` records what the loader actually did and
// `exl3_trellis_layout()` publishes it to the kernels (model/exl3_weights.cpp audits every
// expert tensor first; any contract violation keeps the whole expert set on the legacy layout).
inline constexpr std::uint32_t kExl3TrellisLayoutUnknown = 0xffffffffu;
inline constexpr std::uint32_t kExl3TrellisLayoutLegacy  = 0;
inline constexpr std::uint32_t kExl3TrellisLayoutStrip   = 1;
inline constexpr std::int32_t kExl3TrellisStripTiles     = 8;   // warp tiles per strip = 128 columns
inline constexpr std::size_t kExl3TrellisTileAlign       = 16;  // bytes; every tile start

[[nodiscard]] inline std::size_t exl3_trellis_tile_words(std::int32_t k_bits) noexcept {
    return 8u * static_cast<std::size_t>(k_bits < 1 ? 0 : k_bits);
}

[[nodiscard]] inline std::size_t exl3_trellis_tile_bytes(std::int32_t k_bits) noexcept {
    return 32u * static_cast<std::size_t>(k_bits < 1 ? 0 : k_bits);
}

// Canonical `[k/16][n/16]` word index of tile (kt, nt).
[[nodiscard]] inline std::size_t exl3_trellis_legacy_tile_index(std::int32_t kt, std::int32_t nt,
                                                                std::int32_t nt_total,
                                                                std::int32_t k_bits) noexcept {
    return (static_cast<std::size_t>(kt) * static_cast<std::size_t>(nt_total) + nt) *
           exl3_trellis_tile_words(k_bits);
}

// strip-v1 word index of tile (kt, nt).
[[nodiscard]] inline std::size_t exl3_trellis_strip_tile_index(std::int32_t kt, std::int32_t nt,
                                                               std::int32_t kt_total,
                                                               std::int32_t k_bits) noexcept {
    const std::int32_t cb = nt / kExl3TrellisStripTiles;
    const std::int32_t w8 = nt % kExl3TrellisStripTiles;
    return ((static_cast<std::size_t>(cb) * static_cast<std::size_t>(kt_total) + kt) *
                kExl3TrellisStripTiles +
            w8) *
           exl3_trellis_tile_words(k_bits);
}

// Shape half of the strip contract. n must be a whole number of 128-column blocks and k a whole
// number of 16-row tiles; k_bits 1..8 makes the tile a 16-byte multiple.
[[nodiscard]] inline bool exl3_trellis_strip_shape_ok(std::int32_t k, std::int32_t n,
                                                      std::int32_t k_bits) noexcept {
    return k > 0 && n > 0 && k_bits >= 1 && k_bits <= 8 && (k % 16) == 0 && (n % 128) == 0;
}

// Pointer half: aligned base and 16-byte tile stride.
[[nodiscard]] inline bool exl3_trellis_strip_ptr_ok(const void* base) noexcept {
    return base != nullptr &&
           (reinterpret_cast<std::uintptr_t>(base) % kExl3TrellisTileAlign) == 0;
}

// Pure host permutation: src is one canonical trellis tensor ([kt][nt] tiles, k*n*k_bits/8 bytes),
// dst receives the same bytes reordered strip-v1. Tile copies only: bit-identical by construction.
inline void exl3_trellis_strip_permute(void* dst, const void* src, std::int32_t k, std::int32_t n,
                                       std::int32_t k_bits) noexcept {
    const std::size_t tile = exl3_trellis_tile_bytes(k_bits);
    const auto* in         = static_cast<const std::uint8_t*>(src);
    auto* out              = static_cast<std::uint8_t*>(dst);
    const std::int32_t kt_total = k / 16;
    const std::int32_t nt_total = n / 16;
    for (std::int32_t kt = 0; kt < kt_total; ++kt) {
        for (std::int32_t nt = 0; nt < nt_total; ++nt) {
            const std::size_t si = exl3_trellis_legacy_tile_index(kt, nt, nt_total, k_bits) * 4;
            const std::size_t di = exl3_trellis_strip_tile_index(kt, nt, kt_total, k_bits) * 4;
            std::memcpy(out + di, in + si, tile);
        }
    }
}

// Which layout the routed-expert weights in this process carry (kExl3TrellisLayoutLegacy when
// QWR_TRELLIS_REPACK is unset). The model loader overrides it after its per-weight audit with
// exl3_trellis_set_layout(); kernels read it per launch and must not assume a value.
[[nodiscard]] std::uint32_t exl3_trellis_layout();
void exl3_trellis_set_layout(std::uint32_t layout);

// Device self-test of the strip reader against the legacy reader, all bitrates 1..8, every lane,
// three projections with different bitrates and a padded per-expert slab stride. Returns the
// number of differing values (0 = pass) and prints one line. Called by tests/test_exl3.cpp.
[[nodiscard]] int exl3_moe_repack_selftest();


// One expert-batched projection set. `gate` / `up` / `down` are the expert-0 views and each view's
// `suh` / `svh` already point at that projection's region of the expert-0 slot; the per-expert
// strides default to the loader's concatenated slab (`[expert][gate | up | down]`).
struct Exl3Experts {
    Exl3Weight gate;
    Exl3Weight up;
    Exl3Weight down;
    std::int32_t experts = 0;
    // uint16 / fp16 elements per expert for each of the three arrays.
    std::size_t gate_trellis_stride = 0;
    std::size_t up_trellis_stride   = 0;
    std::size_t down_trellis_stride = 0;
    std::size_t gate_suh_stride     = 0;
    std::size_t up_suh_stride       = 0;
    std::size_t down_suh_stride     = 0;
    std::size_t gate_svh_stride     = 0;
    std::size_t up_svh_stride       = 0;
    std::size_t down_svh_stride     = 0;

    [[nodiscard]] Exl3Weight gate_of(std::int32_t e) const;
    [[nodiscard]] Exl3Weight up_of(std::int32_t e) const;
    [[nodiscard]] Exl3Weight down_of(std::int32_t e) const;
};

// Strides for the loader's slab: trellis/suh/svh are [expert][gate | up | down] concatenated.
[[nodiscard]] Exl3Experts exl3_experts_interleaved(const Exl3Weight& gate0, const Exl3Weight& up0,
                                                   const Exl3Weight& down0,
                                                   std::int32_t experts);
// Strides for three independent per-expert slabs (one allocation per projection).
[[nodiscard]] Exl3Experts exl3_experts_separate(const Exl3Weight& gate0, const Exl3Weight& up0,
                                                const Exl3Weight& down0, std::int32_t experts);

// ------------------------------------------------------------------------------------------ dense
// out[t][k-chunk] = f16( H128( x[t][k-chunk] * suh ) ) for every 128-wide chunk of k.
// `out` is fp16 and must hold `round_up(rows, 16) * k` values; the 9..16 row padding is zeroed.
void exl3_had128(const Bf16* x, std::int32_t rows, std::int32_t k, const __half* suh,
                 std::uint16_t* out, hipStream_t stream);

// Original-basis weights `out[k][n_count]` (fp16, row-major, n_count a multiple of 128) starting at
// output column `n_offset` (a multiple of 128): the fused suh/H/W_hat/H/svh reconstruct.
void exl3_reconstruct_f16(const Exl3Weight& w, std::uint16_t* out, std::int32_t n_offset,
                          std::int32_t n_count, hipStream_t stream);

// Scratch for one exl3_linear() call over up to `max_tokens` rows.
[[nodiscard]] std::size_t exl3_linear_workspace_bytes(const Exl3Weight& w, std::int32_t max_tokens);

// --------------------------------------------------------------- greedy argmax head (T <= 8)
// Per (row, 128-column chunk) top-2 of the projection output, packed as the greedy verifier key
// (value, lower-id-wins; see common/top2.cuh). Merging the chunks with that key order reproduces
// the exact argmax and runner-up (and therefore the margin) of the full FP32 logits row, so the
// lm_head does not need to materialize [tokens][n] FP32 logits for a raw-greedy verify step.
struct alignas(16) Exl3HeadChunk {
    unsigned long long best   = 0;  // top-1 key
    unsigned long long second = 0;  // top-2 key (runner-up)
};

// Number of 128-column chunks per row (n / 128).
[[nodiscard]] std::size_t exl3_head_chunk_count(const Exl3Weight& w);

// Workspace for exl3_dense_argmax over up to `tokens` (<= 8) rows.
[[nodiscard]] std::size_t exl3_dense_argmax_workspace_bytes(const Exl3Weight& w,
                                                            std::int32_t tokens);

// Same arithmetic as exl3_linear(x, tokens, w, StoreF32, ...) but the epilogue writes only one
// Exl3HeadChunk per (row, 128-column chunk) instead of a [tokens][n] FP32 logits matrix.
// `chunks` is row-major [tokens][exl3_head_chunk_count(w)].
void exl3_dense_argmax(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                       Exl3HeadChunk* chunks, void* workspace, std::size_t workspace_bytes,
                       hipStream_t stream);

// out = epilogue(x [tokens][k] . W^T) with W = diag(suh) H W_hat H diag(svh).
// Supported epilogues: StoreBf16, StoreF32, GrWrite (see linear/linear.h).
void exl3_linear(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                 const LinearEpilogueParams& epilogue, void* workspace, std::size_t workspace_bytes,
                 hipStream_t stream);

// QWR_EXL3_V2 (`mul1` cb=2, integer-bitrate dense weights): legacy fallback dense path (exl3_v2_dense.cu).
// Integer-bitrate mul1 weights at 4/5/6 bits are decoded by the tuned CB=2 instantiations inside
// exl3_linear() instead; this entry point is only reached for other mul1 bitrates.
[[nodiscard]] std::size_t exl3_v2_linear_workspace_bytes(const Exl3Weight& w,
                                                         std::int32_t tokens);
void exl3_v2_linear(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                    const LinearEpilogueParams& epilogue, void* workspace,
                    std::size_t workspace_bytes, hipStream_t stream, std::int32_t n_out = 0);

// ----------------------------------------------------------------------------- staged decode (T<=8)
// The T <= 8 dense path is rot_rows -> gemv -> out_had. These helpers expose the two stages that
// remain once the caller fuses the input rotate (writing `xr` itself) and the output transform
// (consuming `part`) into neighbouring kernels. Calling exl3_dense_gemv on an `xr` produced by the
// same math as rot_rows, then folding `part` the way out_had does, is bit-identical to
// exl3_linear(): same kernels, same per-shape slice geometry (gemv_kt_per_slice / gemv_slices),
// same reduction order.
[[nodiscard]] std::size_t exl3_dense_xr_bytes(const Exl3Weight& w, std::int32_t tokens);
[[nodiscard]] std::size_t exl3_dense_part_bytes(const Exl3Weight& w, std::int32_t tokens);
[[nodiscard]] std::int32_t exl3_dense_slices(const Exl3Weight& w);

// `xr` is the f16 rotated input ([tokens][k], row-major: the GEMV path pads to `tokens`) and `part`
// the [slices][tokens][n] FP32 partials scratch (exl3_dense_part_bytes). The launch configuration
// matches the GEMV branch of exl3_linear exactly, so `part` is bit-identical to what it produces
// internally.
void exl3_dense_gemv(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                     float* part, hipStream_t stream);

// Fold `part` into the epilogue exactly as out_had_kernel does:
// out = epilogue(H128(sum_slices part[s]) * svh), one wave per (token, 128-column chunk).
bool exl3_dense_gemv_had8_supported(const Exl3Weight& w, std::int32_t tokens);
void exl3_dense_gemv_had8(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                          const LinearEpilogueParams& ep, float* part, hipStream_t stream);
bool exl3_dense_linear_had8(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                            const LinearEpilogueParams& ep, void* workspace,
                            std::size_t workspace_bytes, hipStream_t stream);
void exl3_dense_out_had(const float* part, std::int32_t tokens, const Exl3Weight& w,
                        const LinearEpilogueParams& epilogue, hipStream_t stream);

// ------------------------------------------------- shared-expert T=1 fusion (QWR_SHEXP_BW)
// At T=1 the three dense shared-expert projections are one 2.36 MB stream of 6-bit trellis per
// layer, but the dense GEMV geometry only puts a few hundred warps on it (~55 GB/s measured). This
// scratch backs a bandwidth-first form: the same three stages with a deep split-K fan-out, all of
// a warp's trellis words loaded before the first dot, and the SwiGLU/down epilogue fused into the
// last-arriving slice (gate/up) and the routed combine (down):

//   exl3_shared_t1_pre()   (1) rotate x by gate.suh / up.suh and run the shared-expert gate dot
//                          (2) 32-slice gate+up GEMV; the last-arriving slice folds the slice
//                              planes, runs H128/svh, BF16-rounds SwiGLU and rotates the result
//                              by down.suh, keeping it out of global memory
//                          (3) 8-slice down GEMV into part_down
//   combine (exl3_moe.cu)  (4) down out_had folded into the routed-expert combine
//
// The dot products, H128, BF16 round trip and SwiGLU expressions are the default path's; only the
// fp32 partial grouping changes (32 / 8 k slices instead of 8 / 2), exactly like the routed
// QWR_MOE_TK_SPLIT recipe. The counters are zero on entry (the model workspace is zero-filled at
// load) and atomicInc wraps them back to zero after each pass.
struct Exl3SharedT1Workspace {
    std::uint16_t* xr_gate  = nullptr;  // [kHidden]        fp16 H128(x * gate.suh)
    std::uint16_t* xr_up    = nullptr;  // [kHidden]        fp16 H128(x * up.suh)
    std::uint16_t* xr_down  = nullptr;  // [kSharedInter]   fp16 H128(act * down.suh)
    float* part_gu          = nullptr;  // [2][32][kSharedInter] gate | up split-K partials
    float* part_down        = nullptr;  // [8][kHidden]     down split-K partials
    std::uint32_t* ctr      = nullptr;  // [kSharedInter/128] gate/up last-arrival counters
};

[[nodiscard]] std::size_t exl3_shared_t1_workspace_bytes();
Exl3SharedT1Workspace make_exl3_shared_t1_workspace(void* base);

// QWR_C26_SHARED_VERIFY_FUSE=1: horizontal shared+routed T=4 verify MoE. The shared gate/up
// partials and inline SwiGLU run as extra work rows of the routed WMMA verify up launch, and the
// shared down slices run as extra work rows of the routed down verify launch. Arithmetic/layout
// match exl3_shared_sup6_pre + out_had_swiglu + gemv_sup_kernel (5-bit mul1), so the result is
// bit-identical while removing 3 launch boundaries per MoE layer.
struct Exl3SharedVerifyArgs {
    Exl3Weight gate{};
    Exl3Weight up{};
    Exl3Weight down{};
    Exl3SharedT1Workspace ws{};
    Bf16* act = nullptr;  // [4][kSharedInter] shared SwiGLU activation (ws.shared_h)
};

// `x` is the BF16 MoE input of exactly one token. `gate_w` is the F32 [kHidden] shared-expert
// gate vector. `act_bf16` receives the BF16 SwiGLU activation (the ws.shared_h bits).
// `gate_logit` receives the raw shared-expert gate dot (gr_gate_f32 semantics: sigmoid is applied
// by the routing kernel). Returns the down slice count for the combine call, which must be given
// `ws.part_down`.
[[nodiscard]] std::int32_t exl3_shared_t1_pre(const Bf16* x, const float* gate_w,
                                              const Exl3Weight& gate, const Exl3Weight& up,
                                              const Exl3Weight& down, std::uint16_t* act_bf16,
                                              const Exl3SharedT1Workspace& ws, float* gate_logit,
                                              hipStream_t stream);

// QWR_SHEXP_BW_TN: T = 1..4 batched extension of exl3_shared_t1_pre. Streams the 2.36 MB 6-bit
// shared-expert weights once across all T tokens with 32/8 split-K slices (1024 warps), fusing
// gate/up + SwiGLU + down-rotate and handing [8][T][kHidden] partials to combine_shared_kernel.
[[nodiscard]] std::int32_t exl3_shared_tn_pre(const Bf16* x, std::int32_t tokens,
                                              const float* gate_w, const Exl3Weight& gate,
                                              const Exl3Weight& up, const Exl3Weight& down,
                                              std::uint16_t* act_bf16,
                                              const Exl3SharedT1Workspace& ws, float* gate_logit,
                                              hipStream_t stream);

// QWR_SUP6_SHARED_FUSE=1 (default OFF): zero-fence, zero-spill 3-launch shared expert for T=2..6:
//   (1) gemv_sup_pair_kernel (256 CTAs: gate || up in parallel via blockIdx.z, uint2 D=2)
//   (2) out_had_swiglu_kernel (reduces+H128s gate & up in 2 warps -> BF16 SwiGLU -> act_bf16)
//   (3) gemv_sup_kernel(down) -> ws.part_down ([2][T][kHidden]), folded into combine_shared_kernel.
// Eliminates 160 WDDM launches/round with bit-identical math to gemv_sup_kernel + out_had + swiglu.
[[nodiscard]] std::int32_t exl3_shared_sup6_pre(const Bf16* x, std::int32_t tokens,
                                                const Exl3Weight& gate, const Exl3Weight& up,
                                                const Exl3Weight& down, Bf16* act_bf16,
                                                const Exl3SharedT1Workspace& ws,
                                                hipStream_t stream);

// QWR_SUP7_QSA_KVI_FUSE=1 (default OFF): fuses QSA k (n=512) || v (n=512) || idx_qk (n=640) into
// one 416-CTA gemv_sup launch + one 13-CTA out_had launch for T = 2..6 (eliminates 44 launches/rd).
// QWR_QSA_KV_CB2=1: mul1 5-bit k||v dense fusion (two launches, bit-identical to separate calls).
void exl3_qsa_kv_cb2_sup(const Bf16* x, std::int32_t tokens, const Exl3Weight& wk,
                         const Exl3Weight& wv, Bf16* out_k, Bf16* out_v, void* workspace,
                         std::size_t workspace_bytes, hipStream_t stream);

void exl3_qsa_kvi_sup7(const Bf16* x, std::int32_t tokens, const Exl3Weight& wk,
                       const Exl3Weight& wv, const Exl3Weight& widx, Bf16* out_k, Bf16* out_v,
                       Bf16* out_idx, void* workspace, std::size_t workspace_bytes,
                       hipStream_t stream);

// QWR_GDN_QKVZ_PAIR=1 (default OFF): mul1 5-bit GDN qkv||z fusion using the trusted split-K
// gemv_rows reader: rot_rows_pair + one fused GEMV+last-arrival out_had launch (2 launches total,
// exact slice geometry and outputs).
void exl3_gdn_qkvz_cb2_pair(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                            const Exl3Weight& wz, const float* w_ab, float* out_ab,
                            Bf16* out_qkvz, std::int32_t out_ld, void* workspace,
                            std::size_t workspace_bytes, hipStream_t stream);

// QWR_SUP8_GDN_QKVZ=1 (default OFF): fuses GDN w.qkv (n=8192) || w.z (n=4096) across all 30 GDN
// layers into 1 paired rot_rows launch + 1 96-CTA fused gemv_rows+out_had launch for T = 2..6
// (cuts 180 -> 60 launches/rd, zero partial buffer DRAM traffic, single ws.mix_bf16 read).
void exl3_gdn_qkvz_sup8(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                        const Exl3Weight& wz, Bf16* out_qkvz, std::int32_t out_ld,
                        void* workspace, std::size_t workspace_bytes, hipStream_t stream);

// QWR_C14_GDN_PRE_FUSE=1|2 (default OFF): fuses 30x GDN rot_rows(qkv) + rot_rows(z) + linear(ab)
// into ONE 32-CTA launch for T = 4 (single ws.mix_bf16 read, -60 launches/rd); mode 2 also fuses
// qkv || z into one raw-pointer horizontal launch (-90 launches/rd total).
void exl3_gdn_pre_c14(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                      const Exl3Weight& wz, const float* w_ab, Bf16* out_qkvz, std::int32_t out_ld,
                      float* out_ab, void* workspace, std::size_t workspace_bytes,
                      bool fuse_qkvz, hipStream_t stream);

// QWR_SUP8_GR_UPMIX=1 (default OFF): fuses gr.up EXL3 GEMV (k=256, n=8192, slices=1) + out_had +
// GrMix + F32->BF16 into ONE launch across all 80 GR mixes/round for T = 2..6 (eliminates 80
// WDDM launches/rd + 20.5 MB part_up traffic + 10.2 MB dead ws.gr_up writes).
void exl3_gr_up_mix_sup8(const std::uint16_t* xr_up, std::int32_t tokens, const Exl3Weight& w_up,
                         const float* xn, Bf16* mix_out, hipStream_t stream);

// QWR_SUP11_GR_UPMIX=1 (default OFF): 64-CTA (16 dchunk x 4 stream) single-pass gr.up + had128 +
// sigmoid*xn + L2-hot 4-stream reduce -> mix_out. Reads w_up 1x across all T tokens (fixes sup8's
// Tx weight re-read) and eliminates 80 launches + part_up DRAM traffic across all 80 GR blocks.
void exl3_gr_up_mix_sup11(const std::uint16_t* xr_up, std::int32_t tokens, const Exl3Weight& w_up,
                          const float* xn, float* gr_scratch, Bf16* mix_out, hipStream_t stream);
// T=1 pair-decode GEMV opt-in (QWR_EXL3_GEMV_PAIR=1; alias QWR_GEMV_DWORD=1): the T=1 GEMV reads
// each lane's field from two (bits <= 4) or two aligned dwordx2 (bits 5..8) trellis loads and
// replaces the 64-bit state extraction with constant 32-bit funnels; the quad reduce uses DPP
// instead of ds_bpermute. The
// weight layout and every other token count are unchanged. The selftest compares the full
// exl3_linear output against the legacy kernel for bits 2/3/4/6/8 at T=1 (and T=2 untouched);
// the host variant only checks the field math and needs no GPU.
[[nodiscard]] int exl3_gemv_pair_selftest();
[[nodiscard]] int exl3_gemv_pair_field_selftest_host();
[[nodiscard]] std::uint64_t exl3_gemv_pair_launch_count() noexcept;

// A5 P1 (QWR_EXL3_T1_DEEP=1): depth-4 trellis prefetch, selected only for GEMV grids with <= 128
// CTAs (the grid-limited shared/GR/QSA-kv/indexer shapes). Same decode and kt order.
[[nodiscard]] std::uint64_t exl3_gemv_deep_launch_count() noexcept;

// -------------------------------------------------------------------------------------------- MoE
// Slot layout follows kernels/moe/moe.h: slot s = t * top_k + k, experts[idx[s]], weight wts[s].
struct Exl3MoeWorkspace {
    std::int32_t* idx        = nullptr;  // [slots]   routed expert per slot (caller filled)
    float* wts               = nullptr;  // [slots]   renormalised routing weight (caller filled)
    float* sh_gate           = nullptr;  // [tokens]  sigmoid(shared-expert gate) (caller filled)
    std::uint16_t* act       = nullptr;  // [slots][inter] SwiGLU output, bf16 bits
    std::uint16_t* xr        = nullptr;  // [2][slots + 1][max k] rotated activations (fp16)
    float* yrot              = nullptr;  // [slots][hidden] rotated down output (fp32)
    float* gscratch          = nullptr;  // [slots][inter] fp32 gate output of the hot up pass
    std::int32_t* uniq       = nullptr;  // [slots]  unique experts of the step
    std::uint64_t* uniq_mask = nullptr;  // [slots][kMoeMaskWords] slot mask per unique expert
    std::int32_t* uniq_n     = nullptr;  // [1]
    std::int32_t* counts     = nullptr;  // [experts]
    std::int32_t* fill       = nullptr;  // [experts]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // {expert, slot_begin, count, 0}
    std::int32_t* hot_tiles_n = nullptr; // [1]  64-slot expert-grouped tiles
    int4* hot_tiles           = nullptr; // {expert, slot_begin, 64, 0}
    float* up_part            = nullptr; // split-K partials: [2][kUpSlicesMax][8*kTopK][inter] fp32
    float* down_part          = nullptr; // split-K partials: [kDnSlicesMax][8*kTopK][hidden] fp32
    std::int32_t* slot_list  = nullptr;  // [slots]  slots bucketed by expert (prefill)
    std::int32_t hot_min     = 64;       // expert count that earns 64-slot tiles (0 disables)
    std::int32_t max_tokens  = 0;        // what the workspace was sized for (T / M bound)
    // w4-moefuse-b: fused small-MoE path (QWR_MOE_FUSE_T1, M = 1..4). Appended after the frozen
    // legacy layout; every field above keeps its offset and meaning.
    std::uint16_t* xr_dn    = nullptr;   // [kFuseMaxTokens*8][kMoeInter] down-input rotation (fp16)
    std::uint32_t* fuse_ctr = nullptr;   // [(kUpTiles + kDnTiles) * kMoeSlots] arrival counters
};

[[nodiscard]] std::size_t exl3_moe_workspace_bytes(std::int32_t max_tokens);
[[nodiscard]] Exl3MoeWorkspace make_exl3_moe_workspace(void* base, std::int32_t max_tokens);

// Decode / verify (1 <= M <= 16): builds the (unique expert, slot mask) list, rotates x per expert
// (H128(x * suh_gate) and H128(x * suh_up)), then gate/up + SwiGLU into ws.act.
// QWR_MOE_T1_BW=1 (T = 1 only, strip trellis layout, bits <= 4) instead runs the bandwidth-first
// pass: 16 up / 8 down k slices, the input rotation computed in-block into LDS (no rot_up / xr
// round trip) and a peeled strip loop; =2 keeps the deployed 8 / 4 slices and is bit-identical.
bool exl3_moe_shared_verify_ok(const Exl3Experts& experts, const Exl3Weight& gate,
                               const Exl3Weight& up, const Exl3Weight& down);

void exl3_moe_up_decode(const Bf16* x, std::int32_t M, const Exl3Experts& experts,
                        const Exl3MoeWorkspace& ws, hipStream_t stream,
                        const Exl3SharedVerifyArgs* shared_verify = nullptr);

// QWR_C14_MOE_HORIZ=1 (default OFF): Horizontal Shared+Routed MoE co-execution on the same stream.
// Runs shared_gate || shared_up (+ inline out_had_swiglu) in the empty wave-4 tail of up_oneshot,
// and shared_down (slices=1) in the empty wave-7 tail of down_oneshot_s1. Eliminates all 3
// exl3_shared_sup6_pre launches per layer (-120 launches/rd) with zero hipEvent WDDM stalls.
void exl3_moe_up_decode_horiz(const Bf16* x, std::int32_t M, const Exl3Experts& experts,
                              const Exl3Weight& sh_gate, const Exl3Weight& sh_up, Bf16* sh_act,
                              const Exl3SharedT1Workspace& sh_ws, const Exl3MoeWorkspace& ws,
                              hipStream_t stream);

void exl3_moe_down_combine_decode_horiz(std::int32_t M, const Exl3Experts& experts,
                                        const Exl3Weight& sh_down, const Bf16* sh_act,
                                        const Exl3SharedT1Workspace& sh_ws, float* y_shared,
                                        const float* inj, float* X, const Exl3MoeWorkspace& ws,
                                        hipStream_t stream);

// Decode / verify: H128(act * suh_down) -> down -> H128(y) * svh -> weighted sum + shared expert
// + 4-stream GR residual write into X (`inj` is FP32 [M][4]).
//
// QWR_SHEXP_BW: when `dn_part` is non-null the shared-expert down output is not read from
// `y_shared`; the combine kernel folds the down partials (`dn_part`, the exl3_shared_t1_pre
// layout) through the same slice sum / H128 / svh arithmetic as out_had_kernel, adds the result
// with the same fmaf, and writes `y_shared` back for debug parity.
void exl3_moe_down_combine_decode(std::int32_t M, const Exl3Experts& experts, float* y_shared,
                                  const float* inj, float* X, const Exl3MoeWorkspace& ws,
                                  hipStream_t stream, const float* dn_part = nullptr,
                                  std::int32_t dn_slices = 0, const __half* dn_svh = nullptr,
                                  const Exl3SharedVerifyArgs* shared_verify = nullptr);

// Eager prefill (T up to 512): expert-grouped gate/up and down matmuls over the routed slots,
// then the same combine as the decode path.
void exl3_moe_prefill(const Bf16* x, std::int32_t T, const Exl3Experts& experts,
                      const float* y_shared, const float* inj, float* X,
                      const Exl3MoeWorkspace& ws, hipStream_t stream);

// Codebook bitrate of a trellis's innermost extent, for loader convenience.
inline std::int32_t exl3_bits_from_trellis_cols(std::int64_t cols) {
    return static_cast<std::int32_t>(cols / 16);
}

}  // namespace qwr::kernels

