#pragma once

// QSA sparse attention for the 10 QSA layers of Qwen4-35B-A3B: HIP/gfx1101, Wave32, Q4_0 paged KV.
//
// Per QSA layer and step the model runs, in order:
//   1. qsa_qk_norm_rope      qkv[T][9216]           -> q[T][16][256], k[T][2][256]
//   2. qsa_kv_append         k, v (= qkv cols 8704..) -> Q4_0 paged KV cache (hot VRAM / cold RAM)
//   3. indexer_prepare       idx[T][640]            -> q_idx[T][4][128]; block keys + raw-key ring
//   4. indexer_score_topk    q_idx, block keys      -> selected[T][512] blocks, counts[T]
//   5. qsa_attention         q, cache, selection, gate -> out[T][4096]
//
// Conventions (all kernels):
//   * Single sequence. `positions[t]` (device int32) is the absolute position of token t; positions
//     inside one call are consecutive (positions[t] = positions[0] + t). They are read on the
//     device, so a HIP graph captured for a fixed T replays at any position.
//   * `tokens` (T) is a host scalar baked into a captured graph (one graph per width).
//   * Kernels never allocate and never synchronize; scratch comes from caller-provided workspace.
//   * RMSNorm multipliers are the pack's FP32 effective multipliers (1 + w already applied).
//   * RoPE: NeoX rotation of dims [0, 64) of each head, pairs (i, i + 32), angle
//     float(float(pos) * inv_freq[i]) with inv_freq the HF float32 table (theta 1e7, dim 64).
//   * Q4_0 blocks are the GGML 18-byte `block_q4_0` (fp16 scale + 32 nibbles) so a cache written
//     here is byte-compatible with the verified llama.cpp / hydrogen path.
#include "qwr/types.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace qwr::kernels {

// Storage type of every BF16 tensor in this area (2 bytes, `data` is the raw u16).
using qsa_bf16 = ::hip_bfloat16;

// QWR_W20_QSA6=1 (default OFF): exact T = 6 native MTP tree-verify fast paths (grouped tree
// attention, single-pass staged KV append and sibling-aliased indexer score/select). Read per
// launch so one process can A/B it; every other width and T = 4 take the unchanged path.
inline bool w20_qsa6_enabled() {
    const char* value = std::getenv("QWR_W20_QSA6");
    return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

// QWR_W20_CTX=1 (default OFF): long-context T = 6 tree verify optimizations, independent of
// QWR_W20_QSA6. Groups the four distinct chain rows' indexer score into one shared block-key
// scan (rows 4,5 alias row 1's selection, bit-identical) and enables the selected-block union
// stage for the T = 6 tree attention path so cold KV blocks are fetched once per block instead
// of once per token. Read per launch.
inline bool w20_ctx_enabled() {
    const char* value = std::getenv("QWR_W20_CTX");
    return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

// ---------------------------------------------------------------------------------------------
// Geometry. These mirror qwr::dims (src/core/model_dims.h) and qwr::KvFormat so the engine can
// pass its own buffers without conversions.
// ---------------------------------------------------------------------------------------------
inline constexpr std::int32_t kQsaHeads       = 16;
inline constexpr std::int32_t kQsaKvHeads     = 2;
inline constexpr std::int32_t kQsaGroup       = kQsaHeads / kQsaKvHeads;  // 8 query heads / KV head
inline constexpr std::int32_t kQsaHeadDim     = 256;
inline constexpr std::int32_t kQsaQkvLd       = 9216;   // 16 heads * (256 query | 256 gate) + 2*2*256
inline constexpr std::int32_t kQsaKeyCol      = 8192;
inline constexpr std::int32_t kQsaValueCol    = 8704;
inline constexpr std::int32_t kQsaOutLd       = kQsaHeads * kQsaHeadDim;  // 4096
inline constexpr std::int32_t kQsaRotaryDim   = 64;
inline constexpr std::int32_t kIdxHeads       = 4;
inline constexpr std::int32_t kIdxDim         = 128;
inline constexpr std::int32_t kIdxLd          = (kIdxHeads + 1) * kIdxDim;  // 640
inline constexpr std::int32_t kIdxBlock       = 4;    // 4 tokens per indexer block
inline constexpr std::int32_t kIdxTopBlocks   = 512;  // selection budget
inline constexpr std::int32_t kIdxRing        = 16;
inline constexpr std::int32_t kIdxMaxBlocks   = 65536;  // 256K context: (262143 + 1) / 4
inline constexpr std::int32_t kQsaMaxKeys     = kIdxTopBlocks * kIdxBlock + kIdxBlock - 1;  // 2051
inline constexpr std::int32_t kQsaKvPageTokens = qwr::kKvPageTokens;  // 64
inline constexpr std::int32_t kQsaKvPageShift  = 6;
inline constexpr std::int32_t kQsaKvPageMask   = kQsaKvPageTokens - 1;
inline constexpr float kQsaNormEps            = 1e-6f;

static_assert(kQsaKvPageTokens == 64 && (1 << kQsaKvPageShift) == kQsaKvPageTokens);
static_assert(kQsaKvPageTokens == qwr::kKvPageTokens, "page size must match the frozen ABI");

// GGML Q4_0 block geometry.
inline constexpr std::int32_t kQ4_0BlockValues = 32;
inline constexpr std::int32_t kQ4_0BlockBytes  = 18;   // fp16 scale + 16 packed nibble bytes
inline constexpr std::int32_t kQ4_0HeadBlocks  = kQsaHeadDim / kQ4_0BlockValues;   // 8
inline constexpr std::int32_t kQ4_0HeadBytes   = kQ4_0HeadBlocks * kQ4_0BlockBytes;  // 144
inline constexpr std::int32_t kBf16HeadBytes   = kQsaHeadDim * 2;                    // 512

// Bytes per (token, KV head) row of one plane.
[[nodiscard]] constexpr std::int32_t qsa_kv_row_bytes(KvFormat format) noexcept {
    return format == KvFormat::BF16 ? kBf16HeadBytes : kQ4_0HeadBytes;
}

// Bytes per token per layer of K + V (both KV heads).
[[nodiscard]] constexpr std::size_t qsa_kv_bytes_per_token(KvFormat format) noexcept {
    switch (format) {
    case KvFormat::Q4_0:
        return 2u * 2u * static_cast<std::size_t>(kQ4_0HeadBytes);  // 576
    case KvFormat::K8V4:
        return 2u * 402u;  // 804 (ABI number; the ROCm QSA path rejects it)
    case KvFormat::K8V8:
        return 2u * 516u;  // 1032 (ABI number)
    case KvFormat::BF16:
        return 2u * 2u * static_cast<std::size_t>(kBf16HeadBytes);  // 2048
    }
    return 0;
}

// Bytes of one plane (K or V) of one layer: whole 64-token pages.
[[nodiscard]] constexpr std::size_t qsa_kv_page_bytes(KvFormat format) noexcept {
    return static_cast<std::size_t>(kQsaKvHeads) * kQsaKvPageTokens *
           static_cast<std::size_t>(qsa_kv_row_bytes(format));
}

[[nodiscard]] inline std::size_t qsa_kv_pages(int32_t capacity_tokens) noexcept {
    return static_cast<std::size_t>((capacity_tokens + kQsaKvPageTokens - 1) / kQsaKvPageTokens);
}

[[nodiscard]] inline std::size_t qsa_kv_layer_bytes(KvFormat format, int32_t capacity_tokens) noexcept {
    return qsa_kv_pages(capacity_tokens) * qsa_kv_page_bytes(format);
}

// ---------------------------------------------------------------------------------------------
// 0. Layer view of the paged cache.
//
// One plane is laid out [page][kv_head][64 tokens][row_bytes] and the page table is the identity:
// position p lives in page p >> 6 at page offset p & 63 (identical addressing to the verified
// paged_kv_address.cuh). The hot/cold split is one comparison: pages below `cold_pages` live in
// pinned host memory (`hipHostRegister`ed, zero-copy reads over PCIe), the rest live in VRAM. No
// kernel restructure is needed because QSA already gathers keys by explicit index.
//
// `hadamard` selects the optional fixed normalized Sylvester H256 rotation of K/V before the Q4_0
// quantizer (outliers spread over 256 dims instead of 32). When set, qsa_attention rotates the
// query and inverse-rotates the output, so the result is unchanged up to the quantizer error.
// ---------------------------------------------------------------------------------------------
struct QsaKvCache {
    KvFormat format                = KvFormat::Q4_0;
    std::int32_t capacity_tokens   = 0;  // multiple of 64
    std::int32_t cold_pages        = 0;  // pages [0, cold_pages) live in host memory
    std::int32_t hot_pages         = 0;  // pages [cold_pages, cold_pages + hot_pages)
    std::int32_t page_bytes        = 0;  // bytes of one plane page (18432 for Q4_0)
    std::int32_t row_bytes         = 0;  // bytes of one (token, kv head) row (144 for Q4_0)
    bool hadamard                  = false;
    const void* k_hot              = nullptr;
    const void* v_hot              = nullptr;
    const void* k_cold             = nullptr;
    const void* v_cold             = nullptr;
    // Tree staging rows (ORDER II FUTURA, `bool tree4` paths only; null on every other run).
    // The sibling slots of the T = 4 / T = 6 tree write their K/V here instead of at a sequence
    // position, so they cannot disturb the row slot 1 (their sibling, same position) already wrote.
    // Two rows per KV head per plane, laid out [staged_idx][kv_head][row_bytes] for K, then for V.
    // `ModelState` owns the backing store (row 0 = d0_b; row 1 = T = 6 d0_c).
    void* k_tree                   = nullptr;
    void* v_tree                   = nullptr;

    [[nodiscard]] constexpr std::int32_t pages() const noexcept { return cold_pages + hot_pages; }
    // Staged-index position of the tree row: one past the last real position.
    [[nodiscard]] constexpr std::int32_t tree_position() const noexcept { return capacity_tokens; }
};

// ---------------------------------------------------------------------------------------------
// 1. Query/key RMSNorm + RoPE.
// ---------------------------------------------------------------------------------------------
// qkv: bf16 [T][9216] (q_proj interleaved per head: query = cols h*512 .. h*512+255,
// gate = h*512+256 .. h*512+511; k = cols 8192..8703 as [2][256]; v = cols 8704..9215).
// q_norm/k_norm: FP32 [256] multipliers. Output q bf16 [T][16][256], k bf16 [T][2][256]:
//   x_n = bf16(x * rsqrt(mean(x^2) + 1e-6) * mult);  out = bf16(rope(x_n, positions[t])).
void qsa_qk_norm_rope(const qsa_bf16* qkv, const float* q_norm, const float* k_norm,
                      const std::int32_t* positions, std::int32_t tokens, qsa_bf16* q_out,
                      qsa_bf16* k_out, hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// 2. Paged KV append (Q4_0 packing, optional Hadamard; BF16 is a plain copy for validation).
// ---------------------------------------------------------------------------------------------
// k: bf16 [T][2][256] (ld 512); v: bf16 rows with v + t * v_ld + head * 256 (v_ld = 9216 to read
// in place from qkv). Writes token t's K/V at positions[t].
//
// `tree4` (ORDER II FUTURA, default OFF; native MTP 2-branch tree
// [slot0=root, slot1=d0_a, slot2=d1_a, slot3=d0_b] with T == 4): slots 0, 1, 2 land at
// positions[0..2] as usual and slot 3 lands at the staged index cache.tree_position() instead of
// its own position, because it shares slot 1's position (its sibling) and must not overwrite the
// row slot 1 wrote. qsa_commit_tree4 promotes the staged row when branch b is accepted. Every
// other width and the default tree4 == false path are unchanged.
void qsa_kv_append(const QsaKvCache& cache, const qsa_bf16* k, const qsa_bf16* v, std::int64_t v_ld,
                   const std::int32_t* positions, std::int32_t tokens, hipStream_t stream,
                   bool tree4 = false);

// Fused Q/K RMSNorm + RoPE + paged KV append: one workgroup per token, so the layer pays one
// launch instead of two. `k_scratch` is unused for Q4_0/BF16 (kept for the ABI). `tree4` stages the
// T = 4 tree's branch-b row exactly like qsa_kv_append.
void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const qsa_bf16* qkv, const float* q_norm,
                                const float* k_norm, const std::int32_t* positions,
                                std::int32_t tokens, qsa_bf16* q_out, qsa_bf16* k_scratch,
                                hipStream_t stream, bool tree4 = false);

// Same fused kernel over the three projection outputs directly (no packed qkv buffer):
// q is [T][q_ld] with head h's query at h * 2 * 256 (the gate follows it, read only by the
// attention kernel), k is [T][k_ld] with kv head h at h * 256, v likewise [T][v_ld].
// k_out may be null (the paged cache is the only consumer of the normalized key). `tree4` stages
// the T = 4 tree's branch-b row exactly like qsa_kv_append.
void qsa_qk_norm_rope_kv_append_split(const QsaKvCache& cache, const qsa_bf16* q,
                                      std::int32_t q_ld, const qsa_bf16* k, std::int32_t k_ld,
                                      const qsa_bf16* v, std::int32_t v_ld, const float* q_norm,
                                      const float* k_norm, const std::int32_t* positions,
                                      std::int32_t tokens, qsa_bf16* q_out, qsa_bf16* k_out,
                                      hipStream_t stream, bool tree4 = false);
// Dense-context fused variant: norm/RoPE/append plus the pooled block-key/ring update in one launch.
void qsa_qk_norm_rope_kv_append_split_dense(
    const QsaKvCache& cache, const qsa_bf16* q, std::int32_t q_ld, const qsa_bf16* k,
    std::int32_t k_ld, const qsa_bf16* v, std::int32_t v_ld, const float* q_norm,
    const float* k_norm, const std::int32_t* positions, std::int32_t tokens, qsa_bf16* q_out,
    qsa_bf16* k_out, hipStream_t stream, bool tree4, const qsa_bf16* idx,
    const float* idx_k_norm, qsa_bf16* ring, qsa_bf16* block_keys, std::int32_t idx_tokens);

// Promotes the staged T = 4 tree row: when *branch_mode_dev == 1 the row staged at
// cache.tree_position() (slot d0_b) is copied to position pos0_dev[0] + 1, i.e. the branch-b child
// takes slot d0_a's place in the committed sequence; *branch_mode_dev == 0 (chain d0_a -> d1_a was
// accepted) is a no-op. Both inputs are device scalars, so the promotion stays graph-capturable.
// The sibling may complete a block itself. Promote its raw and pooled key
// alongside the main KV if indexer_prepare_tree4 staged them.
void qsa_commit_tree4(QsaKvCache& kv, const std::int32_t* pos0_dev,
                      const std::int32_t* branch_mode_dev, hipStream_t stream,
                      qsa_bf16* ring = nullptr, qsa_bf16* block_keys = nullptr);

bool indexer_tree4_enabled();
void indexer_prepare_tree4(const qsa_bf16* idx, const std::int32_t* positions,
                           const float* q_norm, const float* k_norm, qsa_bf16* ring,
                           qsa_bf16* block_keys, qsa_bf16* q_idx, hipStream_t stream);
void indexer_prepare_tree4_alias(const qsa_bf16* idx, const std::int32_t* positions,
                                 const float* q_norm, const float* k_norm, qsa_bf16* ring,
                                 qsa_bf16* block_keys, qsa_bf16* q_idx, hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// 3. Indexer prepare.
// ---------------------------------------------------------------------------------------------
// Per-layer indexer state:
//   ring        bf16 [16][128]          raw key of position p at slot p % 16
//   block_keys  bf16 [max_blocks][128]  block b = RoPE(k_norm(bf16(mean_fp32(raw[4b..4b+3]))), 4b)
// Nothing is zero-initialized: every slot is written before it is read.
[[nodiscard]] constexpr std::size_t indexer_state_bytes(std::int32_t capacity_tokens) noexcept {
    const std::size_t blocks = static_cast<std::size_t>(capacity_tokens + kIdxBlock - 1) / kIdxBlock;
    return (static_cast<std::size_t>(kIdxRing) + blocks) * kIdxDim * sizeof(qsa_bf16);
}

// idx: bf16 [T][640] = 4 query heads x 128 | raw key x 128. q_norm/k_norm: FP32 [128].
// Outputs q_idx bf16 [T][4][128] = bf16(rope(bf16(rmsnorm(q_h) * q_norm), positions[t])).
// For every position p in the batch with p % 4 == 3, writes block_keys[p / 4]; raw keys of in-batch
// positions come from `idx`, earlier ones from the ring. Afterwards the ring holds the raw keys of
// the batch's last min(T, 16) positions.
void indexer_prepare(const qsa_bf16* idx, const std::int32_t* positions, std::int32_t tokens,
                     const float* q_norm, const float* k_norm, qsa_bf16* ring, qsa_bf16* block_keys,
                     qsa_bf16* q_idx, hipStream_t stream);
// Dense-context form: maintains block_keys and the ring only (caller skips indexer_score_topk).
void indexer_prepare_dense(const qsa_bf16* idx, const std::int32_t* positions, std::int32_t tokens,
                           const float* k_norm, qsa_bf16* ring, qsa_bf16* block_keys,
                           hipStream_t stream);

// Rollback safety of a verify batch (see qsa/indexer.cu): a batch of T tokens at positions
// p0..p0+T-1 may commit any n >= 1 of them and stay correct for every later batch when T <= 14,
// because the ring is only read for positions in [4*floor((p0+n)/4), p0+n), i.e. at most 3 back.
inline constexpr std::int32_t kIdxRollbackSafeTokens = kIdxRing - 2;  // 14

[[nodiscard]] constexpr bool indexer_rollback_safe(std::int32_t tokens,
                                                   std::int32_t /*first_position*/) noexcept {
    return tokens >= 1 && tokens <= kIdxRollbackSafeTokens;
}

// ---------------------------------------------------------------------------------------------
// 4. Indexer score + top-k.
// ---------------------------------------------------------------------------------------------
// For query t at position p: nb = (p + 1) / 4 complete blocks; score_b = sum_h relu(q_h . k_b)
// / sqrt(128) (FP32, from bf16 inputs); select the top min(512, nb) blocks (exact ties -> lower
// block id), written sorted ascending to selected[t][0 .. counts[t]) (int32 [T][512]).
// When nb <= 512 every block is selected (dense; scores are not computed): selected = 0..nb-1.
// `max_blocks` is a host bound >= nb of every query in the call. Selection is exact: a sampled
// threshold compacts the candidates, with a full radix-select fallback when sampling misjudges the
// threshold or nb > 65536 (contexts above 256K).
[[nodiscard]] std::size_t indexer_score_workspace_bytes(std::int32_t tokens, std::int32_t max_blocks);

// `tree6_siblings` (QWR_W20_QSA6, default OFF; T == 6 tree only): rows 4 and 5 are the two
// siblings of row 1 and share its rotated indexer query (row 1 of q_idx) and position, so their
// score/selection is bit-identical to row 1's. Only rows 0..3 are scored and selected, then
// selected/counts rows 4 and 5 are copied from row 1.
// `tree6_ctx` (QWR_W20_CTX, default OFF; T == 6 tree only): same four-row alias plus the grouped
// shared block-key scan in indexer_score_topk (exact same FP32 dot order per row).
void indexer_score_topk(const qsa_bf16* q_idx, const qsa_bf16* block_keys,
                        const std::int32_t* positions, std::int32_t tokens, std::int32_t max_blocks,
                        void* workspace, std::size_t workspace_bytes, std::int32_t* selected,
                        std::int32_t* counts, hipStream_t stream,
                        const qsa_bf16* tree_ring = nullptr, bool tree6_siblings = false,
                        bool tree6_ctx = false);

// ---------------------------------------------------------------------------------------------
// 5. Sparse attention.
// ---------------------------------------------------------------------------------------------
// Query t at position p attends to the keys of its selected blocks (4 tokens each) plus the tail
// [4*nb, p] (dense: all of 0..p when nb <= 512), at most 2051 keys. One workgroup per
// (token, KV head, split); the workgroup's 8 waves own the 8 query heads of that KV head. Keys are
// gathered from the paged cache in 24-key chunks (split/decode path) or 32-key chunks (the prefill
// path, see qsa_attention_prefill_kernel) and dequantized to FP32 with an FP32 online softmax
// (scale 1/16) and register PV accumulation. Output:
//   out[t][h*256 + d] = bf16(attn * sigmoid(gate)), gate = qkv cols h*512 + 256 + d (ld 9216).
// `gate_ld` overrides the row stride of `qkv` (9216 for the packed buffer, 8192 when the gate is
// read straight from the q projection output); the gate column is always h*512 + 256 + d.
// For small T the key range is split across qsa_attention_splits(T) workgroups with an FP32 merge.
// At T = 2..8 the rows of a verify batch share their selected blocks: a union pass stages those
// blocks' K/V rows once into VRAM (workspace) before the split kernel reads them, so the cold KV
// tier is fetched once per block instead of once per row. Only used when the cache has a cold tier
// (with every page hot the L2 already dedups the repeats) and Q4_0. Set QWR_QSA_UNION=0 to bypass.
// QWR_W20_CTX=1 also enables it for the T = 6 tree path (QWR_W20_CTX selects the union even when
// QWR_QSA_UNION is unset; the union map covers up to 512K context = 131072 blocks).
//
// `tree4` (ORDER II FUTURA, default OFF; T == 4 tree rows, see qsa_kv_append): slot 3 is the
// branch-b sibling of slot 1 and sits at the same position, so it must not read the row slot 1
// wrote there. Row 3 therefore attends to the cache keys [0, positions[3]) plus the staged row at
// cache.tree_position(): its key list is the one of position positions[3] - 1 with the staged row
// appended as the last key, i.e. exactly "0..p0 plus its own key", and the cache rows at
// positions[3] (slot 1) and positions[3] + 1 (slot 2) are masked out. Rows 0..2 are untouched.
// Requires the split path (tokens == 4 always takes it) and cache.k_tree / cache.v_tree.
[[nodiscard]] std::int32_t qsa_attention_splits(std::int32_t tokens);
[[nodiscard]] std::size_t qsa_attention_workspace_bytes(std::int32_t max_tokens);

void qsa_attention(const QsaKvCache& cache, const qsa_bf16* q, const qsa_bf16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t tokens, void* workspace,
                   std::size_t workspace_bytes, qsa_bf16* out, hipStream_t stream,
                   std::int32_t gate_ld = kQsaQkvLd, bool tree4 = false);

// Validation variant: identical math, FP32 output (post-gate) with no final BF16 rounding. Used by
// tests/test_qsa.cpp to compare against an FP64 CPU oracle at 1e-4 relative rms.
void qsa_attention_f32(const QsaKvCache& cache, const qsa_bf16* q, const qsa_bf16* qkv,
                       const std::int32_t* positions, const std::int32_t* selected,
                       const std::int32_t* counts, std::int32_t tokens, void* workspace,
                       std::size_t workspace_bytes, float* out, hipStream_t stream,
                       std::int32_t gate_ld = kQsaQkvLd);

}  // namespace qwr::kernels
