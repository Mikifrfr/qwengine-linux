#pragma once

// Gated DeltaNet (GDN) kernels for the 30 linear-attention layers of Qwen4-35B-A3B (qwen4exp).
//
// Per-layer data flow (T = tokens of the step/chunk, every buffer token-major):
//   qkvz  BF16 [T][12288] = q(2048) | k(2048) | v(4096) | z(4096)   (GGUF `ssm_qkvz` row layout)
//   ab    FP32 [T][64]    = beta(32) | alpha(32)                   (GGUF `ssm_beta_alpha` rows)
//   conv:     conv_out BF16 [T][8192] = silu(causal depthwise conv4(qkvz[:, 0:8192]))
//             weight F32 [8192][4] channel-major, tap 0 oldest (GGUF `ssm_conv1d`, tap fastest),
//             history BF16 [3][8192] oldest first.
//   gating:   g[t][h]    = ssm_a[h] * softplus(alpha[t][h] + dt_bias[h])   (ssm_a is the GGUF
//                         tensor, i.e. the already negated / exponentiated -exp(A_log) form the
//                         graph multiplies by; the kernel applies no extra exp)
//             beta[t][h] = sigmoid(beta_logit)
//   core:     q = conv_out[:, 0:2048], k = conv_out[:, 2048:4096], v = conv_out[:, 4096:8192]
//             are read in place (row stride 8192, no copies); q/k are L2-normalized
//             (x * rsqrt(sum x^2 + 1e-6)) per 128-wide head, value head h uses q/k head h/2,
//             S = S*exp(g); delta = beta*(v - S k); S += delta k^T; o = (S q) / sqrt(128).
//             Output core BF16 [T][4096]; state FP32 [32][128 v][128 k] per layer.
//   out_norm: out[t][h*128+d] = bf16(bf16(core*rsqrt(mean_h(core^2)+1e-6)) * w[d] * sigmoid(z)).
//
// Decode paths (HIP-graph capturable; no kernel here allocates or synchronizes):
//   * plain T=1 step:   gdn_conv_decode + gdn_gating + gdn_recurrent_decode update the state of
//                       control->source_slot in place.
//   * verify step T<=16: gdn_conv_record + gdn_recurrent_record leave every state untouched and
//                       write per-column records; after acceptance, gdn_fold (one launch, all 30
//                       layers) replays control->commit records from control->source_slot into
//                       control->destination_slot. Records + fold are bit-identical to `commit`
//                       sequential plain T=1 steps (state, conv history and outputs).
//   * gdn_swap_slots flips source/destination for ping-pong state slots (the fold is also correct
//     with source == destination).
//
// Prefill paths (eager; host scalars are read at launch): gdn_conv_prefill and gdn_prefill
// (chunked WY form for the leading T - T%64 tokens, chunk 64, then a recurrent tail; any T >= 1).
//
// Capture-time constants: tensor pointers, `layer`, `tokens` (the graph width) and the pool
// geometry. Dynamic per-replay values are read from the device-resident GdnStepControl
// (source/destination slot, commit count), so one graph replays for any accepted prefix.

#include "core/model_dims.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

namespace gdn_dims {
inline constexpr std::int32_t kLayers       = dims::kGdnLayers;        // 30
inline constexpr std::int32_t kQkHeads      = dims::kGdnQkHeads;       // 16
inline constexpr std::int32_t kValueHeads   = dims::kGdnValueHeads;    // 32
inline constexpr std::int32_t kHeadDim      = dims::kGdnHeadDim;       // 128
inline constexpr std::int32_t kKeyDim       = dims::kGdnKeyDim;        // 2048
inline constexpr std::int32_t kValueDim     = dims::kGdnValueDim;      // 4096
inline constexpr std::int32_t kConvChannels = dims::kGdnConvChannels;  // 8192
inline constexpr std::int32_t kConvWidth    = dims::kGdnConvWidth;     // 4
inline constexpr std::int32_t kConvHistory  = kConvWidth - 1;          // 3
inline constexpr std::int32_t kQkvzLd       = dims::kGdnQkvzRows;      // 12288
inline constexpr std::int32_t kZOffset      = kConvChannels;           // 8192
inline constexpr std::int32_t kAbLd         = 2 * kValueHeads;         // 64
inline constexpr std::int32_t kBetaOffset   = 0;                       // ab columns 0..31
inline constexpr std::int32_t kAlphaOffset  = kValueHeads;             // ab columns 32..63
inline constexpr std::int32_t kMaxRecordWidth = 16;                    // verify width
inline constexpr std::int32_t kChunk          = 64;                    // WY prefill chunk
inline constexpr std::size_t kRecurrentLayerElems =
    static_cast<std::size_t>(kValueHeads) * kHeadDim * kHeadDim;        // 524288 f32 = 2 MiB
inline constexpr std::size_t kConvLayerElems =
    static_cast<std::size_t>(kConvHistory) * kConvChannels;             // 24576 bf16 = 48 KiB
}  // namespace gdn_dims

// ---------------------------------------------------------------------------------------------
// State pool: `slots` complete GDN state images (all 30 layers). Slot-major so one slot is two
// contiguous ranges (snapshots copy a slot with two memcpys):
//   recurrent FP32 [slots][30][32][128 v][128 k]   (2 MiB per layer, 60 MiB per slot)
//   conv      BF16 [slots][30][3][8192]            (48 KiB per layer, 1.4 MiB per slot)
// ---------------------------------------------------------------------------------------------
struct GdnStatePool {
    float* recurrent      = nullptr;
    hip_bfloat16* conv    = nullptr;
    std::int32_t slots    = 0;
};

std::size_t gdn_state_pool_bytes(std::int32_t slots);
std::size_t gdn_state_slot_recurrent_bytes();
std::size_t gdn_state_slot_conv_bytes();
GdnStatePool gdn_state_pool_bind(void* backing, std::size_t backing_bytes, std::int32_t slots);
float* gdn_recurrent_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);
hip_bfloat16* gdn_conv_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);

// Device-resident per-step control, read by the decode kernels at graph replay.
struct alignas(16) GdnStepControl {
    std::int32_t source_slot;       // committed state at the start of the step
    std::int32_t destination_slot;  // fold output (may equal source_slot)
    std::int32_t commit;            // columns the fold commits (clamped to [0, record width])
    std::int32_t reserved;
};

// ---------------------------------------------------------------------------------------------
// Verify records for all 30 layers, width capacity 16 (column index = layer * 16 + t):
//   conv  BF16 [30][16][8192]   raw conv inputs x[t] (qkvz columns 0..8191)
//   key   BF16 [30][16][2048]   raw (unnormalized) keys
//   value BF16 [30][16][4096]
//   gate  FP32 [30][16][32][2]  {g, beta}
// ---------------------------------------------------------------------------------------------
struct GdnRecords {
    hip_bfloat16* conv  = nullptr;
    hip_bfloat16* key   = nullptr;
    hip_bfloat16* value = nullptr;
    float* gate         = nullptr;
};

std::size_t gdn_records_bytes();
GdnRecords gdn_records_bind(void* backing, std::size_t backing_bytes);

// ---------------------------------------------------------------------------------------------
// Convolution. `qkvz` points at row 0 of the projection output (row stride 12288); only columns
// 0..8191 are read. conv_out is BF16 [T][8192]. conv_w is F32 [8192][4], tap 0 oldest.
// ---------------------------------------------------------------------------------------------
void gdn_conv_decode(const hip_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control,
                     hip_bfloat16* conv_out, hipStream_t stream);

// T = 1..16 verify columns from (control->source_slot, layer); no state write. Writes conv_out and
// the layer's conv record columns 0..T-1.
void gdn_conv_record(const hip_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, hip_bfloat16* conv_out, hipStream_t stream);

// Prefill (eager), any T >= 1: reads history `state_in`, writes conv_out and the trailing history
// to `state_out` (may alias state_in).
void gdn_conv_prefill(const hip_bfloat16* qkvz, const float* conv_w, const hip_bfloat16* state_in,
                      hip_bfloat16* state_out, hip_bfloat16* conv_out, std::int32_t tokens,
                      hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gating: ab FP32 [T][64] -> g, beta FP32 [T][32]. ssm_a, dt_bias F32 [32].
// ---------------------------------------------------------------------------------------------
void gdn_gating(const float* ab, const float* ssm_a, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// Recurrence. conv_out BF16 [T][8192] supplies q/k/v; g/beta FP32 [T][32]; core BF16 [T][4096].
// ---------------------------------------------------------------------------------------------
void gdn_recurrent_decode(const hip_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, hip_bfloat16* core, hipStream_t stream);

// T = 1..16 verify columns from (control->source_slot, layer); no state write. Column t's output
// is bit-identical to t+1 sequential gdn_recurrent_decode steps. Writes the layer's key / value /
// gate records.
void gdn_recurrent_record(const hip_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, hip_bfloat16* core, hipStream_t stream);

// QWR_W12_MB_ATTN_GDN_T8=1 (default OFF, T = 2..8): one fused launch that replaces the
// gdn_conv_record + gdn_gating + gdn_recurrent_record prologue of a verify layer. Each CTA computes
// the conv columns it owns, the gate of its value head, and then keeps its [16 v][128 k] state tile
// in registers while it steps every column, so the state is read once and conv_out / g / beta are
// never materialised. Writes the same conv / key / value / gate record planes (and core) with the
// same values as the three-launch path, so gdn_fold is unchanged. `ab` is the raw ssm_beta_alpha
// projection [T][64]; `tokens` is 2..16.
//
// `tree4` (ORDER II FUTURA, default OFF; requires tokens == 4) records the native MTP 2-branch tree
// [slot0 = root, slot1 = d0_a, slot2 = d1_a, slot3 = d0_b] instead of a linear chain: column 0
// advances the state, columns 1 and 2 continue from the state after column 0 (chain a), and column
// 3 is re-started from the saved state after column 0, so it never sees column 1 or 2. The saved
// tile lives in registers (16 floats per lane), so the whole tree still costs one launch and reads
// the state once. All four columns are recorded exactly like a chain round (the planes are inputs
// only), only `core` differs for column 3: it is the branch-b output.
void gdn_verify_fused(const hip_bfloat16* qkvz, const float* conv_w, const float* ab,
                      const float* ssm_a, const float* dt_bias, const GdnStatePool& pool,
                      std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                      std::int32_t tokens, hip_bfloat16* core, hipStream_t stream,
                      bool tree4 = false);

// One launch for all 30 layers: replays record columns [0, commit) from the source slot into the
// destination slot (recurrent state, and conv history = tail3(old history || conv record)).
// commit = 0 copies the source image. `width` is the record width of the step (1..16). `ctas` > 0
// runs that many CTAs, each sweeping its share of the (head, layer, state tile) tiles, for a
// background launch that leaves most CUs to concurrent work; 0 launches one CTA per tile. The
// result does not depend on it.
void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, hipStream_t stream, std::int32_t ctas = 0,
              std::int32_t layer_begin = 0, std::int32_t layer_end = gdn_dims::kLayers);

// Swaps control->source_slot and control->destination_slot (single-thread kernel).
void gdn_swap_slots(GdnStepControl* control, hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// ORDER II FUTURA: the T = 4 2-branch tree fold.
//
// Commits one verify round of the native MTP tree [slot0 = root, slot1 = d0_a, slot2 = d1_a,
// slot3 = d0_b] (a round recorded with gdn_verify_fused(..., tree4 = true)):
//   *branch_mode_dev == 0  columns [0, *commit_count_dev), bit-identical to gdn_fold for the same
//                          commit count (chain root -> d0_a -> d1_a was accepted).
//   *branch_mode_dev == 1  columns 0 then 3 (root, then the branch-b child): every column-1 and
//                          column-2 record is dropped, so the sequence continues at "root, d0_b".
// The conv history is rebuilt as tail3(history || committed conv columns), exactly like gdn_fold.
// `state` is the GDN state pool's recurrent base (slot 0, the engine's single slot; the conv pool
// follows it at the documented 256-byte aligned offset of gdn_state_pool_bind), and the fold runs in
// place, like a gdn_fold with source_slot == destination_slot.
//
// Both the accepted count and the branch mode are device scalars, so the fold is HIP-graph
// capturable and one graph replays for either branch. Nothing else changes: with tree4 unused the
// master gdn_fold path is untouched.
void gdn_fold_tree4(float* state, const GdnRecords& rec, const std::int32_t* commit_count_dev,
                    const std::int32_t* branch_mode_dev, hipStream_t stream,
                    std::int32_t width = 4, std::int32_t ctas = 0);

// Slot-explicit form of the same fold (multi-slot pools / ping-pong slots), same arithmetic.
// `width` is the record width of the round (4 for the tree).
void gdn_fold_tree4(const GdnStatePool& pool, std::int32_t source_slot,
                    std::int32_t destination_slot, const GdnRecords& rec,
                    const std::int32_t* commit_count_dev, const std::int32_t* branch_mode_dev,
                    std::int32_t width, hipStream_t stream, std::int32_t ctas = 0);

// Prefill recurrence (eager), any T >= 1: chunked WY form (chunk 64) over the leading T - T%64
// tokens with FP32 intermediates and FP32 FMA throughout, recurrent kernel for the tail.
// state_in/state_out are one layer's FP32 [32][128][128] (may alias). Workspace ~74 KiB per
// token for T >= 64, 0 below.
std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens);
void gdn_prefill(const hip_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, hip_bfloat16* core, std::int32_t tokens,
                 void* workspace, std::size_t workspace_bytes, hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gated output norm. core BF16 [T][4096]; z = qkvz + 8192 with row stride z_ld (12288); w F32
// [128] (plain weight, not 1+w); out BF16 [T][4096] (may not alias core).
// ---------------------------------------------------------------------------------------------
void gdn_out_norm(const hip_bfloat16* core, const hip_bfloat16* z, std::int32_t z_ld,
                  const float* w, hip_bfloat16* out, std::int32_t tokens, hipStream_t stream);

// QWR_SUP12_GDN_NORM_ROT=1 (default OFF): fuses gdn_out_norm + EXL3 rot_rows(w.out.suh) into one
// launch across all 30 GDN layers (-30 launches/rd, zero ws.normed global round-trip).
void gdn_out_norm_rot_exl3(const hip_bfloat16* core, const hip_bfloat16* z, std::int32_t z_ld,
                           const float* w, const void* out_suh, std::uint16_t* xr_out,
                           std::int32_t tokens, hipStream_t stream);

}  // namespace qwr::kernels
