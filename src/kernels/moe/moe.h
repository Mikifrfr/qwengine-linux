#pragma once
// GPU-resident ggml-quantized Mixture-of-Experts kernels for Qwen4-35B-A3B.
// Q4 blueprint §3.5.3 (decode) and §5.7 QR3 (prefill); geometry follows the NVFP4 originals.
//
//   256 routed experts, top-8 softmax-renormalized routing, hidden = 2048, inter = 512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])            (FP32; router_ld may be 257)
//   top-8 over router_logits[t][0..255]                 (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_j p_{e_j}                      (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x))
//          + sigmoid(shared_logit[t]) * y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                         (4-stream GR residual write)
//
// Expert weights are the GGUF block quants, expert-major (Q4 §2.3.2):
//   gate  [E][I][H]  (rows = I, reduction = H)   IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / Q4_K
//   up    [E][I][H]  (rows = I, reduction = H)   same
//   down  [E][H][I]  (rows = H, reduction = I)   same
// i.e. `gate + e*gate_expert_bytes + row*gate_row_bytes` is one output row.
//
// Decode/verify (1 <= T <= 16) is 4 launches per layer (route, dedup, gate/up, down+combine), all
// hipGraph-capture safe (no allocation, no synchronisation, no host round trip):
//   moe_route_decode  -> idx/wts/shared gate + q8_1 activations (1 warp/token) and the
//                        unique-expert work list (1 warp, deterministic, no atomics)
//   moe_up_decode     -> fused gate+up+SwiGLU, one weight decode per unique expert per step
//   moe_down_combine_decode -> fused down+combine+shared-expert+4-stream GR write
//
// Slot-mask dedup: a token may route to the same expert only once (top-k is over distinct
// experts), but different tokens of a verify step often share experts. `moe_route_decode`
// builds (unique expert, slot mask) pairs; the expert kernels then decode each unique expert
// weight row exactly once and dot it against every token of the mask. A mask is
// `kMoeMaskWords` uint64 words, one 8-bit byte per token (word w holds tokens 8w..8w+7); the
// old single uint64 covered only slots 0..63 and silently dropped tokens 8..15.

#include "core/model_dims.h"
#include "io/gguf.h"
#include "kernels/moe/moe_quant.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

inline constexpr std::int32_t kMoeHidden    = 2048;
inline constexpr std::int32_t kMoeInter     = 512;
inline constexpr std::int32_t kMoeExperts   = 256;
inline constexpr std::int32_t kMoeTopK      = 8;
inline constexpr std::int32_t kMoeMaxTokens = 16;                        // verify width
inline constexpr std::int32_t kMoeSlots     = kMoeMaxTokens * kMoeTopK;  // 128
inline constexpr std::int32_t kMoeMaskWords = kMoeMaxTokens / 8;         // 2 words of 8 slots
static_assert(kMoeMaxTokens % 8 == 0, "moe: one mask word per 8 tokens");
static_assert(kMoeSlots == 8 * kMoeMaskWords * kMoeTopK, "moe: slot/mask geometry");
inline constexpr std::int32_t kMoeXqBlocks  = kMoeHidden / 32;           // 64 per token
inline constexpr std::int32_t kMoeActBlocks = kMoeInter / 32;            // 16 per slot
inline constexpr std::int32_t kMoeStreams   = 4;                         // GR residual streams
inline constexpr std::int32_t kMoeStreamHidden = kMoeStreams * kMoeHidden;

// Compiled against the authoritative model dimensions (QR1 core/model_dims.h).
static_assert(kMoeHidden == dims::kHidden, "moe: hidden mismatch");
static_assert(kMoeInter == dims::kExpertInter, "moe: inter mismatch");
static_assert(kMoeExperts == dims::kExperts, "moe: expert count mismatch");
static_assert(kMoeTopK == dims::kTopK, "moe: top-k mismatch");
static_assert(kMoeMaxTokens == dims::kMaxStepTokens, "moe: verify width mismatch");
static_assert(kMoeStreams == dims::kStreams, "moe: GR stream count mismatch");
static_assert(kMoeStreamHidden == dims::kStreamHidden, "moe: GR stride mismatch");

// ------------------------------------------------------------------------------- expert binding
struct IqExperts {
    const std::uint8_t* gate = nullptr;  // [E][I][H]
    const std::uint8_t* up   = nullptr;  // [E][I][H]
    const std::uint8_t* down = nullptr;  // [E][H][I]
    io::GgmlType gate_type = io::GgmlType::IQ2_XXS;
    io::GgmlType up_type   = io::GgmlType::IQ2_XXS;
    io::GgmlType down_type = io::GgmlType::IQ2_XXS;
    std::uint32_t gate_row_bytes    = 0;  // bytes per output row  (H/b * block)
    std::uint32_t up_row_bytes      = 0;
    std::uint32_t down_row_bytes    = 0;
    std::uint32_t gate_expert_bytes = 0;  // = kMoeInter * gate_row_bytes
    std::uint32_t up_expert_bytes   = 0;
    std::uint32_t down_expert_bytes = 0;  // = kMoeHidden * down_row_bytes
};

// ------------------------------------------------------------------------------------ decode
// One workspace per model layer (or one shared, since the kernels are per-layer re-entrant).
struct MoeDecodeWorkspace {
    std::int32_t* idx       = nullptr;  // [16][8]  expert ids, token-major slots
    float* wts              = nullptr;  // [16][8]  renormalized routing weights
    std::uint16_t* act      = nullptr;  // [16][8][512] SwiGLU output, bf16 bit patterns
    float* sh_gate          = nullptr;  // [16]     sigmoid(shared-expert gate logit)
    MoeQ8_1* xq             = nullptr;  // [16][64] q8_1 quantized MoE input rows
    std::int32_t* uniq      = nullptr;  // [128]    unique expert ids of this step
    std::uint64_t* uniq_mask = nullptr; // [128][2] slot mask words per unique expert
    std::int32_t* uniq_n    = nullptr;  // [1]      number of unique experts
};

std::size_t moe_decode_workspace_bytes();
MoeDecodeWorkspace make_moe_decode_workspace(void* base);  // 256-byte aligned regions

// Router + activation quantization + dedup work list. 1 warp per token.
// `router_logits` is [M][router_ld]; the shared-expert gate logit is either `shared_logits[t]`
// (when non-null) or column `kMoeExperts` of the router row (router_ld >= 257), matching the
// upstream fused router GEMV. With neither, sh_gate = 1.
void moe_route_decode(const float* router_logits, std::int32_t router_ld,
                      const float* shared_logits, const std::uint16_t* x_bf16, std::int32_t M,
                      const MoeDecodeWorkspace& ws, bool pdl, hipStream_t stream);

// Fused gate/up/SwiGLU for every unique expert of the step.
void moe_up_decode(std::int32_t M, const IqExperts& experts, const MoeDecodeWorkspace& ws,
                   bool pdl, hipStream_t stream);

// Fused down + weighted combine + shared expert + 4-stream GR residual write into X.
void moe_down_combine_decode(std::int32_t M, const IqExperts& experts, const float* y_shared,
                             const float* inj, float* X, const MoeDecodeWorkspace& ws,
                             bool pdl, hipStream_t stream);

// ----------------------------------------------------------------------------------- prefill
// Eager prefill up to 512 tokens: router, expert-grouped work list, grouped gate/up matmul,
// grouped down matmul, combine. `act` and `down` are bf16 (bit patterns).
inline constexpr std::int32_t kMoePrefillTileTokens = 16;

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    std::int32_t* pair_token = nullptr;  // [T * 8]  token of expert-grouped pair
    std::int32_t* pair_dst   = nullptr;  // [T * 8]  slot index (t*8+k) of that pair
    std::uint16_t* act       = nullptr;  // [T * 8][512] bf16
    std::uint16_t* down      = nullptr;  // [T * 8][2048] bf16, scattered to slot order
    float* sh_gate           = nullptr;  // [T]
    int4* tiles             = nullptr;  // [max_tiles] {expert, pair_begin, count, 0}
};

constexpr std::int32_t moe_prefill_max_tiles(std::int32_t max_tokens) {
    return kMoeExperts + (max_tokens * kMoeTopK + kMoePrefillTileTokens - 1) /
                             kMoePrefillTileTokens;
}

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

// Routing only (idx/wts/sh_gate), shared by the GGUF and EXL3 prefill paths. `counts` is a
// 256-entry scratch buffer (zeroed internally); `router_ld` >= 256.
void moe_route_prefill(const float* router_logits, std::int32_t router_ld,
                       const float* shared_logits, std::int32_t T, std::int32_t* idx, float* wts,
                       float* sh_gate, std::int32_t* counts, hipStream_t stream);

// Decode routing: the same top-k kernel without the per-layer `counts` memset/atomics (the decode
// path never consumes the expert histogram). Bit-identical idx/wts/sh_gate; one launch instead of
// two graph nodes per layer.
void moe_route_topk(const float* router_logits, std::int32_t router_ld,
                    const float* shared_logits, std::int32_t T, std::int32_t* idx, float* wts,
                    float* sh_gate, hipStream_t stream);

void moe_prefill(const std::uint16_t* x_bf16, const float* router_logits, std::int32_t router_ld,
                 const float* shared_logits, std::int32_t T, const IqExperts& experts,
                 const float* y_shared, const float* inj, float* X,
                 const MoePrefillWorkspace& ws, bool pdl, hipStream_t stream);

}  // namespace qwr::kernels
