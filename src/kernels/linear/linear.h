// Dense projections over GGUF block-quantized weights (Q4 2.2: the GGUF blocks ARE the compute
// format, so there is no dequantize-at-load step).
//
// Every projection is `out = epilogue(x [T][k] . W[n][k]^T)` with one of the seven fused
// epilogues linear_output.cuh carries. Paths:
//   T = 1        one warp-row GEMV, exact dp4a dots (dot_chunk)
//   T = 2..8     batched GEMV: each weight chunk is decoded once and dotted against all rows
//   T >= 9       dequantize-to-BF16 tiles + 16x16x16 WMMA GEMM, FP32 accumulate
// All paths reduce in a fixed order, never allocate and never synchronize, so they are
// deterministic and HIP-graph capturable.
#pragma once

#include "kernels/common/ggml_types.h"
#include "kernels/common/gpu_types.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

using GgmlType = ggml::GgmlType;

// One quantized matrix view. `data` points at the first byte of row 0; `row_bytes` is bytes per
// output row (for 3-D expert tensors the caller passes the per-expert slice base).
struct QWeight {
    const void* data        = nullptr;
    GgmlType type           = GgmlType::F32;
    std::int32_t n          = 0;  // output rows
    std::int32_t k          = 0;  // reduction (innermost)
    std::uint32_t row_bytes = 0;
    const float* f32        = nullptr;      // alias when type == F32
    const Bf16* bf16        = nullptr;      // alias when type == BF16
};

enum class LinearEpilogue : std::uint8_t {
    StoreBf16,
    StoreF32,
    GrWrite,
    SwiGlu,
    SharedScale,
    SiluQuarter,
    GrMix,
    // Draft-only: emit the exact per-128-column top-16 keys instead of the dense row. Used by the
    // DFlash draft head so the 166k-vocabulary logits never touch memory; linear_q() never sees it.
    TopKTiles,
};

const char* linear_epilogue_name(LinearEpilogue epilogue);

// Output side of one projection. Fields not used by `kind` are ignored.
struct LinearEpilogueParams {
    LinearEpilogue kind = LinearEpilogue::StoreBf16;
    // StoreBf16 / SwiGlu / SiluQuarter / GrMix: Bf16*; StoreF32 / SharedScale: float*;
    // GrWrite: the FP32 residual streams X [T][4][n] updated in place.
    void* out               = nullptr;
    const float* inj        = nullptr;  // GrWrite: FP32 [T][4]
    const float* gate_logit = nullptr;  // SharedScale: gate_logit[t * gate_stride]
    std::int32_t gate_stride = 0;
    const Bf16* xn = nullptr;  // GrMix: BF16 [T][4 * n / 4]
    // Optional row stride for the elementwise stores (0 = the weight's n). Used when the output
    // is a column slice of a wider row, e.g. EXL3's split GDN qkv/z into the 12288-row buffer.
    std::int32_t out_ld = 0;
};

inline LinearEpilogueParams linear_store_bf16(Bf16* out) {
    return {LinearEpilogue::StoreBf16, out};
}
inline LinearEpilogueParams linear_store_f32(float* out) { return {LinearEpilogue::StoreF32, out}; }
inline LinearEpilogueParams linear_gr_write(float* x, const float* inj) {
    return {LinearEpilogue::GrWrite, x, inj};
}
inline LinearEpilogueParams linear_swiglu(Bf16* h) {
    return {LinearEpilogue::SwiGlu, h};
}
inline LinearEpilogueParams linear_shared_scale(float* y, const float* gate_logit,
                                                std::int32_t gate_stride) {
    return {LinearEpilogue::SharedScale, y, nullptr, gate_logit, gate_stride};
}
inline LinearEpilogueParams linear_silu_quarter(Bf16* r) {
    return {LinearEpilogue::SiluQuarter, r};
}
inline LinearEpilogueParams linear_gr_mix(Bf16* mix, const Bf16* xn) {
    return {LinearEpilogue::GrMix, mix, nullptr, nullptr, 0, xn};
}

// Q8_1 activation bytes for a [rows][k] tile.
[[nodiscard]] inline std::size_t q8_1_activation_bytes(std::int32_t rows, std::int32_t k) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 32) *
           sizeof(ggml::block_q8_1);
}

// Device workspace for one linear_q() call over up to `max_tokens` rows.
[[nodiscard]] std::size_t linear_workspace_bytes(const QWeight& weight, std::int32_t max_tokens);

// src: BF16 [rows][k] token-major; dst: Q8_1 [rows][k/32].
void quantize_activations_q8_1(const Bf16* src, std::int32_t rows, std::int32_t k,
                               ggml::block_q8_1* dst, hipStream_t stream);

// out = epilogue(x [tokens][k] . W^T). `workspace` needs linear_workspace_bytes(weight, tokens).
void linear_q(const Bf16* x, std::int32_t tokens, const QWeight& weight,
              const LinearEpilogueParams& epilogue, void* workspace, std::size_t workspace_bytes,
              hipStream_t stream);

// Fused dense-f16 GR decode helpers (T = 1..8):
//  * linear_f16_gr_down: F16 [n][k] StoreF32 GEMV + silu(v/4) into lo f32 and lo_bf16.
//  * linear_f16_gr_up_mix: F16 up [4*2048][256] GEMV + GrMix into BF16 mix_out [T][2048].
void linear_f16_gr_down(const void* w, const Bf16* x, std::int32_t tokens, std::int32_t k,
                        std::int32_t n, float* lo, Bf16* lo_bf16, std::int32_t ld,
                        hipStream_t stream);
void linear_f16_gr_up_mix(const void* w, const Bf16* lo, const float* xn, std::int32_t tokens,
                          std::int32_t out_ld, Bf16* mix_out, hipStream_t stream);

// Router GEMV with wide LDS-transposed requests (T = 1, F32/BF16 weights): one row per warp, a
// 512 B weight read per warp instruction, and the same per-lane summation order as
// gemv_float_kernel, so the F32 logits are bit-identical and the BF16 logits are bit-identical
// because the source is BF16. Returns false (launching nothing) when the type, k or alignment
// does not fit; the caller then uses linear_q().
bool router_gemv_wide(const QWeight& weight, const Bf16* x, float* out, hipStream_t stream);

// QWR_SUP7_ROUTER_GATE=1 (default OFF): fused router + shared-expert gate dot product for T = 2..6.
// Appends 1 CTA to gemv_float_wide_batch_kernel so ws.shexp_gate[0..T-1] is computed from the
// already-staged LDS activations while the router runs, eliminating 40 gr_gate_f32 launches/round.
bool router_gate_batch(const QWeight& router_w, const float* shared_gate_w, const Bf16* x,
                       std::int32_t tokens, float* router_out, float* shexp_gate_out,
                       hipStream_t stream);

// QWR_C14_ROUTER_TOPK_FUSE=1 (default OFF): fuses router_gate_batch + moe_route_topk into ONE
// 65-CTA launch for T = 2..6 (last CTA runs softmax + top-8 + sigmoid straight from L2-hot
// router_out/shexp_gate_out, eliminating 40 moe_route_topk launches/round).
bool router_gate_topk_batch(const QWeight& router_w, const float* shared_gate_w, const Bf16* x,
                            std::int32_t tokens, float* router_out, float* shexp_gate_out,
                            std::int32_t* idx_out, float* wts_out, float* sh_gate_out,
                            hipStream_t stream);

}  // namespace qwr::kernels
