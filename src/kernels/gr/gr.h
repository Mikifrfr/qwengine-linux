#pragma once

// Gated residual (hyper-connection) read side of Qwen4-35B-A3B, GGUF `qwen4exp` numerics. The four
// residual streams are kept as F32 [T][4][2048] (`res_hc` in the graph); every weight below is the
// fused GGUF Q4_K tensor, bound as-is:
//
//   gr_norm / gr_norm_down
//     Xn[t][s*2048 + d] = rms_norm_2048(X[t][s][.]) * hc_norm[s*2048 + d]      (hc_norm = 1 + w)
//     y[r][t]           = down_inject_q4k[r] . Xn[t]                            (K = 8192)
//     lo[t][r]          = silu(y[r][t] / 4)                     r < down_rows - 4
//     inj[t][s]         = 2 * sigmoid(y[down_rows - 4 + s][t] / 4)   (only when down_rows = 260)
//   gr_up_mix
//     gate[t][s*2048 + d] = hc_up_q4k[s*2048 + d] . lo[t]                       (K = 256)
//     mix[t][d]           = 0.25 * sum_s sigmoid(gate[t][s*2048 + d]) * Xn[t][s*2048 + d]
//   gr_post
//     dst[t][s][d] = residual[t][s][d] + block_out[t][d] * inj[t][s]
//
// `lo`, `Xn`, `mix` and `inj` are F32 because the GGUF graph keeps every activation F32; the only
// quantized tensors are the two Q4_K weight matrices. `down_rows` is 260 for the trunk mixers
// (256 lo + 4 inject) and 256 for the final head mixer, which passes `inj == nullptr` and then
// reads `mix` only.
//
// gr_norm_down runs ONE 1024-thread workgroup per (token, row group): the normalized 8192-value
// stream is staged once in LDS (32 KiB) and reused by every row, rows are walked 16 lanes at a time
// (2 rows per wave, 64 values per lane iteration), and the split epilogue is applied by the row's
// lane 0. `row_groups` (1..4) splits the 260 rows over that many workgroups, which raises decode
// occupancy at T=1 without changing any row's summation order, so results are identical for any
// value.
//
// Every kernel here is HIP-graph capturable: no allocation, no synchronization, no host callback.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

// hc_norm F32 [8192] (1 + w), X F32 [T][4][2048]; Xn F32 [T][8192]. When Xn_bf16 is non-null the
// same normalized values are written there too, which removes a separate F32->BF16 pass per GR
// read (the dense linear consumes BF16).
void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm, float* Xn,
             hipStream_t stream, hip_bfloat16* Xn_bf16 = nullptr);

// Fused norm + 260-row (or 256-row) Q4_K down GEMV with the split silu/sigmoid epilogue.
// down_inject_q4k is the GGUF Q4_K matrix [down_rows][8192] (row-major, 4608 B per row).
void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const void* down_inject_q4k, std::int32_t down_rows, std::int32_t row_groups,
                  float* Xn, float* lo, float* inj, hipStream_t stream);

// Q4_K up projection [8192][256] plus the GrMix epilogue: mix F32 [T][2048].
void gr_up_mix(const void* up_q4k, const float* lo, const float* Xn, float* mix,
               std::int32_t tokens, hipStream_t stream);

// Per-stream residual write: dst F32 [T][4][2048], block_out F32 [T][2048], inject F32 [T][4]
// (already the 2*sigmoid form produced by gr_norm_down).
void gr_post(const float* block_out, const float* residual, const float* inject, float* dst,
             std::int32_t tokens, hipStream_t stream);

// EXL3 trunk GR inject: raw logits y[t][s] = inject[s] . xn[t] for the 4-row BF16
// `block_inject_weight` [4][8192]. One 128-thread block per token, xn staged once in LDS.
void gr_inject_bf16(const hip_bfloat16* inject, const hip_bfloat16* xn, std::int32_t tokens,
                    float* y, hipStream_t stream);

// Shared-expert gate logit: y[t] = w . x[t] for one F32 row w [2048] and BF16 x [T][2048].
void gr_gate_f32(const float* w, const hip_bfloat16* x, std::int32_t tokens, float* y,
                 hipStream_t stream);

// EXL3 trunk GR split epilogue: `down_raw` F32 [T][256] is the RAW EXL3 down output and
// `inject_raw` F32 [T][4] the RAW BF16 block-inject output. Writes
//   lo[t][r]  = silu(down_raw[t][r] / 4)
//   inj[t][s] = 2 * sigmoid(inject_raw[t][s] / 4)
// `inject_raw` may be null for the 256-row final mixer.
void gr_split_exl3(const float* down_raw, const float* inject_raw, std::int32_t tokens, float* lo,
                   float* inj, hipStream_t stream, hip_bfloat16* lo_bf16 = nullptr);

// Fused gr_inject_bf16 + gr_split_exl3 for the dense-f16 GR path: computes the four inject logits
// from `inject` (BF16 [4][8192]) and `xn_bf16` (BF16 [T][8192]) in the same lane-strided order as
// gr_inject_bf16, then writes lo/lo_bf16/inj exactly as gr_split_exl3.
void gr_split_exl3_inject(const float* down_raw, const hip_bfloat16* inject,
                          const hip_bfloat16* xn_bf16, std::int32_t tokens, float* lo, float* inj,
                          hip_bfloat16* lo_bf16, hipStream_t stream);

// Fused gr_norm + gr_inject_bf16 for the dense-f16 GR path: writes Xn (f32), Xn_bf16 and raw
// inject logits inj_raw[T][4] with the same per-value FMA/xor order as the standalone kernels.
void gr_norm_inject_dense(const float* X, std::int32_t tokens, const float* hc_norm,
                          const hip_bfloat16* inject, float* Xn, hip_bfloat16* Xn_bf16,
                          float* inj_raw, float* inj_final, hipStream_t stream);

// Single-launch persistent fused dense-f16 GR read (norm+inject -> down+SiLU -> up+GrMix).
// Replaces gr_norm_inject_dense + linear_f16_gr_down + linear_f16_gr_up_mix for T = 1..8 with
// the exact same per-value arithmetic and reduction order. Returns false without launching when
// the occupancy/workspace gate does not hold (caller keeps the three-launch fallback).
bool gr_dense_f16_fused(const float* X, std::int32_t tokens, const float* hc_norm,
                        const hip_bfloat16* inject, const void* down_f16, const void* up_f16,
                        float* Xn, hip_bfloat16* Xn_bf16, float* lo,
                        hip_bfloat16* lo_bf16, float* inj_raw, float* inj_final,
                        hip_bfloat16* mix_out, std::int32_t out_ld, hipStream_t stream);

// T=4 verify variant that appends router + shared-gate phases to the persistent grid after the
// Mix phase (one extra grid barrier). Reproduces the exact lane-strided BF16->F32 accumulation
// of gemv_float_wide_batch_kernel<BF16, 4> and gr_gate_f32, writing router_out [4][256] and
// gate_out [4]; the caller then skips the separate router/gate launches in exl3_moe.
bool gr_dense_f16_fused_router_gate(const float* X, std::int32_t tokens, const float* hc_norm,
                                    const hip_bfloat16* inject, const void* down_f16,
                                    const void* up_f16, float* Xn, hip_bfloat16* Xn_bf16,
                                    float* lo, hip_bfloat16* lo_bf16, float* inj_raw,
                                    float* inj_final, hip_bfloat16* mix_out, std::int32_t out_ld,
                                    const hip_bfloat16* router_w, const float* shared_gate_w,
                                    float* router_out, float* gate_out, hipStream_t stream);

// Inject-free variant for the final mixer (256 down rows, no inject rows): runs the same norm +
// down/silu + up/GrMix/BF16 sequence bit-identically to gr_norm + linear_f16 down + gr_split_exl3
// + linear_f16 up + dflash_gr_mix + f32_to_bf16.
bool gr_dense_f16_fused_mixer(const float* X, std::int32_t tokens, const float* hc_norm,
                              const void* down_f16, const void* up_f16, float* Xn,
                              hip_bfloat16* Xn_bf16, float* lo, hip_bfloat16* lo_bf16,
                              hip_bfloat16* mix_out, std::int32_t out_ld, hipStream_t stream);

// ------------------------------------------------------------- fused EXL3 GR read (decode, T <= 8)
// These three kernels fold the GR-only work around the two EXL3 GEMVs. Each fused kernel performs
// exactly the arithmetic of the launch pair(s) it replaces, in the same order and with the same
// intermediates, so the GR read is bit-identical to the unfused sequence.
//
// (1) gr_norm_rot_exl3 = gr_norm + the rot_rows stage of exl3_linear(down):
//     Xn / Xn_bf16 as gr_norm, plus xr[t][k] = f16(H128(bf16(Xn[t]) * down_suh)) for k = 8192.
//     The rotate consumes the BF16-rounded values (rot_rows reads a BF16 input), not the F32 Xn.
void gr_norm_rot_exl3(const float* X, std::int32_t tokens, const float* hc_norm, float* Xn,
                      hip_bfloat16* Xn_bf16, const __half* down_suh, std::uint16_t* xr,
                      hipStream_t stream);

// (2) gr_split_exl3_rot = out_had(down) + gr_inject_bf16 + gr_split_exl3 + rot_rows(up):
//     `part` is the [slices][T][256] F32 GEMV partials buffer, `svh` the down output sign vector.
//     Writes lo (silu F32), lo_bf16, inj_raw (raw inject logits), inj (2*sigmoid) and the
//     already-rotated 256-wide up input xr_up[t][256] = f16(H128(bf16(lo[t]) * up_suh)).
void gr_split_exl3_rot(const float* part, std::int32_t slices, const __half* svh,
                       const hip_bfloat16* inject, const hip_bfloat16* Xn_bf16,
                       const __half* up_suh, std::int32_t tokens, float* lo,
                       hip_bfloat16* lo_bf16, float* inj_raw, float* inj, std::uint16_t* xr_up,
                       hipStream_t stream);

// (3) gr_mix_exl3_up = out_had(up) + dflash_gr_mix + f32_to_bf16:
//     `part` is the [slices][T][8192] F32 GEMV partials buffer, `svh` the up output sign vector.
//     Writes the F32 gr_up staging row (kept for diagnostics) and mix[t][2048] as BF16.
// QWR_W18_RESIDUAL=1 (default OFF) selects bit-identical decode kernels for (1)-(3) that remove
// redundant CTA barriers, the GrMix LDS transpose, and repeated inject-weight loads across tokens.
void gr_mix_exl3_up(const float* part, std::int32_t slices, const __half* svh, const float* Xn,
                    std::int32_t tokens, float* gr_up, hip_bfloat16* mix, hipStream_t stream);

// QWR_C14_GR_PREFILL=1 (default OFF): fuses dflash_gr_mix + f32_to_bf16 in prefill (T > 8),
// skipping the 16 MB ws.mix FP32 round-trip per GR call (80x = 1.28 GB saved per 512-tok chunk).
void gr_mix_to_bf16(const float* gr_up, const float* Xn, std::int32_t tokens,
                    hip_bfloat16* mix_out, hipStream_t stream);

// Upper bound on the token width the decode/verify kernels are launched with.
inline constexpr std::int32_t kGrMaxTokens = 16;

}  // namespace qwr::kernels
