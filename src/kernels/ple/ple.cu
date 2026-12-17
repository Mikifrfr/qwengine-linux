// PLE kernels for Qwen4-35B-A3B: IQ4_NL n-gram row dequantization, the gated value / dilated conv
// mixer, and the conv-state fold used by speculative rollback.

#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/hip_common.cuh"
#include "kernels/gdn/layout.h"
#include "kernels/common/pdl.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using hip::BlockIQ4NL;
using hip::f16_to_f32;
using hip::kIq4NlBytes;
using hip::kIq4NlValues;
using hip::load_vec;
using hip::store_vec;

constexpr int kHidden      = dims::kHidden;         // 2048
constexpr int kStreams     = dims::kStreams;        // 4
constexpr int kStreamHidden = dims::kStreamHidden;  // 8192
constexpr int kHeads       = dims::kPleHeads;       // 16
constexpr int kHeadDim     = dims::kPleHeadDim;     // 128
constexpr int kRowBytes    = dims::kPleRowBytes;    // 72
constexpr int kTokenRawBytes = kHeads * kRowBytes;  // 1152
constexpr int kConvState   = dims::kPleConvState;   // 9
constexpr int kConvTaps    = dims::kPleConvTaps;    // 4
constexpr int kConvDilation = dims::kPleConvDilation;  // 3

static_assert(kTokenRawBytes == kHeads * kRowBytes);
static_assert(kHeadDim * kHeads == kHidden);
static_assert(kRowBytes == 4 * kIq4NlBytes);

void require(bool condition, const char* op, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(op) + ": " + message);
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

// ---------------------------------------------------------------------------------------------
// IQ4_NL row dequantization: 128 threads per token, 8 threads per 128-value head. Thread
// (head, sub) decodes one 32-value half of one 18 B block: sub/2 selects the block, sub&1 the
// nibble half, so each thread reads the block's 16 payload bytes as one uint4.
// ---------------------------------------------------------------------------------------------
inline constexpr int kDequantThreads = kHeads * 8;  // 128

static __global__ void __launch_bounds__(kDequantThreads)
    ple_dequant_kernel(const std::uint8_t* __restrict__ rows, float scale,
                       hip_bfloat16* __restrict__ E) {
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 3;
    const int sub  = tid & 7;
    const int blk  = sub >> 1;
    const bool hi  = (sub & 1) != 0;

    const std::uint8_t* src =
        rows + static_cast<std::int64_t>(t) * kTokenRawBytes + head * kRowBytes + blk * kIq4NlBytes;
    const std::uint16_t* dv = reinterpret_cast<const std::uint16_t*>(src);
    const std::uint32_t d_bits = *dv;
    // The IQ4_NL payload sits at byte offset 2 of an 18-byte block, so it is only 2-byte aligned:
    // assemble the four words from bytes to keep every access naturally aligned.
    const std::uint8_t* qb = src + 2;
    std::uint32_t words[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        words[j >> 2] |= static_cast<std::uint32_t>(qb[j]) << (8 * (j & 3));
    }
    pdl_wait();

    const float d = f16_to_f32(static_cast<std::uint16_t>(d_bits)) * scale;
    std::uint32_t packed[8];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const std::uint32_t byte = (words[j >> 2] >> (8 * (j & 3))) & 0xffu;
        const int code           = hi ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0f);
        const std::uint16_t bits =
            hip::bf16_bits_from_f32(static_cast<float>(kIq4NlValues[code]) * d);
        if ((j & 1) == 0) {
            packed[j >> 1] = static_cast<std::uint32_t>(bits);
        } else {
            packed[j >> 1] |= static_cast<std::uint32_t>(bits) << 16;
        }
    }
    hip_bfloat16* dst = E + static_cast<std::int64_t>(t) * kHidden + head * kHeadDim +
                        blk * 32 + (hi ? 16 : 0);
    store_vec(dst, make_uint4(packed[0], packed[1], packed[2], packed[3]));
    store_vec(dst + 8, make_uint4(packed[4], packed[5], packed[6], packed[7]));
}

// ---------------------------------------------------------------------------------------------
// EXL3 v2 n-gram ring rows (exl3_ngram_trellis): 33 little-endian u16 words per 128-value head
// row. Word 0 is an F16 ring scale; words 1..32 hold the 128*4-bit stream, where stream bits
// [i*4, i*4+4) are the low 4 bits of position i's 16-bit mul1 trellis state and the higher bits
// are the symbols of the preceding positions (wrapping around the ring). One block per head row,
// 128 threads; each thread decodes element i, adds head_bias[head][i], and writes BF16 E.
// ---------------------------------------------------------------------------------------------
inline constexpr int kExl3RingDim   = kHeadDim;     // 128
inline constexpr int kExl3RingWords = 33;           // 1 + 128 * 4 / 16
inline constexpr int kExl3RowBytes  = kExl3RingWords * 2;  // 66

static __global__ void __launch_bounds__(kExl3RingDim)
    ple_dequant_exl3_kernel(const std::uint8_t* __restrict__ rows,
                            const __half* __restrict__ head_bias,
                            hip_bfloat16* __restrict__ E) {
    pdl_trigger();
    const int ring = static_cast<int>(blockIdx.x);  // t * kHeads + head
    const int head = ring % kHeads;
    const int i    = static_cast<int>(threadIdx.x);  // 0..127
    __shared__ std::uint16_t words[kExl3RingWords];
    const auto* src = reinterpret_cast<const std::uint16_t*>(
        rows + static_cast<std::int64_t>(ring) * kExl3RowBytes);
    if (i < kExl3RingWords) words[i] = src[i];
    __syncthreads();

    const float scale = f16_to_f32(words[0]);
    std::uint32_t state = 0;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        int pos = i - (m >> 2);
        if (pos < 0) pos += kExl3RingDim;
        const int sb = (pos << 2) + (m & 3);
        const std::uint32_t bit = (words[1 + (sb >> 4)] >> (sb & 15)) & 1u;
        state |= bit << m;
    }
    pdl_wait();
    // mul1 codebook value, rounded to fp16 like the cached table.
    const std::uint32_t prod = state * 0x83DCD12Du;
    const float h = 1024.0f + static_cast<float>(
        (prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) +
        ((prod >> 24) & 0xffu));
    const float k_inv  = f16_to_f32(0x1eee);
    const float k_bias = f16_to_f32(0xc931);
    const float cb     = __half2float(__float2half_rn(h * k_inv + k_bias));
    const float v      = cb * scale + __half2float(head_bias[head * kHeadDim + i]);
    E[static_cast<std::int64_t>(ring) * kHeadDim + i] = hip::to_bf16(v);
}

// ---------------------------------------------------------------- ple_mix

inline constexpr int kMixThreads   = 256;
inline constexpr int kMixPerThread = kHidden / kMixThreads;  // 8
static_assert(kMixPerThread * kMixThreads == kHidden);

// Deterministic block sum (fixed shuffle tree, waves summed in order); result in every thread.
template <int kThreads>
__device__ __forceinline__ float ple_block_sum(float v, float* red) {
    v = hip::warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & (hip::kWaveSize - 1)) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / hip::kWaveSize; ++w) s += red[w];
    __syncthreads();
    return s;
}

// Phase 1, one CTA per (stream s, token t): Kn, Qn, the gate, GV and c of one 2048 group.
static __global__ void __launch_bounds__(kMixThreads)
    ple_gate_kernel(const float* __restrict__ X, const hip_bfloat16* __restrict__ K,
                    const hip_bfloat16* __restrict__ V, PleMixWeights w,
                    hip_bfloat16* __restrict__ c_record, float* __restrict__ gate_sig) {
    __shared__ float red[kMixThreads / hip::kWaveSize];
    pdl_wait();
    pdl_trigger();
    X             = pdl_coherent(X);
    K             = pdl_coherent(K);
    V             = pdl_coherent(V);
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    // K, X and c share the [T][8192] = [T][4][2048] indexing.
    const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
    const float* nk          = w.norm_key + s * kHidden;
    const float* nq          = w.norm_query + s * kHidden;
    const float* nc          = w.norm_conv + s * kHidden;

    float kv[kMixPerThread], xv[kMixPerThread];
    float sk = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        kv[i]       = hip::bf16_to_f32(K[group + d]);
        xv[i]       = X[group + d];
        sk += kv[i] * kv[i];
        sx += xv[i] * xv[i];
    }
    sk             = ple_block_sum<kMixThreads>(sk, red);
    sx             = ple_block_sum<kMixThreads>(sx, red);
    const float rk = 1.0f / sqrtf(sk / static_cast<float>(kHidden) + dims::kRmsEps);
    const float rx = 1.0f / sqrtf(sx / static_cast<float>(kHidden) + dims::kRmsEps);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d          = tid + i * kMixThreads;
        const float kn       = hip::round_bf16(kv[i] * rk * nk[d]);
        const float qn       = hip::round_bf16(xv[i] * rx * nq[d]);
        dot += kn * qn;
    }
    dot = ple_block_sum<kMixThreads>(dot, red);

    constexpr float kInvSqrtHidden = 0.02209708691207961f;  // 1 / sqrt(2048)
    float g                        = dot * kInvSqrtHidden;
    g = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sig = hip::sigmoid(g);

    const hip_bfloat16* v = V + static_cast<std::int64_t>(t) * kHidden;
    float gv[kMixPerThread];
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        gv[i]       = hip::round_bf16(sig * hip::bf16_to_f32(v[d]));
        sg += gv[i] * gv[i];
    }
    sg             = ple_block_sum<kMixThreads>(sg, red);
    const float rc = 1.0f / sqrtf(sg / static_cast<float>(kHidden) + dims::kRmsEps);
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d         = tid + i * kMixThreads;
        c_record[group + d] = hip::to_bf16(gv[i] * rc * nc[d]);
    }
    if (tid == 0) gate_sig[t * kStreams + s] = sig;
}

inline constexpr int kConvThreads    = 256;
inline constexpr int kChunksPerToken = kStreamHidden / 8;  // 1024

__device__ __forceinline__ void bf16x8_to_float(const uint4& packed, float (&out)[8]) {
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = hip::unpack_bf16x2(words[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

// Phase 2, one thread per (token, 8 channels): GV + silu(dilated conv over c), added to X.
static __global__ void __launch_bounds__(kConvThreads)
    ple_conv_kernel(float* __restrict__ X, const hip_bfloat16* __restrict__ V,
                    const float* __restrict__ conv_weight,
                    const hip_bfloat16* __restrict__ conv_state,
                    const hip_bfloat16* __restrict__ c_record, const float* __restrict__ gate_sig,
                    std::int32_t T, bool tree4) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) return;
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const float sig = gate_sig[t * kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * kHidden + d0),
                    v);

    float taps[kConvTaps][8];
    const int branch_base = (T == 6) ? 4 : 3;
#pragma unroll
    for (int j = 0; j < kConvTaps; ++j) {
        // QWR_MTP_TREE4/TREE6: root sibling slots (slot 3 in T=4; slots 4,5 in T=6) sit at p0+1
        // (logical t = 1) with their own current tap c_record[t] at j == kConvTaps - 1.
        const int p = (j == kConvTaps - 1)
                          ? t
                          : ((tree4 && t >= branch_base ? 1 : t) - kConvState + j * kConvDilation);
        const hip_bfloat16* src  = p >= 0
                                       ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : conv_state + (kConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = hip::round_bf16(sig * v[e]);
        x[e] += gv + hip::silu(acc);
    }
}

template <bool kDeviceCount>
static __global__ void ple_fold_kernel(hip_bfloat16* conv_state, const hip_bfloat16* c_record,
                                       const std::int32_t* n_commit, std::int32_t n_scalar,
                                       std::int32_t max_commit) {
    pdl_wait();
    pdl_trigger();
    c_record = pdl_coherent(c_record);
    if constexpr (kDeviceCount) n_commit = pdl_coherent(n_commit);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) return;
    int n = kDeviceCount ? *n_commit : n_scalar;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) return;
    const int ch0 = chunk * 8;
#pragma unroll
    for (int i = 0; i < kConvState; ++i) {
        const int j     = n + i;
        const uint4 val = j < kConvState
                              ? *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0)
                              : *reinterpret_cast<const uint4*>(
                                    c_record + static_cast<std::int64_t>(j - kConvState) *
                                                   kStreamHidden +
                                    ch0);
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = val;
    }
}

inline constexpr int kFoldThreads = 128;

static __global__ void __launch_bounds__(kMixThreads)
    ple_zero_kernel(hip_bfloat16* conv_state, std::int32_t n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) conv_state[i] = hip::bf16_from_bits(0);
}

}  // namespace

void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, hip_bfloat16* E,
                 hipStream_t stream) {
    if (T == 0) return;
    require(aligned(rows, 16) && aligned(E, 16), "ple_dequant",
            "rows and E must be 16-byte aligned");
    require(T >= 1, "ple_dequant", "T must be positive");
    ple_dequant_kernel<<<static_cast<unsigned>(T), kDequantThreads, 0, stream>>>(rows, weight_scale,
                                                                                E);
    QWR_HIP_CHECK(hipGetLastError());
}

void ple_dequant_exl3(const std::uint8_t* rows, std::int32_t T, const void* head_bias,
                      hip_bfloat16* E, hipStream_t stream) {
    if (T == 0) return;
    require(aligned(rows, 16) && aligned(E, 16), "ple_dequant_exl3",
            "rows and E must be 16-byte aligned");
    require(head_bias != nullptr, "ple_dequant_exl3", "head_bias is null");
    ple_dequant_exl3_kernel<<<static_cast<unsigned>(T * kHeads), kExl3RingDim, 0, stream>>>(
        rows, static_cast<const __half*>(head_bias), E);
    QWR_HIP_CHECK(hipGetLastError());
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
    return gdn::align_up(static_cast<std::size_t>(T) * kStreams * sizeof(float), 256);
}

void ple_mix(float* X, const hip_bfloat16* K, const hip_bfloat16* V, const PleMixWeights& w,
             hip_bfloat16* conv_state, hip_bfloat16* c_record, std::int32_t T, bool commit_state,
             void* workspace, std::size_t workspace_bytes, hipStream_t stream, bool tree4) {
    constexpr const char* kOp = "ple_mix";
    if (T == 0) return;
    require(T > 0 && T <= 65535, kOp, "T must be in [1, 65535]");
    require(commit_state || T <= dims::kMaxStepTokens, kOp,
            "record-only (decode/verify) mode needs T <= kMaxStepTokens");
    require(X != nullptr && K != nullptr && V != nullptr && conv_state != nullptr &&
                c_record != nullptr && w.norm_key != nullptr && w.norm_query != nullptr &&
                w.norm_conv != nullptr && w.conv_weight != nullptr,
            kOp, "null pointer");
    require(workspace_bytes >= ple_mix_workspace_bytes(T), kOp, "workspace too small");
    require(aligned(X, 16) && aligned(K, 16) && aligned(V, 16) && aligned(conv_state, 16) &&
                aligned(c_record, 16) && aligned(w.norm_key, 16) && aligned(w.conv_weight, 16),
            kOp, "pointers must be 16-byte aligned");
    auto* gate_sig = static_cast<float*>(workspace);
    ple_gate_kernel<<<dim3(kStreams, static_cast<unsigned>(T)), kMixThreads, 0, stream>>>(
        X, K, V, w, c_record, gate_sig);
    QWR_HIP_CHECK(hipGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    ple_conv_kernel<<<static_cast<unsigned>((items + kConvThreads - 1) / kConvThreads),
                      kConvThreads, 0, stream>>>(X, V, w.conv_weight, conv_state, c_record,
                                                 gate_sig, T, tree4);
    QWR_HIP_CHECK(hipGetLastError());
    if (commit_state) {
        ple_fold_kernel<false><<<(kChunksPerToken + kFoldThreads - 1) / kFoldThreads, kFoldThreads,
                                 0, stream>>>(conv_state, c_record, nullptr, T, T);
        QWR_HIP_CHECK(hipGetLastError());
    }
}

void ple_fold(hip_bfloat16* conv_state, const hip_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, hipStream_t stream) {
    require(conv_state != nullptr && c_record != nullptr && n_commit != nullptr, "ple_fold",
            "null pointer");
    require(max_commit >= 0, "ple_fold", "max_commit must be non-negative");
    ple_fold_kernel<true><<<(kChunksPerToken + kFoldThreads - 1) / kFoldThreads, kFoldThreads, 0,
                            stream>>>(conv_state, c_record, n_commit, 0, max_commit);
    QWR_HIP_CHECK(hipGetLastError());
}

// Zeroes the conv history (sequence start). Small helper so callers do not need their own kernel.
void ple_reset(hip_bfloat16* conv_state, hipStream_t stream) {
    constexpr int n = kConvState * kStreamHidden;
    ple_zero_kernel<<<(n + 255) / 256, 256, 0, stream>>>(conv_state, n);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
