// MoE prefill (Q4 blueprint §3.5.3, §5.7 QR3 deliverable 3).
//
// Expert-grouped matmul for T up to 512 tokens: every pair (token, slot) is bucketed by expert,
// then each expert's weight rows are streamed once and dotted against the whole token tile.
// Work list = {expert, pair_begin, pair_count} tiles of up to kMoePrefillTileTokens pairs.
//
// Launch order (eager, not graph captured):
//   topk    -> routing (idx/wts/shared gate) + per-expert counts
//   route   -> expert-grouped tiles + pair token/slot maps
//   up      -> grouped gate+up+SwiGLU  (act[pair][I])
//   down    -> grouped down matmul     (down[slot][H], scattered to slot order)
//   combine -> weighted sum + shared expert + 4-stream GR write
//
// LDS: 16 tokens x 64 q8_1 blocks (gate/up) = 40 KB, 16 x 16 blocks (down) = 10 KB.

#include "kernels/moe/moe.h"

#include "kernels/common/pdl.cuh"
#include "kernels/moe/moe_dot.cuh"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace moe_quant;

constexpr int kPreTok     = kMoePrefillTileTokens;   // pairs per tile
constexpr int kPreWarps   = 8;
constexpr int kPreRows    = kPreWarps * 8;           // rows per block (4 lanes per row)
constexpr int kPreUpGrid  = kMoeInter / kPreRows;    // 8 row tiles (I = 512)
constexpr int kPreDnGrid  = kMoeHidden / kPreRows;   // 32 row tiles (H = 2048)

// ------------------------------------------------------------------------------------- topk
// QWR_MOE_EQ4_K=<1..7> (default 8 = OFF, bit-identical): Ebing & Glavas EMNLP 2026 Eq. 4
// expert pruning: keeps top-r weights rescaled by (sum_r / sum_8) = sel_w[k] / sum_8,
// drops k >= active_k (idx = -1, wts = 0) so dedup/rot/up/down/combine skip them.
int env_moe_eq4_k() {
    static const int val = []() {
        const char* v = std::getenv("QWR_MOE_EQ4_K");
        if (v == nullptr || *v == '\0') return kMoeTopK;
        const int k = std::atoi(v);
        return (k >= 1 && k < kMoeTopK) ? k : kMoeTopK;
    }();
    return val;
}
float env_moe_eq4_mass() {
    static const float val = []() {
        const char* v = std::getenv("QWR_MOE_EQ4_MASS");
        if (v == nullptr || *v == '\0') return 1.0f;
        const float m = std::strtof(v, nullptr);
        return (m > 0.0f && m < 1.0f) ? m : 1.0f;
    }();
    return val;
}
int env_moe_eq4_mink() {
    static const int val = []() {
        const float m = env_moe_eq4_mass();
        if (m >= 1.0f) return kMoeTopK;
        const char* v = std::getenv("QWR_MOE_EQ4_MINK");
        if (v == nullptr || *v == '\0') return 2;
        const int k = std::atoi(v);
        return (k >= 1 && k <= kMoeTopK) ? k : 2;
    }();
    return val;
}

__global__ void __launch_bounds__(kPreWarps * 32) moe_prefill_topk_kernel(
    const float* __restrict__ logits, std::int32_t ld, const float* __restrict__ shared_logits,
    std::int32_t T, std::int32_t* __restrict__ idx, float* __restrict__ wts,
    std::int32_t* __restrict__ counts, float* __restrict__ sh_gate, std::int32_t active_k,
    std::int32_t min_k = kMoeTopK, float eq4_mass = 1.0f) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * kPreWarps + warp;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + 32 * i];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor(vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor(psum, o);
    const float inv_sum = 1.0f / psum;

    float prob[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) prob[i] = p[i] * inv_sum;

    int sel_e[kMoeTopK];
    float sel_w[kMoeTopK];
#pragma unroll
    for (int k = 0; k < kMoeTopK; ++k) {
        float best = -INFINITY;
        int best_id = kMoeExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + 32 * i;
            if (prob[i] > best || (prob[i] == best && id < best_id)) {
                best = prob[i];
                best_id = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor(best, o);
            const int oi = __shfl_xor(best_id, o);
            if (ob > best || (ob == best && oi < best_id)) {
                best = ob;
                best_id = oi;
            }
        }
        sel_e[k] = best_id;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + 32 * i == best_id) prob[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        float cum = 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) {
            const float wn  = sel_w[k] * inv_w;
            const bool keep = (k < active_k) && (k < min_k || cum < eq4_mass);
            if (keep) cum += wn;
            const int eid   = keep ? sel_e[k] : -1;
            const float ew  = keep ? wn : 0.0f;
            idx[static_cast<std::size_t>(t) * kMoeTopK + k] = eid;
            wts[static_cast<std::size_t>(t) * kMoeTopK + k] = ew;
            // Decode does not consume the prefill work-list counts; nullptr skips both the
            // atomic (whose order does not affect idx/wts) and the caller's 256-entry memset.
            if (counts != nullptr && eid >= 0) atomicAdd(counts + eid, 1);
        }
        float gate = 1.0f;
        if (shared_logits != nullptr) {
            gate = shared_logits[t];
        } else if (ld >= kMoeExperts + 1) {
            gate = row[kMoeExperts];
        }
        sh_gate[t] = sigmoid(gate);
    }
}

__device__ __forceinline__ bool va_topk_better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

// Exact descending bitonic warp sort under va_topk_better (ties by smaller expert id).
__device__ __forceinline__ void va_topk_sort32_desc(float& val, int& id, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov          = __shfl_xor(val, stride);
            const int oi            = __shfl_xor(id, stride);
            const bool lo_lane      = ((lane & stride) == 0);
            const bool take_better  = (lo_lane != asc);
            const bool other_better = va_topk_better(ov, oi, val, id);
            if (take_better == other_better) {
                val = ov;
                id  = oi;
            }
        }
    }
}

// QWR_VA_TOPK_FAST=1: T=4 decode routing with one 256-thread block per token.
// Warp 0 reproduces the exact matched softmax (same lane/i grouping, expf, sequential
// psum then warp butterfly, inv_sum multiply). All 8 warps then sort their 32 experts and
// the 64 warp-top-8 candidates are ranked in parallel, preserving exact idx/wts/sh_gate.
__global__ void __launch_bounds__(256) moe_route_topk_t4_kernel(
    const float* __restrict__ logits, std::int32_t ld, const float* __restrict__ shared_logits,
    std::int32_t* __restrict__ idx, float* __restrict__ wts, float* __restrict__ sh_gate,
    std::int32_t active_k, std::int32_t min_k = kMoeTopK, float eq4_mass = 1.0f) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    __shared__ float s_prob[kMoeExperts];
    __shared__ float s_cand_val[kPreWarps * kMoeTopK];
    __shared__ int s_cand_id[kPreWarps * kMoeTopK];
    __shared__ int s_out_id[kMoeTopK];
    __shared__ float s_out_w[kMoeTopK];

    if (warp == 0) {
        float v[8];
        float vmax = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = row[lane + 32 * i];
            vmax = fmaxf(vmax, v[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor(vmax, o));

        float p[8];
        float psum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = expf(v[i] - vmax);
            psum += p[i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor(psum, o);
        const float inv_sum = 1.0f / psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) s_prob[lane + 32 * i] = p[i] * inv_sum;
    }
    __syncthreads();

    float val = s_prob[tid];
    int id    = tid;
    va_topk_sort32_desc(val, id, lane);
    if (lane < kMoeTopK) {
        s_cand_val[warp * kMoeTopK + lane] = val;
        s_cand_id[warp * kMoeTopK + lane]  = id;
    }
    __syncthreads();

    {
        const int cand = tid >> 2;   // 0..63 candidate across the eight warp lists
        const int part = tid & 3;    // four threads split the 64 comparisons
        const float p  = s_cand_val[cand];
        const int cid  = s_cand_id[cand];
        int rank       = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = j * 4 + part;
            rank += va_topk_better(s_cand_val[idx], s_cand_id[idx], p, cid) ? 1 : 0;
        }
        rank += __shfl_xor(rank, 1);
        rank += __shfl_xor(rank, 2);
        if (part == 0 && rank < kMoeTopK) {
            s_out_id[rank] = cid;
            s_out_w[rank]  = p;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sel_e[kMoeTopK];
        float sel_w[kMoeTopK];
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) {
            sel_e[k] = s_out_id[k];
            sel_w[k] = s_out_w[k];
        }
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        float cum = 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) {
            const float wn  = sel_w[k] * inv_w;
            const bool keep = (k < active_k) && (k < min_k || cum < eq4_mass);
            if (keep) cum += wn;
            const int eid  = keep ? sel_e[k] : -1;
            const float ew = keep ? wn : 0.0f;
            idx[static_cast<std::size_t>(t) * kMoeTopK + k] = eid;
            wts[static_cast<std::size_t>(t) * kMoeTopK + k] = ew;
        }
        float gate = 1.0f;
        if (shared_logits != nullptr) {
            gate = shared_logits[t];
        } else if (ld >= kMoeExperts + 1) {
            gate = row[kMoeExperts];
        }
        sh_gate[t] = sigmoid(gate);
    }
}

// ------------------------------------------------------------------------------------ route
__global__ void __launch_bounds__(256) moe_prefill_route_kernel(const std::int32_t* __restrict__ idx,
                                                                std::int32_t T,
                                                                MoePrefillWorkspace ws) {
    __shared__ std::int32_t offs[kMoeExperts];
    __shared__ std::int32_t tile0[kMoeExperts + 1];
    __shared__ std::int32_t cursor[kMoeExperts];
    static_assert(sizeof(offs) + sizeof(tile0) + sizeof(cursor) <= 64 * 1024,
                  "moe_prefill_route LDS budget");
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        std::int32_t o = 0, tl = 0;
        for (int e = 0; e < kMoeExperts; ++e) {
            const std::int32_t c = ws.counts[e];
            offs[e]   = o;
            tile0[e]  = tl;
            o += c;
            tl += (c + kPreTok - 1) / kPreTok;
        }
        tile0[kMoeExperts] = tl;
        *ws.tiles_n = tl;
    }
    if (tid < kMoeExperts) cursor[tid] = 0;
    __syncthreads();

    if (tid < kMoeExperts) {
        const std::int32_t c = ws.counts[tid];
        for (int i = 0; i * kPreTok < c; ++i) {
            ws.tiles[tile0[tid] + i] =
                make_int4(tid, offs[tid] + i * kPreTok, std::min(kPreTok, c - i * kPreTok), 0);
        }
    }
    const int pairs = T * kMoeTopK;
    for (int p = tid; p < pairs; p += 256) {
        const std::int32_t e = idx[p];
        const std::int32_t pos = offs[e] + atomicAdd(&cursor[e], 1);
        ws.pair_token[pos] = p / kMoeTopK;
        ws.pair_dst[pos]   = p;
    }
}

// ------------------------------------------------------------------------------ gate/up matmul
__global__ void __launch_bounds__(kPreWarps * 32) moe_prefill_up_kernel(
    IqExperts experts, const MoePrefillWorkspace ws, const std::uint16_t* __restrict__ x) {
    __shared__ MoeQ8_1 s_xq[kPreTok * kMoeXqBlocks];
    static_assert(sizeof(s_xq) <= 64 * 1024, "moe_prefill_up LDS budget");

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *ws.tiles_n) return;
    const int4 tile = ws.tiles[tile_idx];
    const int e    = tile.x;
    const int pb   = tile.y;
    const int cnt  = tile.z;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < cnt * kMoeXqBlocks; i += kPreWarps * 32) {
        const int pos = i / kMoeXqBlocks;
        const int blk = i % kMoeXqBlocks;
        const std::int32_t tok = ws.pair_token[pb + pos];
        quantize_bf16_32(x + static_cast<std::size_t>(tok) * kMoeHidden + blk * 32, s_xq[i]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * kPreRows + warp * 8 + g;
    const std::uint8_t* gbase =
        experts.gate + static_cast<std::size_t>(e) * experts.gate_expert_bytes +
        static_cast<std::size_t>(row) * experts.gate_row_bytes;
    const std::uint8_t* ubase =
        experts.up + static_cast<std::size_t>(e) * experts.up_expert_bytes +
        static_cast<std::size_t>(row) * experts.up_row_bytes;
    const int gbs = block_bytes(static_cast<QType>(experts.gate_type));
    const int ubs = block_bytes(static_cast<QType>(experts.up_type));
    const std::uint32_t gt = static_cast<std::uint32_t>(experts.gate_type);
    const std::uint32_t ut = static_cast<std::uint32_t>(experts.up_type);

    float acc_g[kPreTok];
    float acc_u[kPreTok];
#pragma unroll
    for (int p = 0; p < kPreTok; ++p) {
        acc_g[p] = 0.0f;
        acc_u[p] = 0.0f;
    }

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int kb = 2 * t + q;
        const std::uint8_t* gb = gbase + static_cast<std::size_t>(kb) * gbs;
        const std::uint8_t* ub = ubase + static_cast<std::size_t>(kb) * ubs;
#pragma unroll
        for (int g32 = 0; g32 < 8; ++g32) {
            WGroup wg;
            WGroup wu;
            load_group(gt, gb, g32, wg);
            load_group(ut, ub, g32, wu);
            const int slot = kb * 8 + g32;
            for (int p = 0; p < cnt; ++p) {
                const MoeQ8_1& qq = s_xq[p * kMoeXqBlocks + slot];
                acc_g[p] += group_dot(wg, qq);
                acc_u[p] += group_dot(wu, qq);
            }
        }
    }

#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        for (int p = 0; p < cnt; ++p) {
            acc_g[p] += __shfl_xor(acc_g[p], o);
            acc_u[p] += __shfl_xor(acc_u[p], o);
        }
    }

    if (t != 0) return;
    for (int p = 0; p < cnt; ++p) {
        ws.act[static_cast<std::size_t>(pb + p) * kMoeInter + row] =
            f32_to_bf16(silu(acc_g[p]) * acc_u[p]);
    }
}

// ---------------------------------------------------------------------------------- down matmul
__global__ void __launch_bounds__(kPreWarps * 32) moe_prefill_down_kernel(
    IqExperts experts, const MoePrefillWorkspace ws) {
    __shared__ MoeQ8_1 s_aq[kPreTok * kMoeActBlocks];
    static_assert(sizeof(s_aq) <= 64 * 1024, "moe_prefill_down LDS budget");

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *ws.tiles_n) return;
    const int4 tile = ws.tiles[tile_idx];
    const int e   = tile.x;
    const int pb  = tile.y;
    const int cnt = tile.z;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < cnt * kMoeActBlocks; i += kPreWarps * 32) {
        const int pos = i / kMoeActBlocks;
        const int blk = i % kMoeActBlocks;
        quantize_bf16_32(ws.act + static_cast<std::size_t>(pb + pos) * kMoeInter + blk * 32, s_aq[i]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * kPreRows + warp * 8 + g;
    const std::uint8_t* rp =
        experts.down + static_cast<std::size_t>(e) * experts.down_expert_bytes +
        static_cast<std::size_t>(row) * experts.down_row_bytes;
    const int dbs = block_bytes(static_cast<QType>(experts.down_type));
    const std::uint32_t dt = static_cast<std::uint32_t>(experts.down_type);

    float acc[kPreTok];
#pragma unroll
    for (int p = 0; p < kPreTok; ++p) acc[p] = 0.0f;

    const int kb = t >> 1;                // 2 superblocks for K = kMoeInter = 512
    const int g32_base = (t & 1) * 4;     // 4 x 32-element groups per lane in 4-lane group
    const std::uint8_t* bb = rp + static_cast<std::size_t>(kb) * dbs;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g32 = g32_base + i;
        WGroup wd;
        load_group(dt, bb, g32, wd);
        const int slot = kb * 8 + g32;
        for (int p = 0; p < cnt; ++p) {
            acc[p] += group_dot(wd, s_aq[p * kMoeActBlocks + slot]);
        }
    }

#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        for (int p = 0; p < cnt; ++p) acc[p] += __shfl_xor(acc[p], o);
    }

    if (t != 0) return;
    for (int p = 0; p < cnt; ++p) {
        const std::int32_t dst = ws.pair_dst[pb + p];
        ws.down[static_cast<std::size_t>(dst) * kMoeHidden + row] = f32_to_bf16(acc[p]);
    }
}

// ------------------------------------------------------------------------------------ combine
__global__ void __launch_bounds__(kMoeHidden / 4) moe_prefill_combine_kernel(
    const std::uint16_t* __restrict__ down, const float* __restrict__ wts,
    const float* __restrict__ y_shared, const float* __restrict__ sh_gate,
    const float* __restrict__ inj, float* __restrict__ X) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);  // 4 channels: 4c .. 4c+3
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kMoeTopK; ++k) {
        const std::uint16_t* d =
            down + (static_cast<std::size_t>(t) * kMoeTopK + k) * kMoeHidden + 4 * c;
        const float w = wts[static_cast<std::size_t>(t) * kMoeTopK + k];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(bf16_to_f32(d[j]), w, acc[j]);
    }
    if (y_shared != nullptr) {
        const float* ys = y_shared + static_cast<std::size_t>(t) * kMoeHidden + 4 * c;
        const float sg = sh_gate[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += sg * ys[j];
    }
    const float* ib = inj + static_cast<std::size_t>(t) * kMoeStreams;
    float* xb = X + static_cast<std::size_t>(t) * kMoeStreamHidden + 4 * c;
#pragma unroll
    for (int s = 0; s < kMoeStreams; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xb[s * kMoeHidden + j] = fmaf(ib[s], acc[j], xb[s * kMoeHidden + j]);
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

bool experts_ready(const IqExperts& e) {
    return e.gate != nullptr && e.up != nullptr && e.down != nullptr &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.gate_type)) &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.up_type)) &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.down_type)) &&
           e.gate_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.gate_type), kMoeHidden) &&
           e.up_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.up_type), kMoeHidden) &&
           e.down_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.down_type), kMoeInter) &&
           e.gate_expert_bytes == static_cast<std::uint32_t>(kMoeInter) * e.gate_row_bytes &&
           e.up_expert_bytes == static_cast<std::uint32_t>(kMoeInter) * e.up_row_bytes &&
           e.down_expert_bytes == static_cast<std::uint32_t>(kMoeHidden) * e.down_row_bytes;
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kMoeTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_prefill_max_tiles(max_tokens));
    auto up = [](std::size_t v) { return (v + 255) / 256 * 256; };
    std::size_t off = 0;
    off += up(sizeof(std::int32_t) * pairs);                  // idx
    off += up(sizeof(float) * pairs);                         // wts
    off += up(sizeof(std::int32_t) * kMoeExperts);            // counts
    off += up(sizeof(std::int32_t));                          // tiles_n
    off += up(sizeof(std::int32_t) * pairs);                  // pair_token
    off += up(sizeof(std::int32_t) * pairs);                  // pair_dst
    off += up(sizeof(std::uint16_t) * pairs * kMoeInter);     // act
    off += up(sizeof(std::uint16_t) * pairs * kMoeHidden);    // down
    off += up(sizeof(float) * max_tokens);                    // sh_gate
    off += up(sizeof(int4) * tiles);                          // tiles
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kMoeTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_prefill_max_tiles(max_tokens));
    auto up = [](std::size_t v) { return (v + 255) / 256 * 256; };
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off += up(sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * kMoeExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t));
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<std::uint16_t*>(p + off);
    off += up(sizeof(std::uint16_t) * pairs * kMoeInter);
    ws.down = reinterpret_cast<std::uint16_t*>(p + off);
    off += up(sizeof(std::uint16_t) * pairs * kMoeHidden);
    ws.sh_gate = reinterpret_cast<float*>(p + off);
    off += up(sizeof(float) * max_tokens);
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off += up(sizeof(int4) * tiles);
    return ws;
}

void moe_route_prefill(const float* router_logits, std::int32_t router_ld,
                       const float* shared_logits, std::int32_t T, std::int32_t* idx, float* wts,
                       float* sh_gate, std::int32_t* counts, hipStream_t stream) {
    if (T <= 0) return;
    // The EXL3 prefill path uses this histogram route even when decode
    // routes directly. It has one wave per token and 256 global counters.
    static const int limit = [] {
        const char* v = std::getenv("QWR_ASTRA_LONG_CHUNK");
        return v && std::atoi(v) == 1 ? 2048 : 512;
    }();
    require(T <= limit, "moe_route_prefill: T exceeds configured prefill range");
    require(router_logits != nullptr && idx != nullptr && wts != nullptr && sh_gate != nullptr &&
                counts != nullptr,
            "moe_route_prefill: null pointer");
    require(router_ld >= kMoeExperts, "moe_route_prefill: router_ld < 256");
    require(hipMemsetAsync(counts, 0, sizeof(std::int32_t) * kMoeExperts, stream) == hipSuccess,
            "moe_route_prefill: memset failed");
    const int tw = (T + kPreWarps - 1) / kPreWarps;
    moe_prefill_topk_kernel<<<tw, kPreWarps * 32, 0, stream>>>(
        router_logits, router_ld, shared_logits, T, idx, wts, counts, sh_gate, kMoeTopK);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("moe_route_prefill: launch failed");
    }
}

void moe_route_topk(const float* router_logits, std::int32_t router_ld,
                    const float* shared_logits, std::int32_t T, std::int32_t* idx, float* wts,
                    float* sh_gate, hipStream_t stream) {
    if (T <= 0) return;
    require(T <= 512, "moe_route_topk: T must be <= 512");
    require(router_logits != nullptr && idx != nullptr && wts != nullptr && sh_gate != nullptr,
            "moe_route_topk: null pointer");
    require(router_ld >= kMoeExperts, "moe_route_topk: router_ld < 256");
    static const bool topk_fast = [] {
        const char* v = std::getenv("QWR_VA_TOPK_FAST");
        return v != nullptr && std::atoi(v) == 1;
    }();
    if (topk_fast && T == 4) {
        moe_route_topk_t4_kernel<<<T, 256, 0, stream>>>(
            router_logits, router_ld, shared_logits, idx, wts, sh_gate, env_moe_eq4_k(),
            env_moe_eq4_mink(), env_moe_eq4_mass());
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("moe_route_topk: fast launch failed");
        }
        return;
    }
    // Same top-k kernel as the prefill route, minus the per-layer counts memset and the unused
    // atomicAdd: idx/wts/sh_gate are bit-identical to moe_route_prefill for the same logits.
    const int tw = (T + kPreWarps - 1) / kPreWarps;
    moe_prefill_topk_kernel<<<tw, kPreWarps * 32, 0, stream>>>(
        router_logits, router_ld, shared_logits, T, idx, wts, nullptr, sh_gate,
        env_moe_eq4_k(), env_moe_eq4_mink(), env_moe_eq4_mass());
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("moe_route_topk: launch failed");
    }
}

void moe_prefill(const std::uint16_t* x_bf16, const float* router_logits, std::int32_t router_ld,
                 const float* shared_logits, std::int32_t T, const IqExperts& experts,
                 const float* y_shared, const float* inj, float* X,
                 const MoePrefillWorkspace& ws, bool /*pdl*/, hipStream_t stream) {
    if (T <= 0) return;
    require(T <= 512, "moe_prefill: T must be <= 512");
    require(router_logits != nullptr && x_bf16 != nullptr && inj != nullptr && X != nullptr,
            "moe_prefill: null pointer");
    require(router_ld >= kMoeExperts, "moe_prefill: router_ld < 256");
    require(experts_ready(experts), "moe_prefill: expert binding is inconsistent");
    require(ws.idx != nullptr && ws.wts != nullptr && ws.counts != nullptr && ws.tiles_n != nullptr &&
                ws.pair_token != nullptr && ws.pair_dst != nullptr && ws.act != nullptr &&
                ws.down != nullptr && ws.sh_gate != nullptr && ws.tiles != nullptr,
            "moe_prefill: null workspace");

    require(hipMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kMoeExperts, stream) == hipSuccess,
            "moe_prefill: memset failed");

    const int tw = (T + kPreWarps - 1) / kPreWarps;
    moe_prefill_topk_kernel<<<tw, kPreWarps * 32, 0, stream>>>(
        router_logits, router_ld, shared_logits, T, ws.idx, ws.wts, ws.counts, ws.sh_gate, kMoeTopK);
    moe_prefill_route_kernel<<<1, 256, 0, stream>>>(ws.idx, T, ws);

    const int max_tiles = moe_prefill_max_tiles(T);
    moe_prefill_up_kernel<<<dim3(kPreUpGrid, max_tiles), kPreWarps * 32, 0, stream>>>(
        experts, ws, x_bf16);
    moe_prefill_down_kernel<<<dim3(kPreDnGrid, max_tiles), kPreWarps * 32, 0, stream>>>(experts, ws);
    moe_prefill_combine_kernel<<<T, kMoeHidden / 4, 0, stream>>>(
        ws.down, ws.wts, y_shared, ws.sh_gate, inj, X);
}

}  // namespace qwr::kernels
