// MoE router for decode/verify (Q4 blueprint §5.7 QR3 deliverable 1).
//
// One Wave32 warp per token, FP32 throughout:
//   softmax over the 256 router logits -> top-8 (ties -> lower expert id) -> renormalize,
//   sigmoid of the shared-expert gate logit,
//   q8_1 quantization of the token's MoE input row (the expert kernels' activation format),
//   the unique-expert work list (slot mask dedup) for this verify step.
//
// Determinism: fixed butterfly reductions, no atomics, no run-dependent reordering, so two
// replays of the same input produce bit-identical idx/wts/act.

#include "kernels/moe/moe.h"

#include "kernels/common/pdl.cuh"
#include "kernels/moe/moe_dot.cuh"

#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace moe_quant;

constexpr int kRouteWarps = 1;

// ------------------------------------------------------------------------------------ router
__global__ void __launch_bounds__(32 * kRouteWarps) moe_route_kernel(
    const float* __restrict__ logits, std::int32_t ld, const float* __restrict__ shared_logits,
    const std::uint16_t* __restrict__ x, std::int32_t M, std::int32_t* __restrict__ idx,
    float* __restrict__ wts, float* __restrict__ sh_gate, MoeQ8_1* __restrict__ xq) {
    pdl_trigger();
    pdl_wait();
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= M) return;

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

    // Top-8 over the 256 probabilities. The (probability, id) total order keeps the selection
    // exact and deterministic; ties resolve to the lower expert id.
    std::uint64_t keys[8];
    std::uint64_t my_best = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        keys[i] = order_key(p[i] * inv_sum, lane + 32 * i);
        my_best = keys[i] > my_best ? keys[i] : my_best;
    }

    int sel_e[kMoeTopK];
    float sel_w[kMoeTopK];
#pragma unroll
    for (int k = 0; k < kMoeTopK; ++k) {
        std::uint64_t win = my_best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint64_t other = __shfl_xor(win, o);
            win = other > win ? other : win;
        }
        sel_e[k] = key_id(win);
        sel_w[k] = key_score(win);
        if (my_best == win) {
            std::uint64_t next = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kMoeTopK; ++k) {
            idx[t * kMoeTopK + k] = sel_e[k];
            wts[t * kMoeTopK + k] = sel_w[k] * inv_w;
        }
        float gate = 1.0f;
        if (shared_logits != nullptr) {
            gate = shared_logits[t];
        } else if (ld >= kMoeExperts + 1) {
            gate = row[kMoeExperts];
        }
        sh_gate[t] = sigmoid(gate);
    }

    // q8_1 activations for this token: 64 blocks, 2 per lane.
    const std::uint16_t* xr = x + static_cast<std::int64_t>(t) * kMoeHidden;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        quantize_bf16_32(xr + lane * 64 + b * 32, xq[t * kMoeXqBlocks + 2 * lane + b]);
    }
}

// ------------------------------------------------------------------------------------ dedup
// Builds the (unique expert, slot mask) list for this step. Up to 128 slots, one warp.
// Four ballots form the two 64-bit mask words; a slot is emitted at its first set bit, so
// replays produce identical work lists (and T <= 8 keeps the old ascending order).
static_assert(kMoeSlots <= 128, "moe dedup: the 4-ballot mask covers at most 128 slots");
__global__ void __launch_bounds__(32) moe_dedup_kernel(const std::int32_t* __restrict__ idx,
                                                       std::int32_t nslots,
                                                       std::int32_t* __restrict__ uniq,
                                                       std::uint64_t* __restrict__ uniq_mask,
                                                       std::int32_t* __restrict__ uniq_n) {
    const int lane = static_cast<int>(threadIdx.x);
    const std::int32_t v0 = lane < nslots ? idx[lane] : -1;
    const std::int32_t v1 = (lane + 32) < nslots ? idx[lane + 32] : -1;
    const std::int32_t v2 = (lane + 64) < nslots ? idx[lane + 64] : -1;
    const std::int32_t v3 = (lane + 96) < nslots ? idx[lane + 96] : -1;
    std::int32_t count = 0;
    for (int s = 0; s < nslots; ++s) {
        const std::int32_t e =
            __shfl(s < 32 ? v0 : s < 64 ? v1 : s < 96 ? v2 : v3, s & 31);
        const std::uint64_t w0 = static_cast<std::uint64_t>(__ballot(v0 == e)) |
                                 (static_cast<std::uint64_t>(__ballot(v1 == e)) << 32);
        const std::uint64_t w1 = static_cast<std::uint64_t>(__ballot(v2 == e)) |
                                 (static_cast<std::uint64_t>(__ballot(v3 == e)) << 32);
        const int first = w0 != 0 ? __ffsll(static_cast<long long>(w0)) - 1
                          : w1 != 0 ? 64 + __ffsll(static_cast<long long>(w1)) - 1
                                    : -1;
        if (first != s) continue;
        if (lane == 0) {
            uniq[count]                         = e;
            uniq_mask[kMoeMaskWords * count]     = w0;
            uniq_mask[kMoeMaskWords * count + 1] = w1;
        }
        ++count;
    }
    if (lane == 0) *uniq_n = count;
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

}  // namespace

void moe_route_decode(const float* router_logits, std::int32_t router_ld,
                      const float* shared_logits, const std::uint16_t* x_bf16, std::int32_t M,
                      const MoeDecodeWorkspace& ws, bool /*pdl*/, hipStream_t stream) {
    require(M >= 1 && M <= kMoeMaxTokens, "moe_route_decode: M must be in 1..16");
    require(router_logits != nullptr && x_bf16 != nullptr, "moe_route_decode: null pointer");
    require(ws.idx != nullptr && ws.wts != nullptr && ws.sh_gate != nullptr && ws.xq != nullptr &&
                ws.uniq != nullptr && ws.uniq_mask != nullptr && ws.uniq_n != nullptr,
            "moe_route_decode: null workspace");
    require(router_ld >= kMoeExperts, "moe_route_decode: router_ld < 256");
    // pdl is accepted for call-site compatibility; gfx1101 has no programmatic dependent launch.
    moe_route_kernel<<<M, 32, 0, stream>>>(router_logits, router_ld, shared_logits, x_bf16, M,
                                           ws.idx, ws.wts, ws.sh_gate, ws.xq);
    moe_dedup_kernel<<<1, 32, 0, stream>>>(ws.idx, M * kMoeTopK, ws.uniq, ws.uniq_mask, ws.uniq_n);
}

}  // namespace qwr::kernels
