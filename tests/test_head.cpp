// QR2 acceptance test for the head kernels:
//   * argmax is exact and breaks ties toward the lower id
//   * greedy sampling equals argmax
//   * the truncated top-20 distribution matches a CPU sort (ids exact, probs ~1e-5)
//   * exact speculative acceptance over a matching draft chain
//   * IQ4_NL embedding gather matches a CPU decode
//   * lm_head routes Q8_0/Q4_K/Q5_K through linear_q with the StoreF32 epilogue
#include "core/device.h"
#include "kernels/common/ggml_types.h"
#include "kernels/common/gpu_types.h"
#include "kernels/common/iq_tables.cuh"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using qwr::kernels::Bf16;
using qwr::kernels::DraftDistribution;
using qwr::kernels::GgmlType;
using qwr::kernels::QWeight;
using qwr::kernels::SamplingConfig;
using qwr::kernels::ggml::block_q4_K;
using qwr::kernels::ggml::block_q5_K;
using qwr::kernels::ggml::block_q8_0;
using qwr::kernels::ggml::block_q8_1;
using qwr::kernels::ggml::block_iq4_nl;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

float half_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t sign = (bits & 0x8000u) ? 0x80000000u : 0u;
    const std::uint32_t exp  = (bits >> 10) & 0x1Fu;
    const std::uint32_t mant = bits & 0x3FFu;
    std::uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

std::uint16_t f16_bits(float x) {
    const __half h = __float2half(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <class T>
T* dev_alloc(std::size_t count) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed");
    }
    return static_cast<T*>(p);
}

qwr::DeviceContext* g_ctx = nullptr;

hipStream_t stream() { return nullptr; }

// ---------------------------------------------------------------------------------------------

void test_argmax(int vocab) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (auto& v : logits) v = dist(rng);

    // Ties: ids 11 and 900 share the maximum, so the answer is 11.
    logits[11]  = 3.25f;
    logits[900] = 3.25f;
    logits[17]  = 3.25f;
    for (int i = 0; i < vocab; ++i) {
        if (i != 11 && i != 17 && i != 900) logits[static_cast<std::size_t>(i)] = -1.0f;
    }

    float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
    int* d_out      = dev_alloc<int>(1);
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    qwr::kernels::argmax(d_logits, 1, vocab, d_out, stream());
    int got = -1;
    QWR_HIP_CHECK(hipMemcpy(&got, d_out, sizeof(int), hipMemcpyDeviceToHost));
    CHECK(got == 11);

    // All-zero logits: every id ties, so 0 wins.
    std::vector<float> zeros(static_cast<std::size_t>(vocab), 0.0f);
    QWR_HIP_CHECK(hipMemcpy(d_logits, zeros.data(), zeros.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    qwr::kernels::argmax(d_logits, 1, vocab, d_out, stream());
    QWR_HIP_CHECK(hipMemcpy(&got, d_out, sizeof(int), hipMemcpyDeviceToHost));
    CHECK(got == 0);

    QWR_HIP_CHECK(hipFree(d_out));
    QWR_HIP_CHECK(hipFree(d_logits));
}

struct CpuCandidate {
    float value;
    int id;
};

void test_sampling(int vocab) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);

    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (auto& v : logits) v = dist(rng);

    float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));

    SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;

    float* d_cfg = dev_alloc<float>(1);  // unused; the config lives in a mixed buffer
    static_cast<void>(d_cfg);

    void* d_cfg_raw = nullptr;
    QWR_HIP_CHECK(hipMalloc(&d_cfg_raw, sizeof(SamplingConfig)));
    QWR_HIP_CHECK(hipMemcpy(d_cfg_raw, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    int* d_positions = dev_alloc<int>(1);
    int position     = 5;
    QWR_HIP_CHECK(hipMemcpy(d_positions, &position, sizeof(int), hipMemcpyHostToDevice));

    int* d_out = dev_alloc<int>(1);
    DraftDistribution* d_dist = dev_alloc<DraftDistribution>(1);

    const std::size_t ws_bytes = qwr::kernels::sampling_workspace_bytes(vocab, 1);
    void* ws = nullptr;
    QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));

    qwr::kernels::sample_drafts(d_logits, 1, vocab, vocab, nullptr,
                                static_cast<const SamplingConfig*>(d_cfg_raw), d_positions, 0,
                                nullptr, nullptr, 0, d_out, d_dist, ws, ws_bytes, stream());

    DraftDistribution got{};
    QWR_HIP_CHECK(hipMemcpy(&got, d_dist, sizeof(got), hipMemcpyDeviceToHost));

    // CPU reference: sort by (value desc, id asc), keep 20, softmax, normalize.
    std::vector<CpuCandidate> cands;
    cands.reserve(static_cast<std::size_t>(vocab));
    for (int v = 0; v < vocab; ++v) cands.push_back({logits[static_cast<std::size_t>(v)], v});
    std::partial_sort(cands.begin(), cands.begin() + 20, cands.end(),
                      [](const CpuCandidate& a, const CpuCandidate& b) {
                          if (a.value != b.value) return a.value > b.value;
                          return a.id < b.id;
                      });
    cands.resize(20);

    double sum = 0.0;
    double probs[20];
    for (int j = 0; j < 20; ++j) {
        probs[j] = std::exp(static_cast<double>(cands[j].value) -
                            static_cast<double>(cands[0].value));
        sum += probs[j];
    }
    CHECK(got.n == 20);
    for (int j = 0; j < 20; ++j) {
        if (j >= got.n) break;
        CHECK(got.ids[j] == cands[static_cast<std::size_t>(j)].id);
        const double ref = probs[j] / sum;
        const double diff = std::fabs(static_cast<double>(got.probs[j]) - ref);
        if (!(diff <= 1e-5)) {
            std::printf("FAIL prob[%d] %.8f vs %.8f\n", j, static_cast<double>(got.probs[j]), ref);
            ++g_failures;
        }
    }

    // Greedy sample == argmax (ties lower id).
    SamplingConfig greedy = cfg;
    greedy.temperature    = 0.0f;
    QWR_HIP_CHECK(hipMemcpy(d_cfg_raw, &greedy, sizeof(greedy), hipMemcpyHostToDevice));
    qwr::kernels::sample(d_logits, 1, vocab, static_cast<const SamplingConfig*>(d_cfg_raw),
                         d_positions, 1, d_out, ws, ws_bytes, stream());
    int picked = -1;
    QWR_HIP_CHECK(hipMemcpy(&picked, d_out, sizeof(int), hipMemcpyDeviceToHost));

    int expected = 0;
    for (int v = 1; v < vocab; ++v) {
        if (logits[static_cast<std::size_t>(v)] > logits[static_cast<std::size_t>(expected)]) {
            expected = v;
        }
    }
    CHECK(picked == expected);

    QWR_HIP_CHECK(hipFree(ws));
    QWR_HIP_CHECK(hipFree(d_dist));
    QWR_HIP_CHECK(hipFree(d_out));
    QWR_HIP_CHECK(hipFree(d_positions));
    QWR_HIP_CHECK(hipFree(d_cfg_raw));
    QWR_HIP_CHECK(hipFree(d_cfg));
    QWR_HIP_CHECK(hipFree(d_logits));
}

void test_speculative_greedy(int vocab, int k) {
    // Column i's argmax equals drafts[i] for i < k, so all drafts are accepted and the terminal
    // is the argmax of column k.
    std::vector<float> logits(static_cast<std::size_t>(k + 1) * vocab, -4.0f);
    std::vector<int> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        const int winner = 100 + 7 * i;
        logits[static_cast<std::size_t>(i) * vocab + static_cast<std::size_t>(winner)] = 9.0f;
        if (i < k) drafts[static_cast<std::size_t>(i)] = winner;
    }

    float* d_logits = dev_alloc<float>(logits.size());
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));

    int* d_drafts = dev_alloc<int>(static_cast<std::size_t>(k));
    QWR_HIP_CHECK(hipMemcpy(d_drafts, drafts.data(), drafts.size() * sizeof(int),
                            hipMemcpyHostToDevice));

    int* d_extent = dev_alloc<int>(1);
    const int extent = k;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(int), hipMemcpyHostToDevice));

    int* d_targets = dev_alloc<int>(static_cast<std::size_t>(k + 1));
    std::vector<int> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 100 + 7 * i;
    QWR_HIP_CHECK(hipMemcpy(d_targets, targets.data(), targets.size() * sizeof(int),
                            hipMemcpyHostToDevice));

    SamplingConfig cfg;  // greedy
    void* d_cfg = nullptr;
    QWR_HIP_CHECK(hipMalloc(&d_cfg, sizeof(SamplingConfig)));
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    int* d_length = dev_alloc<int>(1);
    int* d_anchor = dev_alloc<int>(1);
    int* d_licensed = dev_alloc<int>(static_cast<std::size_t>(k + 1));
    int* d_licensed_count = dev_alloc<int>(1);
    int* d_accepted = dev_alloc<int>(1);
    const int length0 = 10;
    QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(int), hipMemcpyHostToDevice));

    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws = nullptr;
    QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));

    qwr::kernels::speculative_accept(d_targets, d_logits, d_drafts, d_extent, k, vocab,
                                     static_cast<const SamplingConfig*>(d_cfg), d_length, d_anchor,
                                     d_licensed, d_licensed_count, d_accepted, ws, ws_bytes,
                                     stream());

    int accepted = -1, licensed = -1, anchor = -1, length = 0;
    QWR_HIP_CHECK(hipMemcpy(&accepted, d_accepted, sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&licensed, d_licensed_count, sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&anchor, d_anchor, sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&length, d_length, sizeof(int), hipMemcpyDeviceToHost));

    CHECK(accepted == k);
    CHECK(licensed == k + 1);
    CHECK(anchor == 100 + 7 * k);
    CHECK(length == length0 + k + 1);

    std::vector<int> licensed_tokens(static_cast<std::size_t>(k + 1));
    QWR_HIP_CHECK(hipMemcpy(licensed_tokens.data(), d_licensed,
                            licensed_tokens.size() * sizeof(int), hipMemcpyDeviceToHost));
    for (int i = 0; i < k; ++i) CHECK(licensed_tokens[static_cast<std::size_t>(i)] == drafts[static_cast<std::size_t>(i)]);
    CHECK(licensed_tokens[static_cast<std::size_t>(k)] == 100 + 7 * k);

    QWR_HIP_CHECK(hipFree(ws));
    QWR_HIP_CHECK(hipFree(d_accepted));
    QWR_HIP_CHECK(hipFree(d_licensed_count));
    QWR_HIP_CHECK(hipFree(d_licensed));
    QWR_HIP_CHECK(hipFree(d_anchor));
    QWR_HIP_CHECK(hipFree(d_length));
    QWR_HIP_CHECK(hipFree(d_cfg));
    QWR_HIP_CHECK(hipFree(d_targets));
    QWR_HIP_CHECK(hipFree(d_extent));
    QWR_HIP_CHECK(hipFree(d_drafts));
    QWR_HIP_CHECK(hipFree(d_logits));
}

void test_embed_gather() {
    constexpr int kRows  = 6;
    constexpr int kDims  = 64;             // 2 IQ4_NL blocks per row
    constexpr int kBlocks = kDims / 32;
    constexpr std::size_t kRowBytes = kBlocks * sizeof(block_iq4_nl);

    std::mt19937 rng(23);
    std::vector<std::uint8_t> table(kRows * kRowBytes);
    std::vector<block_iq4_nl> blocks(kRows * kBlocks);
    for (auto& b : blocks) {
        b.d = __float2half(0.02f);
        for (int j = 0; j < 16; ++j) b.qs[j] = static_cast<std::uint8_t>(rng() & 0xFF);
    }
    std::memcpy(table.data(), blocks.data(), table.size());

    const int tokens[2] = {4, 1};

    float* d_x = dev_alloc<float>(2 * 4 * kDims);
    std::uint8_t* d_table = dev_alloc<std::uint8_t>(table.size());
    int* d_tokens = dev_alloc<int>(2);
    QWR_HIP_CHECK(hipMemcpy(d_table, table.data(), table.size(), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_tokens, tokens, sizeof(tokens), hipMemcpyHostToDevice));

    qwr::kernels::embed_gather(d_table, GgmlType::IQ4_NL, kDims, d_tokens, 2, d_x, nullptr,
                               stream());

    std::vector<float> host_x(2 * 4 * kDims);
    QWR_HIP_CHECK(hipMemcpy(host_x.data(), d_x, host_x.size() * sizeof(float),
                            hipMemcpyDeviceToHost));

    const auto& values = qwr::kernels::iq_tables::kvalues_iq4nl;
    for (int t = 0; t < 2; ++t) {
        const std::uint8_t* row = table.data() + static_cast<std::size_t>(tokens[t]) * kRowBytes;
        for (int d = 0; d < kDims; ++d) {
            const int blk = d / 32;
            const int off = d % 32;
            const auto& b = *reinterpret_cast<const block_iq4_nl*>(row +
                                                                   static_cast<std::size_t>(blk) *
                                                                       sizeof(block_iq4_nl));
            const int nib = off < 16 ? (b.qs[off] & 0xF) : (b.qs[off - 16] >> 4);
            const float ref = half_bits_to_f32(
                                  reinterpret_cast<const std::uint16_t*>(&b.d)[0]) *
                              static_cast<float>(values[nib]);
            for (int s = 0; s < 4; ++s) {
                const float got = host_x[static_cast<std::size_t>(t * 4 + s) * kDims + d];
                if (std::fabs(got - ref) > 1e-6f * (1.0f + std::fabs(ref))) {
                    std::printf("FAIL embed_gather t=%d s=%d d=%d %.6f vs %.6f\n", t, s, d,
                                static_cast<double>(got), static_cast<double>(ref));
                    ++g_failures;
                    return;
                }
            }
        }
    }

    QWR_HIP_CHECK(hipFree(d_tokens));
    QWR_HIP_CHECK(hipFree(d_table));
    QWR_HIP_CHECK(hipFree(d_x));
}

void encode_q8_0_row(const float* x, int k, std::uint8_t* dst) {
    for (int off = 0; off < k; off += 32) {
        auto* b = reinterpret_cast<block_q8_0*>(dst + static_cast<std::size_t>(off / 32) * sizeof(block_q8_0));
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[off + j]));
        const float d = amax / 127.0f;
        b->d          = __float2half(d);
        for (int j = 0; j < 32; ++j) {
            b->qs[j] = static_cast<std::int8_t>(
                std::clamp(static_cast<int>(std::lround(x[off + j] / d)), -127, 127));
        }
    }
}

void test_lm_head(int vocab, int k) {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> w(static_cast<std::size_t>(vocab) * k);
    for (auto& v : w) v = dist(rng);
    std::vector<std::uint8_t> blocks(w.size() / 32 * sizeof(block_q8_0));
    for (int r = 0; r < vocab; ++r) {
        encode_q8_0_row(w.data() + static_cast<std::size_t>(r) * k, k,
                        blocks.data() + static_cast<std::size_t>(r) * (k / 32) * sizeof(block_q8_0));
    }

    std::vector<float> x(static_cast<std::size_t>(k));
    for (auto& v : x) v = dist(rng);
    std::vector<Bf16> xb(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) xb[i] = qwr::kernels::float_to_bf16(x[i]);

    std::uint8_t* d_w = dev_alloc<std::uint8_t>(blocks.size());
    Bf16* d_x         = dev_alloc<Bf16>(xb.size());
    float* d_logits   = dev_alloc<float>(static_cast<std::size_t>(vocab));
    QWR_HIP_CHECK(hipMemcpy(d_w, blocks.data(), blocks.size(), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_x, xb.data(), xb.size() * sizeof(Bf16), hipMemcpyHostToDevice));

    QWeight weight;
    weight.data      = d_w;
    weight.type      = GgmlType::Q8_0;
    weight.n         = vocab;
    weight.k         = k;
    weight.row_bytes = static_cast<std::uint32_t>((k / 32) * sizeof(block_q8_0));

    const std::size_t ws_bytes = qwr::kernels::linear_workspace_bytes(weight, 1);
    void* ws = nullptr;
    if (ws_bytes != 0) QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));

    qwr::kernels::lm_head(d_x, 1, weight, d_logits, ws, ws_bytes, stream());

    std::vector<float> got(static_cast<std::size_t>(vocab));
    QWR_HIP_CHECK(hipMemcpy(got.data(), d_logits, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));

    double rms = 0.0;
    double ref_sq = 0.0;
    for (int r = 0; r < vocab; ++r) {
        double ref = 0.0;
        for (int j = 0; j < k; ++j) {
            const int blk = j / 32;
            const auto& b = *reinterpret_cast<const block_q8_0*>(
                blocks.data() + static_cast<std::size_t>(r) * (k / 32) * sizeof(block_q8_0) +
                static_cast<std::size_t>(blk) * sizeof(block_q8_0));
            const double d = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b.d)[0]);
            ref += d * b.qs[j % 32] *
                   static_cast<double>(qwr::kernels::bf16_to_float(xb[static_cast<std::size_t>(j)]));
        }
        const double diff = static_cast<double>(got[static_cast<std::size_t>(r)]) - ref;
        rms += diff * diff;
        ref_sq += ref * ref;
    }
    rms = std::sqrt(rms / vocab);
    const double rel = rms / std::max(1.0, std::sqrt(ref_sq / vocab));
    if (!(rel <= 1e-2)) {
        std::printf("FAIL lm_head rms %.3e (rel %.3e)\n", rms, rel);
        ++g_failures;
    }

    // Zero activation must give exactly zero logits for every supported block type.
    std::vector<Bf16> zero(x.size(), qwr::kernels::float_to_bf16(0.0f));
    QWR_HIP_CHECK(hipMemcpy(d_x, zero.data(), zero.size() * sizeof(Bf16), hipMemcpyHostToDevice));
    for (GgmlType t : {GgmlType::Q4_K, GgmlType::Q5_K}) {
        const std::size_t rb = qwr::kernels::ggml::row_bytes(t, k);
        std::vector<std::uint8_t> zb(static_cast<std::size_t>(vocab) * rb, 0);
        if (t == GgmlType::Q4_K) {
            for (int r = 0; r < vocab; ++r) {
                auto* b = reinterpret_cast<block_q4_K*>(
                    zb.data() + static_cast<std::size_t>(r) * rb);
                b->d = __float2half(1.0f);
                b->dmin = __float2half(0.0f);
            }
        } else {
            for (int r = 0; r < vocab; ++r) {
                auto* b = reinterpret_cast<block_q5_K*>(
                    zb.data() + static_cast<std::size_t>(r) * rb);
                b->d = __float2half(1.0f);
                b->dmin = __float2half(0.0f);
            }
        }
        std::uint8_t* d_zb = dev_alloc<std::uint8_t>(zb.size());
        QWR_HIP_CHECK(hipMemcpy(d_zb, zb.data(), zb.size(), hipMemcpyHostToDevice));
        weight.data      = d_zb;
        weight.type      = t;
        weight.row_bytes = static_cast<std::uint32_t>(rb);
        const std::size_t zb_ws = qwr::kernels::linear_workspace_bytes(weight, 1);
        void* zw = nullptr;
        if (zb_ws != 0) QWR_HIP_CHECK(hipMalloc(&zw, zb_ws));
        qwr::kernels::lm_head(d_x, 1, weight, d_logits, zw, zb_ws, stream());
        QWR_HIP_CHECK(hipMemcpy(got.data(), d_logits, got.size() * sizeof(float),
                                hipMemcpyDeviceToHost));
        for (float v : got) {
            if (v != 0.0f) {
                std::printf("FAIL lm_head zero-x nonzero for type %u\n",
                            static_cast<unsigned>(t));
                ++g_failures;
                break;
            }
        }
        if (zw != nullptr) QWR_HIP_CHECK(hipFree(zw));
        QWR_HIP_CHECK(hipFree(d_zb));
    }

    if (ws != nullptr) QWR_HIP_CHECK(hipFree(ws));
    QWR_HIP_CHECK(hipFree(d_logits));
    QWR_HIP_CHECK(hipFree(d_x));
    QWR_HIP_CHECK(hipFree(d_w));
}

void test_mtp_round() {
    constexpr int k = 3;
    std::vector<int> verify_ids = {10, 11, 12, 13};
    const int next_anchor = 20;
    const int accepted = 2;
    const int frontier = 40;
    const int remaining = 8;
    const int licensed = 3;

    int* d_verify = dev_alloc<int>(4);
    int* d_next = dev_alloc<int>(1);
    int* d_accept = dev_alloc<int>(1);
    int* d_frontier = dev_alloc<int>(1);
    int* d_remaining = dev_alloc<int>(1);
    int* d_licensed = dev_alloc<int>(1);
    int* d_align = dev_alloc<int>(4);
    int* d_extent = dev_alloc<int>(1);
    int* d_pos = dev_alloc<int>(4);
    int* d_valid = dev_alloc<int>(4);

    QWR_HIP_CHECK(hipMemcpy(d_verify, verify_ids.data(), 4 * sizeof(int), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_next, &next_anchor, sizeof(int), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_accept, &accepted, sizeof(int), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_frontier, &frontier, sizeof(int), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_remaining, &remaining, sizeof(int), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_licensed, &licensed, sizeof(int), hipMemcpyHostToDevice));

    qwr::kernels::mtp_prepare_next_round(d_verify, k, d_next, d_accept, d_frontier, d_remaining,
                                         d_licensed, 1000, d_align, d_extent, d_pos, d_valid,
                                         stream());

    int align[4] = {}, extent = -1, pos[4] = {}, valid[4] = {};
    QWR_HIP_CHECK(hipMemcpy(align, d_align, 4 * sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&extent, d_extent, sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(pos, d_pos, 4 * sizeof(int), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(valid, d_valid, 4 * sizeof(int), hipMemcpyDeviceToHost));

    CHECK(align[0] == 11);
    CHECK(align[1] == 12);
    CHECK(align[2] == 20);
    CHECK(align[3] == 20);
    // remaining - licensed = 5 -> budget extent 4, clamped to k = 3.
    CHECK(extent == 3);
    CHECK(pos[0] == 40 && pos[1] == 41);
    CHECK(valid[0] == 1 && valid[1] == 1);

    QWR_HIP_CHECK(hipFree(d_valid));
    QWR_HIP_CHECK(hipFree(d_pos));
    QWR_HIP_CHECK(hipFree(d_extent));
    QWR_HIP_CHECK(hipFree(d_align));
    QWR_HIP_CHECK(hipFree(d_licensed));
    QWR_HIP_CHECK(hipFree(d_remaining));
    QWR_HIP_CHECK(hipFree(d_frontier));
    QWR_HIP_CHECK(hipFree(d_accept));
    QWR_HIP_CHECK(hipFree(d_next));
    QWR_HIP_CHECK(hipFree(d_verify));
}

}  // namespace

int main() {
    try {
        qwr::DeviceContext ctx(0);
        ctx.bind_to_current_thread();
        g_ctx = &ctx;
        std::printf("test_head: %s wave%d\n", ctx.gcn_arch_name(), ctx.wavefront_size());
        if (ctx.wavefront_size() != 32) {
            std::printf("FAIL: expected wave32\n");
            return 1;
        }

        const int vocab = 1024;
        test_argmax(vocab);
        test_sampling(vocab);
        test_speculative_greedy(vocab, 4);
        test_embed_gather();
        test_lm_head(32, 256);
        test_mtp_round();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::printf("test_head: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_head: PASS\n");
    return 0;
}
