// Exactness test for the tiled T=1 sampler (sample_plain_topk / step_sample_tiled).
//
// Contract: for temperature > 0 the tiled route must emit the same token as step_kernels.cu's
// sample_kernel -- same top-20 candidates, same penalty adjustment, same __expf association,
// same min-p/top-p order, and the same counter RNG (seed, *position, purpose). The test compares
// the two kernels token-for-token over vocabulary sizes that exercise 2..64 tiles, random and
// tie-heavy logits, temperatures/filters/penalties, several positions/seeds/purposes, plus the
// greedy/tiny-vocab/short-workspace fallbacks and replay over a dirty workspace.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

template <class T>
T* dev_alloc(std::size_t count) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed");
    }
    return static_cast<T*>(p);
}

hipStream_t stream() { return nullptr; }

struct CaseConfig {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    float presence;
    float frequency;
};

const CaseConfig kCases[] = {
    {1.0f, 20, 1.00f, 0.00f, 0.0f, 0.0f},  // the measured point: temp 1.0 / top_k 20
    {1.0f, 50, 1.00f, 0.00f, 0.0f, 0.0f},  // top_k is ignored by the plain sampler
    {1.0f, 5, 1.00f, 0.00f, 0.0f, 0.0f},
    {0.7f, 20, 0.90f, 0.02f, 0.0f, 0.0f},
    {1.3f, 20, 0.95f, 0.00f, 0.0f, 0.0f},
    {0.05f, 20, 1.00f, 0.00f, 0.0f, 0.0f},
    {2.0f, 20, 0.80f, 0.01f, 0.0f, 0.0f},
    {1.0f, 20, 1.00f, 0.00f, 0.4f, 0.2f},  // penalties
    {0.8f, 20, 0.90f, 0.02f, 0.3f, 0.1f},  // penalties + min-p/top-p
};

std::vector<float> make_logits(int vocab, std::uint32_t seed, int style) {
    std::mt19937 rng(seed);
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    if (style == 0) {
        std::uniform_real_distribution<float> d(-8.0f, 8.0f);
        for (auto& v : logits) v = d(rng);
    } else if (style == 1) {
        // Many exact ties and duplicated values; ties must break to the lower id.
        std::uniform_int_distribution<int> d(-24, 24);
        for (auto& v : logits) v = static_cast<float>(d(rng)) * 0.25f;
        for (int i = 0; i < vocab / 16; ++i) {
            logits[static_cast<std::size_t>(rng()) % static_cast<std::size_t>(vocab)] =
                logits[static_cast<std::size_t>(rng()) % static_cast<std::size_t>(vocab)];
        }
        logits[0] = -0.0f;
        logits[1] = 0.0f;
    } else {
        // The top-20 is a block of ±0.0 tokens: the sampled loop treats -0.0 and +0.0 as equal
        // and breaks by id, so the tiled key must canonicalize zero too (not order -0 < +0).
        std::fill(logits.begin(), logits.end(), -1000.0f);
        const int zeros = std::min(vocab, 64);
        for (int i = 0; i < zeros; ++i) {
            logits[static_cast<std::size_t>(i)] = (i % 2) ? 0.0f : -0.0f;
        }
        // A few nonzero exact ties below the zeros so the boundary is not just zeros.
        for (int i = zeros; i < std::min(vocab, zeros + 8); ++i) {
            logits[static_cast<std::size_t>(i)] = (i % 2) ? 1.0f : 2.0f;
        }
    }
    return logits;
}

std::vector<std::int32_t> make_counts(int vocab, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, 3);
    std::vector<std::int32_t> counts(static_cast<std::size_t>(vocab));
    for (auto& c : counts) c = d(rng) == 0 ? 0 : d(rng);
    return counts;
}

void run_vocab(int vocab) {
    const std::size_t ws_bytes = qwr::kernels::sampling_workspace_bytes(vocab, 1);
    void* ws = nullptr;
    QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));

    int* d_position = dev_alloc<int>(1);
    int* d_out_plain = dev_alloc<int>(1);
    int* d_out_fast = dev_alloc<int>(1);
    qwr::kernels::SamplingConfig* d_cfg_plain = dev_alloc<qwr::kernels::SamplingConfig>(1);
    qwr::kernels::SamplingConfig* d_cfg_fast = dev_alloc<qwr::kernels::SamplingConfig>(1);
    std::int32_t* d_counts_plain = dev_alloc<std::int32_t>(static_cast<std::size_t>(vocab));
    std::int32_t* d_counts_fast = dev_alloc<std::int32_t>(static_cast<std::size_t>(vocab));

    const std::vector<std::int32_t> counts_seed =
        make_counts(vocab, 0xC0FFEEu + std::uint32_t(vocab));
    int checked = 0;
    int mismatches = 0;

    for (int style = 0; style < 3; ++style) {
        const std::vector<float> logits = make_logits(vocab, 0x51EEDu + std::uint32_t(style),
                                                      style);
        float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
        QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                                hipMemcpyHostToDevice));

        for (const CaseConfig& tc : kCases) {
            const bool penalties = tc.presence != 0.0f || tc.frequency != 0.0f;
            for (int position : {0, 7, 12345}) {
                for (std::uint64_t seed :
                     {std::uint64_t{0}, std::uint64_t{0x9E3779B97F4A7C15ull}}) {
                    for (int purpose : {qwr::kernels::kSamplePurposeDecode,
                                        qwr::kernels::kSamplePurposeDraft}) {
                        qwr::kernels::SamplingConfig cp{};
                        cp.temperature      = tc.temperature;
                        cp.top_k            = tc.top_k;
                        cp.top_p            = tc.top_p;
                        cp.min_p            = tc.min_p;
                        cp.presence_penalty = tc.presence;
                        cp.frequency_penalty = tc.frequency;
                        cp.seed             = seed;
                        cp.token_counts     = penalties ? d_counts_plain : nullptr;
                        qwr::kernels::SamplingConfig cf = cp;
                        cf.token_counts                 = penalties ? d_counts_fast : nullptr;
                        if (penalties) {
                            QWR_HIP_CHECK(hipMemcpy(d_counts_plain, counts_seed.data(),
                                                    counts_seed.size() * sizeof(std::int32_t),
                                                    hipMemcpyHostToDevice));
                            QWR_HIP_CHECK(hipMemcpy(d_counts_fast, counts_seed.data(),
                                                    counts_seed.size() * sizeof(std::int32_t),
                                                    hipMemcpyHostToDevice));
                        }

                        QWR_HIP_CHECK(hipMemcpy(d_cfg_plain, &cp, sizeof(cp),
                                                hipMemcpyHostToDevice));
                        QWR_HIP_CHECK(hipMemcpy(d_cfg_fast, &cf, sizeof(cf),
                                                hipMemcpyHostToDevice));
                        QWR_HIP_CHECK(hipMemcpy(d_position, &position, sizeof(int),
                                                hipMemcpyHostToDevice));

                        // Dirty the workspace so stale partial keys cannot influence the result.
                        QWR_HIP_CHECK(hipMemset(ws, 0xAA, ws_bytes));
                        qwr::model::step_sample(d_logits, vocab, d_cfg_plain, d_position, purpose,
                                                d_out_plain, stream());
                        qwr::model::step_sample_tiled(d_logits, vocab, d_cfg_fast, d_position,
                                                      purpose, d_out_fast, ws, ws_bytes, stream());
                        QWR_HIP_CHECK(hipStreamSynchronize(stream()));

                        int plain = -1, fast = -1;
                        QWR_HIP_CHECK(hipMemcpy(&plain, d_out_plain, sizeof(int),
                                                hipMemcpyDeviceToHost));
                        QWR_HIP_CHECK(hipMemcpy(&fast, d_out_fast, sizeof(int),
                                                hipMemcpyDeviceToHost));
                        ++checked;
                        if (plain != fast) {
                            ++mismatches;
                            std::printf(
                                "MISMATCH vocab=%d style=%d temp=%.3f top_k=%d top_p=%.2f "
                                "min_p=%.3f pen=%.2f/%.2f pos=%d seed=%llu purpose=%d: "
                                "plain=%d fast=%d\n",
                                vocab, style, tc.temperature, tc.top_k, tc.top_p, tc.min_p,
                                tc.presence, tc.frequency, position,
                                static_cast<unsigned long long>(seed), purpose, plain, fast);
                        }
                    }
                }
            }
        }
        QWR_HIP_CHECK(hipFree(d_logits));
    }
    CHECK(mismatches == 0);
    std::printf("test_sampler_fast: vocab=%d checked=%d mismatches=%d\n", vocab, checked,
                mismatches);

    QWR_HIP_CHECK(hipFree(d_counts_fast));
    QWR_HIP_CHECK(hipFree(d_counts_plain));
    QWR_HIP_CHECK(hipFree(d_cfg_fast));
    QWR_HIP_CHECK(hipFree(d_cfg_plain));
    QWR_HIP_CHECK(hipFree(d_out_fast));
    QWR_HIP_CHECK(hipFree(d_out_plain));
    QWR_HIP_CHECK(hipFree(d_position));
    QWR_HIP_CHECK(hipFree(ws));
}

void run_direct_kernel(int vocab) {
    // Exercise sample_plain_topk() without the step wrapper's fallbacks, and check replay over a
    // dirty workspace is idempotent.
    const std::size_t ws_bytes = qwr::kernels::sampling_workspace_bytes(vocab, 1);
    void* ws = nullptr;
    QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));
    const std::vector<float> logits = make_logits(vocab, 0xD1CEu, 0);
    float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    qwr::kernels::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.seed        = 0x123456789ABCDEFull;
    auto* d_cfg = dev_alloc<qwr::kernels::SamplingConfig>(1);
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
    int position = 4096;
    int* d_position = dev_alloc<int>(1);
    QWR_HIP_CHECK(hipMemcpy(d_position, &position, sizeof(int), hipMemcpyHostToDevice));
    int* d_out = dev_alloc<int>(1);

    int first = -1;
    for (int replay = 0; replay < 3; ++replay) {
        QWR_HIP_CHECK(hipMemset(ws, 0xAA, ws_bytes));
        qwr::kernels::sample_plain_topk(d_logits, vocab, d_cfg, d_position,
                                        qwr::kernels::kSamplePurposeDecode, d_out, ws, ws_bytes,
                                        stream());
        QWR_HIP_CHECK(hipStreamSynchronize(stream()));
        int got = -1;
        QWR_HIP_CHECK(hipMemcpy(&got, d_out, sizeof(int), hipMemcpyDeviceToHost));
        if (replay == 0) {
            first = got;
        } else {
            CHECK(got == first);
        }
    }
    CHECK(first >= 0 && first < vocab);

    QWR_HIP_CHECK(hipFree(d_out));
    QWR_HIP_CHECK(hipFree(d_position));
    QWR_HIP_CHECK(hipFree(d_cfg));
    QWR_HIP_CHECK(hipFree(d_logits));
    QWR_HIP_CHECK(hipFree(ws));
    std::printf("test_sampler_fast: direct kernel replay vocab=%d token=%d\n", vocab, first);
}

void run_graph_capture(int vocab) {
    const std::size_t ws_bytes = qwr::kernels::sampling_workspace_bytes(vocab, 1);
    void* ws = nullptr;
    QWR_HIP_CHECK(hipMalloc(&ws, ws_bytes));
    const std::vector<float> logits = make_logits(vocab, 0x9A11u, 0);
    float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    qwr::kernels::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.seed        = 0xABCDEF0123456789ull;
    auto* d_cfg = dev_alloc<qwr::kernels::SamplingConfig>(1);
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
    int position = 2048;
    int* d_position = dev_alloc<int>(1);
    QWR_HIP_CHECK(hipMemcpy(d_position, &position, sizeof(int), hipMemcpyHostToDevice));
    int* d_out = dev_alloc<int>(1);

    hipStream_t capture_stream = nullptr;
    QWR_HIP_CHECK(hipStreamCreate(&capture_stream));
    QWR_HIP_CHECK(hipStreamBeginCapture(capture_stream, hipStreamCaptureModeGlobal));
    qwr::kernels::sample_plain_topk(d_logits, vocab, d_cfg, d_position,
                                    qwr::kernels::kSamplePurposeDecode, d_out, ws, ws_bytes,
                                    capture_stream);
    hipGraph_t graph = nullptr;
    QWR_HIP_CHECK(hipStreamEndCapture(capture_stream, &graph));
    hipGraphExec_t exec = nullptr;
    QWR_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    int first = -1;
    for (int replay = 0; replay < 2; ++replay) {
        // Dirty the workspace outside the graph; the graph must overwrite it every replay.
        QWR_HIP_CHECK(hipMemsetAsync(ws, 0xAA, ws_bytes, capture_stream));
        QWR_HIP_CHECK(hipGraphLaunch(exec, capture_stream));
        QWR_HIP_CHECK(hipStreamSynchronize(capture_stream));
        int got = -1;
        QWR_HIP_CHECK(hipMemcpy(&got, d_out, sizeof(int), hipMemcpyDeviceToHost));
        if (replay == 0) {
            first = got;
        } else {
            CHECK(got == first);
        }
    }
    CHECK(first >= 0 && first < vocab);
    std::printf("test_sampler_fast: graph capture/replay vocab=%d token=%d\n", vocab, first);

    QWR_HIP_CHECK(hipGraphExecDestroy(exec));
    QWR_HIP_CHECK(hipGraphDestroy(graph));
    QWR_HIP_CHECK(hipStreamDestroy(capture_stream));
    QWR_HIP_CHECK(hipFree(d_out));
    QWR_HIP_CHECK(hipFree(d_position));
    QWR_HIP_CHECK(hipFree(d_cfg));
    QWR_HIP_CHECK(hipFree(d_logits));
    QWR_HIP_CHECK(hipFree(ws));
}

void run_fallbacks() {
    // A short workspace (temperature > 0, production-sized vocab) and a tiny vocabulary must
    // defer to the plain sampler and still match it exactly.
    for (int variant = 0; variant < 2; ++variant) {
        const int vocab = variant == 0 ? 4096 : 256;
        const std::vector<float> logits = make_logits(vocab, 0x6EEDu + std::uint32_t(variant), 0);
        float* d_logits = dev_alloc<float>(static_cast<std::size_t>(vocab));
        QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                                hipMemcpyHostToDevice));
        qwr::kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k       = 20;
        cfg.seed        = 0x77u + std::uint64_t(variant);
        auto* d_cfg = dev_alloc<qwr::kernels::SamplingConfig>(1);
        QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
        int position = 3;
        int* d_position = dev_alloc<int>(1);
        QWR_HIP_CHECK(hipMemcpy(d_position, &position, sizeof(int), hipMemcpyHostToDevice));
        int* d_a = dev_alloc<int>(1);
        int* d_b = dev_alloc<int>(1);
        // A null workspace covers the short/missing-workspace fallback; the 256-token case also
        // covers the tiny-vocabulary fallback.
        qwr::model::step_sample(d_logits, vocab, d_cfg, d_position, 1, d_a, stream());
        qwr::model::step_sample_tiled(d_logits, vocab, d_cfg, d_position, 1, d_b, nullptr, 0,
                                      stream());
        QWR_HIP_CHECK(hipStreamSynchronize(stream()));
        int a = -1, b = -1;
        QWR_HIP_CHECK(hipMemcpy(&a, d_a, sizeof(int), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&b, d_b, sizeof(int), hipMemcpyDeviceToHost));
        CHECK(a == b);
        QWR_HIP_CHECK(hipFree(d_b));
        QWR_HIP_CHECK(hipFree(d_a));
        QWR_HIP_CHECK(hipFree(d_position));
        QWR_HIP_CHECK(hipFree(d_cfg));
        QWR_HIP_CHECK(hipFree(d_logits));
    }
    std::printf("test_sampler_fast: fallbacks ok\n");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        qwr::DeviceContext ctx(0);
        ctx.bind_to_current_thread();
        std::printf("test_sampler_fast: %s wave%d\n", ctx.gcn_arch_name(), ctx.wavefront_size());
        if (ctx.wavefront_size() != 32) {
            std::printf("FAIL: expected wave32\n");
            return 1;
        }

        // One tile, odd-sized tiles, a multi-tile tail, and the production vocabulary (64 tiles,
        // 3,880 items per tile).
        for (int vocab : {257, 511, 512, 1537, 32768, 248320}) {
            std::printf("test_sampler_fast: begin vocab=%d\n", vocab);
            run_vocab(vocab);
        }
        std::printf("test_sampler_fast: begin direct kernel\n");
        run_direct_kernel(248320);
        std::printf("test_sampler_fast: begin graph capture\n");
        run_graph_capture(248320);
        std::printf("test_sampler_fast: begin fallbacks\n");
        run_fallbacks();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::printf("test_sampler_fast: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_sampler_fast: PASS\n");
    return 0;
}
