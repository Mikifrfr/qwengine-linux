// Device exactness test for the matched-support speculative sampling helpers.
//
// Runs the production launchers (step_spec_build_support / step_spec_build_union /
// step_spec_sample_residual) on small synthetic vocabularies and compares them with the host
// reference in step_kernels.h. Support construction is compared with a tolerance because the
// device uses __expf while the host reference uses std::exp; union/residual/pick arithmetic is
// compared bit for bit (same source, same float order). Skips cleanly when no GPU is present.
//
// This is a host C++ test that calls HIP (like test_dflash.cpp); a .cu test target links with the
// HIP CRT flags on Windows and cannot find mainCRTStartup.
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using qwr::kernels::DraftDistribution;
using qwr::kernels::SamplingConfig;
using qwr::model::SpecCandidateUnion;
namespace spec = qwr::model::spec;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void check_hip(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        std::cerr << "FAIL: " << what << ": " << hipGetErrorString(status) << "\n";
        std::exit(1);
    }
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

SamplingConfig config(float temperature, std::int32_t top_k, float top_p, float min_p) {
    SamplingConfig cfg;
    cfg.temperature = temperature;
    cfg.top_k       = top_k;
    cfg.top_p       = top_p;
    cfg.min_p       = min_p;
    cfg.seed        = 0x51EC7A11ull;
    return cfg;
}

DraftDistribution host_support(const float* logits, std::int32_t vocab, const SamplingConfig& cfg) {
    const std::int32_t cap = cfg.temperature > 0.0f ? spec::spec_candidate_cap(cfg, vocab) : 1;
    std::vector<std::pair<std::uint64_t, std::int32_t>> keys(vocab);
    for (std::int32_t v = 0; v < vocab; ++v) {
        const float adjusted = spec::spec_adjusted_logit(logits[v], v, cfg, nullptr, 0);
        keys[v] = {spec::spec_order_key(adjusted, v), v};
    }
    std::sort(keys.begin(), keys.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<float> vals(cap);
    std::vector<std::int32_t> ids(cap);
    for (std::int32_t j = 0; j < cap; ++j) {
        vals[j] = spec::spec_key_value(keys[std::size_t(j)].first);
        ids[j]  = spec::spec_key_id(keys[std::size_t(j)].first);
    }
    DraftDistribution out;
    spec::spec_normalize_sorted(cfg, vals.data(), ids.data(), cap, out);
    return out;
}

void compare_support(const DraftDistribution& got, const DraftDistribution& ref, const char* what) {
    require(got.n == ref.n, what);
    for (int j = 0; j < ref.n; ++j) {
        require(got.ids[j] == ref.ids[j], what);
        require(std::fabs(got.probs[j] - ref.probs[j]) <= 3.0e-5f, what);
    }
    float sum = 0.0f;
    for (int j = 0; j < got.n; ++j) { sum += got.probs[j]; }
    require(std::fabs(sum - 1.0f) <= 3.0e-5f, what);
}

void test_build_support() {
    constexpr std::int32_t rows  = 4;
    constexpr std::int32_t vocab = 37;
    std::vector<float> host(std::size_t(rows) * vocab);
    for (std::int32_t r = 0; r < rows; ++r) {
        for (std::int32_t v = 0; v < vocab; ++v) {
            float value = 0.0f;
            switch (r) {
                case 0: value = 0.25f * static_cast<float>(v % 5); break;  // many exact ties
                case 1: value = 3.0f - 0.1f * static_cast<float>(v); break;
                case 2: value = 0.05f * static_cast<float>((v * 13) % 29) - 0.4f; break;
                default: value = (v == 7) ? 10.0f : -0.01f * static_cast<float>(v); break;
            }
            host[std::size_t(r) * vocab + v] = value;
        }
    }

    float* d_logits = nullptr;
    DraftDistribution* d_support = nullptr;
    check_hip(hipMalloc(&d_logits, host.size() * sizeof(float)), "hipMalloc logits");
    check_hip(hipMalloc(&d_support, std::size_t(rows) * sizeof(DraftDistribution)),
              "hipMalloc support");
    check_hip(hipMemcpy(d_logits, host.data(), host.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              "copy logits");

    const SamplingConfig cfgs[] = {
        config(1.0f, 5, 1.0f, 0.0f),
        config(1.0f, 1, 1.0f, 0.0f),
        config(1.0f, 37, 1.0f, 0.0f),
        config(0.0f, 20, 1.0f, 0.0f),
    };
    for (const SamplingConfig& cfg : cfgs) {
        SamplingConfig* d_cfg = nullptr;
        check_hip(hipMalloc(&d_cfg, sizeof(SamplingConfig)), "hipMalloc cfg");
        check_hip(hipMemcpy(d_cfg, &cfg, sizeof(SamplingConfig), hipMemcpyHostToDevice), "copy cfg");
        qwr::model::step_spec_build_support(d_logits, rows, vocab, vocab, d_cfg, d_support,
                                            nullptr, 0, nullptr);
        std::vector<DraftDistribution> got(rows);
        check_hip(hipMemcpy(got.data(), d_support, got.size() * sizeof(DraftDistribution),
                            hipMemcpyDeviceToHost),
                  "copy support");
        for (std::int32_t r = 0; r < rows; ++r) {
            compare_support(got[std::size_t(r)], host_support(host.data() + std::size_t(r) * vocab,
                                                              vocab, cfg),
                            "build support");
        }
        check_hip(hipFree(d_cfg), "hipFree cfg");
    }

    // Truncation rules on a gap-separated row: min_p=.15, top_p=.95 keeps exactly three tokens.
    {
        constexpr std::int32_t gap_vocab = 32;
        std::vector<float> gap(gap_vocab);
        for (std::int32_t v = 0; v < gap_vocab; ++v) { gap[v] = -static_cast<float>(v); }
        check_hip(hipMemcpy(d_logits, gap.data(), gap.size() * sizeof(float),
                            hipMemcpyHostToDevice),
                  "copy gap logits");
        const SamplingConfig cfg = config(1.2f, 20, 0.95f, 0.15f);
        SamplingConfig* d_cfg = nullptr;
        check_hip(hipMalloc(&d_cfg, sizeof(SamplingConfig)), "hipMalloc gap cfg");
        check_hip(hipMemcpy(d_cfg, &cfg, sizeof(SamplingConfig), hipMemcpyHostToDevice),
                  "copy gap cfg");
        qwr::model::step_spec_build_support(d_logits, 1, gap_vocab, gap_vocab, d_cfg, d_support,
                                            nullptr, 0, nullptr);
        DraftDistribution got;
        check_hip(hipMemcpy(&got, d_support, sizeof(got), hipMemcpyDeviceToHost), "copy gap support");
        const DraftDistribution ref = host_support(gap.data(), gap_vocab, cfg);
        require(ref.n == 3, "gap reference keeps three");
        compare_support(got, ref, "gap truncation");
        check_hip(hipFree(d_cfg), "hipFree gap cfg");
    }

    check_hip(hipFree(d_support), "hipFree support");
    check_hip(hipFree(d_logits), "hipFree logits");
}

void test_union_and_residual() {
    constexpr std::int32_t rows = 3;
    std::vector<DraftDistribution> hp(rows), hq(rows);
    // Row 0: overlap with q support outside p.
    hp[0].n = 3;
    hp[0].ids[0] = 10; hp[0].ids[1] = 11; hp[0].ids[2] = 12;
    hp[0].probs[0] = 0.5f; hp[0].probs[1] = 0.3f; hp[0].probs[2] = 0.2f;
    hq[0].n = 3;
    hq[0].ids[0] = 11; hq[0].ids[1] = 20; hq[0].ids[2] = 10;
    hq[0].probs[0] = 0.45f; hq[0].probs[1] = 0.35f; hq[0].probs[2] = 0.20f;
    // Row 1: disjoint supports (q = 0 on every p id).
    hp[1].n = 2;
    hp[1].ids[0] = 1; hp[1].ids[1] = 2;
    hp[1].probs[0] = 0.6f; hp[1].probs[1] = 0.4f;
    hq[1].n = 2;
    hq[1].ids[0] = 3; hq[1].ids[1] = 4;
    hq[1].probs[0] = 0.7f; hq[1].probs[1] = 0.3f;
    // Row 2: q = p (zero residual mass).
    hp[2].n = 2;
    hp[2].ids[0] = 7; hp[2].ids[1] = 8;
    hp[2].probs[0] = 0.8f; hp[2].probs[1] = 0.2f;
    hq[2] = hp[2];

    DraftDistribution* d_p = nullptr;
    DraftDistribution* d_q = nullptr;
    SpecCandidateUnion* d_union = nullptr;
    check_hip(hipMalloc(&d_p, rows * sizeof(DraftDistribution)), "hipMalloc p");
    check_hip(hipMalloc(&d_q, rows * sizeof(DraftDistribution)), "hipMalloc q");
    check_hip(hipMalloc(&d_union, rows * sizeof(SpecCandidateUnion)), "hipMalloc union");
    check_hip(hipMemcpy(d_p, hp.data(), rows * sizeof(DraftDistribution), hipMemcpyHostToDevice),
              "copy p");
    check_hip(hipMemcpy(d_q, hq.data(), rows * sizeof(DraftDistribution), hipMemcpyHostToDevice),
              "copy q");
    qwr::model::step_spec_build_union(d_p, d_q, d_union, rows, nullptr);

    std::vector<SpecCandidateUnion> got(rows);
    check_hip(hipMemcpy(got.data(), d_union, rows * sizeof(SpecCandidateUnion),
                        hipMemcpyDeviceToHost),
              "copy union");
    for (std::int32_t r = 0; r < rows; ++r) {
        SpecCandidateUnion ref;
        spec::spec_union_build(hp[std::size_t(r)], hq[std::size_t(r)], ref);
        const SpecCandidateUnion& g = got[std::size_t(r)];
        require(g.n == ref.n, "union n bitwise");
        require(same_bits(g.residual_mass, ref.residual_mass), "union mass bitwise");
        for (int j = 0; j < ref.n; ++j) {
            require(g.ids[j] == ref.ids[j], "union id bitwise");
            require(same_bits(g.p[j], ref.p[j]), "union p bitwise");
            require(same_bits(g.q[j], ref.q[j]), "union q bitwise");
            require(same_bits(g.residual[j], ref.residual[j]), "union residual bitwise");
        }
    }

    // Residual sampler: same key (seed, position, correction) and same inverse CDF as host.
    const std::int32_t positions[rows] = {100, 101, 102};
    const std::int32_t fallback[rows]  = {-5, -6, -7};
    std::int32_t* d_positions = nullptr;
    std::int32_t* d_fallback  = nullptr;
    std::int32_t* d_pick      = nullptr;
    check_hip(hipMalloc(&d_positions, sizeof(positions)), "hipMalloc positions");
    check_hip(hipMalloc(&d_fallback, sizeof(fallback)), "hipMalloc fallback");
    check_hip(hipMalloc(&d_pick, rows * sizeof(std::int32_t)), "hipMalloc pick");
    check_hip(hipMemcpy(d_positions, positions, sizeof(positions), hipMemcpyHostToDevice),
              "copy positions");
    check_hip(hipMemcpy(d_fallback, fallback, sizeof(fallback), hipMemcpyHostToDevice),
              "copy fallback");
    qwr::model::step_spec_sample_residual(d_union, rows, 0x123456789abcdefull, d_positions,
                                          d_fallback, d_pick, nullptr);
    std::int32_t got_pick[rows] = {};
    check_hip(hipMemcpy(got_pick, d_pick, sizeof(got_pick), hipMemcpyDeviceToHost), "copy pick");
    for (std::int32_t r = 0; r < rows; ++r) {
        const float u = spec::spec_uniform01(
            0x123456789abcdefull, positions[r],
            static_cast<std::int32_t>(qwr::kernels::kSamplePurposeSpeculativeCorrection));
        const std::int32_t want =
            spec::spec_pick_residual(got[std::size_t(r)], u, fallback[r]);
        require(got_pick[r] == want, "residual pick matches host");
    }

    // Device counter-RNG key discipline: 64 positions over a single support; every device pick
    // must equal the host pick from spec_uniform01(seed, position, correction).
    constexpr std::int32_t sweep = 64;
    std::vector<DraftDistribution> sweep_p(sweep), sweep_q(sweep);
    for (std::int32_t i = 0; i < sweep; ++i) {
        sweep_p[i] = hp[0];
        sweep_q[i] = hq[0];
    }
    DraftDistribution* d_sweep_p = nullptr;
    DraftDistribution* d_sweep_q = nullptr;
    SpecCandidateUnion* d_sweep_u = nullptr;
    std::int32_t* d_sweep_pos = nullptr;
    std::int32_t* d_sweep_pick = nullptr;
    check_hip(hipMalloc(&d_sweep_p, sweep * sizeof(DraftDistribution)), "hipMalloc sweep p");
    check_hip(hipMalloc(&d_sweep_q, sweep * sizeof(DraftDistribution)), "hipMalloc sweep q");
    check_hip(hipMalloc(&d_sweep_u, sweep * sizeof(SpecCandidateUnion)), "hipMalloc sweep union");
    check_hip(hipMalloc(&d_sweep_pos, sweep * sizeof(std::int32_t)), "hipMalloc sweep positions");
    check_hip(hipMalloc(&d_sweep_pick, sweep * sizeof(std::int32_t)), "hipMalloc sweep pick");
    std::vector<std::int32_t> sweep_pos(sweep);
    for (std::int32_t i = 0; i < sweep; ++i) { sweep_pos[i] = 500 + i; }
    check_hip(hipMemcpy(d_sweep_p, sweep_p.data(), sweep * sizeof(DraftDistribution),
                        hipMemcpyHostToDevice),
              "copy sweep p");
    check_hip(hipMemcpy(d_sweep_q, sweep_q.data(), sweep * sizeof(DraftDistribution),
                        hipMemcpyHostToDevice),
              "copy sweep q");
    check_hip(hipMemcpy(d_sweep_pos, sweep_pos.data(), sweep * sizeof(std::int32_t),
                        hipMemcpyHostToDevice),
              "copy sweep positions");
    qwr::model::step_spec_build_union(d_sweep_p, d_sweep_q, d_sweep_u, sweep, nullptr);
    qwr::model::step_spec_sample_residual(d_sweep_u, sweep, 0xDEADBEEFCAFEF00Dull, d_sweep_pos,
                                          nullptr, d_sweep_pick, nullptr);
    std::vector<std::int32_t> sweep_got(sweep);
    check_hip(hipMemcpy(sweep_got.data(), d_sweep_pick, sweep * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost),
              "copy sweep pick");
    std::vector<SpecCandidateUnion> sweep_host(sweep);
    for (std::int32_t i = 0; i < sweep; ++i) {
        spec::spec_union_build(sweep_p[std::size_t(i)], sweep_q[std::size_t(i)],
                               sweep_host[std::size_t(i)]);
        const float u = spec::spec_uniform01(
            0xDEADBEEFCAFEF00Dull, sweep_pos[std::size_t(i)],
            static_cast<std::int32_t>(qwr::kernels::kSamplePurposeSpeculativeCorrection));
        const std::int32_t want =
            spec::spec_pick_residual(sweep_host[std::size_t(i)], u,
                                     sweep_host[std::size_t(i)].ids[0]);
        require(sweep_got[std::size_t(i)] == want, "device residual RNG/pick matches host");
    }

    check_hip(hipFree(d_sweep_pick), "hipFree sweep pick");
    check_hip(hipFree(d_sweep_pos), "hipFree sweep positions");
    check_hip(hipFree(d_sweep_u), "hipFree sweep union");
    check_hip(hipFree(d_sweep_q), "hipFree sweep q");
    check_hip(hipFree(d_sweep_p), "hipFree sweep p");
    check_hip(hipFree(d_pick), "hipFree pick");
    check_hip(hipFree(d_fallback), "hipFree fallback");
    check_hip(hipFree(d_positions), "hipFree positions");
    check_hip(hipFree(d_union), "hipFree union");
    check_hip(hipFree(d_q), "hipFree q");
    check_hip(hipFree(d_p), "hipFree p");
}

void test_astra_pair() {
    namespace k = qwr::kernels;
    constexpr int vocab = 16384, trials = 512;
    std::vector<float> logits(vocab * 5, -100.f);
    logits[11] = 1.f;
    logits[12] = .7f;
    logits[13] = .3f;
    logits[vocab + 14] = 1.f;
    logits[2*vocab + 15] = 1.f;
    logits[3*vocab + 16] = 1.f;
    const char* ov = std::getenv("QWR_ASTRA_OVERLAY");
    const bool penalties = ov && std::atoi(ov) == 1;
    if (penalties) logits[3*vocab + 12] = 1.25f;
    logits[4*vocab + 16] = 1.f;
    if (penalties) logits[4*vocab + 12] = 1.25f - 1.5f;
    struct Batch {
        int draft[3] = {11, 14, 12};
        DraftDistribution q[2]{};
        SamplingConfig cfg = config(1.f, 20, .95f, .15f);
        struct Row {
            int pos, len, plain, tokens[4], anchor, count, accepted, branch, next_pos, bonus;
        } rows[trials]{};
    } host;
    for (int j = 0; j < 2; ++j) {
        host.q[j].n = 1;
        host.q[j].probs[0] = 1.f;
        host.q[j].ids[0] = host.draft[j];
    }
    host.q[0].ids[1] = 12;
    host.q[0].probs[1] = -1.f;
    if (penalties) host.cfg.presence_penalty = 1.5f;
    for (int j = 0; j < trials; ++j) {
        host.rows[j].pos = host.rows[j].len = j;
        host.rows[j].next_pos = j + 1;
    }
    Batch* d = nullptr;
    float* l = nullptr;
    void* ws = nullptr;
    const auto bytes = k::sampling_workspace_bytes(vocab, 4);
    check_hip(hipMalloc(&ws, bytes), "pair ws");
    check_hip(hipMalloc(&d, sizeof(host)), "pair batch");
    check_hip(hipMalloc(&l, logits.size()*4), "pair logits");
    check_hip(hipMemcpy(d, &host, sizeof(host), hipMemcpyHostToDevice), "upload pair");
    check_hip(hipMemcpy(l, logits.data(), logits.size()*4, hipMemcpyHostToDevice), "logits");
    for (int j = 0; j < trials; ++j) {
        auto* r = &d->rows[j];
        k::sample_plain_topk(l, vocab, &d->cfg, &r->pos, k::kSamplePurposeDecode,
                             &r->plain, ws, bytes, nullptr);
        k::sample_plain_topk(l+4*vocab, vocab, &d->cfg, &r->next_pos, k::kSamplePurposeDecode,
                             &r->bonus, ws, bytes, nullptr);
        k::speculative_accept_tree4(l, d->draft, &r->pos, vocab, &d->cfg, &r->len,
                                    &r->anchor, r->tokens, &r->count, &r->accepted,
                                    &r->branch, ws, bytes, nullptr, d->q);
    }
    check_hip(hipMemcpy(&host, d, sizeof(host), hipMemcpyDeviceToHost), "download pair");
    int coverage[3]{};
    for (const auto& r : host.rows) {
        require(r.plain >= 11 && r.plain <= 13 && r.tokens[0] == r.plain, "pair root");
        ++coverage[r.plain-11];
        require(r.count == 14-r.plain && r.accepted == r.count-1 && r.len == r.pos+r.count,
                "pair count");
        require(r.branch == (r.plain == 12) && r.anchor == r.tokens[r.count-1], "pair commit");
        if (r.plain == 11) require(r.tokens[1] == 14 && r.anchor == 15, "pair A");
        if (r.plain == 12) require(r.anchor == r.bonus, "pair B penalty overlay");
    }
    for (int n : coverage) require(n > 0, "missing branch");
    std::cout << "  matched plain T1 draws, A/B/miss " << coverage[0] << "/" << coverage[1]
              << "/" << coverage[2] << "\n";
    check_hip(hipFree(d), "free pair");
    check_hip(hipFree(l), "free logits");
    check_hip(hipFree(ws), "free ws");
}

}  // namespace

int main() {
    std::cout << "[test_spec_sampling_device]\n";
    int devices = 0;
    const hipError_t status = hipGetDeviceCount(&devices);
    if (status != hipSuccess || devices <= 0) {
        std::cout << "SKIP: no HIP device (" << hipGetErrorString(status) << ")\n";
        return 0;
    }
    try {
        const char* pair = std::getenv("QWR_ASTRA_PAIR");
        if (pair && std::atoi(pair) == 1) test_astra_pair();
        test_build_support();
        std::cout << "  device support build matches host reference\n";
        test_union_and_residual();
        std::cout << "  device union + residual pick + RNG bitwise\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
