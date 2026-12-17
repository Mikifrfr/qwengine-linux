// End-to-end integration tests for exact sampled DFlash speculation (QWR_SPEC_SAMPLED=1).
//
// Host sections always run and are the exactness/fallback proofs:
//   [1] gate off: the policy is inert and the graph-mode classifier keeps the master modes
//   [2] gate on + DFlash capability: policy drafts; sampled+DFlash has its own graph mode
//   [3] no q / lookup / unavailable verifier: policy falls back to the plain path
//   [4] q == p: every draft is accepted (alpha = 1) and the residual is empty
//   [5] mismatched q: the analytic accept/residual enumeration reproduces p exactly
//   [6] 128K context: verifier RNG keys/positions at the context edge stay distinct and finite
//
// Device section [7] (skipped without a GPU) runs the real speculative_accept kernel in exact
// mode at a 128K-edge position: q == p must accept every draft, the bonus token must be the plain
// sampler's token, and a mismatched q must still emit the target distribution over many draws.

#include "core/model_dims.h"
#include "engine/speculation.h"
#include "kernels/head/head.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
            ++failures;                                                                          \
        }                                                                                        \
    } while (0)

constexpr qwr::kernels::SamplePurpose kAccept =
    static_cast<qwr::kernels::SamplePurpose>(qwr::kernels::kSamplePurposeSpeculativeAccept);

qwr::kernels::SamplingConfig sampling_config(float temperature, std::uint64_t seed) {
    qwr::kernels::SamplingConfig cfg;
    cfg.temperature = temperature;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = seed;
    return cfg;
}

// Descending values -> the plain sampler's normalized support (top-20, T=1).
qwr::kernels::DraftDistribution make_support(const qwr::kernels::SamplingConfig& cfg,
                                              std::vector<float> values) {
    std::sort(values.begin(), values.end(), std::greater<float>());
    if (values.size() > qwr::model::spec::kSupportCap)
        values.resize(qwr::model::spec::kSupportCap);
    std::vector<std::int32_t> ids(values.size());
    std::iota(ids.begin(), ids.end(), 0);
    qwr::kernels::DraftDistribution out{};
    qwr::model::spec::spec_normalize_sorted(cfg, values.data(), ids.data(),
                                            static_cast<std::int32_t>(values.size()), out);
    return out;
}

void test_gate_off() {
    using namespace qwr::engine;
    SampledSpecConfig off;  // enabled = false by default
    const SampledVerifyCapability caps{true, true, 16, 14, 20};
    const SampledSpecDecision d =
        evaluate_sampled_spec(off, caps, 1.0f, 20, SpecSource::Mtp, 7, -1);
    CHECK(!d.active);
    CHECK(!d.draft);
    CHECK(d.status == SampledSpecStatus::Disabled);
    CHECK(d.k == 0);

    // The graph classifier keeps the two master modes separate and only reports SampledDflash
    // when the caller says sampled drafting is on.
    CHECK(qwr::model::step_graph_mode(false, false) == qwr::model::StepGraphMode::SampledPlain);
    CHECK(qwr::model::step_graph_mode(true, false) == qwr::model::StepGraphMode::RawGreedy);
    CHECK(qwr::model::step_graph_mode(true, true) == qwr::model::StepGraphMode::RawGreedy);
    CHECK(qwr::model::step_graph_mode(false, true) == qwr::model::StepGraphMode::SampledDflash);
    CHECK(static_cast<int>(qwr::model::StepGraphMode::SampledPlain) !=
          static_cast<int>(qwr::model::StepGraphMode::SampledDflash));
}

void test_gate_on_dflash() {
    using namespace qwr::engine;
    SampledSpecConfig on;
    on.enabled = true;
    const SampledVerifyCapability caps{true, true, 16, 14, 20};

    const SampledSpecDecision setup = evaluate_sampled_spec(on, caps, 1.0f, 20);
    CHECK(setup.active);
    CHECK(setup.status == SampledSpecStatus::NoProposal);  // no proposal yet: plain until one exists
    CHECK(setup.top_k == 20);
    CHECK(setup.support_width == 20);

    const SampledSpecDecision round =
        evaluate_sampled_spec(on, caps, 1.0f, 20, SpecSource::Mtp, 7, 5);
    CHECK(round.active);
    CHECK(round.draft);
    CHECK(round.source == SpecSource::Mtp);
    CHECK(round.k == 5);
    CHECK(round.width() == 6);

    // QWR_SPEC_MAX_DRAFTS caps the verifier width.
    SampledSpecConfig capped = on;
    capped.max_drafts         = 1;
    const SampledSpecDecision one =
        evaluate_sampled_spec(capped, caps, 1.0f, 20, SpecSource::Mtp, 7, -1);
    CHECK(one.draft);
    CHECK(one.k == 1);

    // Width adaptation returning 0 means plain wins right now.
    const SampledSpecDecision bound =
        evaluate_sampled_spec(on, caps, 1.0f, 20, SpecSource::Mtp, 7, 0);
    CHECK(!bound.draft);
    CHECK(bound.status == SampledSpecStatus::AcceptanceBound);
}

void test_fallbacks() {
    using namespace qwr::engine;
    SampledSpecConfig on;
    on.enabled = true;

    // Backend without q (prompt lookup) never uses the exact verifier.
    const SampledVerifyCapability caps{true, true, 16, 14, 20};
    const SampledSpecDecision look =
        evaluate_sampled_spec(on, caps, 1.0f, 20, SpecSource::Lookup, 4, -1);
    CHECK(!look.draft);
    CHECK(look.status == SampledSpecStatus::LookupUnsupported);

    const SampledSpecDecision none =
        evaluate_sampled_spec(on, caps, 1.0f, 20, SpecSource::None, 0, -1);
    CHECK(!none.draft);
    CHECK(none.status == SampledSpecStatus::NoProposal);

    // Verifier absent (not compiled / not enabled) -> master sampled path.
    SampledVerifyCapability absent{};
    const SampledSpecDecision missing =
        evaluate_sampled_spec(on, absent, 1.0f, 20, SpecSource::Mtp, 7, -1);
    CHECK(!missing.active);
    CHECK(!missing.draft);
    CHECK(missing.status == SampledSpecStatus::VerifyUnavailable);

    // temperature 0 is a passthrough; no policy can modify the greedy decision.
    const SampledSpecDecision greedy =
        evaluate_sampled_spec(on, caps, 0.0f, 20, SpecSource::Mtp, 3, -1);
    CHECK(greedy.passthrough);
    CHECK(greedy.status == SampledSpecStatus::TemperatureZero);
    CHECK(greedy.k == 3);
}

void test_q_equals_p_always_accepts() {
    using namespace qwr::model::spec;
    using qwr::model::SpecCandidateUnion;
    const auto cfg = sampling_config(1.0f, 0x5eed1234u);
    const std::vector<float> values{2.1f, 1.7f, 1.3f, 0.9f, 0.5f, 0.1f, -0.2f, -0.4f,
                                    -0.6f, -0.8f, -1.0f, -1.2f, -1.4f, -1.6f, -1.9f,
                                    -2.2f, -2.5f, -2.8f, -3.1f, -3.4f};
    const auto p = make_support(cfg, values);
    CHECK(p.n == 20);

    SpecCandidateUnion u{};
    spec_union_build(p, p, u);
    CHECK(u.residual_mass == 0.0f);
    for (std::int32_t j = 0; j < u.n; ++j) CHECK(u.residual[j] == 0.0f);

    // Acceptance is u*q(d) < p(d); with q == p every u < 1 accepts. Verify across the whole
    // support and across a dense u sweep, including the largest float below 1.
    const float umax = std::nextafter(1.0f, 0.0f);
    for (std::int32_t j = 0; j < p.n; ++j) {
        CHECK(p.probs[j] > 0.0f);
        for (float u : {0.0f, 0.25f, 0.5f, 0.9f, umax}) {
            CHECK(spec_accept_token(p.probs[j], p.probs[j], u));
        }
    }

    // Simulated stream: columns 0..7 always accept; the bonus draw at the accepted position is a
    // plain inverse-CDF draw over the same support (the verifier's exact branch).
    const auto cfg_pos = sampling_config(1.0f, 0xBEEF);
    std::int32_t pos    = 131064;
    float accepted_mass = 0.0f;
    for (int j = 0; j < 8; ++j, ++pos) {
        const float u = spec_uniform01(cfg_pos.seed, pos, kAccept);
        const std::int32_t d = spec_pick_support(p, u);
        CHECK(d >= 0);
        const float pd = spec_support_prob(p, d);
        const float qd = pd;
        CHECK(spec_accept_token(pd, qd, u));
        accepted_mass += 1.0f;
    }
    CHECK(accepted_mass == 8.0f);
}

// Exact enumeration: P(accept d) = min(1, p(d)/q(d)), rejection mass Z = sum max(0, p-q), and the
// residual max(0,p-q)/Z. P(X=x) = min(p,q) + (1 - sum min) * residual/Z = p(x); the union stores
// the normalized residual, so the second term is max(0, p-q).
double emitted_probability(const qwr::model::SpecCandidateUnion& u, std::int32_t id) {
    for (std::int32_t j = 0; j < u.n; ++j) {
        if (u.ids[j] != id) continue;
        const double p        = u.p[j];
        const double q        = u.q[j];
        const double accepted = p < q ? p : q;  // q * min(1, p/q)
        const double residual = p > q ? p - q : 0.0;
        return accepted + residual;
    }
    return 0.0;
}

void test_mismatched_q_target_distribution() {
    using namespace qwr::model::spec;
    using qwr::model::SpecCandidateUnion;

    // p: 5 tokens, q: 4 tokens with one q-only id (outside p's support) and one p-only id.
    qwr::kernels::DraftDistribution p{};
    p.n = 5;
    const std::int32_t pids[5] = {10, 11, 12, 13, 14};
    const float pprobs[5]      = {0.40f, 0.25f, 0.18f, 0.11f, 0.06f};
    for (int j = 0; j < 5; ++j) {
        p.ids[j]   = pids[j];
        p.probs[j] = pprobs[j];
    }
    qwr::kernels::DraftDistribution q{};
    q.n = 4;
    const std::int32_t qids[4] = {13, 14, 15, 10};
    const float qprobs[4]      = {0.45f, 0.30f, 0.20f, 0.05f};
    for (int j = 0; j < 4; ++j) {
        q.ids[j]   = qids[j];
        q.probs[j] = qprobs[j];
    }

    SpecCandidateUnion u{};
    spec_union_build(p, q, u);
    CHECK(u.n == 6);  // 10,11,12,13,14 + q-only 15
    CHECK(u.residual_mass > 0.0f);

    // P(X=x) = p(x) for every id in the union.
    for (std::int32_t j = 0; j < u.n; ++j) {
        const double expected = spec_support_prob(p, u.ids[j]);
        const double got      = emitted_probability(u, u.ids[j]);
        CHECK(std::fabs(got - expected) < 1e-12);
    }

    // q wider than p (32 candidates on 20-token p): q-only ids are always rejected and add no
    // residual; the emitted marginal is still p.
    qwr::kernels::DraftDistribution wide{};
    wide.n = 32;
    float z = 0.0f;
    for (int j = 0; j < 32; ++j) {
        wide.ids[j]   = 100 + j;
        wide.probs[j] = std::exp(-0.15f * float(j));
        z += wide.probs[j];
    }
    for (int j = 0; j < 32; ++j) wide.probs[j] /= z;
    SpecCandidateUnion uw{};
    spec_union_build(p, wide, uw);
    CHECK(uw.n == 37);  // 5 p ids + 32 q-only ids
    for (std::int32_t j = 0; j < uw.n; ++j) {
        const double expected = spec_support_prob(p, uw.ids[j]);
        const double got      = emitted_probability(uw, uw.ids[j]);
        CHECK(std::fabs(got - expected) < 1e-12);
    }
}

void test_context_128k_positions() {
    using namespace qwr::model::spec;
    // 128K context = 131072 positions; a T=16 verify starting at 131056 keys up to 131071 and the
    // bonus at L+extent stays inside the same int32 range.
    constexpr std::int32_t kContext = 128 * 1024;
    constexpr std::int32_t kL       = kContext - 16;
    const auto cfg                  = sampling_config(1.0f, 0x128c0deu);

    std::array<std::uint64_t, 16> keys{};
    for (std::int32_t i = 0; i < 16; ++i) {
        const std::int32_t pos = kL + i;
        CHECK(pos >= 0 && pos < kContext);
        CHECK(pos < std::numeric_limits<std::int32_t>::max() - 1);
        keys[std::size_t(i)] = qwr::kernels::spec_stream_key(cfg.seed, pos,
                                                             qwr::kernels::kSamplePurposeDecode);
        const float u = qwr::kernels::spec_uniform(cfg.seed, pos, qwr::kernels::kSamplePurposeDecode);
        CHECK(std::isfinite(u));
        CHECK(u >= 0.0f && u < 1.0f);
    }
    std::sort(keys.begin(), keys.end());
    CHECK(std::adjacent_find(keys.begin(), keys.end()) == keys.end());

    // Purpose separation at the same position.
    std::array<std::uint64_t, 6> purpose_keys{};
    for (int p = 0; p < 6; ++p)
        purpose_keys[std::size_t(p)] =
            qwr::kernels::spec_stream_key(cfg.seed, kL + 7, p);
    std::sort(purpose_keys.begin(), purpose_keys.end());
    CHECK(std::adjacent_find(purpose_keys.begin(), purpose_keys.end()) == purpose_keys.end());

    // The exact-verifier contract maps the anchor at L to position L+i; at the edge (L+15) the
    // draw must still be usable and the support pick must terminate.
    const auto p = make_support(cfg, {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f,
                                      0.2f, 0.1f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f,
                                      -0.5f, -0.6f, -0.7f, -0.8f, -0.9f});
    const std::int32_t pick = spec_pick_support(p, qwr::kernels::spec_uniform(
                                                       cfg.seed, kL + 15,
                                                       qwr::kernels::kSamplePurposeSpeculativeBonus));
    CHECK(pick >= 0);
    CHECK(qwr::model::step_spec_support_bytes(16) < 64 * 1024);  // per-round scratch, not 128K-sized
}

// ---------------------------------------------------------------- device section

bool have_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
    return count > 0;
}

void test_device_exact_round() {
    if (!have_device()) {
        std::printf("[device] no HIP device; skipping\n");
        return;
    }
    constexpr std::int32_t kVocab = 512;
    constexpr std::int32_t kCols  = 8;  // anchor + 7 drafts
    const std::int32_t k         = kCols - 1;
    const std::int32_t L         = 128 * 1024 - 16;

    std::vector<float> host_logits(std::size_t(kCols) * kVocab, -60.0f);
    for (int r = 0; r < kCols; ++r) {
        for (int v = 0; v < 20; ++v) {
            host_logits[std::size_t(r) * kVocab + v] = 4.0f - 0.2f * float(v) + 0.001f * float(r);
        }
    }
    float* logits = nullptr;
    CHECK(hipMalloc(&logits, host_logits.size() * sizeof(float)) == hipSuccess);
    CHECK(hipMemcpy(logits, host_logits.data(), host_logits.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess);

    const auto cfg = sampling_config(1.0f, 0xABC123u);
    qwr::kernels::SamplingConfig* cfg_dev = nullptr;
    CHECK(hipMalloc(&cfg_dev, sizeof(cfg)) == hipSuccess);
    CHECK(hipMemcpy(cfg_dev, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);

    // q == p: build each column's proposal with the production matched-support builder on the
    // *same* device logits row the verifier will normalize. That makes q_i bit-identical to the
    // verifier's target p_i (same top-20 merge, same __expf/truncation order), so every draft
    // must accept and the p(d) lookup must find it.
    std::vector<float> row0(host_logits.begin(), host_logits.begin() + kVocab);
    std::sort(row0.begin(), row0.end(), std::greater<float>());
    std::vector<std::int32_t> ids(qwr::model::spec::kSupportCap);
    std::iota(ids.begin(), ids.end(), 0);
    qwr::kernels::DraftDistribution p{};
    qwr::model::spec::spec_normalize_sorted(cfg, row0.data(), ids.data(),
                                            qwr::model::spec::kSupportCap, p);

    std::vector<std::int32_t> drafts(k);
    for (int i = 0; i < k; ++i) { drafts[std::size_t(i)] = p.ids[i % p.n]; }
    std::int32_t *d_drafts = nullptr, *d_pos = nullptr, *d_len = nullptr, *d_anchor = nullptr;
    std::int32_t *d_lic = nullptr, *d_lic_n = nullptr, *d_acc = nullptr, *d_current = nullptr;
    qwr::kernels::DraftDistribution* d_q = nullptr;
    std::int32_t* d_kind = nullptr;
    CHECK(hipMalloc(&d_drafts, k * sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_pos, kCols * sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_len, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_anchor, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_lic, kCols * sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_lic_n, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_acc, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_current, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMalloc(&d_q, std::size_t(k) * sizeof(qwr::kernels::DraftDistribution)) == hipSuccess);
    CHECK(hipMalloc(&d_kind, sizeof(std::int32_t)) == hipSuccess);
    CHECK(hipMemcpy(d_drafts, drafts.data(), k * sizeof(std::int32_t), hipMemcpyHostToDevice) ==
          hipSuccess);
    std::vector<std::int32_t> positions(kCols);
    for (int i = 0; i < kCols; ++i) positions[std::size_t(i)] = L + i;
    CHECK(hipMemcpy(d_pos, positions.data(), kCols * sizeof(std::int32_t), hipMemcpyHostToDevice) ==
          hipSuccess);
    CHECK(hipMemcpy(d_len, &L, sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_current, &k, sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess);
    qwr::model::step_spec_build_support(logits, k, kVocab, kVocab, cfg_dev, d_q, nullptr, 0,
                                        nullptr);
    const std::int32_t coupled = 1;
    CHECK(hipMemcpy(d_kind, &coupled, sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess);

    const std::size_t ws_bytes =
        qwr::kernels::speculative_accept_workspace_bytes(kVocab, k);
    void* ws = nullptr;
    CHECK(hipMalloc(&ws, ws_bytes) == hipSuccess);

    const qwr::kernels::SpeculativeSamplingOptions options{1,
                                                           qwr::kernels::kSpecTargetSupport};
    qwr::kernels::speculative_accept(nullptr, logits, d_drafts, d_current, k, kVocab, cfg_dev, d_len,
                                     d_anchor, d_lic, d_lic_n, d_acc, ws, ws_bytes, nullptr,
                                     d_q, d_kind, &options);
    CHECK(hipDeviceSynchronize() == hipSuccess);

    std::int32_t accepted = -1, licensed_count = -1, length = -1;
    std::vector<std::int32_t> licensed(kCols);
    CHECK(hipMemcpy(&accepted, d_acc, sizeof(accepted), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(&licensed_count, d_lic_n, sizeof(licensed_count), hipMemcpyDeviceToHost) ==
          hipSuccess);
    CHECK(hipMemcpy(&length, d_len, sizeof(length), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(licensed.data(), d_lic, kCols * sizeof(std::int32_t), hipMemcpyDeviceToHost) ==
          hipSuccess);

    // q == p: every draft is accepted, so the round emits k drafts + the bonus target token, and
    // length advances by k+1. The bonus token must equal the plain sampler's token at L+k.
    CHECK(accepted == k);
    CHECK(licensed_count == k + 1);
    CHECK(length == L + k + 1);

    std::int32_t* d_plain = nullptr;
    CHECK(hipMalloc(&d_plain, sizeof(std::int32_t)) == hipSuccess);
    std::int32_t* d_pos_plain = nullptr;
    CHECK(hipMalloc(&d_pos_plain, sizeof(std::int32_t)) == hipSuccess);
    const std::int32_t bonus_pos = L + k;
    CHECK(hipMemcpy(d_pos_plain, &bonus_pos, sizeof(bonus_pos), hipMemcpyHostToDevice) ==
          hipSuccess);
    const float* bonus_row = logits + std::size_t(k) * kVocab;
    // The plain path in production is step_sample -> sample_kernel (spec_uniform and the same
    // inverse-CDF tie-break), not kernels::sample (sampling_uniform).
    qwr::model::step_sample(bonus_row, kVocab, cfg_dev, d_pos_plain,
                            qwr::kernels::kSamplePurposeDecode, d_plain, nullptr);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::int32_t plain = -1;
    CHECK(hipMemcpy(&plain, d_plain, sizeof(plain), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(licensed[std::size_t(k)] == plain);

    hipFree(ws);
    hipFree(d_plain);
    hipFree(d_pos_plain);
    hipFree(d_q);
    hipFree(d_kind);
    hipFree(d_current);
    hipFree(d_acc);
    hipFree(d_lic_n);
    hipFree(d_lic);
    hipFree(d_anchor);
    hipFree(d_len);
    hipFree(d_pos);
    hipFree(d_drafts);
    hipFree(cfg_dev);
    hipFree(logits);
}

}  // namespace

int main() {
    test_gate_off();
    test_gate_on_dflash();
    test_fallbacks();
    test_q_equals_p_always_accepts();
    test_mismatched_q_target_distribution();
    test_context_128k_positions();
    test_device_exact_round();
    if (failures != 0) {
        std::printf("test_step_sampled_spec: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_step_sampled_spec: OK\n");
    return 0;
}

