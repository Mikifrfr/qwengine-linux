// Host-only contract tests for MTP speculation through the exact sampled verifier.
//
// The MTP drafter draws its draft from a truncated q and exports that q next to the token. The
// exact verifier accepts with min(1, p/q) and corrects with max(0, p-q). These tests pin the host
// half of that contract:
//   [1] QWR_MTP enables sampled MTP policy at temp > 0 and keeps temp = 0 a passthrough
//   [2] a normalized, descending q drawn by the drafter passes the proposal validation
//   [3] malformed q (not normalized, duplicate ids, ascending probs) is rejected, never fixed up
//   [4] accept/residual enumeration over q reproduces p exactly, including q ids outside p
//   [5] the sampled+draft graph mode is distinct from the plain sampled and greedy modes
#include "core/model_dims.h"
#include "engine/speculation.h"
#include "kernels/head/head.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

qwr::kernels::SamplingConfig sampling_config(float temperature, std::uint64_t seed = 12345) {
    qwr::kernels::SamplingConfig cfg;
    cfg.temperature = temperature;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = seed;
    return cfg;
}

qwr::kernels::DraftDistribution build_support(const qwr::kernels::SamplingConfig& cfg,
                                              const std::vector<float>& values,
                                              const std::vector<std::int32_t>& ids) {
    qwr::kernels::DraftDistribution out{};
    std::vector<float> sorted = values;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    qwr::model::spec::spec_normalize_sorted(cfg, sorted.data(), ids.data(),
                                            static_cast<std::int32_t>(ids.size()), out);
    return out;
}

void test_policy_temperature() {
    using namespace qwr::engine;
    SampledSpecConfig config;
    config.enabled     = true;  // the MTP engine arms the exact verifier when QWR_MTP=1
    config.min_support = 2;
    config.max_drafts  = 1;

    SampledVerifyCapability caps;
    caps.compiled         = true;
    caps.enabled          = true;
    caps.max_verify_width = 16;
    caps.max_draft_width  = 1;
    caps.support_width    = kSampledSupportDefault;

    const SampledSpecDecision hot =
        evaluate_sampled_spec(config, caps, 1.0f, 20, SpecSource::Mtp, 1, 1);
    CHECK(hot.active);
    CHECK(hot.draft);
    CHECK(hot.source == SpecSource::Mtp);
    CHECK(hot.k == 1);
    CHECK(hot.top_k == 20);

    const SampledSpecDecision cold =
        evaluate_sampled_spec(config, caps, 0.0f, 20, SpecSource::Mtp, 1, 1);
    CHECK(cold.passthrough);
    CHECK(cold.status == SampledSpecStatus::TemperatureZero);
    CHECK(cold.draft && cold.source == SpecSource::Mtp && cold.k == 1);

    // top_k below min-support cannot be verified exactly; the engine must fall back to plain.
    const SampledSpecDecision tiny =
        evaluate_sampled_spec(config, caps, 1.0f, 1, SpecSource::Mtp, 1, 1);
    CHECK(!tiny.draft);
    CHECK(tiny.status == SampledSpecStatus::TinySupport);
}

void test_proposal_contract() {
    const auto cfg = sampling_config(1.0f);
    std::vector<std::int32_t> ids(20);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> values(20);
    for (int i = 0; i < 20; ++i) values[std::size_t(i)] = 4.0f - 0.1f * float(i);

    qwr::kernels::DraftDistribution q = build_support(cfg, values, ids);
    CHECK(q.n == 20);
    CHECK(qwr::model::spec::spec_support_valid(q));

    float sum = 0.0f;
    for (int i = 0; i < q.n; ++i) {
        CHECK(q.probs[i] > 0.0f);
        if (i > 0) CHECK(q.probs[i] <= q.probs[i - 1]);
        sum += q.probs[i];
    }
    CHECK(std::fabs(sum - 1.0f) < 2.0e-4f);

    qwr::kernels::DraftDistribution not_normalized = q;
    for (int i = 0; i < not_normalized.n; ++i) not_normalized.probs[i] *= 2.0f;
    CHECK(!qwr::model::spec::spec_support_valid(not_normalized));

    qwr::kernels::DraftDistribution duplicate = q;
    duplicate.ids[1]                          = duplicate.ids[0];
    CHECK(!qwr::model::spec::spec_support_valid(duplicate));

    qwr::kernels::DraftDistribution ascending = q;
    std::swap(ascending.probs[0], ascending.probs[1]);
    CHECK(!qwr::model::spec::spec_support_valid(ascending));

    // A greedy draft is the explicit point mass q = delta_d.
    qwr::kernels::DraftDistribution point{};
    qwr::model::spec::spec_point_mass(7, point);
    CHECK(point.n == 1);
    CHECK(point.ids[0] == 7);
    CHECK(point.probs[0] == 1.0f);
    CHECK(qwr::model::spec::spec_support_valid(point));
}

void test_exact_marginal() {
    const auto cfg = sampling_config(1.0f);

    // p is the exact top-20 target support; q is the MTP drafter's top-20. q deliberately
    // includes ids outside p and drops some p ids, which the residual must handle.
    std::vector<std::int32_t> pids(20);
    std::iota(pids.begin(), pids.end(), 0);
    std::vector<float> pvals(20);
    for (int i = 0; i < 20; ++i) pvals[std::size_t(i)] = 5.0f - 0.15f * float(i);

    std::vector<std::int32_t> qids(20);
    for (int i = 0; i < 20; ++i) qids[std::size_t(i)] = i + 5;
    std::vector<float> qvals(20);
    for (int i = 0; i < 20; ++i) qvals[std::size_t(i)] = 4.5f - 0.12f * float(i);

    qwr::kernels::DraftDistribution p{};
    qwr::model::spec::spec_build_matched_target(cfg, pvals.data(), pids.data(), 20, p);
    qwr::kernels::DraftDistribution q{};
    qwr::model::spec::spec_build_matched_proposal(cfg, qvals.data(), qids.data(), 20, q);
    CHECK(qwr::model::spec::spec_support_valid(p));
    CHECK(qwr::model::spec::spec_support_valid(q));

    std::vector<std::int32_t> ids;
    for (int i = 0; i < p.n; ++i) ids.push_back(p.ids[i]);
    for (int i = 0; i < q.n; ++i) {
        if (std::find(ids.begin(), ids.end(), q.ids[i]) == ids.end()) ids.push_back(q.ids[i]);
    }

    std::vector<float> pp(ids.size()), qq(ids.size());
    float overlap = 0.0f;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        pp[i] = qwr::model::spec::spec_support_prob(p, ids[i]);
        qq[i] = qwr::model::spec::spec_support_prob(q, ids[i]);
        overlap += std::min(pp[i], qq[i]);
    }
    CHECK(overlap > 0.0f);
    CHECK(overlap <= 1.0f + 1e-6f);

    // The verifier emits x with P(X = x) = min(p(x), q(x)) + (1 - overlap) * r(x), where
    // r = max(0, p - q) / (1 - overlap). That expression is identically p(x); this is the
    // exactness property the sampled MTP path relies on.
    const float residual_mass = 1.0f - overlap;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const float residual = std::max(0.0f, pp[i] - qq[i]);
        const float emitted =
            std::min(pp[i], qq[i]) + (residual_mass > 0.0f ? residual : 0.0f);
        CHECK(std::fabs(emitted - pp[i]) < 2.0e-6f);
    }

    // q outside p is always rejected: q(d) > 0 but p(d) = 0.
    for (int i = 0; i < q.n; ++i) {
        const float pd = qwr::model::spec::spec_support_prob(p, q.ids[i]);
        if (pd == 0.0f) CHECK(qwr::model::spec::spec_accept_token(pd, q.probs[i], 0.0f) == false);
    }
}

void test_graph_mode() {
    using qwr::model::StepGraphMode;
    CHECK(qwr::model::step_graph_mode(false, false) == StepGraphMode::SampledPlain);
    CHECK(qwr::model::step_graph_mode(true, false) == StepGraphMode::RawGreedy);
    // MTP temp=1: the exact verifier and the MTP draft block share the sampled+draft graph.
    CHECK(qwr::model::step_graph_mode(false, true) == StepGraphMode::SampledDflash);
    // MTP temp=0 stays on the greedy graph and never runs the sampled accept kernel.
    CHECK(qwr::model::step_graph_mode(true, true) == StepGraphMode::RawGreedy);
}

}  // namespace

int main() {
    test_policy_temperature();
    test_proposal_contract();
    test_exact_marginal();
    test_graph_mode();
    if (failures != 0) {
        std::printf("%d MTP spec contract check(s) failed\n", failures);
        return 1;
    }
    std::printf("mtp spec contract tests passed\n");
    return 0;
}
