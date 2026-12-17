// Host exactness tests for the matched-support speculative sampling helpers in
// src/model/step_kernels.h (top-k truncation + renormalization, sorted candidate union,
// residual sampler, counter RNG key discipline).
//
// These are pure host checks; tests/test_spec_sampling_device.cu runs the same math on the GPU
// against the same references. No GPU is initialized here.
#include "model/step_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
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

bool close(float a, float b, float tol = 2.0e-6f) {
    return std::fabs(a - b) <= tol;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

SamplingConfig base_config() {
    SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = 0x123456789abcdefull;
    return cfg;
}

std::uint64_t ref_mix(std::uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float ref_uniform(std::uint64_t seed, std::int32_t pos, std::int32_t purpose) {
    const std::uint64_t s =
        seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(pos)) << 32) ^
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose));
    const std::uint64_t v = ref_mix(s);
    return static_cast<float>((v >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

void test_order_key() {
    require(spec::spec_order_key(1.0f, 0) > spec::spec_order_key(1.0f, 1), "tie goes to lower id");
    require(spec::spec_order_key(1.0f, 1) > spec::spec_order_key(0.999f, 0), "score dominates id");
    require(spec::spec_order_key(-1.0f, 0) < spec::spec_order_key(0.0f, 0), "negative below zero");
    require(spec::spec_order_key(0.0f, 5) == spec::spec_order_key(-0.0f, 5),
            "+0 and -0 must tie");
    require(spec::spec_order_key(2.0f, 0) > spec::spec_order_key(1.0f, 1000000),
            "higher score wins a distant id");

    const float values[] = {3.5f, 2.25f, 0.0f, -0.5f, -7.75f};
    const std::int32_t ids[] = {0, 1, 17, 4095, 248319};
    for (int i = 0; i < 5; ++i) {
        const std::uint64_t key = spec::spec_order_key(values[i], ids[i]);
        require(spec::spec_key_id(key) == ids[i], "key id round-trip");
        require(same_bits(spec::spec_key_value(key), values[i]), "key value round-trip");
    }
}

void test_counter_rng() {
    const std::uint64_t seeds[] = {0ull, 1ull, 0xDEADBEEFCAFEF00Dull};
    const std::int32_t positions[] = {-1, 0, 1, 7, 1024, 131071};
    const std::int32_t purposes[] = {
        static_cast<std::int32_t>(qwr::kernels::kSamplePurposeDecode),
        static_cast<std::int32_t>(qwr::kernels::kSamplePurposeSpeculativeAccept),
        static_cast<std::int32_t>(qwr::kernels::kSamplePurposeSpeculativeCorrection),
        static_cast<std::int32_t>(qwr::kernels::kSamplePurposeSpeculativeBonus),
        static_cast<std::int32_t>(qwr::kernels::kSamplePurposeDraft),
    };
    for (std::uint64_t seed : seeds) {
        for (std::int32_t pos : positions) {
            for (std::int32_t purpose : purposes) {
                const float got = spec::spec_uniform01(seed, pos, purpose);
                const float ref = ref_uniform(seed, pos, purpose);
                require(same_bits(got, ref), "uniform01 must match the plain sampler hash");
                require(same_bits(got, qwr::kernels::spec_uniform(seed, pos, purpose)),
                        "model helper and verifier share one RNG implementation");
                require(got >= 0.0f && got < 1.0f, "uniform01 range");
            }
        }
    }
    // Distinct purposes at one position must be uncorrelated draws, not one reused value.
    for (std::int32_t purpose : purposes) {
        require(!same_bits(spec::spec_uniform01(9ull, 123, purpose),
                           spec::spec_uniform01(9ull, 123, purpose + 1)) ||
                    purpose == purposes[4],
                "purpose separates the draw");
    }
    require(!same_bits(spec::spec_uniform01(9ull, 123, 2), spec::spec_uniform01(9ull, 124, 2)),
            "position separates the draw");
}

void test_support_capacities() {
    require(spec::kTargetSupportCap == 20, "plain sampler target width is 20");
    require(spec::kProposalSupportCap == 32, "proposal capacity is 32");
    require(spec::kUnionCap == 52, "union covers p(20) + q(32)");

    // p keeps 20, q keeps 32, and the union represents every id once.
    DraftDistribution p;
    p.n = spec::kTargetSupportCap;
    for (int j = 0; j < p.n; ++j) {
        p.ids[j]   = 1000 + j;
        p.probs[j] = 1.0f / 20.0f;
    }
    DraftDistribution q;
    q.n = spec::kProposalSupportCap;
    q.probs[0] = 0.30f;
    q.ids[0]   = 1000;  // one shared id
    for (int j = 1; j < q.n; ++j) {
        q.ids[j]   = 5000 + j;
        q.probs[j] = (1.0f - q.probs[0]) / 31.0f;
    }
    SpecCandidateUnion u;
    spec::spec_union_build(p, q, u);
    require(u.n == 20 + 32 - 1, "union is p+q minus the shared id");
    require(u.n <= spec::kUnionCap, "union capacity");
    for (int j = 0; j < u.n; ++j) {
        for (int t = 0; t < j; ++t) { require(u.ids[t] != u.ids[j], "union ids unique"); }
    }
    require(spec::spec_union_find(u, 5000 + 31) >= 0, "q-only tail id retained");
    require(u.residual[spec::spec_union_find(u, 5000 + 1)] == 0.0f, "q-only residual is zero");
    require(spec::spec_support_valid(q), "32-wide normalized q is valid");

    DraftDistribution bad = q;
    bad.probs[1] = bad.probs[0] + 0.01f;
    require(!spec::spec_support_valid(bad), "ascending probs are invalid");
    bad = q;
    bad.probs[5] = 0.0f;
    require(!spec::spec_support_valid(bad), "zero probability is invalid");
    bad = q;
    bad.ids[3] = bad.ids[2];
    require(!spec::spec_support_valid(bad), "duplicate ids are invalid");
    bad = q;
    for (int j = 0; j < bad.n; ++j) { bad.probs[j] *= 0.5f; }
    require(!spec::spec_support_valid(bad), "un-normalized q is invalid");
    bad = q;
    bad.n = 33;
    require(!spec::spec_support_valid(bad), "n above 32 is invalid");
}

void test_matcher_builder() {
    SamplingConfig cfg = base_config();
    cfg.temperature     = 2.0f;
    const float vals[25] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f,
                            0.4f, 0.3f, 0.2f, 0.1f, 0.0f, -0.1f, -0.2f, -0.3f, -0.4f, -0.5f,
                            -0.6f, -0.7f, -0.8f, -0.9f, -1.0f};
    std::int32_t ids[25];
    for (int j = 0; j < 25; ++j) { ids[j] = 1000 + j; }

    DraftDistribution p;
    DraftDistribution q;
    spec::spec_build_matched_target(cfg, vals, ids, 25, p);
    spec::spec_build_matched_proposal(cfg, vals, ids, 25, q);
    require(p.n == 20 && q.n == 20, "matched builders truncate to the plain sampler's 20");
    for (int j = 0; j < 20; ++j) {
        require(p.ids[j] == q.ids[j] && same_bits(p.probs[j], q.probs[j]),
                "target and proposal builders are the same pipeline");
    }
    // exp((v - max)/T) with the top-20 renormalized.
    double z = 0.0;
    double e[20];
    for (int j = 0; j < 20; ++j) {
        e[j] = std::exp(double(vals[j] - vals[0]) / 2.0);
        z += e[j];
    }
    for (int j = 0; j < 20; ++j) {
        require(std::fabs(double(p.probs[j]) - e[j] / z) <= 2.0e-6,
                "temperature scaling is exp((v-max)/T)");
    }
    require(spec::spec_support_valid(p) && spec::spec_support_valid(q),
            "matched builders emit a valid normalized support");
    require(spec::spec_support_prob(q, ids[19]) > 0.0f, "20th candidate retained");
    require(spec::spec_support_find(q, ids[20]) < 0, "21st candidate truncated");
}

void test_candidate_cap() {
    SamplingConfig cfg = base_config();
    cfg.top_k          = 0;
    require(spec::spec_candidate_cap(cfg, 100) == 20, "top_k 0 keeps the cap");
    cfg.top_k = -1;
    require(spec::spec_candidate_cap(cfg, 100) == 20, "top_k < 0 keeps the cap");
    cfg.top_k = 1;
    require(spec::spec_candidate_cap(cfg, 100) == 1, "top_k 1");
    cfg.top_k = 7;
    require(spec::spec_candidate_cap(cfg, 100) == 7, "top_k 7");
    cfg.top_k = 20;
    require(spec::spec_candidate_cap(cfg, 100) == 20, "top_k 20");
    cfg.top_k = 99;
    require(spec::spec_candidate_cap(cfg, 100) == 20, "top_k above cap clamps");
    cfg.top_k = 20;
    require(spec::spec_candidate_cap(cfg, 5) == 5, "vocab below cap");
    require(spec::spec_candidate_cap(cfg, 0) == 1, "empty vocab clamps to one");
}

void test_normalize_truncation_and_ties() {
    SamplingConfig cfg = base_config();
    cfg.top_k          = 3;
    const float vals[] = {3.0f, 2.0f, 1.0f, 0.0f, -1.0f};
    const std::int32_t ids[] = {7, 2, 9, 4, 5};
    DraftDistribution d;
    spec::spec_normalize_sorted(cfg, vals, ids, 3, d);
    require(d.n == 3, "top_k=3 support size");
    require(d.ids[0] == 7 && d.ids[1] == 2 && d.ids[2] == 9, "sorted ids preserved");
    const float e0 = std::exp(3.0f), e1 = std::exp(2.0f), e2 = std::exp(1.0f);
    const float z  = e0 + e1 + e2;
    require(close(d.probs[0], e0 / z) && close(d.probs[1], e1 / z) && close(d.probs[2], e2 / z),
            "top-k renormalization");
    require(close(d.probs[0] + d.probs[1] + d.probs[2], 1.0f), "support sums to one");

    // Numeric ties: equal values keep the lower id and split mass evenly.
    SamplingConfig tie_cfg = base_config();
    tie_cfg.top_k          = 4;
    const float tie_vals[] = {1.0f, 1.0f, 1.0f, 1.0f};
    const std::int32_t tie_ids[] = {0, 1, 2, 3};
    DraftDistribution t;
    spec::spec_normalize_sorted(tie_cfg, tie_vals, tie_ids, 4, t);
    require(t.n == 4, "tie support size");
    for (int i = 0; i < 4; ++i) {
        require(t.ids[i] == i, "tie ids in ascending order");
        require(close(t.probs[i], 0.25f), "tie probabilities equal");
    }

    // min_p prunes relative to the maximum, then renormalizes.
    SamplingConfig min_cfg = base_config();
    min_cfg.top_k          = 3;
    min_cfg.min_p          = 0.3f;
    DraftDistribution m;
    spec::spec_normalize_sorted(min_cfg, vals, ids, 3, m);
    require(m.n == 2, "min_p truncation");
    const float p0 = e0 / z, p1 = e1 / z;
    require(close(m.probs[0], p0 / (p0 + p1)) && close(m.probs[1], p1 / (p0 + p1)),
            "min_p renormalization");

    // top_p keeps the first prefix that reaches the target mass.
    SamplingConfig top_cfg = base_config();
    top_cfg.top_k          = 3;
    top_cfg.top_p          = 0.8f;
    DraftDistribution tp;
    spec::spec_normalize_sorted(top_cfg, vals, ids, 3, tp);
    require(tp.n == 2, "top_p keeps two");
    top_cfg.top_p = 0.6f;
    spec::spec_normalize_sorted(top_cfg, vals, ids, 3, tp);
    require(tp.n == 1, "top_p keeps one");
    require(close(tp.probs[0], 1.0f), "top_p renormalizes a singleton");

    // Greedy support is the point mass at the selected id.
    SamplingConfig greedy = base_config();
    greedy.temperature    = 0.0f;
    DraftDistribution g;
    spec::spec_normalize_sorted(greedy, vals, ids, 3, g);
    require(g.n == 1 && g.ids[0] == 7 && g.probs[0] == 1.0f, "greedy point mass");

    // Fixed-draft contract.
    DraftDistribution pm;
    spec::spec_point_mass(42, pm);
    require(pm.n == 1 && pm.ids[0] == 42 && pm.probs[0] == 1.0f, "point mass helper");
}

void test_pick_support() {
    DraftDistribution d;
    d.n        = 3;
    d.ids[0]   = 9;
    d.ids[1]   = 2;
    d.ids[2]   = 7;
    d.probs[0] = 0.5f;
    d.probs[1] = 0.3f;
    d.probs[2] = 0.2f;
    require(spec::spec_pick_support(d, 0.0f) == 9, "inverse CDF u=0");
    require(spec::spec_pick_support(d, 0.25f) == 9, "inverse CDF u=.25");
    require(spec::spec_pick_support(d, 0.75f) == 2, "inverse CDF u=.75");
    require(spec::spec_pick_support(d, 0.9f) == 7, "inverse CDF u=.9");
    DraftDistribution empty;
    require(spec::spec_pick_support(empty, 0.5f) == -1, "empty support returns -1");
}

void test_union_sorted() {
    DraftDistribution p;
    p.n        = 2;
    p.ids[0]   = 4;
    p.ids[1]   = 1;
    p.probs[0] = 0.7f;
    p.probs[1] = 0.3f;
    DraftDistribution q;
    q.n        = 2;
    q.ids[0]   = 2;
    q.ids[1]   = 1;
    q.probs[0] = 0.5f;
    q.probs[1] = 0.5f;
    SpecCandidateUnion u;
    spec::spec_union_build(p, q, u);
    require(u.n == 3, "union size");
    require(u.ids[0] == 1 && u.ids[1] == 4 && u.ids[2] == 2, "union sorted by p+q");
    require(close(u.p[0], 0.3f) && close(u.q[0], 0.5f), "shared id lookup");
    require(close(u.p[1], 0.7f) && close(u.q[1], 0.0f), "p-only id q=0");
    require(close(u.p[2], 0.0f) && close(u.q[2], 0.5f), "q-only id p=0");
    require(close(u.residual_mass, 0.7f), "residual mass = TV(p,q)");
    require(close(u.residual[0], 0.0f), "shared id residual is zero");
    require(close(u.residual[1], 1.0f), "p-only id carries the residual");
    require(close(u.residual[2], 0.0f), "q-only id has no residual");

    // Exact (p+q) ties break to the lower id.
    DraftDistribution tp;
    tp.n = 1;
    tp.ids[0] = 5;
    tp.probs[0] = 0.2f;
    DraftDistribution tq;
    tq.n = 1;
    tq.ids[0] = 6;
    tq.probs[0] = 0.2f;
    spec::spec_union_build(tp, tq, u);
    require(u.n == 2 && u.ids[0] == 5 && u.ids[1] == 6, "union tie lower id first");
}

void test_residual_sampler_edges() {
    DraftDistribution p;
    p.n        = 3;
    p.ids[0]   = 10;
    p.ids[1]   = 11;
    p.ids[2]   = 12;
    p.probs[0] = 0.5f;
    p.probs[1] = 0.3f;
    p.probs[2] = 0.2f;

    // q = p: no residual mass, every r falls back, and acceptance is certain.
    SpecCandidateUnion same;
    spec::spec_union_build(p, p, same);
    require(same.n == 3 && same.residual_mass == 0.0f, "p==q has zero residual mass");
    for (int j = 0; j < same.n; ++j) {
        require(same.residual[j] == 0.0f, "p==q residual entries are zero");
        require(spec::spec_accept_token(same.p[j], same.q[j], 0.999f), "p==q always accepts");
    }
    require(spec::spec_pick_residual(same, 0.5f, -7) == -7, "zero residual returns fallback");

    // q = delta_d: residual is p with d removed, renormalized; the rejected token can never win.
    DraftDistribution point;
    spec::spec_point_mass(11, point);
    SpecCandidateUnion fixed;
    spec::spec_union_build(p, point, fixed);
    require(close(fixed.residual_mass, 0.7f), "point mass residual mass = 1-p(d)");
    const int jd = spec::spec_union_find(fixed, 11);
    require(jd >= 0 && fixed.residual[jd] == 0.0f, "fixed draft id has zero residual");
    for (int i = 0; i < 100; ++i) {
        const float r = (static_cast<float>(i) + 0.5f) / 100.0f;
        require(spec::spec_pick_residual(fixed, r, 10) != 11, "residual never re-proposes d");
    }

    // q empty (q=0 everywhere): residual is exactly p, renormalized to mass one.
    DraftDistribution empty;
    empty.n = 0;
    SpecCandidateUnion gone;
    spec::spec_union_build(p, empty, gone);
    require(gone.n == 3 && close(gone.residual_mass, 1.0f), "q=0 residual is p");
    for (int i = 0; i < 100; ++i) {
        const float r = (static_cast<float>(i) + 0.5f) / 100.0f;
        require(spec::spec_pick_residual(gone, r, -1) == spec::spec_pick_support(p, r),
                "q=0 residual pick equals the target pick");
    }

    // Acceptance edge cases.
    require(spec::spec_accept_token(0.5f, 0.0f, 0.0f), "q(d)=0, p(d)>0 accepts");
    require(!spec::spec_accept_token(0.0f, 0.0f, 0.5f), "p=q=0 rejects");
    require(spec::spec_accept_token(0.5f, 1.0f, 0.0f), "u=0 accepts a possible token");
    require(!spec::spec_accept_token(0.5f, 1.0f, 0.75f), "u above p/q rejects");
}

void test_exactness_identity() {
    // Analytic check of P(X=x) = p(x): acceptance mass + rejection mass * residual.
    DraftDistribution p;
    p.n        = 5;
    p.ids[0]   = 10;
    p.ids[1]   = 11;
    p.ids[2]   = 12;
    p.ids[3]   = 13;
    p.ids[4]   = 14;
    p.probs[0] = 0.40f;
    p.probs[1] = 0.25f;
    p.probs[2] = 0.20f;
    p.probs[3] = 0.10f;
    p.probs[4] = 0.05f;

    DraftDistribution q;
    q.n        = 4;
    q.ids[0]   = 11;
    q.ids[1]   = 10;
    q.ids[2]   = 20;
    q.ids[3]   = 21;
    q.probs[0] = 0.45f;
    q.probs[1] = 0.30f;
    q.probs[2] = 0.15f;
    q.probs[3] = 0.10f;

    SpecCandidateUnion u;
    spec::spec_union_build(p, q, u);
    require(u.n == 7, "union covers p and q supports");

    float accept_mass = 0.0f;
    for (int j = 0; j < u.n; ++j) {
        if (u.q[j] > 0.0f) {
            const float ratio = u.p[j] < u.q[j] ? u.p[j] / u.q[j] : 1.0f;
            accept_mass += u.q[j] * ratio;
        }
    }
    const float reject_mass = 1.0f - accept_mass;
    require(close(reject_mass, u.residual_mass, 2.0e-6f),
            "rejection mass equals the residual normalizer");

    for (int j = 0; j < u.n; ++j) {
        const float accept_prob = u.q[j] * (u.p[j] < u.q[j] ? u.p[j] / u.q[j] : 1.0f);
        const float out_prob    = accept_prob + reject_mass * u.residual[j];
        const float target      = spec::spec_support_prob(p, u.ids[j]);
        require(close(out_prob, target, 2.0e-6f), "residual correction reproduces p");
    }
    require(close(reject_mass, 1.0f - accept_mass), "rejection mass identity");
}

}  // namespace

int main() {
    std::cout << "[test_spec_sampling]\n";
    try {
        test_order_key();
        std::cout << "  order key ok\n";
        test_counter_rng();
        std::cout << "  counter RNG ok\n";
        test_support_capacities();
        std::cout << "  support capacities (20/32/52) + proposal contract ok\n";
        test_matcher_builder();
        std::cout << "  matched target/proposal builder ok\n";
        test_candidate_cap();
        std::cout << "  candidate cap ok\n";
        test_normalize_truncation_and_ties();
        std::cout << "  top-k/min_p/top_p truncation ok\n";
        test_pick_support();
        std::cout << "  support pick ok\n";
        test_union_sorted();
        std::cout << "  sorted union ok\n";
        test_residual_sampler_edges();
        std::cout << "  residual edges ok\n";
        test_exactness_identity();
        std::cout << "  exactness identity ok\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
