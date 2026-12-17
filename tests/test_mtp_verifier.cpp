// MTP draft -> exact sampled-verifier contract tests.
//
// The trained MTP head exports one DraftDistribution q per draft slot and the next step's verifier
// consumes the dists_->bridge snapshot with draft_kind=1. The pending T1/T3 StepRunner producer is
// not merged at this base, so these tests pin the documented kernel-level interface it must call:
//
//   producer: step_greedy_draft_advance(..., config_dev, position) -> draft token + q
//   bridge:   memcpy(dists_->bridge, dists_->next, sizeof(dists_->bridge)) before next is rewritten
//   verifier: speculative_accept(..., draft_dist=dists_->bridge, draft_kind=&kind)
//
// Sections:
//   [1] host: MTP q contract, bridge snapshot lifetime, and the draft_kind array-equality guard
//   [2] host: point-mass q (n=1 and n=0) emits exactly the target p
//   [3] host: a true sampled MTP q (including q ids outside p) emits exactly the target p
//   [4] host: temp=0 policy passthrough keeps the controller's MTP choice untouched
//   [5] device: producer q -> bridge -> verifier round is bit-replayed by the analytic reference;
//              draft_kind=1 and the bridge q are both required for the coupled q/p result
//   [6] device: a fully accepted MTP round's bonus is bit-identical to the plain T=1 sampler
//   [7] device: temp=0 is a passthrough; q/draft_kind never change the greedy result
//   [8] StepRunner end-to-end MTP producer test is skipped until the T1/T3 API merges
//
// Device sections skip cleanly when no HIP device is present; --host-only skips them explicitly so
// the host proof can run without touching the GPU.
#include "core/device.h"
#include "engine/speculation.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using qwr::engine::SampledSpecConfig;
using qwr::engine::SampledSpecDecision;
using qwr::engine::SampledSpecStatus;
using qwr::engine::SampledVerifyCapability;
using qwr::engine::SpecSource;
using qwr::kernels::DraftDistribution;
using qwr::kernels::kDraftSupport;
using qwr::kernels::kSamplePurposeDecode;
using qwr::kernels::kSamplePurposeDraft;
using qwr::kernels::kSamplePurposeSpeculativeCorrection;
using qwr::kernels::kSpecTargetSupport;
using qwr::kernels::SamplingConfig;
using qwr::kernels::SpeculativeSamplingOptions;
using qwr::kernels::spec_uniform;
using qwr::model::kMtpDrafts;
using qwr::model::StepDraftDists;
using qwr::model::StepOutDev;
using qwr::model::StepScratch;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_MSG(cond, ...)                                                                     \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                     \
            std::printf(__VA_ARGS__);                                                            \
            std::printf("\n");                                                                   \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

constexpr std::int32_t kTestVocab = 512;

SamplingConfig sampling_config(float temperature, std::uint64_t seed) {
    SamplingConfig cfg;
    cfg.temperature = temperature;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = seed;
    return cfg;
}

// Sorted (value desc, lower id on ties) top-20 builder, the same object the MTP producer exports.
DraftDistribution build_support(const SamplingConfig& cfg,
                                std::vector<std::pair<float, std::int32_t>> cand) {
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const std::size_t n = std::min<std::size_t>(cand.size(), 20);
    std::vector<float> vals(n);
    std::vector<std::int32_t> ids(n);
    for (std::size_t j = 0; j < n; ++j) {
        vals[j] = cand[j].first;
        ids[j]  = cand[j].second;
    }
    DraftDistribution out{};
    qwr::model::spec::spec_normalize_sorted(cfg, vals.data(), ids.data(),
                                            static_cast<std::int32_t>(n), out);
    return out;
}

// Reference emitted marginal for one exact round:
//   P(X=d) += q(d) * min(1, p(d)/q(d))
//   rejected mass q(d) * (1 - min(1,p(d)/q(d))) is spread over max(0,p-q).
// q may be a point mass (n=1) or a sampled top-20 (n up to 32) and may extend outside p.
void check_emitted_marginal(const char* name, const DraftDistribution& p,
                            const DraftDistribution& q) {
    CHECK_MSG(qwr::model::spec::spec_support_valid(p), "%s: p is not a valid support", name);
    CHECK_MSG(qwr::model::spec::spec_support_valid(q), "%s: q is not a valid support", name);
    const std::int32_t pn = std::min(p.n, qwr::model::spec::kProposalSupportCap);
    const std::int32_t qn = std::min(q.n, qwr::model::spec::kProposalSupportCap);

    double residual_mass = 0.0;
    for (std::int32_t j = 0; j < pn; ++j) {
        const double qp = qwr::model::spec::spec_support_prob(q, p.ids[j]);
        residual_mass += std::max(0.0, double(p.probs[j]) - qp);
    }
    double total = 0.0;
    for (std::int32_t j = 0; j < pn; ++j) {
        const std::int32_t id = p.ids[j];
        const double px       = p.probs[j];
        double emitted        = 0.0;
        for (std::int32_t t = 0; t < qn; ++t) {
            const std::int32_t d = q.ids[t];
            const double qd      = q.probs[t];
            const double pd      = qwr::model::spec::spec_support_prob(p, d);
            const double alpha   = qd > 0.0 ? std::min(1.0, pd / qd) : 0.0;
            const double accepted = qd * alpha;
            if (d == id) emitted += accepted;
            const double rejected = qd - accepted;
            if (rejected > 0.0 && residual_mass > 0.0) {
                const double r = std::max(0.0, px - qwr::model::spec::spec_support_prob(q, id));
                emitted += rejected * r / residual_mass;
            }
        }
        total += emitted;
        CHECK_MSG(std::fabs(emitted - px) < 2e-6, "%s: id %d emitted %.9g != p %.9g", name, id,
                  emitted, px);
    }
    CHECK_MSG(std::fabs(total - 1.0) < 2e-5, "%s: emitted mass %.9g", name, total);
}

// The verifier's n=0 / missing-q fallback is q = delta_drafted_token: accepted mass p(d), then the
// residual p excluding d. Prove it emits p for every possible fixed draft d in p's support.
void check_point_mass_fallback(const char* name, const DraftDistribution& p) {
    const std::int32_t pn = std::min(p.n, qwr::model::spec::kProposalSupportCap);
    for (std::int32_t picked = 0; picked < pn; ++picked) {
        const std::int32_t d = p.ids[picked];
        const double pd      = p.probs[picked];
        CHECK(pd > 0.0);
        for (std::int32_t j = 0; j < pn; ++j) {
            const double px = p.probs[j];
            double emitted  = (p.ids[j] == d) ? pd : 0.0;
            if (p.ids[j] != d) emitted += (1.0 - pd) * px / (1.0 - pd);
            CHECK_MSG(std::fabs(emitted - px) < 2e-6, "%s: fixed draft %d, id %d -> %.9g != %.9g",
                      name, d, p.ids[j], emitted, px);
        }
    }
}

// ---------------------------------------------------------------- [1] bridge + kind guard

void test_bridge_snapshot_and_kind_guard() {
    StepDraftDists dists{};
    for (std::int32_t i = 0; i < kMtpDrafts; ++i) {
        dists.next[i].n        = 3;
        dists.next[i].ids[0]   = 100 + i;
        dists.next[i].ids[1]   = 200 + i;
        dists.next[i].ids[2]   = 300 + i;
        dists.next[i].probs[0] = 0.6f;
        dists.next[i].probs[1] = 0.3f;
        dists.next[i].probs[2] = 0.1f;
    }
    std::memcpy(dists.bridge, dists.next, sizeof(dists.bridge));
    // The next draft block overwrites next[]; verify uses the stable bridge snapshot.
    for (std::int32_t i = 0; i < kMtpDrafts; ++i) dists.next[i] = DraftDistribution{};
    for (std::int32_t i = 0; i < kMtpDrafts; ++i) {
        CHECK(dists.bridge[i].n == 3);
        CHECK(dists.bridge[i].ids[0] == 100 + i);
        CHECK(dists.bridge[i].probs[0] == 0.6f);
    }

    // Mirrors step_graph.cpp:375-376 exactly: a draft array is coupled only when the caller says
    // it is MTP, k is in range, and every draft equals the last MTP producer's prefix. Any other
    // shape must clear draft_kind so the verifier falls back to point-mass semantics.
    auto draft_kind_for = [](bool mtp_drafts, const std::vector<std::int32_t>& drafts,
                             std::int32_t last_count,
                             const std::array<std::int32_t, qwr::model::kStepMaxTokens>& last) {
        const std::int32_t k = static_cast<std::int32_t>(drafts.size());
        const bool ok = mtp_drafts && k > 0 && k <= last_count &&
                        std::equal(drafts.begin(), drafts.end(), last.begin());
        return ok ? 1 : 0;
    };
    std::array<std::int32_t, qwr::model::kStepMaxTokens> last{};
    last[0] = 7;
    last[1] = 8;
    last[2] = 9;
    CHECK(draft_kind_for(true, {7, 8}, 3, last) == 1);
    CHECK(draft_kind_for(true, {7, 8, 9}, 3, last) == 1);
    CHECK(draft_kind_for(true, {7, 9}, 3, last) == 0);
    CHECK(draft_kind_for(true, {7, 8, 9}, 2, last) == 0);
    CHECK(draft_kind_for(false, {7, 8}, 3, last) == 0);
    CHECK(draft_kind_for(true, {}, 3, last) == 0);
    std::printf("[1] MTP bridge snapshot + draft_kind guard: OK\n");
}

// ---------------------------------------------------------------- [2]/[3] host exactness

void test_host_point_mass_and_sampled_q() {
    const auto cfg = sampling_config(1.0f, 0x5eed1234u);
    std::vector<std::pair<float, std::int32_t>> target;
    for (int j = 0; j < 20; ++j) target.emplace_back(3.0f - 0.11f * float(j), j);
    const DraftDistribution p = build_support(cfg, target);

    // The trained MTP drafter's q: same top-20 shape but a different/flatter support that also
    // includes ids outside p (10..29 vs p's 0..19). q-wider-than-p is legal and must stay exact.
    std::vector<std::pair<float, std::int32_t>> proposal;
    for (int j = 0; j < 20; ++j) proposal.emplace_back(2.0f - 0.06f * float(j), 10 + j);
    const DraftDistribution q = build_support(cfg, proposal);
    CHECK(p.n == 20);
    CHECK(q.n == 20);
    CHECK(qwr::model::spec::spec_support_valid(q));
    CHECK(qwr::model::spec::spec_support_prob(p, 29) == 0.0f);
    CHECK(qwr::model::spec::spec_support_prob(q, 29) > 0.0f);

    check_emitted_marginal("q=p", p, p);
    check_emitted_marginal("MTP sampled q", p, q);

    // Greedy MTP producer exports n=1, prob 1 (the sampled kernel's defensive greedy branch).
    for (std::int32_t d : {p.ids[0], p.ids[7], p.ids[19]}) {
        DraftDistribution pm{};
        qwr::model::spec::spec_point_mass(d, pm);
        CHECK(pm.n == 1 && pm.probs[0] == 1.0f);
        check_emitted_marginal("MTP point-mass q", p, pm);
    }
    // Missing/legacy q has no id, so the verifier treats the draft as an explicit point mass.
    check_point_mass_fallback("MTP n=0 fallback", p);
    std::printf("[2] point-mass q + [3] true sampled q emit target p exactly: OK\n");
}

// ---------------------------------------------------------------- [4] temp=0 policy

void test_host_temp_zero_passthrough() {
    SampledSpecConfig on;
    on.enabled = true;
    const SampledVerifyCapability caps{true, true, 16, 14, 20};

    const SampledSpecDecision d =
        qwr::engine::evaluate_sampled_spec(on, caps, 0.0f, 20, SpecSource::Mtp, 3, -1);
    CHECK(d.passthrough);
    CHECK(d.status == SampledSpecStatus::TemperatureZero);
    CHECK(d.source == SpecSource::Mtp);
    CHECK(d.k == 3);
    CHECK(d.draft);
    CHECK(d.width() == 4);

    // A zero-draft proposal is still the controller's choice; the policy must not invent drafts.
    const SampledSpecDecision none =
        qwr::engine::evaluate_sampled_spec(on, caps, 0.0f, 20, SpecSource::Mtp, 0, -1);
    CHECK(none.passthrough);
    CHECK(!none.draft);
    CHECK(none.k == 0);

    // Even with the exact-verify policy disabled, temp=0 is the caller's path: pass it through.
    SampledSpecConfig off;
    const SampledSpecDecision offd =
        qwr::engine::evaluate_sampled_spec(off, caps, 0.0f, 20, SpecSource::Mtp, 2, -1);
    CHECK(offd.passthrough);
    CHECK(offd.status == SampledSpecStatus::TemperatureZero);
    CHECK(offd.draft);
    CHECK(offd.k == 2);
    std::printf("[4] temp=0 policy passthrough: OK\n");
}

// ---------------------------------------------------------------- device helpers

bool have_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
    if (count <= 0) return false;
    return hipSetDevice(0) == hipSuccess;
}

// step_greedy_draft_advance only exports q when QWR_SPEC_SAMPLED is armed; the verifier is called
// with the explicit options flag so the two gates are exercised exactly as production wires them.
class EnvValueGuard {
public:
    EnvValueGuard(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        had_ = old != nullptr;
        if (had_) old_ = old;
        set(value);
    }
    ~EnvValueGuard() { set(had_ ? old_.c_str() : ""); }
    EnvValueGuard(const EnvValueGuard&)            = delete;
    EnvValueGuard& operator=(const EnvValueGuard&) = delete;

private:
    void set(const char* value) {
#if defined(_WIN32)
        _putenv_s(name_, value);
#else
        if (value == nullptr || value[0] == '\0') {
            unsetenv(name_);
        } else {
            setenv(name_, value, 1);
        }
#endif
    }
    const char* name_;
    bool had_ = false;
    std::string old_;
};

struct DeviceBuffers {
    std::vector<void*> ptrs;
    ~DeviceBuffers() {
        for (void* p : ptrs) {
            if (p != nullptr) (void)hipFree(p);
        }
    }
    template <class T>
    T* alloc(std::size_t count) {
        void* p = nullptr;
        if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
            throw std::runtime_error("hipMalloc failed");
        }
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
};

struct RefRound {
    std::int32_t accepted = -1;
    std::int32_t count    = -1;
    std::int32_t anchor   = -1;
    std::int32_t length   = -1;
    std::array<std::int32_t, qwr::model::kStepMaxTokens> licensed{};
};

RefRound reference_round(const DraftDistribution& p, const DraftDistribution* q_slots,
                         const std::int32_t* drafts, std::int32_t k, const SamplingConfig& cfg,
                         std::int32_t L, bool coupled) {
    RefRound out;
    std::int32_t a     = 0;
    std::int32_t tstar = 0;
    const std::int32_t pn = std::min(p.n, qwr::model::spec::kProposalSupportCap);
    for (std::int32_t i = 0; i <= k; ++i) {
        if (i < k) {
            const std::int32_t d = drafts[i];
            const float pd       = qwr::model::spec::spec_support_prob(p, d);
            const DraftDistribution* q = nullptr;
            float qd                   = 1.0f;
            bool q_defined             = true;
            if (coupled) {
                const DraftDistribution& dd = q_slots[i];
                if (dd.n == 0) {
                    qd = 1.0f;
                } else if (!qwr::model::spec::spec_support_valid(dd)) {
                    q_defined = false;
                } else {
                    const std::int32_t j = qwr::model::spec::spec_support_find(dd, d);
                    if (j >= 0 && dd.probs[j] > 0.0f) {
                        q  = &dd;
                        qd = dd.probs[j];
                    } else {
                        q_defined = false;
                    }
                }
            }
            const float u = spec_uniform(cfg.seed, L + i, kSamplePurposeDecode);
            if (q_defined && u * qd < pd) {
                a = i + 1;
                continue;
            }
            const float ur = spec_uniform(cfg.seed, L + i, kSamplePurposeSpeculativeCorrection);
            if (q != nullptr) {
                // sampling_pick_residual(): enumerate p's support, max(0, p - q), renormalize.
                float residual[qwr::model::spec::kTargetSupportCap];
                float mass = 0.0f;
                const std::int32_t qn = std::min(q->n, kDraftSupport);
                for (std::int32_t j = 0; j < pn; ++j) {
                    float qv = 0.0f;
                    for (std::int32_t t = 0; t < qn; ++t) {
                        if (q->ids[t] == p.ids[j]) {
                            qv = q->probs[t];
                            break;
                        }
                    }
                    residual[j] = p.probs[j] > qv ? p.probs[j] - qv : 0.0f;
                    mass += residual[j];
                }
                if (mass <= 0.0f) {
                    tstar = p.ids[0];
                } else {
                    const float goal = ur * mass;
                    float acc        = 0.0f;
                    tstar            = p.ids[0];
                    for (std::int32_t j = 0; j < pn; ++j) {
                        if (!(residual[j] > 0.0f)) continue;
                        acc += residual[j];
                        tstar = p.ids[j];
                        if (goal < acc) break;
                    }
                }
            } else {
                // sampling_pick_from_support(): p with the rejected draft excluded.
                float mass = 0.0f;
                for (std::int32_t j = 0; j < pn; ++j) {
                    if (p.ids[j] != d) mass += p.probs[j];
                }
                if (mass <= 0.0f) {
                    tstar = p.ids[0];
                } else {
                    const float goal = ur * mass;
                    float acc        = 0.0f;
                    tstar            = -1;
                    for (std::int32_t j = 0; j < pn; ++j) {
                        if (p.ids[j] == d) continue;
                        acc += p.probs[j];
                        tstar = p.ids[j];
                        if (goal < acc) break;
                    }
                }
            }
            break;
        }
        // spec_pick_bonus(): the plain sampler's key and strict inverse CDF at L+k.
        const float u = spec_uniform(cfg.seed, L + k, kSamplePurposeDecode);
        float acc     = 0.0f;
        tstar         = p.ids[pn - 1];
        for (std::int32_t j = 0; j < pn; ++j) {
            acc += p.probs[j];
            if (u < acc) {
                tstar = p.ids[j];
                break;
            }
        }
    }
    out.accepted = a;
    out.count    = a + 1;
    out.anchor   = tstar;
    out.length   = L + a + 1;
    for (std::int32_t i = 0; i < a; ++i) out.licensed[std::size_t(i)] = drafts[i];
    out.licensed[std::size_t(a)] = tstar;
    return out;
}

void check_round_equal(const char* what, int iter, const RefRound& got, const RefRound& want) {
    CHECK_MSG(got.accepted == want.accepted && got.count == want.count &&
                  got.anchor == want.anchor && got.length == want.length,
              "%s iter %d: accepted %d/%d count %d/%d anchor %d/%d length %d/%d", what, iter,
              got.accepted, want.accepted, got.count, want.count, got.anchor, want.anchor,
              got.length, want.length);
    CHECK_MSG(std::memcmp(got.licensed.data(), want.licensed.data(),
                          want.licensed.size() * sizeof(std::int32_t)) == 0,
              "%s iter %d: licensed[] differs", what, iter);
}

bool same_round(const RefRound& a, const RefRound& b) {
    return a.accepted == b.accepted && a.count == b.count && a.anchor == b.anchor &&
           a.length == b.length &&
           std::memcmp(a.licensed.data(), b.licensed.data(),
                       a.licensed.size() * sizeof(std::int32_t)) == 0;
}

// ---------------------------------------------------------------- [5] producer -> verifier

// Runs the documented MTP producer sequence for one round: per-slot q into next[], then the
// step_graph.cpp next -> bridge copy (and a clobber of next[] so a verifier reading next would
// fail), then the exact verifier against the bridge snapshot.
void test_device_producer_verifier_contract(int vocab) {
    constexpr std::int32_t k     = 3;
    constexpr std::int32_t cols  = k + 1;
    constexpr std::int32_t L     = 1000;
    constexpr int kSeeds         = 64;

    std::vector<float> target(static_cast<std::size_t>(vocab), -60.0f);
    for (std::int32_t j = 0; j < 20; ++j)
        target[std::size_t(j)] = 3.0f - 0.11f * float(j);  // p support: ids 0..19
    std::vector<float> target_rows(static_cast<std::size_t>(cols) * vocab);
    for (std::int32_t c = 0; c < cols; ++c)
        std::copy(target.begin(), target.end(),
                  target_rows.begin() + static_cast<std::size_t>(c) * vocab);

    // Each MTP draft slot sees its own hidden state, so its q is a different support. All three
    // overlap p partially and extend outside it; a verifier that reused slot 0's q would fail the
    // per-slot replay below.
    std::vector<float> proposal_rows(static_cast<std::size_t>(k) * vocab);
    for (std::int32_t slot = 0; slot < k; ++slot) {
        float* row = proposal_rows.data() + static_cast<std::size_t>(slot) * vocab;
        std::fill(row, row + vocab, -60.0f);
        const std::int32_t first = 10 + 5 * slot;
        const float base         = 2.0f - 0.2f * float(slot);
        const float slope        = 0.06f + 0.01f * float(slot);
        for (std::int32_t j = 0; j < 20; ++j) row[first + j] = base - slope * float(j);
    }

    DeviceBuffers mem;
    float* d_target_rows = mem.alloc<float>(target_rows.size());
    QWR_HIP_CHECK(hipMemcpy(d_target_rows, target_rows.data(),
                            target_rows.size() * sizeof(float), hipMemcpyHostToDevice));
    float* d_proposal = mem.alloc<float>(proposal_rows.size());
    QWR_HIP_CHECK(hipMemcpy(d_proposal, proposal_rows.data(),
                            proposal_rows.size() * sizeof(float), hipMemcpyHostToDevice));
    std::int32_t* d_pos = mem.alloc<std::int32_t>(k);
    std::vector<std::int32_t> positions(k);
    for (std::int32_t i = 0; i < k; ++i) positions[std::size_t(i)] = L + i;
    QWR_HIP_CHECK(hipMemcpy(d_pos, positions.data(), positions.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));

    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    SamplingConfig cfg    = sampling_config(1.0f, 0x0);
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    StepOutDev* d_out = mem.alloc<StepOutDev>(1);
    QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
    StepScratch* d_scratch = mem.alloc<StepScratch>(1);
    QWR_HIP_CHECK(hipMemset(d_scratch, 0, sizeof(StepScratch)));
    DraftDistribution* d_q_next = mem.alloc<DraftDistribution>(k);
    DraftDistribution* d_q_bridge = mem.alloc<DraftDistribution>(k);

    DraftDistribution* d_p = mem.alloc<DraftDistribution>(1);
    qwr::model::step_spec_build_support(d_target_rows, 1, vocab, vocab, d_cfg, d_p, nullptr, 0,
                                        nullptr);
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
    DraftDistribution p_host{};
    QWR_HIP_CHECK(hipMemcpy(&p_host, d_p, sizeof(p_host), hipMemcpyDeviceToHost));
    CHECK(p_host.n == 20);

    std::int32_t* d_drafts = mem.alloc<std::int32_t>(k);
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = k;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(cols);
    QWR_HIP_CHECK(hipMemset(d_targets, 0, cols * sizeof(std::int32_t)));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    std::int32_t* d_anchor = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(cols);
    std::int32_t* d_count = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);
    std::int32_t* d_kind = mem.alloc<std::int32_t>(1);
    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws = mem.alloc<unsigned char>(ws_bytes);

    SpeculativeSamplingOptions opts;
    opts.sampled        = 1;
    opts.target_support = kSpecTargetSupport;

    auto set_seed = [&](std::uint64_t seed) {
        cfg.seed = seed;
        QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
    };

    // Producer sequence: q -> next[], then bridge = next[], then next[] is clobbered.
    auto produce = [&](std::uint64_t seed, bool sampled, std::vector<DraftDistribution>& q_out,
                       std::vector<std::int32_t>& drafts_out) {
        set_seed(seed);
        QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
        QWR_HIP_CHECK(hipMemset(d_q_next, 0, std::size_t(k) * sizeof(DraftDistribution)));
        for (std::int32_t i = 0; i < k; ++i) {
            qwr::model::step_greedy_draft_advance(
                d_proposal + std::size_t(i) * vocab, vocab, nullptr, nullptr, nullptr, d_out,
                d_scratch, d_q_next + i, i, nullptr, d_cfg, d_pos + i);
        }
        QWR_HIP_CHECK(hipMemcpy(d_q_bridge, d_q_next,
                                std::size_t(k) * sizeof(DraftDistribution),
                                hipMemcpyDeviceToDevice));
        QWR_HIP_CHECK(hipMemset(d_q_next, 0, std::size_t(k) * sizeof(DraftDistribution)));
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));

        StepOutDev out_host{};
        QWR_HIP_CHECK(hipMemcpy(&out_host, d_out, sizeof(out_host), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(d_drafts, out_host.mtp_drafts, k * sizeof(std::int32_t),
                                hipMemcpyHostToDevice));
        drafts_out.assign(out_host.mtp_drafts, out_host.mtp_drafts + k);
        q_out.resize(static_cast<std::size_t>(k));
        QWR_HIP_CHECK(hipMemcpy(q_out.data(), d_q_bridge,
                                std::size_t(k) * sizeof(DraftDistribution),
                                hipMemcpyDeviceToHost));
        (void)sampled;
    };

    auto verify = [&](const DraftDistribution* q_dev, std::int32_t kind, bool sampled_opts,
                      std::uint64_t seed) {
        set_seed(seed);
        const std::int32_t length0 = L;
        QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
        QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));
        SpeculativeSamplingOptions o = opts;
        o.sampled                    = sampled_opts ? 1 : 0;
        qwr::kernels::speculative_accept(d_targets, d_target_rows, d_drafts, d_extent, k, vocab,
                                         d_cfg, d_length, d_anchor, d_licensed, d_count,
                                         d_accepted, ws, ws_bytes, nullptr, q_dev, d_kind, &o);
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        RefRound got;
        QWR_HIP_CHECK(hipMemcpy(&got.accepted, d_accepted, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.count, d_count, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.anchor, d_anchor, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.length, d_length, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(got.licensed.data(), d_licensed,
                                std::size_t(cols) * sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        return got;
    };

    // ---- true sampled MTP q (step_greedy_draft_advance hot path)
    std::vector<DraftDistribution> q_sampled;
    std::vector<std::int32_t> drafts;
    produce(0x4D545035ull, true, q_sampled, drafts);
    for (std::int32_t i = 0; i < k; ++i) {
        CHECK(q_sampled[std::size_t(i)].n == 20);
        CHECK(qwr::model::spec::spec_support_valid(q_sampled[std::size_t(i)]));
        const std::int32_t expected = qwr::model::spec::spec_sample_support(
            q_sampled[std::size_t(i)], cfg.seed, L + i, kSamplePurposeDraft);
        CHECK_MSG(drafts[std::size_t(i)] == expected,
                  "producer draft %d (%d) != q draw at %d (%d)", i, drafts[std::size_t(i)],
                  L + i, expected);
    }
    CHECK(q_sampled[0].ids[0] != q_sampled[1].ids[0]);

    int sampled_diff = 0;
    int sampled_accepted = 0;
    for (int iter = 0; iter < kSeeds; ++iter) {
        const std::uint64_t seed = 0x5A3C0000ull + std::uint64_t(iter);
        produce(seed, true, q_sampled, drafts);
        const RefRound coupled = verify(d_q_bridge, 1, true, seed);
        const RefRound kind0   = verify(d_q_bridge, 0, true, seed);
        const RefRound no_q1   = verify(nullptr, 1, true, seed);
        const RefRound no_q0   = verify(nullptr, 0, true, seed);
        const RefRound ref_coupled =
            reference_round(p_host, q_sampled.data(), drafts.data(), k, cfg, L, true);
        const RefRound ref_point =
            reference_round(p_host, q_sampled.data(), drafts.data(), k, cfg, L, false);
        check_round_equal("MTP sampled q", iter, coupled, ref_coupled);
        check_round_equal("MTP kind=0", iter, kind0, ref_point);
        check_round_equal("MTP missing q kind=1", iter, no_q1, ref_point);
        check_round_equal("MTP missing q kind=0", iter, no_q0, ref_point);
        check_round_equal("MTP kind=0 == kind=0/no-q", iter, kind0, no_q0);
        if (!same_round(coupled, kind0)) ++sampled_diff;
        sampled_accepted += coupled.accepted;
    }
    // The q actually participates: dropping draft_kind (or the bridge q) must change the round,
    // and the coupled acceptance must be neither all-accept nor all-reject.
    CHECK_MSG(sampled_diff > 0, "draft_kind/bridge q never affected the sampled MTP round");
    CHECK(sampled_accepted > 0);
    CHECK(sampled_accepted < kSeeds * k);

    // ---- point-mass MTP q (greedy producer branch exports n=1, prob 1)
    std::vector<DraftDistribution> q_pm;
    std::vector<std::int32_t> pm_drafts;
    auto produce_point = [&](std::uint64_t seed, std::vector<DraftDistribution>& q_out,
                             std::vector<std::int32_t>& drafts_out) {
        // Reuse produce()'s wiring with a temperature=0 config: the sampled draft kernel's
        // defensive greedy branch is what exports the n=1 point mass.
        cfg.temperature = 0.0f;
        produce(seed, true, q_out, drafts_out);
        cfg.temperature = 1.0f;
    };
    int pm_diff = 0;
    for (int iter = 0; iter < kSeeds; ++iter) {
        const std::uint64_t seed = 0x9A110000ull + std::uint64_t(iter);
        produce_point(seed, q_pm, pm_drafts);
        CHECK(q_pm[0].n == 1);
        CHECK(q_pm[0].probs[0] == 1.0f);
        const RefRound coupled = verify(d_q_bridge, 1, true, seed);
        const RefRound kind0   = verify(d_q_bridge, 0, true, seed);
        const RefRound no_q     = verify(nullptr, 1, true, seed);
        const RefRound ref = reference_round(p_host, q_pm.data(), pm_drafts.data(), k, cfg, L,
                                             true);
        check_round_equal("MTP point mass", iter, coupled, ref);
        check_round_equal("MTP point mass kind=0", iter, kind0, ref);
        check_round_equal("MTP point mass no-q", iter, no_q, ref);
        if (!same_round(coupled, kind0)) ++pm_diff;
    }
    CHECK(pm_diff == 0);  // delta q: kind/q are mathematically redundant
    std::printf("[5] MTP producer -> bridge -> verifier bit-replay: OK (%d sampled q diffs)\n",
                sampled_diff);
}

// ---------------------------------------------------------------- [6] full-accept bonus

void test_device_bonus_matches_plain(int vocab) {
    constexpr std::int32_t k    = 3;
    constexpr std::int32_t cols = k + 1;
    constexpr std::int32_t L    = 1000;
    constexpr int kSeeds        = 64;

    std::vector<float> target(static_cast<std::size_t>(vocab), -60.0f);
    for (std::int32_t j = 0; j < 20; ++j)
        target[std::size_t(j)] = 3.0f - 0.11f * float(j);
    std::vector<float> rows(static_cast<std::size_t>(cols) * vocab);
    for (std::int32_t c = 0; c < cols; ++c)
        std::copy(target.begin(), target.end(), rows.begin() + static_cast<std::size_t>(c) * vocab);

    DeviceBuffers mem;
    float* d_rows = mem.alloc<float>(rows.size());
    QWR_HIP_CHECK(hipMemcpy(d_rows, rows.data(), rows.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    std::int32_t* d_pos = mem.alloc<std::int32_t>(k);
    std::vector<std::int32_t> positions(k);
    for (std::int32_t i = 0; i < k; ++i) positions[std::size_t(i)] = L + i;
    QWR_HIP_CHECK(hipMemcpy(d_pos, positions.data(), positions.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));
    std::int32_t* d_bonus_pos = mem.alloc<std::int32_t>(1);
    const std::int32_t bonus_pos = L + k;
    QWR_HIP_CHECK(hipMemcpy(d_bonus_pos, &bonus_pos, sizeof(bonus_pos),
                            hipMemcpyHostToDevice));

    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    SamplingConfig cfg    = sampling_config(1.0f, 0);
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    StepOutDev* d_out = mem.alloc<StepOutDev>(1);
    QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
    StepScratch* d_scratch = mem.alloc<StepScratch>(1);
    QWR_HIP_CHECK(hipMemset(d_scratch, 0, sizeof(StepScratch)));
    DraftDistribution* d_q_next = mem.alloc<DraftDistribution>(k);
    DraftDistribution* d_q_bridge = mem.alloc<DraftDistribution>(k);
    DraftDistribution* d_p = mem.alloc<DraftDistribution>(1);

    qwr::model::step_spec_build_support(d_rows, 1, vocab, vocab, d_cfg, d_p, nullptr, 0, nullptr);
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
    DraftDistribution p_host{};
    QWR_HIP_CHECK(hipMemcpy(&p_host, d_p, sizeof(p_host), hipMemcpyDeviceToHost));

    std::int32_t* d_drafts = mem.alloc<std::int32_t>(k);
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = k;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(cols);
    QWR_HIP_CHECK(hipMemset(d_targets, 0, cols * sizeof(std::int32_t)));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    std::int32_t* d_anchor = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(cols);
    std::int32_t* d_count = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);
    std::int32_t* d_kind = mem.alloc<std::int32_t>(1);
    std::int32_t kind = 1;
    QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));
    std::int32_t* d_plain = mem.alloc<std::int32_t>(1);
    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws = mem.alloc<unsigned char>(ws_bytes);

    SpeculativeSamplingOptions opts;
    opts.sampled        = 1;
    opts.target_support = kSpecTargetSupport;

    auto set_seed = [&](std::uint64_t seed) {
        cfg.seed = seed;
        QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
    };

    // q from the producer on the target row is bit-identical to the verifier's p: full acceptance.
    {
        set_seed(0x600D0001ull);
        QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
        for (std::int32_t i = 0; i < k; ++i) {
            qwr::model::step_greedy_draft_advance(d_rows, vocab, nullptr, nullptr, nullptr, d_out,
                                                  d_scratch, d_q_next + i, i, nullptr, d_cfg,
                                                  d_pos + i);
        }
        QWR_HIP_CHECK(hipMemcpy(d_q_bridge, d_q_next,
                                std::size_t(k) * sizeof(DraftDistribution),
                                hipMemcpyDeviceToDevice));
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        DraftDistribution q_host{};
        QWR_HIP_CHECK(hipMemcpy(&q_host, d_q_bridge, sizeof(q_host), hipMemcpyDeviceToHost));
        CHECK(q_host.n == p_host.n);
        for (std::int32_t j = 0; j < q_host.n; ++j) {
            CHECK_MSG(q_host.ids[j] == p_host.ids[j], "[6] q id %d %d != p %d", j,
                      q_host.ids[j], p_host.ids[j]);
            CHECK_MSG(q_host.probs[j] == p_host.probs[j], "[6] q prob %d %.9g != p %.9g", j,
                      double(q_host.probs[j]), double(p_host.probs[j]));
        }
    }

    int matches = 0;
    for (int iter = 0; iter < kSeeds; ++iter) {
        const std::uint64_t seed = 0x600D1000ull + std::uint64_t(iter);
        set_seed(seed);
        QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
        for (std::int32_t i = 0; i < k; ++i) {
            qwr::model::step_greedy_draft_advance(d_rows, vocab, nullptr, nullptr, nullptr, d_out,
                                                  d_scratch, d_q_next + i, i, nullptr, d_cfg,
                                                  d_pos + i);
        }
        QWR_HIP_CHECK(hipMemcpy(d_q_bridge, d_q_next,
                                std::size_t(k) * sizeof(DraftDistribution),
                                hipMemcpyDeviceToDevice));
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        StepOutDev out_host{};
        QWR_HIP_CHECK(hipMemcpy(&out_host, d_out, sizeof(out_host), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(d_drafts, out_host.mtp_drafts, k * sizeof(std::int32_t),
                                hipMemcpyHostToDevice));

        const std::int32_t length0 = L;
        QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
        qwr::kernels::speculative_accept(d_targets, d_rows, d_drafts, d_extent, k, vocab, d_cfg,
                                         d_length, d_anchor, d_licensed, d_count, d_accepted, ws,
                                         ws_bytes, nullptr, d_q_bridge, d_kind, &opts);
        // Plain T=1 production path for the bonus position L+k.
        qwr::model::step_sample(d_rows + std::size_t(k) * vocab, vocab, d_cfg, d_bonus_pos,
                                kSamplePurposeDecode, d_plain, nullptr);
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));

        RefRound got;
        QWR_HIP_CHECK(hipMemcpy(&got.accepted, d_accepted, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.count, d_count, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.length, d_length, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(got.licensed.data(), d_licensed, std::size_t(cols) * sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        std::int32_t plain = -1;
        QWR_HIP_CHECK(hipMemcpy(&plain, d_plain, sizeof(plain), hipMemcpyDeviceToHost));

        CHECK_MSG(got.accepted == k && got.count == k + 1 && got.length == L + k + 1,
                  "[6] iter %d not fully accepted (accepted=%d count=%d length=%d)", iter,
                  got.accepted, got.count, got.length);
        for (std::int32_t i = 0; i < k; ++i)
            CHECK_MSG(got.licensed[std::size_t(i)] == out_host.mtp_drafts[i],
                      "[6] iter %d draft %d mismatch", iter, i);
        const std::int32_t expected = qwr::model::spec::spec_sample_support(
            p_host, seed, bonus_pos, kSamplePurposeDecode);
        CHECK_MSG(plain == expected, "[6] iter %d: step_sample %d != host pick %d", iter, plain,
                  expected);
        if (got.licensed[std::size_t(k)] == plain) ++matches;
        CHECK_MSG(got.licensed[std::size_t(k)] == plain,
                  "[6] iter %d: MTP bonus %d != plain T=1 token %d", iter,
                  got.licensed[std::size_t(k)], plain);
    }
    CHECK(matches == kSeeds);
    std::printf("[6] fully accepted MTP bonus == plain T=1 sampler: %d/%d bit-identical\n",
                matches, kSeeds);
}

// ---------------------------------------------------------------- [7] temp=0 passthrough

void test_device_temp_zero_passthrough(int vocab) {
    constexpr std::int32_t k    = 3;
    constexpr std::int32_t cols = k + 1;
    constexpr std::int32_t L    = 1000;

    std::vector<float> target(static_cast<std::size_t>(vocab), -60.0f);
    for (std::int32_t j = 0; j < 20; ++j)
        target[std::size_t(j)] = 3.0f - 0.11f * float(j);
    std::vector<float> rows(static_cast<std::size_t>(cols) * vocab);
    for (std::int32_t c = 0; c < cols; ++c)
        std::copy(target.begin(), target.end(), rows.begin() + static_cast<std::size_t>(c) * vocab);

    DeviceBuffers mem;
    float* d_rows = mem.alloc<float>(rows.size());
    QWR_HIP_CHECK(hipMemcpy(d_rows, rows.data(), rows.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    std::int32_t* d_pos = mem.alloc<std::int32_t>(k);
    std::vector<std::int32_t> positions(k, 0);
    for (std::int32_t i = 0; i < k; ++i) positions[std::size_t(i)] = L + i;
    QWR_HIP_CHECK(hipMemcpy(d_pos, positions.data(), positions.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));
    std::int32_t* d_bonus_pos = mem.alloc<std::int32_t>(1);
    const std::int32_t bonus_pos = L + k;
    QWR_HIP_CHECK(hipMemcpy(d_bonus_pos, &bonus_pos, sizeof(bonus_pos),
                            hipMemcpyHostToDevice));

    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    SamplingConfig cfg    = sampling_config(0.0f, 0x7777);
    cfg.presence_penalty  = 0.01f;  // keep the greedy sampling route non-trivial
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    StepOutDev* d_out = mem.alloc<StepOutDev>(1);
    QWR_HIP_CHECK(hipMemset(d_out, 0, sizeof(StepOutDev)));
    StepScratch* d_scratch = mem.alloc<StepScratch>(1);
    QWR_HIP_CHECK(hipMemset(d_scratch, 0, sizeof(StepScratch)));
    DraftDistribution* d_q_next = mem.alloc<DraftDistribution>(k);
    DraftDistribution* d_q_bridge = mem.alloc<DraftDistribution>(k);
    std::int32_t* d_drafts = mem.alloc<std::int32_t>(k);
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = k;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(cols);
    QWR_HIP_CHECK(hipMemset(d_targets, 0, cols * sizeof(std::int32_t)));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    std::int32_t* d_anchor = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(cols);
    std::int32_t* d_count = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);
    std::int32_t* d_kind = mem.alloc<std::int32_t>(1);
    std::int32_t* d_plain = mem.alloc<std::int32_t>(1);
    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws = mem.alloc<unsigned char>(ws_bytes);

    // Greedy producer exports the point mass at the argmax (id 0 here).
    for (std::int32_t i = 0; i < k; ++i) {
        qwr::model::step_greedy_draft_advance(d_rows, vocab, nullptr, nullptr, nullptr, d_out,
                                              d_scratch, d_q_next + i, i, nullptr, d_cfg,
                                              d_pos + i);
    }
    QWR_HIP_CHECK(hipMemcpy(d_q_bridge, d_q_next, std::size_t(k) * sizeof(DraftDistribution),
                            hipMemcpyDeviceToDevice));
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
    StepOutDev out_host{};
    QWR_HIP_CHECK(hipMemcpy(&out_host, d_out, sizeof(out_host), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(d_drafts, out_host.mtp_drafts, k * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));
    DraftDistribution q_host{};
    QWR_HIP_CHECK(hipMemcpy(&q_host, d_q_bridge, sizeof(q_host), hipMemcpyDeviceToHost));
    CHECK(q_host.n == 1 && q_host.probs[0] == 1.0f);
    for (std::int32_t i = 0; i < k; ++i) CHECK(out_host.mtp_drafts[i] == 0);

    auto run = [&](const DraftDistribution* q_dev, std::int32_t kind, bool sampled_opts) {
        const std::int32_t length0 = L;
        QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
        QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));
        SpeculativeSamplingOptions o;
        o.sampled        = sampled_opts ? 1 : 0;
        o.target_support = kSpecTargetSupport;
        qwr::kernels::speculative_accept(d_targets, d_rows, d_drafts, d_extent, k, vocab, d_cfg,
                                         d_length, d_anchor, d_licensed, d_count, d_accepted, ws,
                                         ws_bytes, nullptr, q_dev, d_kind, &o);
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        RefRound got;
        QWR_HIP_CHECK(hipMemcpy(&got.accepted, d_accepted, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.count, d_count, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&got.length, d_length, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(got.licensed.data(), d_licensed, std::size_t(cols) * sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        return got;
    };

    const RefRound legacy   = run(nullptr, 0, false);
    const RefRound exact    = run(d_q_bridge, 1, true);
    const RefRound kind0    = run(d_q_bridge, 0, true);
    const RefRound no_q     = run(nullptr, 1, true);
    check_round_equal("temp=0 legacy vs exact", 0, legacy, exact);
    check_round_equal("temp=0 q ignored (kind=0)", 0, legacy, kind0);
    check_round_equal("temp=0 missing q", 0, legacy, no_q);
    for (std::int32_t i = 0; i <= k; ++i) CHECK(legacy.licensed[std::size_t(i)] == 0);
    CHECK(legacy.accepted == k && legacy.count == cols && legacy.length == L + cols);

    qwr::model::step_sample(d_rows + std::size_t(k) * vocab, vocab, d_cfg, d_bonus_pos,
                            kSamplePurposeDecode, d_plain, nullptr);
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
    std::int32_t plain = -1;
    QWR_HIP_CHECK(hipMemcpy(&plain, d_plain, sizeof(plain), hipMemcpyDeviceToHost));
    CHECK(plain == 0);
    CHECK(legacy.licensed[std::size_t(k)] == plain);
    std::printf("[7] temp=0 passthrough: q/draft_kind inert, greedy token preserved\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool host_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--host-only") == 0) host_only = true;
    }

    test_bridge_snapshot_and_kind_guard();
    test_host_point_mass_and_sampled_q();
    test_host_temp_zero_passthrough();

    if (host_only) {
        std::printf("[5-7] --host-only: device sections skipped\n");
    } else if (!have_device()) {
        std::printf("[5-7] no HIP device: device sections skipped\n");
    } else {
        EnvValueGuard sampled_env("QWR_SPEC_SAMPLED", "1");
        test_device_producer_verifier_contract(kTestVocab);
        test_device_bonus_matches_plain(kTestVocab);
        test_device_temp_zero_passthrough(kTestVocab);
    }

    // The StepRunner MTP producer (StepRunner(rt, ..., mtp=true) / enqueue_mtp at step_graph.cpp)
    // is not merged at this base: its constructor still throws. The kernel-level sequence exercised
    // by [5] is the documented interface that path must call; enable this section when T1/T3 land.
    std::printf("[8] StepRunner MTP producer API not merged (T1/T3); end-to-end section skipped\n");

    if (g_failures == 0) {
        std::printf("test_mtp_verifier: PASS\n");
        return 0;
    }
    std::printf("test_mtp_verifier: %d FAILURE(S)\n", g_failures);
    return 1;
}
