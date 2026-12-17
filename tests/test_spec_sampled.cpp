// Exact stochastic speculative verification: CPU proof + device distribution test.
//
// The verifier must emit the *target* marginal at temperature > 0:
//   accept d ~ q with probability min(1, p(d)/q(d));
//   on rejection emit x ~ max(0, p(x) - q(x)) / Z over the retained target support.
// P(X = x) = min(p,q) + (1 - sum min(p,q)) * r(x) = p(x).
//
// Sections:
//   [1] host: the exact verifier RNG is byte-identical to the plain T=1 sampler's uniform01()
//   [2] host: exhaustive enumeration for tiny supports
//   [3] host: chi-square over the reference algorithm (point mass, q=p, q sharper, 32-wide q)
//   [4] device: chi-square over the real kernels (512-token vocab, matched top-20 support)
//   [5] device: greedy path parity between QWR_SPEC_SAMPLED=0/1 and the explicit option
//   [6] device: QWR_SPEC_SAMPLED env gate selects the same path as the explicit option
//   [7] device: fully accepted bonus == plain T=1 sampler at the same seed/position
//   [8] device: deterministic options-seed path (replay, override, separation)
//   [9] device: proposal contract; 32-wide q accepted, wider-than-cap/malformed q rejected
//
// The device sections skip cleanly when no HIP device is present; the CPU sections always run.
#include "core/device.h"
#include "kernels/head/head.h"
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using qwr::kernels::DraftDistribution;
using qwr::kernels::kDraftSupport;
using qwr::kernels::kSamplePurposeDecode;
using qwr::kernels::kSamplePurposeSpeculativeAccept;
using qwr::kernels::kSamplePurposeSpeculativeCorrection;
using qwr::kernels::kSpecTargetSupport;
using qwr::kernels::SamplingConfig;
using qwr::kernels::SpeculativeSamplingOptions;
using qwr::kernels::spec_stream_key;
using qwr::kernels::spec_uniform;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

#define CHECK_MSG(cond, ...)                                                         \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                         \
            std::printf(__VA_ARGS__);                                                \
            std::printf("\n");                                                       \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

// ---------------------------------------------------------------------------------------------
// chi-square survival function (regularized upper incomplete gamma, Numerical Recipes style)

double gamma_ln(double x) {
    static const double c[6] = {76.18009172947146,     -86.50532032941677,
                                24.01409824083091,      -1.231739572450155,
                                0.1208650973866179e-2, -0.5395239384953e-5};
    double y = x;
    double t = x + 5.5;
    t -= (x + 0.5) * std::log(t);
    double ser = 1.000000000190015;
    for (double v : c) { ser += v / ++y; }
    return -t + std::log(2.5066282746310005 * ser / x);
}

double gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 300; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
        }
        return 1.0 - sum * std::exp(-x + a * std::log(x) - gamma_ln(a));
    }
    const double tiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 300; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-15) break;
    }
    return std::exp(-x + a * std::log(x) - gamma_ln(a)) * h;
}

double chi2_sf(double chi2, int dof) { return gamma_q(0.5 * dof, 0.5 * chi2); }

// ---------------------------------------------------------------------------------------------
// distributions

struct Dist {
    std::vector<std::int32_t> ids;
    std::vector<double> probs;  // normalized over ids, descending
};

double dist_prob(const Dist& d, std::int32_t id) {
    for (std::size_t j = 0; j < d.ids.size(); ++j) {
        if (d.ids[j] == id) return d.probs[j];
    }
    return 0.0;
}

bool dist_has(const Dist& d, std::int32_t id) { return dist_prob(d, id) > 0.0; }

double alpha_math(const Dist& p, const Dist* q, std::int32_t point_mass_id) {
    double a = 0.0;
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        const double qp = q != nullptr ? dist_prob(*q, p.ids[j])
                                       : (p.ids[j] == point_mass_id ? 1.0 : 0.0);
        a += std::min(p.probs[j], qp);
    }
    return a;
}

Dist build_target(const std::vector<float>& logits, int vocab, float temperature, float min_p,
                  float top_p, int support = 20) {
    std::vector<std::int32_t> order(static_cast<std::size_t>(vocab));
    for (int v = 0; v < vocab; ++v) order[static_cast<std::size_t>(v)] = v;
    std::partial_sort(order.begin(), order.begin() + support, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          const float va = logits[static_cast<std::size_t>(a)];
                          const float vb = logits[static_cast<std::size_t>(b)];
                          if (va != vb) return va > vb;
                          return a < b;
                      });
    order.resize(static_cast<std::size_t>(support));
    Dist d;
    d.ids = order;
    d.probs.resize(order.size());
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double mx    = logits[static_cast<std::size_t>(order[0])];
    double z           = 0.0;
    for (std::size_t j = 0; j < order.size(); ++j) {
        d.probs[j] = std::exp((static_cast<double>(logits[static_cast<std::size_t>(order[j])]) - mx) *
                              inv_t);
        z += d.probs[j];
    }
    for (double& v : d.probs) v /= z;
    int n = static_cast<int>(d.probs.size());
    if (min_p > 0.0f) {
        const double thr = static_cast<double>(min_p) * d.probs[0];
        while (n > 1 && d.probs[static_cast<std::size_t>(n - 1)] < thr) --n;
    }
    if (top_p < 1.0f) {
        double cum = 0.0;
        int keep   = 1;
        for (int j = 0; j < n; ++j) {
            cum += d.probs[static_cast<std::size_t>(j)];
            keep = j + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        n = keep;
    }
    double s = 0.0;
    for (int j = 0; j < n; ++j) s += d.probs[static_cast<std::size_t>(j)];
    d.ids.resize(static_cast<std::size_t>(n));
    d.probs.resize(static_cast<std::size_t>(n));
    for (double& v : d.probs) v /= s;
    return d;
}

std::int32_t draw_dist(const Dist& d, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double x = u(rng);
    double acc     = 0.0;
    for (std::size_t j = 0; j < d.ids.size(); ++j) {
        acc += d.probs[j];
        if (x < acc) return d.ids[j];
    }
    return d.ids.back();
}

// Reference exact-verifier step. `q == nullptr` is the fixed point mass at `point_mass_id`.
std::int32_t ref_emit(const Dist& p, const Dist* q, std::int32_t draft_token,
                      std::int32_t point_mass_id, float u_accept, float u_correction) {
    const double pd = dist_prob(p, draft_token);
    const double qd = q != nullptr ? dist_prob(*q, draft_token)
                                   : (draft_token == point_mass_id ? 1.0 : 0.0);
    if (static_cast<double>(u_accept) * qd < pd) return draft_token;

    std::vector<double> residual(p.ids.size(), 0.0);
    double mass = 0.0;
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        const double qp = q != nullptr ? dist_prob(*q, p.ids[j])
                                       : (p.ids[j] == point_mass_id ? 1.0 : 0.0);
        const double r  = std::max(0.0, p.probs[j] - qp);
        residual[j]     = r;
        mass += r;
    }
    if (mass <= 0.0) return p.ids.back();
    const double goal = static_cast<double>(u_correction) * mass;
    double acc        = 0.0;
    std::int32_t pick = p.ids.back();
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        if (!(residual[j] > 0.0)) continue;
        acc += residual[j];
        pick = p.ids[j];
        if (goal < acc) return pick;
    }
    return pick;
}

// ---------------------------------------------------------------------------------------------
// [1] host RNG identity

// Independent reimplementation of step_kernels.cu's uniform01(), constant by constant.
float plain_sampler_uniform_ref(std::uint64_t seed, std::int32_t pos, std::int32_t purpose) {
    std::uint64_t s = seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(pos)) << 32) ^
                      static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose));
    s += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<float>((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

void test_rng_matches_plain_sampler() {
    const std::int32_t purposes[3] = {kSamplePurposeDecode,
                                      kSamplePurposeSpeculativeCorrection,
                                      kSamplePurposeSpeculativeAccept};
    for (std::uint64_t seed : {0ull, 1ull, 0x9E3779B97F4A7C15ull, 0xDEADBEEFCAFEF00Dull}) {
        for (std::int32_t pos = 0; pos < 2048; pos += 37) {
            for (std::int32_t purpose : purposes) {
                const float got = spec_uniform(seed, pos, purpose);
                const float ref = plain_sampler_uniform_ref(seed, pos, purpose);
                std::uint32_t gb = 0, rb = 0;
                std::memcpy(&gb, &got, sizeof(gb));
                std::memcpy(&rb, &ref, sizeof(rb));
                CHECK_MSG(gb == rb, "rng seed=%llu pos=%d purpose=%d got=%.9g ref=%.9g",
                          static_cast<unsigned long long>(seed), pos, purpose,
                          static_cast<double>(got), static_cast<double>(ref));
            }
        }
    }
    // Counter keys are unique for the whole legal position range and every purpose: the low 32 bits
    // are the purpose and the high 32 bits are the position.
    for (std::int32_t pos = 0; pos < 4096; ++pos) {
        CHECK(spec_stream_key(7, pos, kSamplePurposeDecode) !=
              spec_stream_key(7, pos, kSamplePurposeSpeculativeCorrection));
        if (pos > 0) {
            CHECK(spec_stream_key(7, pos, kSamplePurposeDecode) !=
                  spec_stream_key(7, pos - 1, kSamplePurposeDecode));
        }
    }
    // The exact verifier keys the token at position P with purpose Decode, i.e. exactly the plain
    // sampler's draw for that token. Distinguish it from the accept/correct keys at the same spot.
    CHECK(spec_uniform(11, 1234, kSamplePurposeDecode) !=
          spec_uniform(11, 1234, kSamplePurposeSpeculativeCorrection));
    std::printf("[1] RNG matches plain sampler: OK\n");
}

// ---------------------------------------------------------------------------------------------
// [2] exhaustive enumeration on a tiny support

void test_exhaustive_enumeration() {
    Dist p;
    p.ids   = {0, 1, 2, 3};
    p.probs = {0.4, 0.3, 0.2, 0.1};
    Dist q;
    q.ids   = {0, 1};
    q.probs = {0.6, 0.4};

    double out[4] = {0.0, 0.0, 0.0, 0.0};
    double mass   = 0.0;
    double res[4];
    for (int j = 0; j < 4; ++j) {
        const double qp = dist_prob(q, j);
        res[j]          = std::max(0.0, p.probs[static_cast<std::size_t>(j)] - qp);
        mass += res[j];
    }
    for (std::size_t d = 0; d < q.ids.size(); ++d) {
        const double pd    = dist_prob(p, q.ids[d]);
        const double qd    = q.probs[d];
        const double alpha = std::min(1.0, pd / qd);
        out[q.ids[d]] += qd * alpha;
        const double rejected = qd * (1.0 - alpha);
        for (int j = 0; j < 4; ++j) {
            out[j] += rejected * (mass > 0.0 ? res[j] / mass : 0.0);
        }
    }
    for (int j = 0; j < 4; ++j) {
        CHECK_MSG(std::fabs(out[j] - p.probs[static_cast<std::size_t>(j)]) < 1e-12,
                  "enumeration p[%d] %.15g vs %.15g", j, out[j],
                  p.probs[static_cast<std::size_t>(j)]);
    }
    std::printf("[2] exhaustive enumeration: OK\n");
}

// ---------------------------------------------------------------------------------------------
// [3] CPU chi-square over the reference algorithm

Dist make_q_wide(const Dist& p, int extra_count, std::mt19937_64& rng) {
    Dist q;
    q.ids = p.ids;
    q.probs.resize(p.probs.size());
    double mass = 0.0;
    for (std::size_t j = 0; j < p.probs.size(); ++j) {
        q.probs[j] = 0.5 * p.probs[j] + 0.5 / static_cast<double>(p.probs.size() + extra_count);
        mass += q.probs[j];
    }
    // Extra ids outside p's support, all with the same small mass.
    std::uint64_t state = rng();
    int added           = 0;
    while (added < extra_count) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const std::int32_t id = static_cast<std::int32_t>((state >> 33) % 248320u);
        if (id < 256 || dist_has(p, id) || dist_has(q, id)) continue;
        q.ids.push_back(id);
        q.probs.push_back(0.5 / static_cast<double>(p.probs.size() + extra_count));
        mass += q.probs.back();
        ++added;
    }
    for (double& v : q.probs) v /= mass;
    return q;
}

void cpu_case(const char* name, const Dist& p, const Dist* q, std::int32_t point_mass_id,
              std::uint64_t seed_base, int samples) {
    std::mt19937_64 rng(0x5EED1234ull + static_cast<std::uint64_t>(samples));
    std::vector<int> hist(p.ids.size(), 0);
    int accepted = 0;
    const std::int32_t L = 1000;
    for (int i = 0; i < samples; ++i) {
        const std::int32_t d =
            q != nullptr ? draw_dist(*q, rng) : point_mass_id;
        const float u  = spec_uniform(seed_base + static_cast<std::uint64_t>(i), L,
                                      kSamplePurposeDecode);
        const float ur = spec_uniform(seed_base + static_cast<std::uint64_t>(i), L,
                                      kSamplePurposeSpeculativeCorrection);
        const std::int32_t x = ref_emit(p, q, d, point_mass_id, u, ur);
        if (x == d) ++accepted;
        const auto it = std::find(p.ids.begin(), p.ids.end(), x);
        CHECK_MSG(it != p.ids.end(), "%s emitted token %d outside the retained target support", name,
                  x);
        if (it != p.ids.end()) {
            ++hist[static_cast<std::size_t>(std::distance(p.ids.begin(), it))];
        }
    }
    double chi2 = 0.0;
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        const double expect = static_cast<double>(samples) * p.probs[j];
        const double diff   = static_cast<double>(hist[j]) - expect;
        chi2 += diff * diff / expect;
    }
    const int dof   = static_cast<int>(p.ids.size()) - 1;
    const double sf = chi2_sf(chi2, dof);
    CHECK_MSG(sf > 1e-3, "%s chi2=%.2f dof=%d p=%.4g (distribution mismatch)", name, chi2, dof,
              sf);
    const double alpha = q != nullptr ? alpha_math(p, q, point_mass_id)
                                      : dist_prob(p, point_mass_id);
    const double sigma = std::max(std::sqrt(std::max(1e-12, alpha * (1.0 - alpha) /
                                                               static_cast<double>(samples))),
                                  1.0 / static_cast<double>(samples));
    const double z     = (static_cast<double>(accepted) / samples - alpha) / sigma;
    CHECK_MSG(std::fabs(z) < 5.0, "%s acceptance %.4f vs math %.4f (z=%.2f)", name,
              static_cast<double>(accepted) / samples, alpha, z);
    std::printf("[3] %-22s chi2=%6.2f/%2d p=%.3f alpha=%.3f (z=%+.2f)\n", name, chi2, dof, sf,
                static_cast<double>(accepted) / samples, z);
}

void test_cpu_chi_square() {
    constexpr int kVocab = 512;
    std::mt19937_64 rng(0xC0FFEEull);
    // Geometric weights with p_max ~ 0.15 over the top-20; every other id is far below.
    std::vector<float> logits(static_cast<std::size_t>(kVocab), -30.0f);
    std::vector<std::int32_t> ids;
    for (int j = 0; j < 20; ++j) {
        const std::int32_t id = (j * 23 + 7) % kVocab;
        ids.push_back(id);
        logits[static_cast<std::size_t>(id)] = -0.15f * static_cast<float>(j);
    }
    const Dist p = build_target(logits, kVocab, 1.0f, 0.0f, 1.0f);

    Dist q_p = p;
    Dist q_wide = make_q_wide(p, 12, rng);
    Dist q_sharp;
    q_sharp.ids = p.ids;
    q_sharp.probs.resize(p.probs.size());
    double z = 0.0;
    for (std::size_t j = 0; j < p.probs.size(); ++j) {
        q_sharp.probs[j] = p.probs[j] * p.probs[j];
        z += q_sharp.probs[j];
    }
    for (double& v : q_sharp.probs) v /= z;

    const int samples = 120000;
    cpu_case("point-mass q", p, nullptr, p.ids[0], 0x1111ull, samples);
    cpu_case("q = p", p, &q_p, p.ids[0], 0x2222ull, samples);
    cpu_case("q = p^2", p, &q_sharp, p.ids[0], 0x3333ull, samples);
    cpu_case("q 32-wide", p, &q_wide, p.ids[0], 0x4444ull, samples);
    CHECK(q_wide.ids.size() == 32);
    CHECK(q_wide.probs.size() == 32);
    std::printf("[3] CPU chi-square: done\n");
}

// ---------------------------------------------------------------------------------------------
// device helpers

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

bool device_available() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
    if (count <= 0) return false;
    if (hipSetDevice(0) != hipSuccess) return false;
    return true;
}

// One device scenario: `samples` independent verifier calls with a fresh seed each, sharing the
// read-only proposal q (or the fixed point mass when q == nullptr) and an identical logits row.
void device_case(const char* name, const std::vector<float>& logits, int vocab, const Dist& p,
                 const Dist* q, std::int32_t point_mass_id, std::uint64_t seed_base, int samples,
                 int k, int64_t length0) {
    DeviceBuffers mem;
    const int cols = k + 1;
    std::vector<float> rows(static_cast<std::size_t>(cols) * vocab);
    for (int c = 0; c < cols; ++c) {
        std::copy(logits.begin(), logits.end(), rows.begin() + static_cast<std::size_t>(c) * vocab);
    }
    float* d_logits = mem.alloc<float>(rows.size());
    QWR_HIP_CHECK(hipMemcpy(d_logits, rows.data(), rows.size() * sizeof(float),
                            hipMemcpyHostToDevice));

    std::mt19937_64 rng(0xABCDEFull + static_cast<std::uint64_t>(samples));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(samples) * k);
    for (int i = 0; i < samples; ++i) {
        for (int j = 0; j < k; ++j) {
            drafts[static_cast<std::size_t>(i) * k + j] =
                q != nullptr ? draw_dist(*q, rng) : point_mass_id;
        }
    }
    std::int32_t* d_drafts = mem.alloc<std::int32_t>(drafts.size());
    QWR_HIP_CHECK(hipMemcpy(d_drafts, drafts.data(), drafts.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));

    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = k;  // verify k drafts at columns 0..k-1
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));

    std::int32_t* d_targets = mem.alloc<std::int32_t>(static_cast<std::size_t>(cols));
    std::vector<std::int32_t> targets(static_cast<std::size_t>(cols), 0);
    QWR_HIP_CHECK(hipMemcpy(d_targets, targets.data(), targets.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));

    std::vector<std::int32_t> lengths(static_cast<std::size_t>(samples),
                                      static_cast<std::int32_t>(length0));
    std::int32_t* d_lengths = mem.alloc<std::int32_t>(lengths.size());
    QWR_HIP_CHECK(hipMemcpy(d_lengths, lengths.data(), lengths.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));

    std::int32_t* d_licensed = mem.alloc<std::int32_t>(static_cast<std::size_t>(samples) * cols);
    std::int32_t* d_counts = mem.alloc<std::int32_t>(static_cast<std::size_t>(samples));
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(static_cast<std::size_t>(samples));
    std::int32_t* d_anchor = mem.alloc<std::int32_t>(static_cast<std::size_t>(samples));

    std::vector<SamplingConfig> cfgs(static_cast<std::size_t>(samples));
    for (int i = 0; i < samples; ++i) {
        cfgs[static_cast<std::size_t>(i)].temperature = 1.0f;
        cfgs[static_cast<std::size_t>(i)].top_k       = 20;
        cfgs[static_cast<std::size_t>(i)].top_p       = 1.0f;
        cfgs[static_cast<std::size_t>(i)].min_p       = 0.0f;
        cfgs[static_cast<std::size_t>(i)].seed        = seed_base + static_cast<std::uint64_t>(i);
        cfgs[static_cast<std::size_t>(i)].token_counts = nullptr;
    }
    SamplingConfig* d_cfgs = mem.alloc<SamplingConfig>(cfgs.size());
    QWR_HIP_CHECK(hipMemcpy(d_cfgs, cfgs.data(), cfgs.size() * sizeof(SamplingConfig),
                            hipMemcpyHostToDevice));

    DraftDistribution q_dev{};
    DraftDistribution* d_q = nullptr;
    std::int32_t* d_kind   = nullptr;
    if (q != nullptr) {
        q_dev.n = static_cast<std::int32_t>(q->ids.size());
        CHECK(q_dev.n <= kDraftSupport);
        const std::size_t n_copy = std::min(q->ids.size(), static_cast<std::size_t>(kDraftSupport));
        for (std::size_t j = 0; j < n_copy; ++j) {
            q_dev.ids[j]   = q->ids[j];
            q_dev.probs[j] = static_cast<float>(q->probs[j]);
        }
        // The verifier indexes draft_dist[i] per draft slot; every slot sees the same q here.
        std::vector<DraftDistribution> q_all(static_cast<std::size_t>(k), q_dev);
        d_q = mem.alloc<DraftDistribution>(q_all.size());
        QWR_HIP_CHECK(hipMemcpy(d_q, q_all.data(), q_all.size() * sizeof(DraftDistribution),
                                hipMemcpyHostToDevice));
        d_kind = mem.alloc<std::int32_t>(1);
        const std::int32_t kind = 1;
        QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));
    }

    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws                   = mem.alloc<unsigned char>(ws_bytes);

    SpeculativeSamplingOptions opts;
    opts.sampled        = 1;
    opts.target_support = kSpecTargetSupport;
    for (int i = 0; i < samples; ++i) {
        qwr::kernels::speculative_accept(
            d_targets, d_logits, d_drafts + static_cast<std::size_t>(i) * k, d_extent, k, vocab,
            d_cfgs + i, d_lengths + i, d_anchor + i,
            d_licensed + static_cast<std::size_t>(i) * cols, d_counts + i, d_accepted + i, ws,
            ws_bytes, nullptr, d_q, d_kind, &opts);
    }
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));

    std::vector<std::int32_t> counts(static_cast<std::size_t>(samples));
    std::vector<std::int32_t> accepted(static_cast<std::size_t>(samples));
    std::vector<std::int32_t> licensed(static_cast<std::size_t>(samples) * cols);
    QWR_HIP_CHECK(hipMemcpy(counts.data(), d_counts, counts.size() * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(accepted.data(), d_accepted, accepted.size() * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(licensed.data(), d_licensed, licensed.size() * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost));

    std::vector<int> hist(p.ids.size(), 0);
    int first_accepted = 0;
    for (int i = 0; i < samples; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * cols;
        CHECK_MSG(counts[static_cast<std::size_t>(i)] >= 1 && counts[static_cast<std::size_t>(i)] <= cols,
                  "%s bad licensed_count at %d", name, i);
        const std::int32_t token = licensed[base];
        const auto it            = std::find(p.ids.begin(), p.ids.end(), token);
        CHECK_MSG(it != p.ids.end(), "%s device emitted %d outside matched support", name, token);
        if (it != p.ids.end()) ++hist[static_cast<std::size_t>(std::distance(p.ids.begin(), it))];
        // Column 0 accepted iff its emitted token is the draft (a rejected draft is excluded from
        // the residual), which is the per-slot acceptance probability the math predicts.
        if (token == drafts[static_cast<std::size_t>(i) * k]) ++first_accepted;
    }
    double chi2 = 0.0;
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        const double expect = static_cast<double>(samples) * p.probs[j];
        const double diff   = static_cast<double>(hist[j]) - expect;
        chi2 += diff * diff / expect;
    }
    const int dof   = static_cast<int>(p.ids.size()) - 1;
    const double sf = chi2_sf(chi2, dof);
    CHECK_MSG(sf > 1e-3, "%s device chi2=%.2f dof=%d p=%.4g", name, chi2, dof, sf);
    const double alpha = q != nullptr ? alpha_math(p, q, point_mass_id)
                                      : dist_prob(p, point_mass_id);
    const double sigma = std::max(std::sqrt(std::max(1e-12, alpha * (1.0 - alpha) /
                                                               static_cast<double>(samples))),
                                  1.0 / static_cast<double>(samples));
    const double z = (static_cast<double>(first_accepted) / samples - alpha) / sigma;
    CHECK_MSG(std::fabs(z) < 5.0, "%s device acceptance %.4f vs math %.4f (z=%.2f)", name,
              static_cast<double>(first_accepted) / samples, alpha, z);
    std::printf("[4] %-22s chi2=%6.2f/%2d p=%.3f alpha=%.3f (z=%+.2f)\n", name, chi2, dof, sf,
                static_cast<double>(first_accepted) / samples, z);
}

void test_device_chi_square(int vocab) {
    std::vector<float> logits(static_cast<std::size_t>(vocab), -30.0f);
    for (int j = 0; j < 20; ++j) {
        const std::int32_t id = (j * 23 + 7) % vocab;
        logits[static_cast<std::size_t>(id)] = -0.15f * static_cast<float>(j);
    }
    const Dist p = build_target(logits, vocab, 1.0f, 0.0f, 1.0f);

    std::mt19937_64 rng(0x1234ABCDull);
    Dist q_p = p;
    Dist q_wide = make_q_wide(p, 12, rng);
    Dist q_sharp;
    q_sharp.ids = p.ids;
    q_sharp.probs.resize(p.probs.size());
    double z = 0.0;
    for (std::size_t j = 0; j < p.probs.size(); ++j) {
        q_sharp.probs[j] = p.probs[j] * p.probs[j];
        z += q_sharp.probs[j];
    }
    for (double& v : q_sharp.probs) v /= z;

    const int samples = 3072;
    device_case("point-mass q", logits, vocab, p, nullptr, p.ids[0], 0x1000ull, samples, 1, 1000);
    device_case("q = p", logits, vocab, p, &q_p, p.ids[0], 0x2000ull, samples, 1, 1000);
    device_case("q = p^2", logits, vocab, p, &q_sharp, p.ids[0], 0x3000ull, samples, 1, 1000);
    device_case("q 32-wide", logits, vocab, p, &q_wide, p.ids[0], 0x4000ull, samples, 1, 1000);
    // k = 2 exercises the multi-column accept/reject chain and the bonus column.
    device_case("q 32-wide k=2", logits, vocab, p, &q_wide, p.ids[0], 0x5000ull, samples, 2, 1000);
    std::printf("[4] device chi-square: done\n");
}

// ---------------------------------------------------------------------------------------------
// [7] fully-accepted round: the bonus token is bit-identical to the plain T=1 sampler

void test_bonus_matches_plain_sampler(int vocab) {
    // Columns 0 and 1 (the bonus) are separate logits rows; both hold the same distribution so a
    // fully accepted round's bonus must be the plain draw at that row's position. The verifier
    // strides rows by token_domain, so this is a compact [2][vocab] matrix.
    std::vector<float> logits(static_cast<std::size_t>(2) * vocab, -30.0f);
    for (int row = 0; row < 2; ++row) {
        for (int j = 0; j < 20; ++j) {
            const std::int32_t id = (j * 23 + 7) % vocab;
            logits[static_cast<std::size_t>(row) * vocab + static_cast<std::size_t>(id)] =
                -0.15f * static_cast<float>(j);
        }
    }
    const Dist p = build_target(logits, vocab, 1.0f, 0.0f, 1.0f);

    // q slightly flatter than p on the argmax only: q(argmax) < p(argmax), so column 0 accepts with
    // probability 1 and the round reaches the bonus draw.
    Dist q;
    q.ids = p.ids;
    q.probs.resize(p.probs.size());
    double s = 0.0;
    for (std::size_t j = 0; j < p.probs.size(); ++j) {
        q.probs[j] = 0.999 * p.probs[j] + 0.001 / static_cast<double>(p.probs.size());
        s += q.probs[j];
    }
    for (double& v : q.probs) v /= s;
    CHECK(q.probs[0] < p.probs[0]);

    DeviceBuffers mem;
    float* d_logits = mem.alloc<float>(logits.size());
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    std::int32_t* d_position = mem.alloc<std::int32_t>(1);
    std::int32_t* d_plain    = mem.alloc<std::int32_t>(1);

    std::int32_t* d_drafts = mem.alloc<std::int32_t>(1);
    const std::int32_t draft = p.ids[0];
    QWR_HIP_CHECK(hipMemcpy(d_drafts, &draft, sizeof(draft), hipMemcpyHostToDevice));
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = 1;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(2);
    const std::int32_t zero_targets[2] = {0, 0};
    QWR_HIP_CHECK(hipMemcpy(d_targets, zero_targets, sizeof(zero_targets),
                            hipMemcpyHostToDevice));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    const std::int32_t length0 = 1000;
    QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
    std::int32_t* d_anchor   = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(2);
    std::int32_t* d_count    = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);

    DraftDistribution q_dev{};
    q_dev.n = static_cast<std::int32_t>(q.ids.size());
    for (std::size_t j = 0; j < q.ids.size(); ++j) {
        q_dev.ids[j]   = q.ids[j];
        q_dev.probs[j] = static_cast<float>(q.probs[j]);
    }
    DraftDistribution* d_q = mem.alloc<DraftDistribution>(1);
    QWR_HIP_CHECK(hipMemcpy(d_q, &q_dev, sizeof(q_dev), hipMemcpyHostToDevice));
    std::int32_t* d_kind = mem.alloc<std::int32_t>(1);
    const std::int32_t kind = 1;
    QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));

    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, 1);
    void* ws                   = mem.alloc<unsigned char>(ws_bytes);

    SpeculativeSamplingOptions opts;
    opts.sampled        = 1;
    opts.target_support = kSpecTargetSupport;

    const std::int32_t bonus_position = 1001;
    QWR_HIP_CHECK(hipMemcpy(d_position, &bonus_position, sizeof(bonus_position),
                            hipMemcpyHostToDevice));
    int matches = 0;
    constexpr int kSeeds = 64;
    for (int iter = 0; iter < kSeeds; ++iter) {
        cfg.seed = 0xBEEF0000ull + static_cast<std::uint64_t>(iter);
        QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
        QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
        qwr::model::step_sample(d_logits, vocab, d_cfg, d_position, kSamplePurposeDecode, d_plain,
                                nullptr);
        qwr::kernels::speculative_accept(d_targets, d_logits, d_drafts, d_extent, 1, vocab, d_cfg,
                                         d_length, d_anchor, d_licensed, d_count, d_accepted, ws,
                                         ws_bytes, nullptr, d_q, d_kind, &opts);
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        std::int32_t plain = -1, first = -1, second = -1, count = 0, accepted = 0;
        QWR_HIP_CHECK(hipMemcpy(&plain, d_plain, sizeof(plain), hipMemcpyDeviceToHost));
        std::int32_t licensed[2] = {-1, -1};
        QWR_HIP_CHECK(hipMemcpy(licensed, d_licensed, sizeof(licensed), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&count, d_count, sizeof(count), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&accepted, d_accepted, sizeof(accepted), hipMemcpyDeviceToHost));
        first  = licensed[0];
        second = licensed[1];
        CHECK_MSG(accepted == 1 && count == 2 && first == draft,
                  "[7] iter %d: round not fully accepted (accepted=%d count=%d first=%d)", iter,
                  accepted, count, first);
        if (second == plain) ++matches;
        CHECK_MSG(second == plain,
                  "[7] iter %d: verifier bonus %d != plain T=1 token %d", iter, second, plain);
    }
    std::printf("[7] bonus == plain T=1 sampler: %d/%d bit-identical\n", matches, kSeeds);
}

// ---------------------------------------------------------------------------------------------
// [8] deterministic seed path and [9] proposal contract / 32-wide support
struct OneRound {
    std::int32_t accepted = -1;
    std::int32_t count    = -1;
    std::int32_t first    = -1;
    std::int32_t second   = -1;
};

void test_seed_and_proposal_contract(int vocab) {
    constexpr int k = 1;
    constexpr int cols = k + 1;
    std::vector<float> logits(static_cast<std::size_t>(cols) * vocab, -30.0f);
    for (int row = 0; row < cols; ++row) {
        for (int j = 0; j < 20; ++j) {
            const std::int32_t id = (j * 23 + 7) % vocab;
            logits[static_cast<std::size_t>(row) * vocab + static_cast<std::size_t>(id)] =
                -0.15f * static_cast<float>(j);
        }
    }
    const Dist p = build_target(logits, vocab, 1.0f, 0.0f, 1.0f);
    // q differs from p only by moving 1e-3 of mass off the argmax, so q(argmax) < p(argmax) and the
    // first draft accepts with probability 1 (the round always reaches the bonus draw).
    Dist q = p;
    {
        const double moved = 1.0e-3;
        q.probs[0] -= moved;
        double rest = 0.0;
        for (std::size_t j = 1; j < q.probs.size(); ++j) rest += q.probs[j];
        for (std::size_t j = 1; j < q.probs.size(); ++j) q.probs[j] += moved * q.probs[j] / rest;
    }
    CHECK(q.probs[0] < p.probs[0]);
    std::mt19937_64 rng(0x0BADF00Dull);
    Dist q_wide = make_q_wide(p, 12, rng);
    CHECK(q_wide.ids.size() == 32);

    DeviceBuffers mem;
    float* d_logits = mem.alloc<float>(logits.size());
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    std::int32_t* d_drafts = mem.alloc<std::int32_t>(1);
    const std::int32_t draft = p.ids[0];
    QWR_HIP_CHECK(hipMemcpy(d_drafts, &draft, sizeof(draft), hipMemcpyHostToDevice));
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = 1;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(2);
    const std::int32_t zero_targets[2] = {0, 0};
    QWR_HIP_CHECK(hipMemcpy(d_targets, zero_targets, sizeof(zero_targets),
                            hipMemcpyHostToDevice));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    std::int32_t* d_anchor = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(2);
    std::int32_t* d_count = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);
    std::int32_t* d_kind = mem.alloc<std::int32_t>(1);
    const std::int32_t kind = 1;
    QWR_HIP_CHECK(hipMemcpy(d_kind, &kind, sizeof(kind), hipMemcpyHostToDevice));

    auto to_device_dist = [](const Dist& src) {
        DraftDistribution d{};
        d.n = static_cast<std::int32_t>(src.ids.size());
        for (int j = 0; j < d.n; ++j) {
            d.ids[j]   = src.ids[static_cast<std::size_t>(j)];
            d.probs[j] = static_cast<float>(src.probs[static_cast<std::size_t>(j)]);
        }
        return d;
    };
    const DraftDistribution q_host      = to_device_dist(q);
    const DraftDistribution q_wide_host = to_device_dist(q_wide);
    DraftDistribution* d_q       = mem.alloc<DraftDistribution>(1);
    DraftDistribution* d_q_wide  = mem.alloc<DraftDistribution>(1);
    QWR_HIP_CHECK(hipMemcpy(d_q, &q_host, sizeof(q_host), hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_q_wide, &q_wide_host, sizeof(q_wide_host),
                            hipMemcpyHostToDevice));
    DraftDistribution q_bad = q_host;
    q_bad.probs[1] = q_bad.probs[0] + 0.01f;  // not descending: contract violation
    DraftDistribution* d_q_bad = mem.alloc<DraftDistribution>(1);
    QWR_HIP_CHECK(hipMemcpy(d_q_bad, &q_bad, sizeof(q_bad), hipMemcpyHostToDevice));

    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws                   = mem.alloc<unsigned char>(ws_bytes);

    auto run = [&](const DraftDistribution* q_dev, SamplingConfig cfg,
                   SpeculativeSamplingOptions opts) {
        const std::int32_t length0 = 1000;
        QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
        QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));
        qwr::kernels::speculative_accept(d_targets, d_logits, d_drafts, d_extent, k, vocab, d_cfg,
                                         d_length, d_anchor, d_licensed, d_count, d_accepted, ws,
                                         ws_bytes, nullptr, q_dev, d_kind, &opts);
        QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
        OneRound out;
        std::int32_t licensed[2] = {-1, -1};
        QWR_HIP_CHECK(hipMemcpy(&out.accepted, d_accepted, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(&out.count, d_count, sizeof(std::int32_t),
                                hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(licensed, d_licensed, sizeof(licensed), hipMemcpyDeviceToHost));
        out.first  = licensed[0];
        out.second = licensed[1];
        return out;
    };
    auto same_round = [](const OneRound& a, const OneRound& b) {
        return a.accepted == b.accepted && a.count == b.count && a.first == b.first &&
               a.second == b.second;
    };

    SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 20;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = 0x1234ABCDull;

    SpeculativeSamplingOptions seeded;
    seeded.sampled        = 1;
    seeded.target_support = kSpecTargetSupport;
    seeded.use_seed       = 1;
    seeded.seed           = 0x5EED0001ull;

    const OneRound a = run(d_q, cfg, seeded);
    const OneRound b = run(d_q, cfg, seeded);
    CHECK_MSG(same_round(a, b), "[8] identical options seed must reproduce the round bit-for-bit");
    CHECK_MSG(a.accepted == 1 && a.count == 2 && a.first == draft,
              "[8] q=p round must accept the draft");

    SpeculativeSamplingOptions cfg_seeded = seeded;
    cfg_seeded.use_seed                   = 0;
    cfg.seed                              = seeded.seed;
    const OneRound c = run(d_q, cfg, cfg_seeded);
    CHECK_MSG(same_round(a, c), "[8] options seed overrides config seed identically");

    int distinct = 0;
    for (std::uint64_t s = 0; s < 32; ++s) {
        SpeculativeSamplingOptions other = seeded;
        other.seed                       = seeded.seed + s + 1;
        const OneRound r                 = run(d_q, cfg, other);
        if (r.second != a.second) ++distinct;
    }
    CHECK_MSG(distinct > 0, "[8] different seeds must explore the target stream");

    // [9] 32-wide q is consumed when proposal_support = 32, rejected when capped at 20.
    SpeculativeSamplingOptions wide = seeded;
    wide.proposal_support           = 32;
    const OneRound w32              = run(d_q_wide, cfg, wide);
    CHECK_MSG(w32.accepted == 1 && w32.first == draft, "[9] 32-wide proposal accepted");
    wide.proposal_support = 20;
    const OneRound w20    = run(d_q_wide, cfg, wide);
    CHECK_MSG(w20.accepted == 0, "[9] q wider than proposal_support is a contract rejection");

    // [9] a malformed q is rejected, never silently renormalized or used with a wrong q.
    SpeculativeSamplingOptions strict = seeded;
    const OneRound bad                = run(d_q_bad, cfg, strict);
    CHECK_MSG(bad.accepted == 0, "[9] malformed proposal must not accept its draft");

    std::printf("[8] deterministic seed path + [9] 32-wide proposal contract: OK\n");
}

// ---------------------------------------------------------------------------------------------
// [5] greedy parity (legacy vs exact option) and [6] env gate
struct VerifierOutputs {
    std::int32_t accepted = -1;
    std::int32_t count    = -1;
    std::int32_t anchor   = -1;
    std::int32_t length   = 0;
    std::vector<std::int32_t> licensed;
};

VerifierOutputs run_once(const std::vector<float>& logits, int vocab, const std::vector<int>& drafts,
                         int k, const std::vector<std::int32_t>& targets, float temperature,
                         float presence, float frequency, std::uint64_t seed,
                         const SamplingConfig* cfg_override, bool use_options,
                         const SpeculativeSamplingOptions* opts) {
    const int cols = k + 1;
    DeviceBuffers mem;
    float* d_logits = mem.alloc<float>(logits.size());
    QWR_HIP_CHECK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                            hipMemcpyHostToDevice));
    std::int32_t* d_drafts = mem.alloc<std::int32_t>(drafts.size());
    QWR_HIP_CHECK(hipMemcpy(d_drafts, drafts.data(), drafts.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));
    std::int32_t* d_extent = mem.alloc<std::int32_t>(1);
    const std::int32_t extent = k;
    QWR_HIP_CHECK(hipMemcpy(d_extent, &extent, sizeof(extent), hipMemcpyHostToDevice));
    std::int32_t* d_targets = mem.alloc<std::int32_t>(targets.size());
    QWR_HIP_CHECK(hipMemcpy(d_targets, targets.data(), targets.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice));
    std::int32_t* d_length = mem.alloc<std::int32_t>(1);
    const std::int32_t length0 = 1000;
    QWR_HIP_CHECK(hipMemcpy(d_length, &length0, sizeof(length0), hipMemcpyHostToDevice));
    std::int32_t* d_anchor   = mem.alloc<std::int32_t>(1);
    std::int32_t* d_licensed = mem.alloc<std::int32_t>(static_cast<std::size_t>(cols));
    std::int32_t* d_count    = mem.alloc<std::int32_t>(1);
    std::int32_t* d_accepted = mem.alloc<std::int32_t>(1);

    SamplingConfig cfg;
    if (cfg_override != nullptr) cfg = *cfg_override;
    cfg.temperature   = temperature;
    cfg.presence_penalty = presence;
    cfg.frequency_penalty = frequency;
    cfg.seed          = seed;
    SamplingConfig* d_cfg = mem.alloc<SamplingConfig>(1);
    QWR_HIP_CHECK(hipMemcpy(d_cfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice));

    const std::size_t ws_bytes = qwr::kernels::speculative_accept_workspace_bytes(vocab, k);
    void* ws                   = mem.alloc<unsigned char>(ws_bytes);

    qwr::kernels::speculative_accept(d_targets, d_logits, d_drafts, d_extent, k, vocab, d_cfg,
                                     d_length, d_anchor, d_licensed, d_count, d_accepted, ws,
                                     ws_bytes, nullptr, nullptr, nullptr,
                                     use_options ? opts : nullptr);
    QWR_HIP_CHECK(hipStreamSynchronize(nullptr));
    VerifierOutputs out;
    QWR_HIP_CHECK(hipMemcpy(&out.accepted, d_accepted, sizeof(std::int32_t), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&out.count, d_count, sizeof(std::int32_t), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&out.anchor, d_anchor, sizeof(std::int32_t), hipMemcpyDeviceToHost));
    QWR_HIP_CHECK(hipMemcpy(&out.length, d_length, sizeof(std::int32_t), hipMemcpyDeviceToHost));
    out.licensed.resize(static_cast<std::size_t>(cols));
    QWR_HIP_CHECK(hipMemcpy(out.licensed.data(), d_licensed,
                            out.licensed.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost));
    return out;
}

void check_same(const VerifierOutputs& a, const VerifierOutputs& b, const char* what, int iter) {
    CHECK_MSG(a.accepted == b.accepted && a.count == b.count && a.anchor == b.anchor &&
                  a.length == b.length &&
                  std::memcmp(a.licensed.data(), b.licensed.data(),
                              a.licensed.size() * sizeof(std::int32_t)) == 0,
              "%s mismatch at iter %d (accepted %d/%d anchor %d/%d count %d/%d)", what, iter,
              a.accepted, b.accepted, a.anchor, b.anchor, a.count, b.count);
}

void set_env_sampled(const char* value) {
#if defined(_WIN32)
    _putenv_s("QWR_SPEC_SAMPLED", value);
#else
    if (value == nullptr || value[0] == '\0') {
        unsetenv("QWR_SPEC_SAMPLED");
    } else {
        setenv("QWR_SPEC_SAMPLED", value, 1);
    }
#endif
}

void test_greedy_parity_and_env_gate(int vocab) {
    constexpr int k = 2;
    const int cols = k + 1;
    std::mt19937_64 rng(0xFEEDFACEull);
    SpeculativeSamplingOptions legacy;
    legacy.sampled = 0;
    SpeculativeSamplingOptions exact;
    exact.sampled        = 1;
    exact.target_support = kSpecTargetSupport;

    for (int iter = 0; iter < 6; ++iter) {
        std::vector<float> logits(static_cast<std::size_t>(cols) * vocab, -6.0f);
        std::vector<std::int32_t> targets(static_cast<std::size_t>(cols));
        std::vector<int> drafts(static_cast<std::size_t>(k));
        for (int c = 0; c < cols; ++c) {
            const std::int32_t winner = static_cast<std::int32_t>((iter * 37 + c * 5) % vocab);
            targets[static_cast<std::size_t>(c)]   = winner;
            logits[static_cast<std::size_t>(c) * vocab + static_cast<std::size_t>(winner)] =
                (iter % 2 == 0) ? 9.0f : 9.0f + static_cast<float>(c);
        }
        for (int j = 0; j < k; ++j) {
            drafts[static_cast<std::size_t>(j)] =
                targets[static_cast<std::size_t>(j)] +
                ((iter + j) % 3 == 0 ? 1 : 0);  // mismatch on some iterations
        }
        const float presence  = (iter == 4) ? 0.5f : 0.0f;
        const float frequency = (iter == 5) ? 0.25f : 0.0f;
        const auto a = run_once(logits, vocab, drafts, k, targets, 0.0f, presence, frequency,
                                static_cast<std::uint64_t>(iter), nullptr, true, &legacy);
        const auto b = run_once(logits, vocab, drafts, k, targets, 0.0f, presence, frequency,
                                static_cast<std::uint64_t>(iter), nullptr, true, &exact);
        check_same(a, b, "greedy legacy-vs-exact", iter);

        set_env_sampled("");
        const auto c = run_once(logits, vocab, drafts, k, targets, 0.0f, presence, frequency,
                                static_cast<std::uint64_t>(iter), nullptr, false, nullptr);
        check_same(a, c, "greedy env-off-vs-legacy", iter);

        set_env_sampled("1");
        const auto d = run_once(logits, vocab, drafts, k, targets, 0.0f, presence, frequency,
                                static_cast<std::uint64_t>(iter), nullptr, false, nullptr);
        check_same(b, d, "greedy env-on-vs-exact", iter);
        set_env_sampled("");
    }
    std::printf("[5] greedy parity + [6] env gate: OK\n");
}

}  // namespace

int main() {
    test_rng_matches_plain_sampler();
    test_exhaustive_enumeration();
    test_cpu_chi_square();

    if (!device_available()) {
        std::printf("[4-7] no HIP device: device sections skipped\n");
    } else {
        test_device_chi_square(512);
        test_greedy_parity_and_env_gate(512);
        test_bonus_matches_plain_sampler(512);
        test_seed_and_proposal_contract(512);
    }

    if (g_failures == 0) {
        std::printf("test_spec_sampled: PASS\n");
        return 0;
    }
    std::printf("test_spec_sampled: %d FAILURE(S)\n", g_failures);
    return 1;
}
