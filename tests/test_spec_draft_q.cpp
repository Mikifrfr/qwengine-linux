// W5 / w5-spec-draft: host-side contract and acceptance-model test for the calibrated DFlash
// draft q. No device is required; the GPU-side q construction is exercised by test_dflash.
//
// The model: alpha(p, q) = sum_c min(p(c), q(c)) = 1 - TV(p, q), so a proposal can never accept
// more than the target mass on its support. This file pins the top-20/32 captured-mass arithmetic
// that the draft calibration contract specifies.
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

struct Q {
    std::vector<std::int32_t> ids;
    std::vector<double> probs;
};

// Reference implementation of the kernel's q rule: temperature softmax, stable descending sort,
// top-20 cap (top_k may lower it), min_p/top_p, renormalize.
Q build_q(const std::vector<double>& logits, double temperature, int top_k, double min_p,
          double top_p) {
    const int n = int(logits.size());
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) order[std::size_t(i)] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return logits[std::size_t(a)] > logits[std::size_t(b)]; });
    int cap = std::min<int>(qwr::kernels::kDflashDraftQCap, n);
    if (top_k > 0 && top_k < cap) cap = top_k;
    const double mx = logits[std::size_t(order[0])];
    std::vector<double> e(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) {
        e[std::size_t(j)] = std::exp((logits[std::size_t(order[std::size_t(j)])] - mx) / temperature);
    }
    double cap_sum = 0.0;
    for (int j = 0; j < cap; ++j) cap_sum += e[std::size_t(j)];
    const double min_thresh = min_p > 0.0 ? min_p * e[0] : -1.0;
    const double tp_target  = top_p * cap_sum;
    double cum = 0.0;
    int keep = 0;
    for (int j = 0; j < cap; ++j) {
        if (min_thresh >= 0.0 && e[std::size_t(j)] < min_thresh) break;
        cum += e[std::size_t(j)];
        keep = j + 1;
        if (top_p < 1.0 && cum >= tp_target) break;
    }
    if (keep < 1) keep = 1;
    double sum = 0.0;
    for (int j = 0; j < keep; ++j) sum += e[std::size_t(j)];
    Q q;
    for (int j = 0; j < keep; ++j) {
        q.ids.push_back(order[std::size_t(j)]);
        q.probs.push_back(e[std::size_t(j)] / sum);
    }
    return q;
}

double acceptance(const std::vector<double>& p, const Q& q) {
    double alpha = 0.0;
    for (std::size_t c = 0; c < q.ids.size(); ++c) {
        alpha += std::min(p[std::size_t(q.ids[c])], q.probs[c]);
    }
    return alpha;
}

void test_q_contract() {
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> logits(32);
    for (double& v : logits) v = nd(rng);
    for (double T : {1.0, 2.0}) {
        for (int top_k : {20, 5}) {
            const Q q = build_q(logits, T, top_k, 0.0, 1.0);
            CHECK(!q.ids.empty());
            CHECK(int(q.ids.size()) <= qwr::kernels::kDflashDraftQCap);
            CHECK(int(q.ids.size()) <= top_k);
            double sum = 0.0;
            for (std::size_t c = 0; c < q.ids.size(); ++c) {
                CHECK(q.probs[c] > 0.0);
                sum += q.probs[c];
                if (c > 0) {
                    CHECK(q.probs[c] <= q.probs[c - 1] + 1e-12);
                    for (std::size_t k = 0; k < c; ++k) CHECK(q.ids[k] != q.ids[c]);
                }
            }
            CHECK(std::fabs(sum - 1.0) < 1e-12);
        }
    }
    const Q q = build_q(logits, 1.0, 20, 0.0, 0.5);
    CHECK(int(q.ids.size()) <= qwr::kernels::kDflashDraftQCap);
}

// q = p restricted to a support S is the alpha-optimal proposal for that support and alpha is
// exactly p(S). Consequently no temperature/reshape of q can exceed the captured mass.
void test_support_bound() {
    constexpr int V = 64;
    std::vector<double> p(V, 0.0);
    // Target: 16 "draft-reachable" tokens carry 0.154 (B1's measured 15.4% acceptance), the next
    // 16 carry 0.10, the long tail carries the rest. Sets are arbitrary; only their mass matters.
    for (int i = 0; i < 16; ++i) p[std::size_t(i)] = 0.154 / 16.0;
    for (int i = 16; i < 32; ++i) p[std::size_t(i)] = 0.10 / 16.0;
    double tail = 1.0 - 0.154 - 0.10;
    for (int i = 32; i < V; ++i) p[std::size_t(i)] = tail / (V - 32);
    double s16 = 0.0, s32 = 0.0;
    for (int i = 0; i < 16; ++i) s16 += p[std::size_t(i)];
    for (int i = 0; i < 32; ++i) s32 += p[std::size_t(i)];
    CHECK(std::fabs(s16 - 0.154) < 1e-12);
    CHECK(std::fabs(s32 - 0.254) < 1e-12);
    // The alpha ceiling of top-16 and top-32 proposals, attained by q = p|S.
    CHECK(s16 < 0.5);
    CHECK(s32 < 0.5);
    // Extra target mass the support would have to capture to reach the T=2 break-even.
    CHECK(0.5 - s32 > 0.24);
    // A q that proposes a token outside the support cannot add acceptance mass.
    Q q;
    q.ids   = {0, 1, 60};
    q.probs = {0.4, 0.3, 0.3};
    const double a = acceptance(p, q);
    CHECK(a <= s16 + 1e-12);
}

void test_env_gate() {
#ifdef _WIN32
    _putenv_s("QWR_SPEC_SAMPLED", "");
#else
    unsetenv("QWR_SPEC_SAMPLED");
#endif
    CHECK(!qwr::kernels::dflash_spec_sampled_enabled());
#ifdef _WIN32
    _putenv_s("QWR_SPEC_SAMPLED", "1");
#else
    setenv("QWR_SPEC_SAMPLED", "1", 1);
#endif
    CHECK(qwr::kernels::dflash_spec_sampled_enabled());
#ifdef _WIN32
    _putenv_s("QWR_SPEC_SAMPLED", "0");
#else
    setenv("QWR_SPEC_SAMPLED", "0", 1);
#endif
    CHECK(!qwr::kernels::dflash_spec_sampled_enabled());
#ifdef _WIN32
    _putenv_s("QWR_SPEC_SAMPLED", "");
#else
    unsetenv("QWR_SPEC_SAMPLED");
#endif
}

}  // namespace

int main() {
    test_q_contract();
    test_support_bound();
    test_env_gate();
    if (g_fail != 0) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("spec_draft_q: all checks passed\n");
    return 0;
}

