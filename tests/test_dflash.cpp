// QR6 DFlash2 kernel test: exact 2-stage top-16, fused selector walk, dynamic conv, and the
// self-contained Q8_0/Q4_K mat-vec path used by the drafter. Skips GPU-heavy checks when no
// device is present.
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dflash_weights.h"
#include "kernels/common/gpu_types.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

hip_bfloat16 bf(float v) { return qwr::kernels::float_to_bf16(v); }
float bff(hip_bfloat16 v) { return qwr::kernels::bf16_to_float(v); }

std::vector<std::uint8_t> make_q8_0(const std::vector<float>& rows, int n, int k) {
    std::vector<std::uint8_t> out(std::size_t(n) * (k / 32) * 34);
    std::size_t at = 0;
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(rows[std::size_t(r) * k + b * 32 + j]));
            const float d = amax / 127.0f;
            const __half hd = __float2half(d == 0.0f ? 1.0f : d);
            std::memcpy(&out[at], &hd, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = int(std::lround(rows[std::size_t(r) * k + b * 32 + j] / (d == 0.0f ? 1.0f : d)));
                out[at + 2 + j] = std::uint8_t(std::int8_t(std::clamp(q, -127, 127)));
            }
            at += 34;
        }
    }
    return out;
}

float cpu_q8_dot(const std::vector<std::uint8_t>& w, int row, int k, const std::vector<float>& x) {
    float acc = 0.0f;
    for (int b = 0; b < k / 32; ++b) {
        const std::uint8_t* p = w.data() + (std::size_t(row) * (k / 32) + b) * 34;
        __half hd;
        std::memcpy(&hd, p, 2);
        const float d = __half2float(hd);
        for (int j = 0; j < 32; ++j) {
            acc += d * float(std::int8_t(p[2 + j])) * x[b * 32 + j];
        }
    }
    return acc;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        std::printf("[dflash] no HIP device; kernel checks skipped\n");
        return 0;
    }

    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q8_0, 64) == 2 * 34);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q4_K, 256) == 144);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q5_K, 256) == 176);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::BF16, 32) == 64);

    // ---- Q8_0 GEMV ----------------------------------------------------------------
    {
        constexpr int n = 4, k = 64;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> wf(std::size_t(n) * k), xf(k);
        for (auto& v : wf) v = dist(rng);
        for (auto& v : xf) v = dist(rng);
        auto q = make_q8_0(wf, n, k);
        std::uint8_t* dw = nullptr;
        hip_bfloat16* dx = nullptr;
        float* dout = nullptr;
        CHECK(hipMalloc(&dw, q.size()) == hipSuccess);
        CHECK(hipMalloc(&dx, k * sizeof(hip_bfloat16)) == hipSuccess);
        CHECK(hipMalloc(&dout, n * sizeof(float)) == hipSuccess);
        CHECK(hipMemcpy(dw, q.data(), q.size(), hipMemcpyHostToDevice) == hipSuccess);
        std::vector<hip_bfloat16> xb(k);
        std::vector<float> xref(k);
        for (int i = 0; i < k; ++i) {
            xb[std::size_t(i)]  = bf(xf[std::size_t(i)]);
            xref[std::size_t(i)] = bff(xb[std::size_t(i)]);
        }
        CHECK(hipMemcpy(dx, xb.data(), k * sizeof(hip_bfloat16), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat m{dw, qwr::kernels::DFType::Q8_0, n, k, 2 * 34, nullptr, nullptr};
        qwr::kernels::dflash_gemv(m, dx, 1, dout, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> got(n);
        CHECK(hipMemcpy(got.data(), dout, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < n; ++r) {
            const float ref = cpu_q8_dot(q, r, k, xref);
            if (std::fabs(got[std::size_t(r)] - ref) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::printf("FAIL q8 gemv row %d got %.6f ref %.6f\n", r, got[std::size_t(r)], ref);
                ++g_fail;
            }
        }
        hipFree(dw); hipFree(dx); hipFree(dout);
    }

    // ---- exact top-16 -------------------------------------------------------------
    {
        constexpr int rows = 2, vocab = 1000;
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> logits(std::size_t(rows) * vocab);
        for (auto& v : logits) v = dist(rng);
        float* dl = nullptr;
        float* dvals = nullptr;
        std::int32_t* dids = nullptr;
        unsigned long long* dws = nullptr;
        CHECK(hipMalloc(&dl, logits.size() * sizeof(float)) == hipSuccess);
        CHECK(hipMalloc(&dvals, rows * 16 * sizeof(float)) == hipSuccess);
        CHECK(hipMalloc(&dids, rows * 16 * sizeof(std::int32_t)) == hipSuccess);
        CHECK(hipMalloc(&dws, qwr::kernels::dflash_topk_workspace_bytes()) == hipSuccess);
        CHECK(hipMemcpy(dl, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_topk16(dl, rows, vocab, nullptr, dws, dvals, dids, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids(std::size_t(rows) * 16);
        std::vector<float> vals(std::size_t(rows) * 16);
        CHECK(hipMemcpy(ids.data(), dids, ids.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(vals.data(), dvals, vals.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < rows; ++r) {
            std::vector<std::int32_t> order(vocab);
            for (int i = 0; i < vocab; ++i) order[std::size_t(i)] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float va = logits[std::size_t(r) * vocab + a];
                const float vb = logits[std::size_t(r) * vocab + b];
                return va != vb ? va > vb : a < b;
            });
            for (int j = 0; j < 16; ++j) {
                if (ids[std::size_t(r) * 16 + j] != order[std::size_t(j)]) {
                    std::printf("FAIL topk row %d pos %d got %d ref %d\n", r, j,
                                ids[std::size_t(r) * 16 + j], order[std::size_t(j)]);
                    ++g_fail;
                    break;
                }
            }
        }
        hipFree(dl); hipFree(dvals); hipFree(dids); hipFree(dws);
    }

    // ---- dynamic grouped conv -----------------------------------------------------
    {
        constexpr int B = 2;
        std::vector<hip_bfloat16> x(B * 2048), proj(B * 512), base(4 * 2048), y(B * 2048);
        for (int i = 0; i < B * 2048; ++i) x[std::size_t(i)] = bf(0.01f * float((i * 7) % 31));
        for (int i = 0; i < B * 512; ++i) proj[std::size_t(i)] = bf(0.001f * float((i * 3) % 17));
        for (int i = 0; i < 4 * 2048; ++i) base[std::size_t(i)] = bf(0.002f * float((i * 5) % 13));
        hip_bfloat16 *dx = nullptr, *dp = nullptr, *db = nullptr, *dy = nullptr;
        CHECK(hipMalloc(&dx, x.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&dp, proj.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&db, base.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&dy, y.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dp, proj.data(), proj.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(db, base.data(), base.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_conv_prepare(dx, dp, db, B, dy, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        for (int t = 0; t < B; ++t) {
            for (int c = 0; c < 2048; ++c) {
                const int g = c / 16;
                const float d0 = bff(proj[std::size_t(t) * 512 + g]);
                const float d1 = bff(proj[std::size_t(t) * 512 + 128 + g]);
                float ref = (bff(base[std::size_t(c)]) + d0) * bff(x[std::size_t(t) * 2048 + c]);
                if (t >= 1) {
                    ref += (bff(base[2048 + c]) + d1) * bff(x[std::size_t(t - 1) * 2048 + c]);
                }
                const float got = bff(y[std::size_t(t) * 2048 + c]);
                if (std::fabs(got - ref) > 1e-3f) {
                    std::printf("FAIL conv t=%d c=%d got %.6f ref %.6f\n", t, c, got, ref);
                    ++g_fail;
                    break;
                }
            }
        }
        hipFree(dx); hipFree(dp); hipFree(db); hipFree(dy);
    }

    // ---- selector walk ------------------------------------------------------------
    {
        constexpr int vocab = 64, rank = 256, slots = 3;
        std::mt19937 rng(19);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> predf(std::size_t(vocab) * rank), succf(std::size_t(vocab) * rank);
        for (auto& v : predf) v = dist(rng);
        for (auto& v : succf) v = dist(rng);
        auto predq = make_q8_0(predf, vocab, rank);
        auto succq = make_q8_0(succf, vocab, rank);
        std::vector<float> g(std::size_t(slots) * rank);
        for (auto& v : g) v = dist(rng);
        std::vector<float> topv(std::size_t(slots) * 16);
        std::vector<std::int32_t> topi(std::size_t(slots) * 16);
        for (int s = 0; s < slots; ++s) {
            for (int j = 0; j < 16; ++j) {
                topi[std::size_t(s) * 16 + j] = int((s * 16 + j) % vocab);
                topv[std::size_t(s) * 16 + j] = dist(rng);
            }
        }
        std::uint8_t *dpred = nullptr, *dsucc = nullptr;
        float *dg = nullptr, *dtv = nullptr;
        std::int32_t *danchor = nullptr, *dfrontier = nullptr;
        std::int32_t *dti = nullptr, *ddrafts = nullptr;
        std::uint32_t* dseq32 = nullptr;
        qwr::kernels::SamplingConfig* dcfg = nullptr;
        qwr::kernels::DraftDistribution* ddists = nullptr;
        CHECK(hipMalloc(&dpred, predq.size()) == hipSuccess);
        CHECK(hipMalloc(&dsucc, succq.size()) == hipSuccess);
        CHECK(hipMalloc(&dg, g.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv, topv.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti, topi.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&ddrafts, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&danchor, 4) == hipSuccess);
        CHECK(hipMalloc(&dfrontier, 4) == hipSuccess);
        CHECK(hipMalloc(&dseq32, 4) == hipSuccess);
        CHECK(hipMalloc(&dcfg, sizeof(qwr::kernels::SamplingConfig)) == hipSuccess);
        CHECK(hipMalloc(&ddists, slots * sizeof(qwr::kernels::DraftDistribution)) == hipSuccess);
        CHECK(hipMemcpy(dpred, predq.data(), predq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dsucc, succq.data(), succq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dg, g.data(), g.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv, topv.data(), topv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti, topi.data(), topi.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        const std::int32_t anchor = 3;
        const std::int32_t frontier = 100;
        const std::uint32_t seq = 1;
        CHECK(hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dfrontier, &frontier, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dseq32, &seq, 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::SamplingConfig cfg{};
        cfg.temperature = 0.0f;
        cfg.seed = 42;
        CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat pm{dpred, qwr::kernels::DFType::Q8_0, vocab, rank, 34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::DFMat sm{dsucc, qwr::kernels::DFType::Q8_0, vocab, rank, 34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::dflash_select_candidates(dtv, dti, dg, pm, sm, danchor, dfrontier, dseq32, dcfg,
                                              slots, ddrafts, ddists, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> drafts(slots);
        CHECK(hipMemcpy(drafts.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        // CPU reference: same greedy walk over dequantized codebooks.
        auto deq = [](const std::vector<std::uint8_t>& w, int row, int r) {
            const int b = r / 32, j = r % 32;
            const std::uint8_t* p = w.data() + (std::size_t(row) * (256 / 32) + b) * 34;
            __half hd; std::memcpy(&hd, p, 2);
            return __half2float(hd) * float(std::int8_t(p[2 + j]));
        };
        int pred = anchor;
        bool ok = true;
        for (int s = 0; s < slots; ++s) {
            int best = 0;
            float best_score = -INFINITY;
            for (int c = 0; c < 16; ++c) {
                const int cid = topi[std::size_t(s) * 16 + c];
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r)
                    dot += (deq(predq, pred, r) * g[std::size_t(s) * rank + r]) * deq(succq, cid, r);
                const float sc = topv[std::size_t(s) * 16 + c] + dot;
                if (sc > best_score) { best_score = sc; best = c; }
            }
            pred = topi[std::size_t(s) * 16 + best];
            if (drafts[std::size_t(s)] != pred) {
                std::printf("FAIL selector slot %d got %d ref %d\n", s, drafts[std::size_t(s)], pred);
                ok = false;
            }
        }
        if (!ok) ++g_fail;
        hipFree(dpred); hipFree(dsucc); hipFree(dg); hipFree(dtv); hipFree(dti);
        hipFree(ddrafts); hipFree(danchor); hipFree(dfrontier); hipFree(dseq32); hipFree(dcfg); hipFree(ddists);
    }

    // ---- wide top-32 extraction ---------------------------------------------------
    {
        constexpr int rows = 2, vocab = 1024;  // 64 tiles x 16 values: per-tile top-16 is exact
        std::mt19937 rng(29);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> logits(std::size_t(rows) * vocab);
        for (auto& v : logits) v = dist(rng);
        float* dl               = nullptr;
        unsigned long long* dws = nullptr;
        float* dv32             = nullptr;
        float* dv16             = nullptr;
        float* dv32b            = nullptr;
        std::int32_t* di32      = nullptr;
        std::int32_t* di16      = nullptr;
        std::int32_t* di32b     = nullptr;
        CHECK(hipMalloc(&dl, logits.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dws, qwr::kernels::dflash_topk_workspace_bytes()) == hipSuccess);
        CHECK(hipMalloc(&dv32, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&di32, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&dv16, rows * 16 * 4) == hipSuccess);
        CHECK(hipMalloc(&di16, rows * 16 * 4) == hipSuccess);
        CHECK(hipMalloc(&dv32b, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&di32b, rows * 32 * 4) == hipSuccess);
        CHECK(hipMemcpy(dl, logits.data(), logits.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_topk32(dl, rows, vocab, nullptr, dws, dv32, di32, 32, nullptr);
        qwr::kernels::dflash_topk32(dl, rows, vocab, nullptr, dws, dv16, di16, 16, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids32(std::size_t(rows) * 32), ids16(std::size_t(rows) * 16);
        CHECK(hipMemcpy(ids32.data(), di32, ids32.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(ids16.data(), di16, ids16.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < rows; ++r) {
            std::vector<int> order(vocab);
            for (int i = 0; i < vocab; ++i) order[std::size_t(i)] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float va = logits[std::size_t(r) * vocab + a];
                const float vb = logits[std::size_t(r) * vocab + b];
                return va != vb ? va > vb : a < b;
            });
            for (int j = 0; j < 32; ++j) {
                if (ids32[std::size_t(r) * 32 + j] != order[std::size_t(j)]) {
                    std::printf("FAIL topk32 row %d pos %d got %d ref %d\n", r, j,
                                ids32[std::size_t(r) * 32 + j], order[std::size_t(j)]);
                    ++g_fail;
                    break;
                }
                if (j < 16 && ids16[std::size_t(r) * 16 + j] != ids32[std::size_t(r) * 32 + j]) {
                    std::printf("FAIL topk32 first-16 row %d pos %d differs from top-16\n", r, j);
                    ++g_fail;
                    break;
                }
            }
        }
        // The fused-head path enters at stage 2 with the same per-tile workspace; it must produce
        // the identical top-32 list.
        qwr::kernels::dflash_topk32_merge(dws, rows, qwr::kernels::kDflashTopkTiles, dv32b, di32b,
                                          nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids32b(std::size_t(rows) * 32);
        CHECK(hipMemcpy(ids32b.data(), di32b, ids32b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (std::size_t i = 0; i < ids32b.size(); ++i) {
            if (ids32b[i] != ids32[i]) {
                std::printf("FAIL topk32_merge entry %zu got %d ref %d\n", i, ids32b[i], ids32[i]);
                ++g_fail;
                break;
            }
        }
        hipFree(dl); hipFree(dws); hipFree(dv32); hipFree(di32); hipFree(dv16); hipFree(di16);
        hipFree(dv32b); hipFree(di32b);
    }

    // ---- W5 calibrated wide draft q ------------------------------------------------
    // g = 0 makes the selector score exactly the candidate logit, so the kernel's q can be
    // compared against a CPU softmax and the acceptance proxy is independent of the codebooks.
    {
        constexpr int vocab = 64, rank = 256, slots = 2, sup = 32;
        std::mt19937 rng(31);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> predf(std::size_t(vocab) * rank), succf(std::size_t(vocab) * rank);
        for (auto& v : predf) v = dist(rng);
        for (auto& v : succf) v = dist(rng);
        auto predq = make_q8_0(predf, vocab, rank);
        auto succq = make_q8_0(succf, vocab, rank);
        std::vector<float> g(std::size_t(slots) * rank, 0.0f);
        std::vector<float> topv(std::size_t(slots) * sup), topv16(std::size_t(slots) * 16);
        std::vector<std::int32_t> topi(std::size_t(slots) * sup), topi16(std::size_t(slots) * 16);
        for (int s = 0; s < slots; ++s) {
            for (int j = 0; j < sup; ++j) {
                topi[std::size_t(s) * sup + j] = (s * 32 + j) % vocab;
                // Shallow descending 32-way distribution: top-20 carries ~79% of the mass.
                topv[std::size_t(s) * sup + j] = 3.0f - 0.05f * float(j);
                if (j < 16) {
                    topi16[std::size_t(s) * 16 + j] = topi[std::size_t(s) * sup + j];
                    topv16[std::size_t(s) * 16 + j] = topv[std::size_t(s) * sup + j];
                }
            }
        }
        std::uint8_t *dpred = nullptr, *dsucc = nullptr;
        float *dg = nullptr, *dtv = nullptr, *dtv16 = nullptr;
        std::int32_t *dti = nullptr, *dti16 = nullptr, *danchor = nullptr, *dfrontier = nullptr;
        std::int32_t *ddrafts = nullptr, *ddrafts16 = nullptr;
        std::uint32_t* dseq32 = nullptr;
        qwr::kernels::SamplingConfig* dcfg = nullptr;
        qwr::kernels::DraftDistribution* dprops = nullptr;
        CHECK(hipMalloc(&dpred, predq.size()) == hipSuccess);
        CHECK(hipMalloc(&dsucc, succq.size()) == hipSuccess);
        CHECK(hipMalloc(&dg, g.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv, topv.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv16, topv16.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti, topi.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti16, topi16.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&danchor, 4) == hipSuccess);
        CHECK(hipMalloc(&dfrontier, 4) == hipSuccess);
        CHECK(hipMalloc(&dseq32, 4) == hipSuccess);
        CHECK(hipMalloc(&dcfg, sizeof(qwr::kernels::SamplingConfig)) == hipSuccess);
        CHECK(hipMalloc(&ddrafts, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&ddrafts16, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&dprops, slots * sizeof(qwr::kernels::DraftDistribution)) == hipSuccess);
        CHECK(hipMemcpy(dpred, predq.data(), predq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dsucc, succq.data(), succq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dg, g.data(), g.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv, topv.data(), topv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv16, topv16.data(), topv16.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti, topi.data(), topi.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti16, topi16.data(), topi16.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        const std::int32_t anchor = 3, frontier = 100;
        const std::uint32_t seq = 1;
        CHECK(hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dfrontier, &frontier, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dseq32, &seq, 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat pm{dpred, qwr::kernels::DFType::Q8_0, vocab, rank,
                               34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::DFMat sm{dsucc, qwr::kernels::DFType::Q8_0, vocab, rank,
                               34 * (rank / 32), nullptr, nullptr};

        // CPU reference: softmax(topv/T) -> stable descending order -> min(20, top_k) cap ->
        // min_p / top_p exactly like the plain sampler -> renormalize.
        auto ref_q = [&](int s, double temp, int top_k, double min_p, double top_p,
                         std::vector<std::int32_t>& rid, std::vector<double>& rpr) {
            std::vector<int> ord(sup);
            for (int j = 0; j < sup; ++j) ord[std::size_t(j)] = j;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                return topv[std::size_t(s) * sup + a] > topv[std::size_t(s) * sup + b];
            });
            int cap = std::min<int>(qwr::kernels::kDflashDraftQCap, sup);
            if (top_k > 0 && top_k < cap) cap = top_k;
            const double mx = double(topv[std::size_t(s) * sup + ord[0]]);
            std::vector<double> e(sup);
            for (int j = 0; j < sup; ++j) {
                e[std::size_t(j)] =
                    std::exp((double(topv[std::size_t(s) * sup + ord[std::size_t(j)]]) - mx) / temp);
            }
            double cap_sum = 0.0;
            for (int j = 0; j < cap; ++j) cap_sum += e[std::size_t(j)];
            const double min_thresh = min_p > 0.0 ? min_p * e[0] : -1.0;
            const double tp_target  = top_p * cap_sum;
            double cum = 0.0;
            int n = 0;
            for (int j = 0; j < cap; ++j) {
                if (min_thresh >= 0.0 && e[std::size_t(j)] < min_thresh) break;
                cum += e[std::size_t(j)];
                n = j + 1;
                if (top_p < 1.0 && cum >= tp_target) break;
            }
            if (n < 1) n = 1;
            double sum = 0.0;
            for (int j = 0; j < n; ++j) sum += e[std::size_t(j)];
            rid.clear();
            rpr.clear();
            for (int j = 0; j < n; ++j) {
                rid.push_back(topi[std::size_t(s) * sup + ord[std::size_t(j)]]);
                rpr.push_back(e[std::size_t(j)] / sum);
            }
        };

        qwr::kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_k       = 20;
        cfg.seed        = 42;
        auto run_wide = [&](int support, const float* vals, const std::int32_t* ids) {
            CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
            qwr::kernels::dflash_select_candidates_topk(vals, ids, support, dg, pm, sm, danchor,
                                                        dfrontier, dseq32, dcfg, slots, ddrafts,
                                                        dprops, nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
        };
        auto read_back = [&](std::vector<qwr::kernels::DraftDistribution>& prop,
                             std::vector<std::int32_t>& drafts) {
            CHECK(hipMemcpy(prop.data(), dprops,
                            slots * sizeof(qwr::kernels::DraftDistribution),
                            hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(drafts.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        };

        // [1] T = 1: q is the plain sampler's top-20 of the 32 candidates, normalized and sorted.
        run_wide(sup, dtv, dti);
        std::vector<qwr::kernels::DraftDistribution> prop(slots);
        std::vector<std::int32_t> drafts_wide(slots);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            const auto& q = prop[std::size_t(s)];
            CHECK(q.n == qwr::kernels::kDflashDraftQCap);
            double sum = 0.0;
            for (int c = 0; c < q.n; ++c) {
                const float pr = q.probs[c];
                if (!(pr > 0.0f)) { std::printf("FAIL wide q non-positive prob\n"); ++g_fail; }
                sum += double(pr);
                if (c > 0 && q.probs[c] > q.probs[c - 1]) {
                    std::printf("FAIL wide q not descending slot %d pos %d\n", s, c);
                    ++g_fail;
                }
                for (int k = 0; k < c; ++k) {
                    if (q.ids[k] == q.ids[c]) {
                        std::printf("FAIL wide q duplicate id slot %d\n", s);
                        ++g_fail;
                    }
                }
            }
            if (std::fabs(sum - 1.0) > 2e-5) {
                std::printf("FAIL wide q normalization slot %d: sum %.8f\n", s, sum);
                ++g_fail;
            }
            std::vector<std::int32_t> rid;
            std::vector<double> rpr;
            ref_q(s, 1.0, 20, 0.0, 1.0, rid, rpr);
            CHECK(q.n == int(rid.size()));
            for (int c = 0; c < q.n; ++c) {
                if (q.ids[c] != rid[std::size_t(c)]) {
                    std::printf("FAIL wide q id slot %d pos %d got %d ref %d\n", s, c, q.ids[c],
                                rid[std::size_t(c)]);
                    ++g_fail;
                    break;
                }
                if (std::fabs(double(q.probs[c]) - rpr[std::size_t(c)]) > 2e-5) {
                    std::printf("FAIL wide q prob slot %d pos %d got %.7f ref %.7f\n", s, c,
                                double(q.probs[c]), rpr[std::size_t(c)]);
                    ++g_fail;
                    break;
                }
            }
            // The drawn draft must be an exported entry with positive mass (q is the draw law).
            bool found = false;
            for (int c = 0; c < q.n; ++c) {
                if (q.ids[c] == drafts_wide[std::size_t(s)] && q.probs[c] > 0.0f) found = true;
            }
            CHECK(found);
            // top_k truncation: no candidate beyond rank 19 may appear.
            for (int c = 0; c < q.n; ++c) {
                bool in_top20 = false;
                for (int j = 0; j < qwr::kernels::kDflashDraftQCap; ++j) {
                    if (q.ids[c] == topi[std::size_t(s) * sup + j]) in_top20 = true;
                }
                if (!in_top20) { std::printf("FAIL wide q escaped top-20\n"); ++g_fail; break; }
            }

            // Acceptance proxy with the ideal target p = softmax(same 32 candidates / T): q is the
            // top-20 restriction of p, so alpha = sum min(p,q) = p(top-20) exactly.
            double z32 = 0.0, mx32 = -1e30;
            for (int j = 0; j < sup; ++j) mx32 = std::max(mx32, double(topv[std::size_t(s) * sup + j]));
            for (int j = 0; j < sup; ++j) {
                z32 += std::exp(double(topv[std::size_t(s) * sup + j]) - mx32);
            }
            double cov20 = 0.0, alpha = 0.0;
            for (int c = 0; c < q.n; ++c) {
                int j = -1;
                for (int k = 0; k < sup; ++k) {
                    if (topi[std::size_t(s) * sup + k] == q.ids[c]) { j = k; break; }
                }
                if (j < 0) { std::printf("FAIL wide q id outside support\n"); ++g_fail; continue; }
                const double pj = std::exp(double(topv[std::size_t(s) * sup + j]) - mx32) / z32;
                cov20 += pj;
                alpha += std::min(pj, double(q.probs[c]));
            }
            // Synthetic shallow drafter: top-20 covers ~79% of the 32-way mass. This is the
            // unit-test form of the acceptance model, not the real 15.4% case.
            if (!(cov20 > 0.75 && std::fabs(alpha - cov20) < 2e-5)) {
                std::printf("FAIL acceptance proxy slot %d cov20 %.4f alpha %.4f\n", s, cov20,
                            alpha);
                ++g_fail;
            }
        }

        // [2] Temperature scaling: T = 2 matches the CPU reference (same sort, same cap).
        cfg.temperature = 2.0f;
        run_wide(sup, dtv, dti);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            std::vector<std::int32_t> rid;
            std::vector<double> rpr;
            ref_q(s, 2.0, 20, 0.0, 1.0, rid, rpr);
            CHECK(prop[std::size_t(s)].n == int(rid.size()));
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                if (std::fabs(double(prop[std::size_t(s)].probs[c]) - rpr[std::size_t(c)]) > 2e-5) {
                    std::printf("FAIL T=2 q prob slot %d pos %d\n", s, c);
                    ++g_fail;
                    break;
                }
            }
        }

        // [3] top_k < 20 and top_p truncate exactly like the plain sampler.
        cfg.temperature = 1.0f;
        cfg.top_k       = 5;
        run_wide(sup, dtv, dti);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            std::vector<std::int32_t> rid;
            std::vector<double> rpr;
            ref_q(s, 1.0, 5, 0.0, 1.0, rid, rpr);
            CHECK(prop[std::size_t(s)].n == 5);
            CHECK(prop[std::size_t(s)].n == int(rid.size()));
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                if (prop[std::size_t(s)].ids[c] != rid[std::size_t(c)]) {
                    std::printf("FAIL top_k=5 q id slot %d pos %d\n", s, c);
                    ++g_fail;
                    break;
                }
            }
        }
        cfg.top_k = 20;
        cfg.top_p = 0.5f;
        run_wide(sup, dtv, dti);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            std::vector<std::int32_t> rid;
            std::vector<double> rpr;
            ref_q(s, 1.0, 20, 0.0, 0.5, rid, rpr);
            CHECK(prop[std::size_t(s)].n == int(rid.size()));
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                if (prop[std::size_t(s)].ids[c] != rid[std::size_t(c)] ||
                    std::fabs(double(prop[std::size_t(s)].probs[c]) - rpr[std::size_t(c)]) > 2e-5) {
                    std::printf("FAIL top_p=0.5 q mismatch slot %d pos %d\n", s, c);
                    ++g_fail;
                    break;
                }
            }
        }
        cfg.top_p = 1.0f;

        // [4] support = 16: q is capped at 16 (no reads past the legacy list).
        run_wide(16, dtv16, dti16);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            CHECK(prop[std::size_t(s)].n == 16);
            for (int c = 0; c < 16; ++c) {
                if (prop[std::size_t(s)].ids[c] != topi16[std::size_t(s) * 16 + c]) {
                    std::printf("FAIL support=16 q id slot %d pos %d\n", s, c);
                    ++g_fail;
                    break;
                }
            }
        }

        // [5] Greedy wide walk: native top-16 argmax + explicit point mass, bit-identical tokens
        // to the legacy greedy selector.
        cfg.temperature = 0.0f;
        run_wide(sup, dtv, dti);
        CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_select_candidates(dtv16, dti16, dg, pm, sm, danchor, dfrontier,
                                               dseq32, dcfg, slots, ddrafts16, nullptr, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> drafts_legacy(slots);
        CHECK(hipMemcpy(drafts_legacy.data(), ddrafts16, slots * 4, hipMemcpyDeviceToHost) ==
              hipSuccess);
        read_back(prop, drafts_wide);
        for (int s = 0; s < slots; ++s) {
            CHECK(drafts_wide[std::size_t(s)] == drafts_legacy[std::size_t(s)]);
            CHECK(prop[std::size_t(s)].n == 1);
            CHECK(prop[std::size_t(s)].probs[0] == 1.0f);
            CHECK(prop[std::size_t(s)].ids[0] == drafts_wide[std::size_t(s)]);
        }

        // [6] The env gate defaults off and flips with QWR_SPEC_SAMPLED.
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
        _putenv_s("QWR_SPEC_SAMPLED", "");
#else
        unsetenv("QWR_SPEC_SAMPLED");
#endif

        hipFree(dpred); hipFree(dsucc); hipFree(dg); hipFree(dtv); hipFree(dtv16); hipFree(dti);
        hipFree(dti16); hipFree(danchor); hipFree(dfrontier); hipFree(dseq32); hipFree(dcfg);
        hipFree(ddrafts); hipFree(ddrafts16); hipFree(dprops);
    }

    // ---- optional GGUF bind -------------------------------------------------------
    {
        const std::filesystem::path path =
            std::filesystem::path(QWR_MODELS_DIR) / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf";
        if (std::filesystem::exists(path)) {
            auto file = qwr::io::GgufFile::open(path);
            auto w    = qwr::kernels::DFlashWeights::load(file, nullptr);
            CHECK(w.loaded());
            CHECK(w.config().num_layers == 5);
            CHECK(w.tap_slot_for_layer(20) == 0);
            CHECK(w.tap_slot_for_layer(36) == 4);
            CHECK(w.layer(0).q_proj.k == 2048 && w.layer(0).q_proj.n == 2048);
            CHECK(w.layer(0).gate_proj.n == 6144);
            CHECK(w.selector().predecessor_codebook.n == 248320);
            std::printf("[dflash] bound dflash2 GGUF: %.1f MiB\n",
                        double(w.vram_bytes()) / (1024.0 * 1024.0));
        } else {
            std::printf("[dflash] %s not present; GGUF bind skipped\n", path.string().c_str());
        }
    }

    if (g_fail == 0) std::printf("[dflash] PASS\n");
    return g_fail == 0 ? 0 : 1;
}
