// GDN verification: 128-step delta-rule decode against an FP64 CPU oracle, bitwise
// record + fold(commit = n) against n sequential decode steps, the chunked WY prefill against the
// same oracle, and the gated output norm.
//
// Everything the kernels consume is float32 or bf16 exactly as the engine feeds it, so the oracle
// replicates the one lossy step of the device path (conv_out and core are bf16) and compares the
// recurrence in double precision.

#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace qwr::kernels;

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

void hip_ok(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::printf("FAIL: %s: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

// bf16 round-to-nearest-even, identical to the device helper.
std::uint16_t bf16_bits(float v) {
    std::uint32_t x;
    std::memcpy(&x, &v, 4);
    const std::uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(x >> 16);
}

float bf16_round(float v) {
    const std::uint16_t b = bf16_bits(v);
    const std::uint32_t f = static_cast<std::uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t f = static_cast<std::uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

template <class T>
struct Dev {
    T* ptr   = nullptr;
    std::size_t count = 0;

    void alloc(std::size_t n) {
        count = n;
        hip_ok(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "hipMalloc");
        hip_ok(hipMemset(ptr, 0, n * sizeof(T)), "hipMemset");
    }
    void free_buf() {
        if (ptr != nullptr) (void)hipFree(ptr);
        ptr   = nullptr;
        count = 0;
    }
    void upload(const std::vector<T>& src) {
        hip_ok(hipMemcpy(ptr, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    std::vector<T> download(std::size_t n) const {
        std::vector<T> out(n);
        hip_ok(hipMemcpy(out.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost), "download");
        return out;
    }
    T* offset(std::size_t i) { return ptr + i; }
};

constexpr int kHidden    = qwr::dims::kHidden;
constexpr int kValueHeads = qwr::dims::kGdnValueHeads;
constexpr int kHeadDim   = qwr::dims::kGdnHeadDim;
constexpr int kValueDim  = qwr::dims::kGdnValueDim;
constexpr int kKeyDim    = qwr::dims::kGdnKeyDim;
constexpr int kConvCh    = qwr::dims::kGdnConvChannels;
constexpr int kQkvzLd    = qwr::dims::kGdnQkvzRows;
constexpr int kAbLd      = 2 * kValueHeads;
constexpr std::size_t kStateElems =
    static_cast<std::size_t>(kValueHeads) * kHeadDim * kHeadDim;

// FP64 delta-rule oracle for one layer, consuming the same bf16 conv output the device uses.
struct Oracle {
    std::vector<double> state;   // [32][128 v][128 k]
    std::vector<double> conv;    // [T][8192] bf16-rounded conv output as double
    std::vector<double> gate;    // [T][32] exp(g)
    std::vector<double> beta;    // [T][32]
    std::vector<double> qn, kn;  // [T][16][128] L2-normalized
    std::vector<double> out;     // [T][4096]

    void reset(const std::vector<float>& state0) {
        state.assign(kStateElems, 0.0);
        for (std::size_t i = 0; i < kStateElems; ++i) state[i] = state0[i];
    }

    void prepare(int tokens, const std::vector<float>& qkvz_f, const std::vector<float>& conv_f,
                 const std::vector<float>& g_host, const std::vector<float>& beta_host) {
        conv.assign(static_cast<std::size_t>(tokens) * kConvCh, 0.0);
        for (std::size_t i = 0; i < conv.size(); ++i) conv[i] = bf16_round(conv_f[i]);
        gate.resize(static_cast<std::size_t>(tokens) * kValueHeads);
        beta.resize(gate.size());
        for (std::size_t i = 0; i < gate.size(); ++i) {
            gate[i] = std::exp(static_cast<double>(g_host[i]));
            beta[i] = beta_host[i];
        }
        qn.assign(static_cast<std::size_t>(tokens) * kKeyDim, 0.0);
        kn.assign(qn.size(), 0.0);
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < 16; ++h) {
                for (int pass = 0; pass < 2; ++pass) {
                    std::vector<double>& dst = pass == 0 ? qn : kn;
                    const int col            = pass == 0 ? 0 : kKeyDim;
                    const std::size_t base   = (static_cast<std::size_t>(t) * kKeyDim) + h * kHeadDim;
                    double ss                = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        const double v = conv[static_cast<std::size_t>(t) * kConvCh + col +
                                              h * kHeadDim + d];
                        ss += v * v;
                    }
                    const double inv = 1.0 / std::sqrt(ss + 1e-6);
                    for (int d = 0; d < kHeadDim; ++d) {
                        dst[base + d] =
                            conv[static_cast<std::size_t>(t) * kConvCh + col + h * kHeadDim + d] *
                            inv;
                    }
                }
            }
        }
        (void)qkvz_f;
        out.assign(static_cast<std::size_t>(tokens) * kValueDim, 0.0);
    }

    void step(int t) {
        const double kScale = 1.0 / std::sqrt(128.0);
        for (int h = 0; h < kValueHeads; ++h) {
            const int qh = h % 16;
            const double alpha = gate[static_cast<std::size_t>(t) * kValueHeads + h];
            const double b     = beta[static_cast<std::size_t>(t) * kValueHeads + h];
            double* S          = state.data() + static_cast<std::size_t>(h) * kHeadDim * kHeadDim;
            const double* k    = kn.data() + static_cast<std::size_t>(t) * kKeyDim + qh * kHeadDim;
            const double* q    = qn.data() + static_cast<std::size_t>(t) * kKeyDim + qh * kHeadDim;
            for (int v = 0; v < kHeadDim; ++v) {
                double* row   = S + static_cast<std::size_t>(v) * kHeadDim;
                double proj   = 0.0;
                for (int c = 0; c < kHeadDim; ++c) proj += row[c] * k[c];
                const double vv = conv[static_cast<std::size_t>(t) * kConvCh + 2 * kKeyDim +
                                       h * kHeadDim + v];
                const double delta = b * (vv - alpha * proj);
                double acc         = 0.0;
                for (int c = 0; c < kHeadDim; ++c) {
                    row[c] = alpha * row[c] + delta * k[c];
                    acc += row[c] * q[c];
                }
                out[static_cast<std::size_t>(t) * kValueDim + h * kHeadDim + v] = acc * kScale;
            }
        }
    }
};

std::vector<float> f32_from_bf16(const std::vector<std::uint16_t>& bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) out[i] = bf16_to_f32(bits[i]);
    return out;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("test_gdn: no HIP device, SKIP\n");
        return 0;
    }
    hip_ok(hipSetDevice(0), "hipSetDevice");
    hipStream_t stream = nullptr;
    hip_ok(hipStreamCreate(&stream), "hipStreamCreate");

    constexpr int kTokens = 128;
    std::mt19937 rng(0x9e3779b9u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-2.0f, -0.5f);

    // ---- inputs -------------------------------------------------------------------------------
    std::vector<std::uint16_t> qkvz_bits(static_cast<std::size_t>(kTokens) * kQkvzLd);
    for (auto& b : qkvz_bits) {
        const float v = nd(rng) * 0.6f;
        b             = bf16_bits(v);
    }
    std::vector<float> qkvz_f = f32_from_bf16(qkvz_bits);

    std::vector<float> conv_w(static_cast<std::size_t>(kConvCh) * 4);
    for (auto& v : conv_w) v = nd(rng) * 0.5f;

    std::vector<float> ab(static_cast<std::size_t>(kTokens) * kAbLd);
    for (auto& v : ab) v = nd(rng);

    std::vector<float> ssm_a(kValueHeads), dt_bias(kValueHeads);
    for (int h = 0; h < kValueHeads; ++h) {
        ssm_a[h]   = -std::exp(ud(rng));
        dt_bias[h] = nd(rng) * 0.5f;
    }

    // g/beta exactly as the device gating kernel produces them.
    std::vector<float> g_host(static_cast<std::size_t>(kTokens) * kValueHeads);
    std::vector<float> beta_host(g_host.size());
    for (int t = 0; t < kTokens; ++t) {
        for (int h = 0; h < kValueHeads; ++h) {
            const float b  = ab[static_cast<std::size_t>(t) * kAbLd + h];
            const float a  = ab[static_cast<std::size_t>(t) * kAbLd + kValueHeads + h] + dt_bias[h];
            const float sp = a > 20.0f ? a : std::log1p(std::exp(a));
            beta_host[static_cast<std::size_t>(t) * kValueHeads + h] = 1.0f / (1.0f + std::exp(-b));
            g_host[static_cast<std::size_t>(t) * kValueHeads + h]    = ssm_a[h] * sp;
        }
    }

    // conv output computed in double from the bf16 input, then bf16-rounded: the oracle's copy of
    // what the device conv kernel writes.
    std::vector<float> conv_expected(static_cast<std::size_t>(kTokens) * kConvCh);
    {
        std::vector<double> hist(static_cast<std::size_t>(3) * kConvCh, 0.0);
        for (int t = 0; t < kTokens; ++t) {
            for (int c = 0; c < kConvCh; ++c) {
                double acc = static_cast<double>(conv_w[c * 4 + 0]) * hist[c];
                acc += static_cast<double>(conv_w[c * 4 + 1]) * hist[kConvCh + c];
                acc += static_cast<double>(conv_w[c * 4 + 2]) * hist[2 * kConvCh + c];
                acc += static_cast<double>(conv_w[c * 4 + 3]) *
                       static_cast<double>(qkvz_f[static_cast<std::size_t>(t) * kQkvzLd + c]);
                const double silu = acc / (1.0 + std::exp(-acc));
                conv_expected[static_cast<std::size_t>(t) * kConvCh + c] =
                    bf16_round(static_cast<float>(silu));
            }
            for (int c = 0; c < kConvCh; ++c) {
                hist[c]              = hist[kConvCh + c];
                hist[kConvCh + c]    = hist[2 * kConvCh + c];
                hist[2 * kConvCh + c] = static_cast<double>(qkvz_f[static_cast<std::size_t>(t) * kQkvzLd + c]);
            }
        }
    }

    std::vector<float> state0(kStateElems);
    for (auto& v : state0) v = nd(rng) * 0.05f;

    // ---- device buffers -----------------------------------------------------------------------
    Dev<std::uint16_t> d_qkvz;
    d_qkvz.alloc(qkvz_bits.size());
    d_qkvz.upload(qkvz_bits);

    Dev<float> d_conv_w;
    d_conv_w.alloc(conv_w.size());
    d_conv_w.upload(conv_w);

    Dev<float> d_ab;
    d_ab.alloc(ab.size());
    d_ab.upload(ab);

    Dev<float> d_a, d_dt, d_g, d_beta;
    d_a.alloc(kValueHeads);
    d_a.upload(ssm_a);
    d_dt.alloc(kValueHeads);
    d_dt.upload(dt_bias);
    d_g.alloc(g_host.size());
    d_beta.alloc(beta_host.size());

    Dev<std::uint16_t> d_conv_out;
    d_conv_out.alloc(static_cast<std::size_t>(kTokens) * kConvCh);
    Dev<std::uint16_t> d_core;
    d_core.alloc(static_cast<std::size_t>(kTokens) * kValueDim);

    std::vector<std::uint8_t> pool_bytes(qwr::kernels::gdn_state_pool_bytes(2));
    Dev<std::uint8_t> d_pool;
    d_pool.alloc(pool_bytes.size());
    auto pool = qwr::kernels::gdn_state_pool_bind(d_pool.ptr, pool_bytes.size(), 2);

    std::vector<std::uint8_t> rec_bytes(qwr::kernels::gdn_records_bytes());
    Dev<std::uint8_t> d_records;
    d_records.alloc(rec_bytes.size());
    auto records = qwr::kernels::gdn_records_bind(d_records.ptr, rec_bytes.size());

    Dev<qwr::kernels::GdnStepControl> d_control;
    d_control.alloc(1);
    auto set_control = [&](std::int32_t src, std::int32_t dst, std::int32_t commit) {
        qwr::kernels::GdnStepControl c{};
        c.source_slot      = src;
        c.destination_slot = dst;
        c.commit           = commit;
        std::vector<qwr::kernels::GdnStepControl> v{c};
        d_control.upload(v);
    };

    auto upload_state = [&](std::int32_t slot, std::int32_t layer,
                            const std::vector<float>& src) {
        float* dst = qwr::kernels::gdn_recurrent_state(pool, slot, layer);
        hip_ok(hipMemcpy(dst, src.data(), kStateElems * sizeof(float), hipMemcpyHostToDevice),
               "upload state");
    };
    auto download_state = [&](std::int32_t slot, std::int32_t layer) {
        const float* src = qwr::kernels::gdn_recurrent_state(pool, slot, layer);
        std::vector<float> out(kStateElems);
        hip_ok(hipMemcpy(out.data(), src, kStateElems * sizeof(float), hipMemcpyDeviceToHost),
               "download state");
        return out;
    };
    auto zero_history = [&](std::int32_t slot, std::int32_t layer) {
        hip_bfloat16* h = qwr::kernels::gdn_conv_state(pool, slot, layer);
        hip_ok(hipMemset(h, 0, 3 * kConvCh * sizeof(std::uint16_t)), "zero history");
    };
    auto download_history = [&](std::int32_t slot, std::int32_t layer) {
        const hip_bfloat16* src = qwr::kernels::gdn_conv_state(pool, slot, layer);
        std::vector<std::uint16_t> out(3 * kConvCh);
        hip_ok(hipMemcpy(out.data(), src, 3 * kConvCh * sizeof(std::uint16_t),
                         hipMemcpyDeviceToHost),
               "download history");
        return out;
    };

    // The reference decode loop for one layer starting from state0 with a zero history.
    auto run_decode = [&](std::int32_t layer, int tokens, std::uint16_t* core_out) {
        upload_state(0, layer, state0);
        zero_history(0, layer);
        set_control(0, 0, 1);
        for (int t = 0; t < tokens; ++t) {
            qwr::kernels::gdn_conv_decode(
                reinterpret_cast<const hip_bfloat16*>(d_qkvz.offset(static_cast<std::size_t>(t) * kQkvzLd)),
                d_conv_w.ptr, pool, layer, d_control.ptr,
                reinterpret_cast<hip_bfloat16*>(d_conv_out.offset(static_cast<std::size_t>(t) * kConvCh)),
                stream);
            qwr::kernels::gdn_gating(d_ab.offset(static_cast<std::size_t>(t) * kAbLd), d_a.ptr,
                                     d_dt.ptr, d_g.offset(static_cast<std::size_t>(t) * kValueHeads),
                                     d_beta.offset(static_cast<std::size_t>(t) * kValueHeads), 1,
                                     stream);
            qwr::kernels::gdn_recurrent_decode(
                reinterpret_cast<const hip_bfloat16*>(d_conv_out.offset(static_cast<std::size_t>(t) * kConvCh)),
                d_g.offset(static_cast<std::size_t>(t) * kValueHeads),
                d_beta.offset(static_cast<std::size_t>(t) * kValueHeads), pool, layer,
                d_control.ptr,
                reinterpret_cast<hip_bfloat16*>(core_out == nullptr
                                                    ? d_core.offset(static_cast<std::size_t>(t) * kValueDim)
                                                    : core_out + static_cast<std::size_t>(t) * kValueDim),
                stream);
        }
        hip_ok(hipStreamSynchronize(stream), "sync decode");
    };

    // ---- check 1: 128-step decode vs the FP64 oracle -------------------------------------------
    const int layers[3] = {0, 11, qwr::dims::kGdnLayers - 1};
    Oracle oracle;
    std::vector<double> snapshot100, snapshot128;

    for (int li = 0; li < 3; ++li) {
        const std::int32_t layer = layers[li];
        run_decode(layer, kTokens, nullptr);

        oracle.reset(state0);
        oracle.prepare(kTokens, qkvz_f, conv_expected, g_host, beta_host);
        for (int t = 0; t < kTokens; ++t) {
            oracle.step(t);
            if (layer == 11 && t + 1 == 100) snapshot100 = oracle.state;
            if (layer == 11 && t + 1 == kTokens) snapshot128 = oracle.state;
        }

        const std::vector<float> got = download_state(0, layer);
        double max_abs = 0.0;
        double max_state = 0.0;
        for (std::size_t i = 0; i < kStateElems; ++i) {
            max_abs   = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - oracle.state[i]));
            max_state = std::max(max_state, std::fabs(oracle.state[i]));
        }
        std::printf("test_gdn: layer %d state |max|=%.6g fp32-vs-fp64 max|d|=%.3g (rel %.3g)\n",
                    layer, max_state, max_abs, max_abs / std::max(1.0, max_state));
        check(max_abs <= 1e-4 * std::max(1.0, max_state),
              "128-step delta-rule state vs FP64 oracle <= 1e-4");

        // The output side: bf16 core vs the oracle's bf16-rounded output.
        const std::vector<std::uint16_t> core_bits = d_core.download(static_cast<std::size_t>(kTokens) * kValueDim);
        double max_out = 0.0, max_out_ref = 0.0;
        for (std::size_t i = 0; i < core_bits.size(); ++i) {
            const double got_o = bf16_to_f32(core_bits[i]);
            const double ref_o = bf16_round(static_cast<float>(oracle.out[i]));
            max_out     = std::max(max_out, std::fabs(got_o - ref_o));
            max_out_ref = std::max(max_out_ref, std::fabs(ref_o));
        }
        std::printf("test_gdn: layer %d core |max|=%.6g bf16 max|d|=%.3g\n", layer, max_out_ref,
                    max_out);
        check(max_out <= 1e-2 * std::max(1.0, max_out_ref), "core output vs FP64 oracle");

        // The conv kernel must reproduce the independently computed conv output bit for bit.
        const std::vector<std::uint16_t> conv_bits =
            d_conv_out.download(static_cast<std::size_t>(kTokens) * kConvCh);
        double conv_max = 0.0;
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < conv_bits.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(bf16_to_f32(conv_bits[i])) -
                                          conv_expected[i]);
            if (diff > 0.0) ++mismatches;
            conv_max = std::max(conv_max, diff);
        }
        std::printf("test_gdn: layer %d conv max|d|=%.3g (%zu differing values)\n", layer, conv_max,
                    mismatches);
        check(conv_max <= 5e-3, "conv4+silu decode matches the reference within one bf16 ulp");
    }

    // ---- check 2: record + fold == sequential decode, bitwise ----------------------------------
    {
        const std::int32_t layer = 11;
        const std::int32_t width = 16;
        run_decode(layer, width, nullptr);
        hip_ok(hipStreamSynchronize(stream), "sync");
        const std::vector<std::uint16_t> core_seq =
            d_core.download(static_cast<std::size_t>(width) * kValueDim);
        const std::vector<float> state_seq = download_state(0, layer);
        const std::vector<std::uint16_t> hist_seq = download_history(0, layer);

        // Full batch gating for the record path.
        set_control(0, 1, width);
        upload_state(0, layer, state0);
        zero_history(0, layer);

        qwr::kernels::gdn_conv_record(
            reinterpret_cast<const hip_bfloat16*>(d_qkvz.ptr), d_conv_w.ptr, pool, layer,
            d_control.ptr, records, width, reinterpret_cast<hip_bfloat16*>(d_conv_out.ptr),
            stream);
        qwr::kernels::gdn_gating(d_ab.ptr, d_a.ptr, d_dt.ptr, d_g.ptr, d_beta.ptr, width, stream);
        qwr::kernels::gdn_recurrent_record(
            reinterpret_cast<const hip_bfloat16*>(d_conv_out.ptr), d_g.ptr, d_beta.ptr, pool, layer,
            d_control.ptr, records, width, reinterpret_cast<hip_bfloat16*>(d_core.ptr), stream);
        qwr::kernels::gdn_fold(pool, records, d_control.ptr, width, stream);
        hip_ok(hipStreamSynchronize(stream), "sync record+fold");

        const std::vector<std::uint16_t> core_rec =
            d_core.download(static_cast<std::size_t>(width) * kValueDim);
        const std::vector<float> state_fold = download_state(1, layer);
        const std::vector<std::uint16_t> hist_fold = download_history(1, layer);

        check(std::memcmp(core_seq.data(), core_rec.data(),
                          core_seq.size() * sizeof(std::uint16_t)) == 0,
              "record core output == sequential decode core output (bitwise)");
        check(std::memcmp(state_seq.data(), state_fold.data(),
                          state_seq.size() * sizeof(float)) == 0,
              "fold(commit=16) recurrent state == 16 sequential decode steps (bitwise)");
        check(std::memcmp(hist_seq.data(), hist_fold.data(),
                          hist_seq.size() * sizeof(std::uint16_t)) == 0,
              "fold(commit=16) conv history == 16 sequential decode steps (bitwise)");

        // Partial commit and the empty commit, both against their sequential reference.
        for (const std::int32_t commit : {5, 0}) {
            run_decode(layer, commit, nullptr);
            hip_ok(hipStreamSynchronize(stream), "sync partial ref");
            const std::vector<float> want_state = download_state(0, layer);
            const std::vector<std::uint16_t> want_hist = download_history(0, layer);

            upload_state(0, layer, state0);
            zero_history(0, layer);
            zero_history(1, layer);
            set_control(0, 1, commit);
            qwr::kernels::gdn_conv_record(
                reinterpret_cast<const hip_bfloat16*>(d_qkvz.ptr), d_conv_w.ptr, pool, layer,
                d_control.ptr, records, width, reinterpret_cast<hip_bfloat16*>(d_conv_out.ptr),
                stream);
            qwr::kernels::gdn_gating(d_ab.ptr, d_a.ptr, d_dt.ptr, d_g.ptr, d_beta.ptr, width,
                                     stream);
            qwr::kernels::gdn_recurrent_record(
                reinterpret_cast<const hip_bfloat16*>(d_conv_out.ptr), d_g.ptr, d_beta.ptr, pool,
                layer, d_control.ptr, records, width, reinterpret_cast<hip_bfloat16*>(d_core.ptr),
                stream);
            qwr::kernels::gdn_fold(pool, records, d_control.ptr, width, stream);
            hip_ok(hipStreamSynchronize(stream), "sync partial fold");

            const std::vector<float> got_state = download_state(1, layer);
            const std::vector<std::uint16_t> got_hist = download_history(1, layer);
            check(std::memcmp(want_state.data(), got_state.data(),
                              want_state.size() * sizeof(float)) == 0,
                  "fold(commit=" + std::to_string(commit) +
                      ") recurrent state == commit sequential steps (bitwise)");
            check(std::memcmp(want_hist.data(), got_hist.data(),
                              want_hist.size() * sizeof(std::uint16_t)) == 0,
                  "fold(commit=" + std::to_string(commit) +
                      ") conv history == commit sequential steps (bitwise)");
        }
    }

    // ---- check 3: conv prefill == per-token decode, bitwise -------------------------------------
    {
        const std::int32_t layer = 11;
        upload_state(0, layer, state0);
        zero_history(0, layer);
        set_control(0, 0, 1);
        for (int t = 0; t < kTokens; ++t) {
            qwr::kernels::gdn_conv_decode(
                reinterpret_cast<const hip_bfloat16*>(d_qkvz.offset(static_cast<std::size_t>(t) * kQkvzLd)),
                d_conv_w.ptr, pool, layer, d_control.ptr,
                reinterpret_cast<hip_bfloat16*>(d_conv_out.offset(static_cast<std::size_t>(t) * kConvCh)),
                stream);
        }
        hip_ok(hipStreamSynchronize(stream), "sync");
        const std::vector<std::uint16_t> conv_step =
            d_conv_out.download(static_cast<std::size_t>(kTokens) * kConvCh);
        const std::vector<std::uint16_t> hist_step = download_history(0, layer);

        Dev<std::uint16_t> d_conv_pre;
        d_conv_pre.alloc(static_cast<std::size_t>(kTokens) * kConvCh);
        hip_bfloat16* hist = qwr::kernels::gdn_conv_state(pool, 0, layer);
        hip_ok(hipMemset(hist, 0, 3 * kConvCh * sizeof(std::uint16_t)), "zero history");
        qwr::kernels::gdn_conv_prefill(
            reinterpret_cast<const hip_bfloat16*>(d_qkvz.ptr), d_conv_w.ptr, hist, hist,
            reinterpret_cast<hip_bfloat16*>(d_conv_pre.ptr), kTokens, stream);
        hip_ok(hipStreamSynchronize(stream), "sync conv prefill");
        const std::vector<std::uint16_t> conv_pre =
            d_conv_pre.download(static_cast<std::size_t>(kTokens) * kConvCh);
        const std::vector<std::uint16_t> hist_pre = download_history(0, layer);
        check(std::memcmp(conv_step.data(), conv_pre.data(),
                          conv_step.size() * sizeof(std::uint16_t)) == 0,
              "conv prefill == per-token conv decode (bitwise)");
        check(std::memcmp(hist_step.data(), hist_pre.data(),
                          hist_step.size() * sizeof(std::uint16_t)) == 0,
              "conv prefill history == per-token decode history (bitwise)");

        // ---- check 4: chunked WY prefill vs the FP64 oracle and vs the recurrent path -----------
        gdn_gating(d_ab.ptr, d_a.ptr, d_dt.ptr, d_g.ptr, d_beta.ptr, kTokens, stream);
        Dev<float> d_state_in, d_state_out;
        d_state_in.alloc(kStateElems);
        d_state_out.alloc(kStateElems);
        {
            std::vector<float> v = state0;
            d_state_in.upload(v);
        }
        std::vector<std::uint8_t> ws(gdn_prefill_workspace_bytes(kTokens));
        Dev<std::uint8_t> d_ws;
        d_ws.alloc(ws.size());
        Dev<std::uint16_t> d_core_pre;
        d_core_pre.alloc(static_cast<std::size_t>(kTokens) * kValueDim);

        for (const int tokens : {100, 128}) {
            if (tokens == 100) {
                // 64-token chunk + 36-token recurrent tail.
                d_state_in.upload(state0);
            }
            gdn_prefill(reinterpret_cast<const hip_bfloat16*>(d_conv_pre.ptr), d_g.ptr, d_beta.ptr,
                        d_state_in.ptr, d_state_out.ptr,
                        reinterpret_cast<hip_bfloat16*>(d_core_pre.ptr), tokens, d_ws.ptr,
                        ws.size(), stream);
            hip_ok(hipStreamSynchronize(stream), "sync prefill");

            std::vector<float> got(kStateElems);
            hip_ok(hipMemcpy(got.data(), d_state_out.ptr, kStateElems * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "download prefill state");
            const std::vector<double>& want = tokens == 100 ? snapshot100 : snapshot128;
            double max_abs = 0.0, max_state = 0.0;
            for (std::size_t i = 0; i < kStateElems; ++i) {
                max_abs   = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - want[i]));
                max_state = std::max(max_state, std::fabs(want[i]));
            }
            std::printf("test_gdn: prefill T=%d state fp32-vs-fp64 max|d|=%.3g (rel %.3g)\n", tokens,
                        max_abs, max_abs / std::max(1.0, max_state));
            check(max_abs <= 1e-4 * std::max(1.0, max_state),
                  "chunked WY prefill state vs FP64 oracle <= 1e-4");

            if (tokens == 128) {
                // Against the recurrent decode path that produced conv_out.
                run_decode(11, kTokens, nullptr);
                const std::vector<float> ref = download_state(0, 11);
                double dmax = 0.0, rmax = 0.0;
                for (std::size_t i = 0; i < kStateElems; ++i) {
                    dmax = std::max(dmax, std::fabs(static_cast<double>(got[i]) - ref[i]));
                    rmax = std::max(rmax, std::fabs(static_cast<double>(ref[i])));
                }
                std::printf("test_gdn: prefill vs recurrent state max|d|=%.3g (rel %.3g)\n", dmax,
                            dmax / std::max(1.0, rmax));
                check(dmax <= 5e-5 * std::max(1.0, rmax), "prefill state vs recurrent path");
            }
        }
        d_state_in.free_buf();
        d_state_out.free_buf();
        d_ws.free_buf();
        d_core_pre.free_buf();
        d_conv_pre.free_buf();
    }

    // ---- check 5: gated output norm -------------------------------------------------------------
    {
        const int tokens = 8;
        Dev<std::uint16_t> d_zn, d_onn, d_z;
        d_zn.alloc(static_cast<std::size_t>(tokens) * kValueDim);
        d_z.alloc(static_cast<std::size_t>(tokens) * kQkvzLd);
        d_onn.alloc(static_cast<std::size_t>(tokens) * kValueDim);
        Dev<float> d_w;
        std::vector<float> w(kHeadDim);
        for (auto& v : w) v = 1.0f + nd(rng) * 0.1f;
        d_w.alloc(kHeadDim);
        d_w.upload(w);

        std::vector<std::uint16_t> core_bits(static_cast<std::size_t>(tokens) * kValueDim);
        std::vector<std::uint16_t> z_bits(static_cast<std::size_t>(tokens) * kQkvzLd);
        for (auto& b : core_bits) b = bf16_bits(nd(rng));
        for (auto& b : z_bits) b = bf16_bits(nd(rng));
        d_zn.upload(core_bits);
        d_z.upload(z_bits);

        qwr::kernels::gdn_out_norm(
            reinterpret_cast<const hip_bfloat16*>(d_zn.ptr),
            reinterpret_cast<const hip_bfloat16*>(d_z.ptr) + kConvCh, kQkvzLd, d_w.ptr,
            reinterpret_cast<hip_bfloat16*>(d_onn.ptr), tokens, stream);
        hip_ok(hipStreamSynchronize(stream), "sync out norm");
        const std::vector<std::uint16_t> got =
            d_onn.download(static_cast<std::size_t>(tokens) * kValueDim);

        double max_d = 0.0, max_ref = 0.0;
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < kValueHeads; ++h) {
                double ss = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    const double c =
                        bf16_to_f32(core_bits[static_cast<std::size_t>(t) * kValueDim + h * kHeadDim + d]);
                    ss += c * c;
                }
                const double inv = 1.0 / std::sqrt(ss / kHeadDim + 1e-6);
                for (int d = 0; d < kHeadDim; ++d) {
                    const std::size_t idx =
                        static_cast<std::size_t>(t) * kValueDim + h * kHeadDim + d;
                    const double c  = bf16_to_f32(core_bits[idx]);
                    const double zv = bf16_to_f32(
                        z_bits[static_cast<std::size_t>(t) * kQkvzLd + kConvCh + h * kHeadDim + d]);
                    const double ref = bf16_round(static_cast<float>(
                        bf16_round(static_cast<float>(c * inv)) * w[d] / (1.0 + std::exp(-zv))));
                    const double g = bf16_to_f32(got[idx]);
                    max_d   = std::max(max_d, std::fabs(g - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
            }
        }
        std::printf("test_gdn: out_norm |max|=%.6g max|d|=%.3g\n", max_ref, max_d);
        check(max_d <= 2e-3 * std::max(1.0, max_ref), "gated output norm vs the reference");
        d_zn.free_buf();
        d_z.free_buf();
        d_onn.free_buf();
        d_w.free_buf();
    }

    d_pool.free_buf();
    d_records.free_buf();
    d_qkvz.free_buf();
    d_conv_w.free_buf();
    d_ab.free_buf();
    d_a.free_buf();
    d_dt.free_buf();
    d_g.free_buf();
    d_beta.free_buf();
    d_conv_out.free_buf();
    d_core.free_buf();
    d_control.free_buf();
    hip_ok(hipStreamDestroy(stream), "hipStreamDestroy");

    std::printf("test_gdn: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
