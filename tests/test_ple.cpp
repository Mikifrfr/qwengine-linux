// PLE verification: IQ4_NL engram-row dequantization (bitwise against ggml's codebook), the
// 3-norm + sigmoid gate + dilated conv mixer against an FP64 oracle, the record/fold pair against
// a committed run (bitwise), and chunked-vs-single-shot conv history (bitwise).

#include "core/model_dims.h"
#include "kernels/ple/ple.h"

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

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp        = (h >> 10) & 0x1fu;
    std::uint32_t mant       = h & 0x3ffu;
    std::uint32_t bits       = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            std::uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

const std::int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};

template <class T>
struct Dev {
    T* ptr            = nullptr;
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
};

constexpr int kHidden      = qwr::dims::kHidden;
constexpr int kStreams     = qwr::dims::kStreams;
constexpr int kStreamHidden = qwr::dims::kStreamHidden;
constexpr int kHeads       = qwr::dims::kPleHeads;
constexpr int kHeadDim     = qwr::dims::kPleHeadDim;
constexpr int kRowBytes    = qwr::dims::kPleRowBytes;
constexpr int kTokenRaw    = kHeads * kRowBytes;
constexpr int kConvState   = qwr::dims::kPleConvState;
constexpr int kConvTaps    = qwr::dims::kPleConvTaps;
constexpr int kConvDilation = qwr::dims::kPleConvDilation;

}  // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("test_ple: no HIP device, SKIP\n");
        return 0;
    }
    hip_ok(hipSetDevice(0), "hipSetDevice");
    hipStream_t stream = nullptr;
    hip_ok(hipStreamCreate(&stream), "hipStreamCreate");

    std::mt19937 rng(0x5eed1234u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- 1. IQ4_NL engram-row dequantization --------------------------------------------------
    {
        constexpr int kTokens = 4;
        std::vector<std::uint8_t> rows(static_cast<std::size_t>(kTokens) * kTokenRaw);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            rows[i] = static_cast<std::uint8_t>(rng() & 0xffu);
        }
        // Plausible fp16 block scales (2^-9 .. 2^-4) in the first 2 bytes of each 18 B block.
        for (int t = 0; t < kTokens; ++t) {
            for (int head = 0; head < kHeads; ++head) {
                for (int blk = 0; blk < 4; ++blk) {
                    const float d  = std::ldexp(1.0f, -9 + (rng() % 5));
                    const std::uint16_t h = static_cast<std::uint16_t>(
                        ((static_cast<std::uint32_t>(std::ilogb(d) + 15) & 0x1fu) << 10));
                    std::uint8_t* p =
                        rows.data() + static_cast<std::size_t>(t) * kTokenRaw + head * kRowBytes +
                        blk * 18;
                    p[0] = static_cast<std::uint8_t>(h & 0xffu);
                    p[1] = static_cast<std::uint8_t>(h >> 8);
                }
            }
        }

        // Host-mapped source buffer, like the shard-2 engram gather target.
        void* mapped = nullptr;
        hip_ok(hipHostMalloc(&mapped, rows.size()), "hipHostMalloc");
        std::memcpy(mapped, rows.data(), rows.size());

        Dev<std::uint16_t> d_E;
        d_E.alloc(static_cast<std::size_t>(kTokens) * kHidden);
        ple_dequant(static_cast<const std::uint8_t*>(mapped), kTokens, 1.0f,
                    reinterpret_cast<hip_bfloat16*>(d_E.ptr), stream);
        hip_ok(hipStreamSynchronize(stream), "sync dequant");
        const std::vector<std::uint16_t> got = d_E.download(static_cast<std::size_t>(kTokens) * kHidden);

        std::size_t mismatches = 0;
        std::vector<std::uint16_t> want(got.size());
        for (int t = 0; t < kTokens; ++t) {
            for (int head = 0; head < kHeads; ++head) {
                for (int blk = 0; blk < 4; ++blk) {
                    const std::uint8_t* p =
                        rows.data() + static_cast<std::size_t>(t) * kTokenRaw + head * kRowBytes +
                        blk * 18;
                    const float d = f16_to_f32(static_cast<std::uint16_t>(
                        static_cast<std::uint16_t>(p[0]) |
                        (static_cast<std::uint16_t>(p[1]) << 8)));
                    for (int hi = 0; hi < 2; ++hi) {
                        for (int j = 0; j < 16; ++j) {
                            const int code = hi == 0 ? (p[2 + j] & 0x0f) : (p[2 + j] >> 4);
                            const float v  = static_cast<float>(kIq4Nl[code]) * d;
                            const std::size_t idx = static_cast<std::size_t>(t) * kHidden +
                                                    head * kHeadDim + blk * 32 + hi * 16 + j;
                            want[idx] = bf16_bits(v);
                        }
                    }
                }
            }
        }
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != want[i]) ++mismatches;
        }
        std::printf("test_ple: IQ4_NL dequant mismatches = %zu / %zu\n", mismatches, got.size());
        check(mismatches == 0, "IQ4_NL engram row dequant matches ggml bit for bit");
        (void)hipHostFree(mapped);
        d_E.free_buf();
    }

    // ---- 2. ple_mix vs the FP64 oracle --------------------------------------------------------
    constexpr int kTokens = 16;
    std::vector<float> X(static_cast<std::size_t>(kTokens) * kStreamHidden);
    for (auto& v : X) v = nd(rng);
    std::vector<std::uint16_t> K_bits(static_cast<std::size_t>(kTokens) * kStreamHidden);
    std::vector<std::uint16_t> V_bits(static_cast<std::size_t>(kTokens) * kHidden);
    for (auto& b : K_bits) b = bf16_bits(nd(rng));
    for (auto& b : V_bits) b = bf16_bits(nd(rng) * 0.8f);
    std::vector<float> norm_key(kStreamHidden), norm_query(kStreamHidden), norm_conv(kStreamHidden);
    for (auto& v : norm_key) v = 1.0f + nd(rng) * 0.1f;
    for (auto& v : norm_query) v = 1.0f + nd(rng) * 0.1f;
    for (auto& v : norm_conv) v = 1.0f + nd(rng) * 0.1f;
    std::vector<float> conv_w(static_cast<std::size_t>(kStreamHidden) * kConvTaps);
    for (auto& v : conv_w) v = nd(rng) * 0.5f;

    std::vector<std::uint16_t> hist0(static_cast<std::size_t>(kConvState) * kStreamHidden);
    for (auto& b : hist0) b = bf16_bits(nd(rng) * 0.5f);

    Dev<float> d_X;
    d_X.alloc(X.size());
    Dev<std::uint16_t> d_K, d_V;
    d_K.alloc(K_bits.size());
    d_V.alloc(V_bits.size());
    Dev<float> d_nk, d_nq, d_nc, d_cw;
    d_nk.alloc(kStreamHidden);
    d_nq.alloc(kStreamHidden);
    d_nc.alloc(kStreamHidden);
    d_cw.alloc(conv_w.size());
    Dev<std::uint16_t> d_conv_state, d_c_record;
    d_conv_state.alloc(static_cast<std::size_t>(kConvState) * kStreamHidden);
    d_c_record.alloc(static_cast<std::size_t>(kTokens) * kStreamHidden);
    Dev<float> d_ws;
    d_ws.alloc(ple_mix_workspace_bytes(kTokens) / sizeof(float) + 1);

    PleMixWeights w{};
    w.norm_key    = d_nk.ptr;
    w.norm_query  = d_nq.ptr;
    w.norm_conv   = d_nc.ptr;
    w.conv_weight = d_cw.ptr;

    d_X.upload(X);
    d_K.upload(K_bits);
    d_V.upload(V_bits);
    d_nk.upload(norm_key);
    d_nq.upload(norm_query);
    d_nc.upload(norm_conv);
    d_cw.upload(conv_w);

    auto run_mix = [&](int tokens, bool commit) {
        ple_mix(d_X.ptr, reinterpret_cast<const hip_bfloat16*>(d_K.ptr),
                reinterpret_cast<const hip_bfloat16*>(d_V.ptr), w,
                reinterpret_cast<hip_bfloat16*>(d_conv_state.ptr),
                reinterpret_cast<hip_bfloat16*>(d_c_record.ptr), tokens, commit, d_ws.ptr,
                d_ws.count * sizeof(float), stream);
        hip_ok(hipStreamSynchronize(stream), "sync mix");
    };
    d_conv_state.upload(hist0);
    run_mix(8, false);
    const std::vector<float> X_got = d_X.download(X.size());
    std::vector<double> X_ref(X.begin(), X.end());
    std::vector<double> gvv(X.size(), 0.0);
    std::vector<double> c(X.size(), 0.0);
    {
        for (int t = 0; t < kTokens; ++t) {
            for (int s = 0; s < kStreams; ++s) {
                const std::size_t base = static_cast<std::size_t>(t) * kStreamHidden + s * kHidden;
                double sk = 0.0, sx = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    const double kv = bf16_to_f32(K_bits[base + d]);
                    sk += kv * kv;
                    sx += X_ref[base + d] * X_ref[base + d];
                }
                const double rk = 1.0 / std::sqrt(sk / kHidden + 1e-6);
                const double rx = 1.0 / std::sqrt(sx / kHidden + 1e-6);
                double dot = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    const double kn =
                        bf16_round(static_cast<float>(bf16_to_f32(K_bits[base + d]) * rk * norm_key[s * kHidden + d]));
                    const double qn = bf16_round(static_cast<float>(X_ref[base + d] * rx * norm_query[s * kHidden + d]));
                    dot += kn * qn;
                }
                double g = dot / std::sqrt(2048.0);
                g = g == 0.0 ? 0.0 : std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6)), g);
                const double sig = 1.0 / (1.0 + std::exp(-g));
                double sg = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    const double gv = bf16_round(static_cast<float>(
                        sig * bf16_to_f32(V_bits[static_cast<std::size_t>(t) * kHidden + d])));
                    gvv[base + d] = gv;
                    sg += gv * gv;
                }
                const double rc = 1.0 / std::sqrt(sg / kHidden + 1e-6);
                for (int d = 0; d < kHidden; ++d) {
                    c[base + d] = bf16_round(static_cast<float>(gvv[base + d] * rc * norm_conv[s * kHidden + d]));
                }
            }
        }
        for (int t = 0; t < kTokens; ++t) {
            for (int s = 0; s < kStreams; ++s) {
                const std::size_t base = static_cast<std::size_t>(t) * kStreamHidden + s * kHidden;
                const std::size_t chan = static_cast<std::size_t>(s) * kHidden;
                for (int d = 0; d < kHidden; ++d) {
                    const std::size_t ch = base + d;
                    const std::size_t cc = chan + d;
                    double acc           = 0.0;
                    for (int j = 0; j < kConvTaps; ++j) {
                        const int p = t - kConvState + j * kConvDilation;
                        const double cv =
                            p >= 0 ? c[static_cast<std::size_t>(p) * kStreamHidden + cc]
                                   : static_cast<double>(bf16_to_f32(
                                         hist0[(kConvState + p) * kStreamHidden + cc]));
                        acc += static_cast<double>(conv_w[cc * kConvTaps + j]) * cv;
                    }
                    const double act = acc / (1.0 + std::exp(-acc));
                    X_ref[ch] += gvv[ch] + act;
                }
            }
        }
    }
    {
        double max_d = 0.0, max_v = 0.0;
        std::size_t within = 0;
        const std::size_t kCmp = static_cast<std::size_t>(8) * kStreamHidden;
        for (std::size_t i = 0; i < kCmp; ++i) {
            const double diff = std::fabs(static_cast<double>(X_got[i]) - X_ref[i]);
            max_d             = std::max(max_d, diff);
            max_v             = std::max(max_v, std::fabs(X_ref[i]));
            if (diff <= 1e-5 * std::max(1.0, std::fabs(X_ref[i]))) ++within;
        }
        const double frac = static_cast<double>(within) / static_cast<double>(kCmp);
        std::printf("test_ple: mix |max|=%.6g max|d|=%.3g, %.6f within 1e-5\n", max_v, max_d, frac);
        // bf16 intermediates: an occasional 1-ulp tie flip is expected where the FP64 gate lands
        // exactly on a rounding boundary, so the strict bound is a bf16 ulp plus a coverage floor.
        check(max_d <= 1e-2 * std::max(1.0, max_v), "PLE mix vs FP64 oracle (bf16 intermediate ulp)");
        check(frac >= 0.999, "PLE mix: >= 99.9% of elements within 1e-5 of the FP64 oracle");
    }

    // ---- 3. record + fold == the committed run, bitwise ---------------------------------------
    {
        Dev<std::uint16_t> d_cs_fold, d_c_record2;
        d_cs_fold.alloc(static_cast<std::size_t>(kConvState) * kStreamHidden);
        d_c_record2.alloc(static_cast<std::size_t>(kTokens) * kStreamHidden);
        Dev<std::int32_t> d_commit;
        d_commit.alloc(1);

        // Reference for the 8-token commit: a single commit-state call over 8 tokens.
        d_X.upload(X);
        d_conv_state.upload(hist0);
        run_mix(8, true);
        const std::vector<std::uint16_t> hist_ref8 = d_conv_state.download(d_conv_state.count);

        // Record path: 8 tokens without touching the state, then fold(commit = 8).
        d_X.upload(X);
        d_cs_fold.upload(hist0);
        ple_mix(d_X.ptr, reinterpret_cast<const hip_bfloat16*>(d_K.ptr),
                reinterpret_cast<const hip_bfloat16*>(d_V.ptr), w,
                reinterpret_cast<hip_bfloat16*>(d_cs_fold.ptr),
                reinterpret_cast<hip_bfloat16*>(d_c_record2.ptr), 8, false, d_ws.ptr,
                d_ws.count * sizeof(float), stream);
        {
            std::vector<std::int32_t> n{8};
            d_commit.upload(n);
        }
        ple_fold(reinterpret_cast<hip_bfloat16*>(d_cs_fold.ptr),
                 reinterpret_cast<const hip_bfloat16*>(d_c_record2.ptr), d_commit.ptr, 8, stream);
        hip_ok(hipStreamSynchronize(stream), "sync fold");
        const std::vector<std::uint16_t> hist_fold = d_cs_fold.download(d_cs_fold.count);
        check(std::memcmp(hist_ref8.data(), hist_fold.data(),
                          hist_ref8.size() * sizeof(std::uint16_t)) == 0,
              "ple_fold(commit=8) conv history == committed 8-token run (bitwise)");

        // clamp: commit beyond the record width must equal the full commit.
        {
            std::vector<std::int32_t> n{99};
            d_commit.upload(n);
            d_cs_fold.upload(hist0);
            ple_fold(reinterpret_cast<hip_bfloat16*>(d_cs_fold.ptr),
                     reinterpret_cast<const hip_bfloat16*>(d_c_record2.ptr), d_commit.ptr, 8,
                     stream);
            hip_ok(hipStreamSynchronize(stream), "sync fold clamp");
            const std::vector<std::uint16_t> clamped = d_cs_fold.download(d_cs_fold.count);
            check(std::memcmp(hist_ref8.data(), clamped.data(),
                              hist_ref8.size() * sizeof(std::uint16_t)) == 0,
                  "ple_fold clamps n_commit to max_commit (bitwise)");
        }

        // commit = 0 leaves the history untouched.
        {
            std::vector<std::int32_t> n{0};
            d_commit.upload(n);
            d_cs_fold.upload(hist0);
            ple_fold(reinterpret_cast<hip_bfloat16*>(d_cs_fold.ptr),
                     reinterpret_cast<const hip_bfloat16*>(d_c_record2.ptr), d_commit.ptr, 8,
                     stream);
            hip_ok(hipStreamSynchronize(stream), "sync fold zero");
            const std::vector<std::uint16_t> untouched = d_cs_fold.download(d_cs_fold.count);
            check(std::memcmp(hist0.data(), untouched.data(),
                              hist0.size() * sizeof(std::uint16_t)) == 0,
                  "ple_fold(commit=0) leaves the conv history untouched (bitwise)");
        }
        d_cs_fold.free_buf();
        d_c_record2.free_buf();
        d_commit.free_buf();
    }

    // ---- 4. chunked == single shot, bitwise ----------------------------------------------------
    {
        // 16 tokens in one call, then two 8-token calls with the same X/K/V (second call's rows
        // start at token 8), which must reproduce the same X and conv history exactly.
        d_X.upload(X);
        d_conv_state.upload(hist0);
        run_mix(kTokens, true);
        const std::vector<float> X_shot = d_X.download(X.size());
        const std::vector<std::uint16_t> hist_shot = d_conv_state.download(d_conv_state.count);

        d_X.upload(X);
        d_conv_state.upload(hist0);
        run_mix(8, true);
        ple_mix(d_X.ptr + static_cast<std::size_t>(8) * kStreamHidden,
                reinterpret_cast<const hip_bfloat16*>(d_K.ptr) + static_cast<std::size_t>(8) * kStreamHidden,
                reinterpret_cast<const hip_bfloat16*>(d_V.ptr) + static_cast<std::size_t>(8) * kHidden,
                w, reinterpret_cast<hip_bfloat16*>(d_conv_state.ptr),
                reinterpret_cast<hip_bfloat16*>(d_c_record.ptr), 8, true, d_ws.ptr,
                d_ws.count * sizeof(float), stream);
        hip_ok(hipStreamSynchronize(stream), "sync chunked mix");
        const std::vector<float> X_chunk = d_X.download(X.size());
        const std::vector<std::uint16_t> hist_chunk = d_conv_state.download(d_conv_state.count);

        for (std::size_t i = 0; i < X_shot.size(); ++i) {
            if (X_shot[i] != X_chunk[i]) {
                std::printf("FAIL: chunked PLE X differs at %zu (%.9g vs %.9g)\n", i,
                            static_cast<double>(X_shot[i]), static_cast<double>(X_chunk[i]));
                break;
            }
        }
        check(std::memcmp(X_shot.data(), X_chunk.data(), X_shot.size() * sizeof(float)) == 0,
              "PLE mix is bitwise invariant to 8+8 chunking");
        check(std::memcmp(hist_shot.data(), hist_chunk.data(),
                          hist_shot.size() * sizeof(std::uint16_t)) == 0,
              "PLE conv history is bitwise invariant to 8+8 chunking");
    }

    // ---- 5. ple_reset --------------------------------------------------------------------------
    {
        d_conv_state.upload(hist0);
        ple_reset(reinterpret_cast<hip_bfloat16*>(d_conv_state.ptr), stream);
        hip_ok(hipStreamSynchronize(stream), "sync reset");
        const std::vector<std::uint16_t> zeroed = d_conv_state.download(d_conv_state.count);
        std::size_t nonzero = 0;
        for (auto b : zeroed) nonzero += (b != 0);
        check(nonzero == 0, "ple_reset zeroes the conv history");
    }

    d_X.free_buf();
    d_K.free_buf();
    d_V.free_buf();
    d_nk.free_buf();
    d_nq.free_buf();
    d_nc.free_buf();
    d_cw.free_buf();
    d_conv_state.free_buf();
    d_c_record.free_buf();
    d_ws.free_buf();
    hip_ok(hipStreamDestroy(stream), "hipStreamDestroy");

    std::printf("test_ple: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::printf("FAIL: test_ple threw: %s\n", e.what());
    return 1;
}
