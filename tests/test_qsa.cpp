// QR5 acceptance tests: Q4_0 paged KV cache plan, sparse QSA attention vs an FP64 CPU oracle,
// exact top-512 indexer selection, bit-exact hot-KV vs cold-KV logits, and the MTP / loop ops.
//
// Everything here is checked against an independent host implementation of the same math:
//   * the attention oracle dequantizes the cache bytes the kernel wrote and sums in double;
//   * the indexer reference accumulates in the same FP32 order as the kernel, so the selected
//     index sets must match exactly (bit-for-bit scores);
//   * the hot/cold comparison requires bit-identical outputs, not a tolerance.
#include "kernels/dflash/dflash.h"
#include "kernels/loop/loop_ops.h"
#include "kernels/mtp/mtp.h"
#include "kernels/qsa/qsa.h"
#include "model/kv_cache.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qwr::KvFormat;
using qwr::KvPlan;
using qwr::kernels::qsa_bf16;
namespace qsa = qwr::kernels;
namespace k   = qwr::kernels;

int g_failures = 0;

void require(bool condition, std::string_view what) {
    if (condition) return;
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
}

template <class A, class B>
void require_eq(const A& got, const B& want, std::string_view what) {
    if (got == want) return;
    std::cerr << "FAIL: " << what << ": got " << got << ", expected " << want << '\n';
    ++g_failures;
}

void require_le(double got, double limit, std::string_view what) {
    if (got <= limit) return;
    std::cerr << "FAIL: " << what << ": got " << got << ", limit " << limit << '\n';
    ++g_failures;
}

void set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr && value[0] != '\0') {
        (void)setenv(name, value, 1);
    } else {
        (void)unsetenv(name);
    }
#endif
}

void check_hip(hipError_t err, const char* what) {
    if (err == hipSuccess) return;
    std::cerr << "FAIL: " << what << ": " << hipGetErrorString(err) << '\n';
    std::exit(1);
}

// ---------------------------------------------------------------------------------------------
// Host BF16 / FP16 helpers.
// ---------------------------------------------------------------------------------------------
std::uint16_t bf16_bits(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

float bf16_value(qsa_bf16 value) { return bf16_value(value.data); }

std::uint16_t half_bits(float value) {
    const __half h = __float2half_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float half_value(std::uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

std::vector<qsa_bf16> to_bf16(const std::vector<float>& values) {
    std::vector<qsa_bf16> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) out[i].data = bf16_bits(values[i]);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Deterministic random data.
// ---------------------------------------------------------------------------------------------
struct Rng {
    std::mt19937 state{0x5151u};

    float uniform(float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        return dist(state);
    }
    void fill(std::vector<float>& values, float lo = -1.0f, float hi = 1.0f) {
        for (float& value : values) value = uniform(lo, hi);
    }
};

// ---------------------------------------------------------------------------------------------
// Device buffers and stream.
// ---------------------------------------------------------------------------------------------
struct DevBuffer {
    void* p           = nullptr;
    std::size_t bytes = 0;

    explicit DevBuffer(std::size_t size) : bytes(size) {
        check_hip(hipMalloc(&p, size == 0 ? 1 : size), "hipMalloc");
    }
    ~DevBuffer() {
        if (p != nullptr) (void)hipFree(p);
    }
    DevBuffer(const DevBuffer&)            = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;

    template <class T>
    T* as() {
        return static_cast<T*>(p);
    }
    void upload(const void* source, std::size_t size) {
        check_hip(hipMemcpy(p, source, size, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }
    void download(void* destination, std::size_t size) const {
        check_hip(hipMemcpy(destination, p, size, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }
};

struct Stream {
    hipStream_t stream = nullptr;
    Stream() { check_hip(hipStreamCreate(&stream), "hipStreamCreate"); }
    ~Stream() {
        if (stream != nullptr) (void)hipStreamDestroy(stream);
    }
    void sync() const { check_hip(hipStreamSynchronize(stream), "hipStreamSynchronize"); }
};

// ---------------------------------------------------------------------------------------------
// Host side of the KV byte layout (identical to qsa_common.cuh).
// ---------------------------------------------------------------------------------------------
constexpr int kPageTokens = 64;
constexpr int kRowBytes   = 144;

const std::uint8_t* plane_row(const std::vector<std::uint8_t>& plane, int kv_head, int position) {
    const int page = position / kPageTokens;
    const int off  = position % kPageTokens;
    return plane.data() + static_cast<std::size_t>(page * 2 + kv_head) * kPageTokens * kRowBytes +
           static_cast<std::size_t>(off) * kRowBytes;
}

void dequant_q4_0_row(const std::uint8_t* row, float (&out)[256]) {
    for (int block = 0; block < 8; ++block) {
        const std::uint8_t* base = row + block * 18;
        std::uint16_t scale_bits;
        std::memcpy(&scale_bits, base, sizeof(scale_bits));
        const float scale = half_value(scale_bits);
        for (int j = 0; j < 16; ++j) {
            const int packed = base[2 + j];
            out[block * 32 + j]      = static_cast<float>((packed & 0x0f) - 8) * scale;
            out[block * 32 + j + 16] = static_cast<float>(((packed >> 4) & 0x0f) - 8) * scale;
        }
    }
}

// GGML quantize_row_q4_0_ref for one 256-wide row (8 blocks), without the Hadamard rotation.
// The (|x|, x) total order matches the kernel's wave reduction on an exact magnitude tie.
void quantize_q4_0_reference(const float (&source)[256], std::uint8_t (&out)[kRowBytes]) {
    for (int block = 0; block < 8; ++block) {
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float value = source[block * 32 + j];
            const float ax    = std::fabs(value);
            if (ax > amax || (ax == amax && value > vmax)) {
                amax = ax;
                vmax = value;
            }
        }
        (void)amax;
        const float d  = vmax / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const std::uint16_t scale = half_bits(d);
        out[block * 18]     = static_cast<std::uint8_t>(scale & 0xff);
        out[block * 18 + 1] = static_cast<std::uint8_t>(scale >> 8);
        for (int j = 0; j < 16; ++j) {
            const float x0 = source[block * 32 + j] * id;
            const float x1 = source[block * 32 + j + 16] * id;
            const int xi0  = std::min(15, static_cast<int>(x0 + 8.5f));
            const int xi1  = std::min(15, static_cast<int>(x1 + 8.5f));
            out[block * 18 + 2 + j] = static_cast<std::uint8_t>(xi0 | (xi1 << 4));
        }
    }
}

struct KeyListHost {
    std::vector<int> positions;
};

KeyListHost key_list_host(int position, int count, const std::int32_t* selected) {
    KeyListHost list;
    const int nb = (position + 1) / 4;
    if (nb <= 512) {
        list.positions.resize(static_cast<std::size_t>(position + 1));
        std::iota(list.positions.begin(), list.positions.end(), 0);
        return list;
    }
    const int selected_keys = count * 4;
    const int tail_start    = nb * 4;
    list.positions.reserve(static_cast<std::size_t>(selected_keys + position + 1 - tail_start));
    for (int i = 0; i < selected_keys; ++i) {
        list.positions.push_back(selected[i >> 2] * 4 + (i & 3));
    }
    for (int p = tail_start; p <= position; ++p) list.positions.push_back(p);
    return list;
}

double rel_rms(const std::vector<float>& got, const std::vector<double>& want) {
    double error = 0.0;
    double scale = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double diff = static_cast<double>(got[i]) - want[i];
        error += diff * diff;
        scale += want[i] * want[i];
    }
    if (scale == 0.0) return error == 0.0 ? 0.0 : INFINITY;
    return std::sqrt(error / scale);
}

// =============================================================================================
// 1. Plan arithmetic: 64K / 131K / 256K under the 14.5 GiB budget, the cold spill, the downgrade.
// =============================================================================================
void test_kv_plan() {
    using namespace qwr::model;
    KvPlanRequest base;
    base.free_vram_bytes = 15872ull << 20;  // 15.5 GiB free on a 16 GiB card after boot
    base.weights_bytes   = 11074ull << 20;
    base.dflash_bytes    = 411ull << 20;
    base.gdn_bytes       = 133ull << 20;
    base.workspace_bytes = 128ull << 20;

    struct Row {
        std::uint32_t ctx;
        std::uint64_t kv_mib;
        std::uint64_t indexer_mib;
    };
    const Row rows[3] = {{65536, 360, 40}, {131072, 720, 80}, {262144, 1440, 160}};
    for (const Row& row : rows) {
        KvPlanRequest request   = base;
        request.capacity_tokens = row.ctx;
        request.hot_tokens      = 65536;  // the default; must not force a spill when all fits
        const KvPlan plan       = negotiate_kv_plan(request);
        require(plan.format == KvFormat::Q4_0, "plan: Q4_0 for the default path");
        require_eq<std::uint64_t>(static_cast<std::uint64_t>(plan.hot_tokens), row.ctx,
                                  "plan: whole context hot");
        require_eq(plan.cold_tokens, 0, "plan: no cold tier when the context fits");
        const std::uint64_t kv      = static_cast<std::uint64_t>(10) * row.ctx * 576;
        const std::uint64_t indexer = kv_indexer_bytes(10, row.ctx);
        require_eq<std::uint64_t>(plan.vram_bytes, kv + indexer, "plan: KV + indexer VRAM bytes");
        require_eq<std::uint64_t>(kv >> 20, row.kv_mib, "plan: KV MiB matches blueprint 2.4");
        require_eq<std::uint64_t>((indexer + ((1ull << 20) / 2)) >> 20, row.indexer_mib,
                                  "plan: indexer MiB matches blueprint 2.4");
        require(plan.vram_bytes <= (14464ull << 20), "plan: fits the 14.5 GiB budget");
    }

    // Forced cold tier at 256K: 65,536 hot tokens + 196,608 cold tokens.
    {
        KvPlanRequest request   = base;
        request.capacity_tokens = 262144;
        request.hot_tokens      = 65536;
        request.force_cold      = true;
        const KvPlan plan       = negotiate_kv_plan(request);
        require_eq(plan.hot_tokens, 65536, "plan: forced cold hot window");
        require_eq(plan.cold_tokens, 262144 - 65536, "plan: forced cold cold window");
        require_eq<std::uint64_t>(plan.host_bytes, 1080ull << 20, "plan: cold tier is 1080 MiB");
    }

    // A tight budget spills the leading pages instead of failing.
    {
        KvPlanRequest request   = base;
        request.free_vram_bytes = base.weights_bytes + base.dflash_bytes + base.gdn_bytes +
                                  base.workspace_bytes + (300ull << 20) + (1536ull << 20) +
                                  (1000ull << 20);
        request.capacity_tokens = 262144;
        const KvPlan plan       = negotiate_kv_plan(request);
        require_eq(static_cast<int>(plan.format), static_cast<int>(KvFormat::Q4_0), "plan: tight budget keeps Q4_0");
        require(plan.cold_tokens > 0, "plan: tight budget spills to the cold tier");
        require(plan.vram_bytes <= (1000ull << 20), "plan: spilled plan fits the budget");
        require_eq(plan.hot_tokens + plan.cold_tokens, 262144, "plan: hot + cold == capacity");
    }

    // K8V8 at 256K under a tight budget is downgraded to Q4_0 (blueprint 2.4 rule).
    {
        KvPlanRequest request   = base;
        request.free_vram_bytes = base.weights_bytes + base.dflash_bytes + base.gdn_bytes +
                                  base.workspace_bytes + (300ull << 20) + (1536ull << 20) +
                                  (1000ull << 20);
        request.capacity_tokens = 262144;
        request.format          = KvFormat::K8V8;
        const KvPlan plan       = negotiate_kv_plan(request);
        require_eq(static_cast<int>(plan.format), static_cast<int>(KvFormat::Q4_0), "plan: K8V8 downgraded when it does not fit");
    }

    // Cold explicitly disabled and infeasible: StartupError, not a silent downgrade.
    {
        KvPlanRequest request   = base;
        request.free_vram_bytes = base.weights_bytes + base.desktop_reserve_bytes +
                                  base.module_reserve_bytes + (64ull << 20);
        request.capacity_tokens = 262144;
        request.cold_allowed    = false;
        bool threw              = false;
        try {
            (void)negotiate_kv_plan(request);
        } catch (const qwr::StartupError&) {
            threw = true;
        }
        require(threw, "plan: infeasible all-hot budget throws StartupError");
    }
}

// Fixed normalized Sylvester H256 (the optional K/V rotation), in double.
void hadamard_d256(std::vector<double>& v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a  = v[static_cast<std::size_t>(i + j)];
                const double b  = v[static_cast<std::size_t>(i + j + len)];
                v[static_cast<std::size_t>(i + j)]       = a + b;
                v[static_cast<std::size_t>(i + j + len)] = a - b;
            }
        }
    }
    for (double& x : v) x *= 1.0 / 16.0;
}

// =============================================================================================
// 2. Q4_0 packing: 576 B/token/layer, exact GGML block bytes, bounded error with Hadamard.
// =============================================================================================
void test_kv_append() {
    const std::int32_t tokens = 8;
    Rng rng;

    std::vector<float> kf(static_cast<std::size_t>(tokens) * 512);
    std::vector<float> vf(static_cast<std::size_t>(tokens) * 512);
    rng.fill(kf);
    rng.fill(vf);
    const std::vector<qsa_bf16> kb = to_bf16(kf);
    const std::vector<qsa_bf16> vb = to_bf16(vf);
    std::vector<std::int32_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), 0);

    for (int hadamard = 0; hadamard < 2; ++hadamard) {
        qwr::model::KvCacheOptions options;
        options.format          = KvFormat::Q4_0;
        options.capacity_tokens = 128;
        options.layers          = 1;
        options.cold_kv         = 0;
        options.hadamard        = hadamard != 0;
        qwr::model::KvCache cache(options);
        require_eq<std::size_t>(static_cast<std::size_t>(cache.hot_pages()), std::size_t{2},
                                "kv append: 128 tokens = 2 pages");
        require_eq<std::size_t>(cache.vram_bytes() - qsa::indexer_state_bytes(128),
                                static_cast<std::size_t>(128) * 576,
                                "kv append: 576 B/token/layer of K+V");

        DevBuffer k_dev(kb.size() * sizeof(qsa_bf16));
        DevBuffer v_dev(vb.size() * sizeof(qsa_bf16));
        DevBuffer pos_dev(positions.size() * sizeof(std::int32_t));
        k_dev.upload(kb.data(), kb.size() * sizeof(qsa_bf16));
        v_dev.upload(vb.data(), vb.size() * sizeof(qsa_bf16));
        pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));

        Stream stream;
        qsa::qsa_kv_append(cache.layer_view(0), k_dev.as<qsa_bf16>(), v_dev.as<qsa_bf16>(), 512,
                           pos_dev.as<std::int32_t>(), tokens, stream.stream);
        stream.sync();

        std::vector<std::uint8_t> kplane(static_cast<std::size_t>(2) * kPageTokens * kRowBytes);
        std::vector<std::uint8_t> vplane(kplane.size());
        check_hip(hipMemcpy(kplane.data(), cache.hot_k(0), kplane.size(), hipMemcpyDeviceToHost),
                  "read hot K");
        check_hip(hipMemcpy(vplane.data(), cache.hot_v(0), vplane.size(), hipMemcpyDeviceToHost),
                  "read hot V");

        // Q4_0 keeps 4 bits per value, so a row reproduces to ~amax/8 per element (the +8 code
        // saturates, which costs the block maximum one full step) and ~0.1 of rms overall. With the
        // Hadamard rotation the check runs in the rotated basis: the dequantized row is rotated back
        // (H is its own inverse) and compared with the unrotated source, so a wrong rotation fails.
        double worst = 0.0;
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (int head = 0; head < 2; ++head) {
                for (int plane = 0; plane < 2; ++plane) {
                    const std::vector<std::uint8_t>& bytes = plane == 0 ? kplane : vplane;
                    const std::vector<qsa_bf16>& source   = plane == 0 ? kb : vb;
                    float value[256];
                    dequant_q4_0_row(plane_row(bytes, head, positions[t]), value);
                    std::vector<double> original(256), recovered(256);
                    for (int d = 0; d < 256; ++d) {
                        original[static_cast<std::size_t>(d)] =
                            bf16_value(source[static_cast<std::size_t>(t) * 512 + head * 256 + d]);
                        recovered[static_cast<std::size_t>(d)] = value[d];
                    }
                    if (hadamard != 0) hadamard_d256(recovered);
                    double error = 0.0;
                    double scale = 0.0;
                    for (int d = 0; d < 256; ++d) {
                        const double diff = recovered[static_cast<std::size_t>(d)] -
                                            original[static_cast<std::size_t>(d)];
                        error += diff * diff;
                        scale += original[static_cast<std::size_t>(d)] *
                                 original[static_cast<std::size_t>(d)];
                    }
                    worst = std::max(worst, std::sqrt(error / scale));
                }
            }
        }
        require_le(worst, 0.25,
                   hadamard != 0 ? "kv append: hadamard Q4_0 round trip"
                                 : "kv append: Q4_0 round trip");

        if (hadamard == 0) {
            // The packed bytes must be exactly the GGML quantizer's (token 0, both heads, K and V).
            for (int plane = 0; plane < 2; ++plane) {
                const std::vector<std::uint8_t>& bytes = plane == 0 ? kplane : vplane;
                const std::vector<qsa_bf16>& source   = plane == 0 ? kb : vb;
                for (int head = 0; head < 2; ++head) {
                    float row[256];
                    for (int d = 0; d < 256; ++d) {
                        row[d] = bf16_value(source[static_cast<std::size_t>(head) * 256 + d]);
                    }
                    std::uint8_t reference[kRowBytes] = {};
                    quantize_q4_0_reference(row, reference);
                    const std::uint8_t* got = plane_row(bytes, head, 0);
                    bool same               = true;
                    for (int i = 0; i < kRowBytes; ++i) same &= got[i] == reference[i];
                    require(same, "kv append: byte-identical GGML Q4_0 block");
                }
            }
        }
    }
}

// =============================================================================================
// 3. Q/K norm + RoPE vs an FP64 oracle.
// =============================================================================================
const std::vector<float>& rope_inv_freq() {
    static const std::vector<float> table = [] {
        const std::uint32_t bits[32] = {
            0x3f800000u, 0x3f1ab32bu, 0x3ebaf81bu, 0x3e61f835u, 0x3e088d77u, 0x3da50956u,
            0x3d47763fu, 0x3cf11177u, 0x3c91ad39u, 0x3c301052u, 0x3bd4ca15u, 0x3b80967du,
            0x3b1b690du, 0x3abbd3edu, 0x3a6301e2u, 0x3a092e02u, 0x39a5cb60u, 0x394860c1u,
            0x38f22ce2u, 0x3892587eu, 0x3830df52u, 0x37d5c441u, 0x37812dabu, 0x371c1fc4u,
            0x36bcb0c1u, 0x36640cc6u, 0x3609cf4au, 0x35a68e4cu, 0x35494c57u, 0x34f3499du,
            0x3493048eu, 0x3431af44u};
        std::vector<float> values(32);
        for (int i = 0; i < 32; ++i) std::memcpy(&values[i], &bits[i], sizeof(float));
        return values;
    }();
    return table;
}

void test_qk_norm_rope() {
    const std::int32_t tokens = 4;
    Rng rng;
    std::vector<float> qkv_f(static_cast<std::size_t>(tokens) * 9216);
    rng.fill(qkv_f);
    const std::vector<qsa_bf16> qkv = to_bf16(qkv_f);
    std::vector<float> q_norm(256), k_norm(256);
    rng.fill(q_norm, 0.5f, 1.5f);
    rng.fill(k_norm, 0.5f, 1.5f);
    std::vector<std::int32_t> positions(tokens);
    for (std::int32_t i = 0; i < tokens; ++i) positions[i] = 3000 + i;

    DevBuffer qkv_dev(qkv.size() * sizeof(qsa_bf16));
    DevBuffer qn_dev(256 * sizeof(float));
    DevBuffer kn_dev(256 * sizeof(float));
    DevBuffer pos_dev(positions.size() * sizeof(std::int32_t));
    DevBuffer q_dev(static_cast<std::size_t>(tokens) * 16 * 256 * sizeof(qsa_bf16));
    DevBuffer k_dev(static_cast<std::size_t>(tokens) * 2 * 256 * sizeof(qsa_bf16));
    qkv_dev.upload(qkv.data(), qkv.size() * sizeof(qsa_bf16));
    qn_dev.upload(q_norm.data(), 256 * sizeof(float));
    kn_dev.upload(k_norm.data(), 256 * sizeof(float));
    pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));

    Stream stream;
    qsa::qsa_qk_norm_rope(qkv_dev.as<qsa_bf16>(), qn_dev.as<float>(), kn_dev.as<float>(),
                          pos_dev.as<std::int32_t>(), tokens, q_dev.as<qsa_bf16>(),
                          k_dev.as<qsa_bf16>(), stream.stream);
    stream.sync();

    std::vector<qsa_bf16> q_got(static_cast<std::size_t>(tokens) * 16 * 256);
    std::vector<qsa_bf16> k_got(static_cast<std::size_t>(tokens) * 2 * 256);
    q_dev.download(q_got.data(), q_got.size() * sizeof(qsa_bf16));
    k_dev.download(k_got.data(), k_got.size() * sizeof(qsa_bf16));

    const std::vector<float>& inv_freq = rope_inv_freq();
    double worst                       = 0.0;
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int head = 0; head < 18; ++head) {
            const bool query    = head < 16;
            const int row       = query ? head : head - 16;
            const qsa_bf16* got = query
                                      ? q_got.data() + (static_cast<std::size_t>(t) * 16 + row) * 256
                                      : k_got.data() + (static_cast<std::size_t>(t) * 2 + row) * 256;
            const qsa_bf16* src = qkv.data() + static_cast<std::size_t>(t) * 9216 +
                                  (query ? head * 512 : 8192 + (head - 16) * 256);
            const float* weight = query ? q_norm.data() : k_norm.data();

            // RMSNorm (eps 1e-6) -> bf16 -> RoPE on dims [0, 64) -> bf16, all in double.
            double sum = 0.0;
            for (int d = 0; d < 256; ++d) {
                const double x = bf16_value(src[d]);
                sum += x * x;
            }
            const double inv = 1.0 / std::sqrt(sum / 256.0 + 1e-6);
            std::vector<double> want(256);
            for (int d = 0; d < 256; ++d) {
                want[d] = bf16_value(
                    bf16_bits(static_cast<float>(bf16_value(src[d]) * inv * weight[d])));
            }
            for (int i = 0; i < 32; ++i) {
                const float angle = static_cast<float>(static_cast<float>(positions[t]) *
                                                       inv_freq[i]);
                const double c     = std::cos(angle);
                const double s     = std::sin(angle);
                const double first = want[i];
                const double second = want[i + 32];
                want[i] = bf16_value(bf16_bits(static_cast<float>(first * c - second * s)));
                want[i + 32] = bf16_value(bf16_bits(static_cast<float>(first * s + second * c)));
            }
            std::vector<float> got_flat(256);
            for (int d = 0; d < 256; ++d) got_flat[d] = bf16_value(got[d]);
            worst = std::max(worst, rel_rms(got_flat, want));
        }
    }
    require_le(worst, 1e-4, "qk norm+rope: rel rms vs FP64 oracle");
}

// =============================================================================================
// 4. Indexer: exact top-512, ascending order, dense pass-through, ties, rollback predicate.
// =============================================================================================
std::vector<float> reference_scores(const std::vector<qsa_bf16>& q_idx,
                                    const std::vector<qsa_bf16>& block_keys, std::int32_t token,
                                    int blocks) {
    std::vector<float> scores(static_cast<std::size_t>(blocks));
    for (int b = 0; b < blocks; ++b) {
        float sum = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float acc = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float q =
                    bf16_value(q_idx[(static_cast<std::size_t>(token) * 4 + h) * 128 + d]);
                const float k = bf16_value(block_keys[static_cast<std::size_t>(b) * 128 + d]);
                acc           = std::fma(q, k, acc);
            }
            sum = sum + std::max(acc, 0.0f);
        }
        scores[static_cast<std::size_t>(b)] = sum / 11.313708498984761f;
    }
    return scores;
}

std::vector<std::int32_t> reference_topk(const std::vector<float>& scores, int want) {
    std::vector<std::int32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + want, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          if (scores[a] != scores[b]) return scores[a] > scores[b];
                          return a < b;
                      });
    order.resize(static_cast<std::size_t>(want));
    std::sort(order.begin(), order.end());
    return order;
}

void test_indexer_prepare() {
    const std::int32_t tokens = 8;
    const std::int32_t p0     = 4093;  // block 1023 straddles the ring/batch boundary
    const int blocks          = 1026;
    Rng rng;
    std::vector<float> qf(static_cast<std::size_t>(tokens) * 640);
    std::vector<float> rng_f(static_cast<std::size_t>(16) * 128);
    std::vector<float> qn(128), kn(128);
    rng.fill(qf);
    rng.fill(rng_f);
    rng.fill(qn, 0.5f, 1.5f);
    rng.fill(kn, 0.5f, 1.5f);
    const std::vector<qsa_bf16> idx    = to_bf16(qf);
    const std::vector<qsa_bf16> ring_in = to_bf16(rng_f);
    std::vector<std::int32_t> positions(tokens);
    for (std::int32_t i = 0; i < tokens; ++i) positions[i] = p0 + i;

    DevBuffer idx_dev(idx.size() * sizeof(qsa_bf16));
    DevBuffer qn_dev(128 * sizeof(float));
    DevBuffer kn_dev(128 * sizeof(float));
    DevBuffer pos_dev(positions.size() * sizeof(std::int32_t));
    DevBuffer ring_dev(16 * 128 * sizeof(qsa_bf16));
    DevBuffer keys_dev(static_cast<std::size_t>(blocks) * 128 * sizeof(qsa_bf16));
    DevBuffer qidx_dev(static_cast<std::size_t>(tokens) * 4 * 128 * sizeof(qsa_bf16));
    idx_dev.upload(idx.data(), idx.size() * sizeof(qsa_bf16));
    qn_dev.upload(qn.data(), 128 * sizeof(float));
    kn_dev.upload(kn.data(), 128 * sizeof(float));
    pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));
    ring_dev.upload(ring_in.data(), ring_in.size() * sizeof(qsa_bf16));
    check_hip(hipMemset(keys_dev.p, 0, keys_dev.bytes), "clear block keys");

    Stream stream;
    qsa::indexer_prepare(idx_dev.as<qsa_bf16>(), pos_dev.as<std::int32_t>(), tokens,
                         qn_dev.as<float>(), kn_dev.as<float>(), ring_dev.as<qsa_bf16>(),
                         keys_dev.as<qsa_bf16>(), qidx_dev.as<qsa_bf16>(), stream.stream);
    stream.sync();

    std::vector<qsa_bf16> q_idx(static_cast<std::size_t>(tokens) * 4 * 128);
    std::vector<qsa_bf16> keys(static_cast<std::size_t>(blocks) * 128);
    std::vector<qsa_bf16> ring(16 * 128);
    qidx_dev.download(q_idx.data(), q_idx.size() * sizeof(qsa_bf16));
    keys_dev.download(keys.data(), keys.size() * sizeof(qsa_bf16));
    ring_dev.download(ring.data(), ring.size() * sizeof(qsa_bf16));

    // Reference: rmsnorm(1e-6) -> bf16 -> rope -> bf16, in double.
    const std::vector<float>& inv_freq = rope_inv_freq();
    const auto reference_row          = [&](const double* x, const float* weight,
                                            std::int32_t position, std::vector<double>& out) {
        double sum = 0.0;
        for (int d = 0; d < 128; ++d) sum += x[d] * x[d];
        const double inv = 1.0 / std::sqrt(sum / 128.0 + 1e-6);
        out.assign(128, 0.0);
        for (int d = 0; d < 128; ++d) {
            out[static_cast<std::size_t>(d)] =
                bf16_value(bf16_bits(static_cast<float>(x[d] * inv * weight[d])));
        }
        for (int i = 0; i < 32; ++i) {
            const float angle = static_cast<float>(static_cast<float>(position) * inv_freq[i]);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const double first  = out[static_cast<std::size_t>(i)];
            const double second = out[static_cast<std::size_t>(i + 32)];
            out[static_cast<std::size_t>(i)] =
                bf16_value(bf16_bits(static_cast<float>(first * c - second * s)));
            out[static_cast<std::size_t>(i + 32)] =
                bf16_value(bf16_bits(static_cast<float>(first * s + second * c)));
        }
    };

    double worst = 0.0;
    std::vector<double> want;
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int head = 0; head < 4; ++head) {
            std::vector<double> x(128);
            for (int d = 0; d < 128; ++d) {
                x[static_cast<std::size_t>(d)] =
                    bf16_value(idx[static_cast<std::size_t>(t) * 640 + head * 128 + d]);
            }
            reference_row(x.data(), qn.data(), positions[t], want);
            std::vector<float> got(128);
            for (int d = 0; d < 128; ++d) {
                got[static_cast<std::size_t>(d)] =
                    bf16_value(q_idx[(static_cast<std::size_t>(t) * 4 + head) * 128 + d]);
            }
            worst = std::max(worst, rel_rms(got, want));
        }
    }
    require_le(worst, 1e-4, "indexer prepare: q_idx vs FP64 oracle");

    worst = 0.0;
    for (int b = p0 / 4; b < (p0 + tokens) / 4; ++b) {
        std::vector<double> mean(128, 0.0);
        std::vector<double> raw(128);
        for (int j = 0; j < 4; ++j) {
            const int position = b * 4 + j;
            const qsa_bf16* src = position >= p0
                                      ? idx.data() + static_cast<std::size_t>(position - p0) * 640 +
                                            512
                                      : ring_in.data() + static_cast<std::size_t>(position % 16) * 128;
            for (int d = 0; d < 128; ++d) raw[static_cast<std::size_t>(d)] = bf16_value(src[d]);
            for (int d = 0; d < 128; ++d) {
                mean[static_cast<std::size_t>(d)] += raw[static_cast<std::size_t>(d)];
            }
        }
        for (int d = 0; d < 128; ++d) {
            mean[static_cast<std::size_t>(d)] =
                bf16_value(bf16_bits(static_cast<float>(mean[static_cast<std::size_t>(d)] * 0.25)));
        }
        reference_row(mean.data(), kn.data(), b * 4, want);
        std::vector<float> got(128);
        for (int d = 0; d < 128; ++d) {
            got[static_cast<std::size_t>(d)] =
                bf16_value(keys[static_cast<std::size_t>(b) * 128 + d]);
        }
        worst = std::max(worst, rel_rms(got, want));
    }
    require_le(worst, 1e-4, "indexer prepare: block keys vs FP64 oracle");

    // The ring must now hold the batch's last min(T, 16) raw keys.
    bool ring_ok = true;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const int slot = (p0 + t) % 16;
        for (int d = 0; d < 128; ++d) {
            ring_ok &= ring[static_cast<std::size_t>(slot) * 128 + d].data ==
                       idx[static_cast<std::size_t>(t) * 640 + 512 + d].data;
        }
    }
    require(ring_ok, "indexer prepare: ring holds the batch's raw keys");
}

void test_indexer(std::int32_t tokens = 4) {
    Rng rng;
    const int blocks = tokens == 4 ? 1024 : 1031;
    std::vector<float> qf(static_cast<std::size_t>(tokens) * 4 * 128);
    std::vector<float> kf(static_cast<std::size_t>(blocks) * 128);
    rng.fill(qf);
    rng.fill(kf);
    const std::vector<qsa_bf16> q_idx = to_bf16(qf);
    const std::vector<qsa_bf16> keys  = to_bf16(kf);
    std::vector<std::int32_t> positions(tokens);
    for (int i = 0; i < tokens; ++i) positions[i] = 4 * blocks - tokens + i;

    DevBuffer q_dev(q_idx.size() * sizeof(qsa_bf16));
    DevBuffer k_dev(keys.size() * sizeof(qsa_bf16));
    DevBuffer pos_dev(positions.size() * sizeof(std::int32_t));
    DevBuffer sel_dev(static_cast<std::size_t>(tokens) * 512 * sizeof(std::int32_t));
    DevBuffer cnt_dev(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    const std::size_t workspace_bytes = qsa::indexer_score_workspace_bytes(tokens, blocks);
    DevBuffer workspace(workspace_bytes);
    q_dev.upload(q_idx.data(), q_idx.size() * sizeof(qsa_bf16));
    k_dev.upload(keys.data(), keys.size() * sizeof(qsa_bf16));
    pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));

    std::vector<std::int32_t> selected(static_cast<std::size_t>(tokens) * 512);
    std::vector<std::int32_t> counts(tokens);
    Stream stream;

    const auto run = [&] {
        qsa::indexer_score_topk(q_dev.as<qsa_bf16>(), k_dev.as<qsa_bf16>(),
                                pos_dev.as<std::int32_t>(), tokens, blocks, workspace.p,
                                workspace_bytes, sel_dev.as<std::int32_t>(),
                                cnt_dev.as<std::int32_t>(), stream.stream);
        stream.sync();
        sel_dev.download(selected.data(), selected.size() * sizeof(std::int32_t));
        cnt_dev.download(counts.data(), counts.size() * sizeof(std::int32_t));
    };

    // ---- sparse (1024 blocks > 512): exact top-512 of the CPU scores, ascending.
    run();
    for (std::int32_t t = 0; t < tokens; ++t) {
        const int nb                         = (positions[t] + 1) / 4;
        const std::vector<float> scores      = reference_scores(q_idx, keys, t, nb);
        const std::vector<std::int32_t> want = reference_topk(scores, 512);
        require_eq(counts[t], 512, "indexer: top-512 count for a sparse query");
        bool identical = true;
        for (int i = 0; i < 512; ++i) {
            identical &= selected[static_cast<std::size_t>(t) * 512 + i] == want[i];
        }
        require(identical, "indexer: exact top-512 match with the CPU selection");
        bool ascending = true;
        for (int i = 1; i < 512; ++i) {
            ascending &= selected[static_cast<std::size_t>(t) * 512 + i - 1] <
                         selected[static_cast<std::size_t>(t) * 512 + i];
        }
        require(ascending, "indexer: selection is strictly ascending");
    }

    // ---- dense (nb <= 512): every block is selected, scores are not computed.
    {
        std::vector<std::int32_t> dense_positions(tokens);
        for (int i = 0; i < tokens; ++i) dense_positions[i] = 100 + i;
        pos_dev.upload(dense_positions.data(), dense_positions.size() * sizeof(std::int32_t));
        run();
        for (std::int32_t t = 0; t < tokens; ++t) {
            const int nb = (dense_positions[t] + 1) / 4;
            require_eq(counts[t], nb, "indexer: dense count");
            bool identity = true;
            for (int i = 0; i < nb; ++i) {
                identity &= selected[static_cast<std::size_t>(t) * 512 + i] == i;
            }
            require(identity, "indexer: dense selection is 0..nb-1");
        }
    }

    // ---- exact ties: identical block keys make every score equal, top-512 = 0..511.
    {
        std::vector<qsa_bf16> tied(static_cast<std::size_t>(blocks) * 128);
        for (int b = 0; b < blocks; ++b) {
            std::memcpy(tied.data() + static_cast<std::size_t>(b) * 128, keys.data(),
                        128 * sizeof(qsa_bf16));
        }
        k_dev.upload(tied.data(), tied.size() * sizeof(qsa_bf16));
        pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));
        run();
        bool identity = true;
        for (int i = 0; i < 512 * tokens; ++i) identity &= selected[i] == i % 512;
        require(identity, "indexer: exact score ties resolve to the lowest block ids");
    }

    require(qsa::indexer_rollback_safe(1, 0), "indexer: single-token commit is rollback safe");
    require(qsa::indexer_rollback_safe(14, 12345), "indexer: 14-token verify is rollback safe");
    require(!qsa::indexer_rollback_safe(15, 12345), "indexer: 15-token verify is not");
}

// =============================================================================================
// 5. Sparse attention vs an FP64 oracle, and hot-KV vs cold-KV bit-exactness.
// =============================================================================================
struct AttentionCase {
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> selected;
    std::vector<std::int32_t> counts;
    std::vector<float> q;
    std::vector<float> qkv;
};

void run_attention_case(const qwr::model::KvCache& cache, const std::vector<std::uint8_t>& kplane,
                        const std::vector<std::uint8_t>& vplane, const AttentionCase& test_case,
                        const char* label, bool compare_oracle,
                        std::vector<float>* out_f32_result,
                        std::vector<qsa_bf16>* out_bf16_result) {
    const std::int32_t tokens = static_cast<std::int32_t>(test_case.positions.size());
    const std::size_t q_count = static_cast<std::size_t>(tokens) * 16 * 256;

    const std::vector<qsa_bf16> q   = to_bf16(test_case.q);
    const std::vector<qsa_bf16> qkv = to_bf16(test_case.qkv);

    DevBuffer q_dev(q_count * sizeof(qsa_bf16));
    DevBuffer qkv_dev(qkv.size() * sizeof(qsa_bf16));
    DevBuffer pos_dev(test_case.positions.size() * sizeof(std::int32_t));
    DevBuffer sel_dev(test_case.selected.size() * sizeof(std::int32_t));
    DevBuffer cnt_dev(test_case.counts.size() * sizeof(std::int32_t));
    DevBuffer out_dev(q_count * sizeof(float));
    DevBuffer out_bf16_dev(q_count * sizeof(qsa_bf16));
    const std::size_t workspace_bytes =
        qsa::qsa_attention_workspace_bytes(std::max<std::int32_t>(tokens, 16));
    DevBuffer workspace(workspace_bytes);
    q_dev.upload(q.data(), q.size() * sizeof(qsa_bf16));
    qkv_dev.upload(qkv.data(), qkv.size() * sizeof(qsa_bf16));
    pos_dev.upload(test_case.positions.data(), test_case.positions.size() * sizeof(std::int32_t));
    sel_dev.upload(test_case.selected.data(), test_case.selected.size() * sizeof(std::int32_t));
    cnt_dev.upload(test_case.counts.data(), test_case.counts.size() * sizeof(std::int32_t));

    Stream stream;
    qsa::qsa_attention_f32(cache.layer_view(0), q_dev.as<qsa_bf16>(), qkv_dev.as<qsa_bf16>(),
                           pos_dev.as<std::int32_t>(), sel_dev.as<std::int32_t>(),
                           cnt_dev.as<std::int32_t>(), tokens, workspace.p, workspace_bytes,
                           out_dev.as<float>(), stream.stream);
    qsa::qsa_attention(cache.layer_view(0), q_dev.as<qsa_bf16>(), qkv_dev.as<qsa_bf16>(),
                       pos_dev.as<std::int32_t>(), sel_dev.as<std::int32_t>(),
                       cnt_dev.as<std::int32_t>(), tokens, workspace.p, workspace_bytes,
                       out_bf16_dev.as<qsa_bf16>(), stream.stream);
    stream.sync();

    std::vector<float> out_f32(q_count);
    std::vector<qsa_bf16> out_bf16(q_count);
    out_dev.download(out_f32.data(), out_f32.size() * sizeof(float));
    out_bf16_dev.download(out_bf16.data(), out_bf16.size() * sizeof(qsa_bf16));
    if (out_f32_result != nullptr) *out_f32_result = out_f32;
    if (out_bf16_result != nullptr) *out_bf16_result = out_bf16;

    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < out_f32.size(); ++i) {
        mismatches += out_bf16[i].data != bf16_bits(out_f32[i]);
    }
    require_eq<std::size_t>(mismatches, 0, std::string(label) + ": bf16 store is the f32 rounding");

    if (!compare_oracle) return;

    std::vector<double> want(q_count, 0.0);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const KeyListHost list = key_list_host(
            test_case.positions[t], test_case.counts[t],
            test_case.selected.data() + static_cast<std::size_t>(t) * 512);
        // Dequantize this query's key list once per KV head.
        std::vector<float> kdec(static_cast<std::size_t>(2) * list.positions.size() * 256);
        std::vector<float> vdec(kdec.size());
        for (int kv_head = 0; kv_head < 2; ++kv_head) {
            for (std::size_t i = 0; i < list.positions.size(); ++i) {
                float* kd = kdec.data() + (static_cast<std::size_t>(kv_head) * list.positions.size() + i) * 256;
                float* vd = vdec.data() + (static_cast<std::size_t>(kv_head) * list.positions.size() + i) * 256;
                dequant_q4_0_row(plane_row(kplane, kv_head, list.positions[i]),
                                 *reinterpret_cast<float (*)[256]>(kd));
                dequant_q4_0_row(plane_row(vplane, kv_head, list.positions[i]),
                                 *reinterpret_cast<float (*)[256]>(vd));
            }
        }
        for (int head = 0; head < 16; ++head) {
            const int kv_head     = head / 8;
            const std::size_t base = (static_cast<std::size_t>(t) * 16 + head) * 256;
            std::vector<double> score(list.positions.size());
            double m = -INFINITY;
            for (std::size_t i = 0; i < list.positions.size(); ++i) {
                const float* kd =
                    kdec.data() + (static_cast<std::size_t>(kv_head) * list.positions.size() + i) * 256;
                double dot = 0.0;
                for (int d = 0; d < 256; ++d) {
                    dot += static_cast<double>(bf16_value(q[base + d])) *
                           static_cast<double>(kd[d]);
                }
                score[i] = dot * 0.0625;
                m        = std::max(m, score[i]);
            }
            double sum = 0.0;
            for (double& s : score) {
                s = std::exp(s - m);
                sum += s;
            }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (std::size_t i = 0; i < list.positions.size(); ++i) {
                    const float* vd = vdec.data() +
                                      (static_cast<std::size_t>(kv_head) * list.positions.size() + i) * 256;
                    acc += score[i] * static_cast<double>(vd[d]);
                }
                const std::int64_t gate_index = static_cast<std::int64_t>(t) * 9216 + head * 512 +
                                                256 + d;
                const float gate = 1.0f / (1.0f + std::exp(-bf16_value(qkv[gate_index])));
                want[base + d]   = acc / sum * static_cast<double>(gate);
            }
        }
    }
    const double error = rel_rms(out_f32, want);
    require_le(error, 1e-4, std::string(label) + ": attention rel rms vs FP64 oracle");
    std::cout << "  " << label << ": rel rms " << error << " over " << tokens << " queries\n";
}

AttentionCase make_case(Rng& rng, std::vector<std::int32_t> positions, bool sparse) {
    AttentionCase test_case;
    test_case.positions = std::move(positions);
    const std::size_t tokens = test_case.positions.size();
    test_case.counts.assign(tokens, 0);
    test_case.selected.assign(tokens * 512, 0);
    test_case.q.resize(tokens * 16 * 256);
    test_case.qkv.assign(tokens * 9216, 0.0f);
    rng.fill(test_case.q);
    for (float& value : test_case.qkv) value = bf16_value(bf16_bits(rng.uniform(-3.0f, 3.0f)));
    if (sparse) {
        // Ascending, distinct, below nb (blocks 0, 2, 4, ...): the indexer's output contract.
        for (std::size_t t = 0; t < tokens; ++t) {
            const int nb = (test_case.positions[t] + 1) / 4;
            test_case.counts[t] = 512;
            for (int i = 0; i < 512; ++i) {
                test_case.selected[t * 512 + i] = std::min(i * 2, nb - 1);
            }
        }
    }
    return test_case;
}

void test_attention() {
    Rng rng;
    const std::int32_t appended = 4096;

    std::vector<float> kf(static_cast<std::size_t>(appended) * 512);
    std::vector<float> vf(static_cast<std::size_t>(appended) * 512);
    rng.fill(kf);
    rng.fill(vf);
    const std::vector<qsa_bf16> kb = to_bf16(kf);
    const std::vector<qsa_bf16> vb = to_bf16(vf);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(appended));
    std::iota(positions.begin(), positions.end(), 0);

    qwr::model::KvCacheOptions hot_options;
    hot_options.format          = KvFormat::Q4_0;
    hot_options.capacity_tokens = static_cast<std::uint32_t>(appended);
    hot_options.layers          = 1;
    hot_options.cold_kv         = 0;
    qwr::model::KvCache hot(hot_options);

    qwr::model::KvCacheOptions cold_options = hot_options;
    cold_options.hot_tokens                 = 2048;
    cold_options.cold_kv                    = 1;
    qwr::model::KvCache cold(cold_options);
    require(cold.cold_enabled(), "hot/cold: the cold tier is enabled");
    require_eq(cold.cold_pages(), 32, "hot/cold: 32 cold pages of 64 tokens");
    require_eq(cold.hot_pages(), 32, "hot/cold: 32 hot pages of 64 tokens");

    DevBuffer k_dev(kb.size() * sizeof(qsa_bf16));
    DevBuffer v_dev(vb.size() * sizeof(qsa_bf16));
    DevBuffer pos_dev(positions.size() * sizeof(std::int32_t));
    k_dev.upload(kb.data(), kb.size() * sizeof(qsa_bf16));
    v_dev.upload(vb.data(), vb.size() * sizeof(qsa_bf16));
    pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));

    Stream stream;
    qsa::qsa_kv_append(hot.layer_view(0), k_dev.as<qsa_bf16>(), v_dev.as<qsa_bf16>(), 512,
                       pos_dev.as<std::int32_t>(), appended, stream.stream);
    qsa::qsa_kv_append(cold.layer_view(0), k_dev.as<qsa_bf16>(), v_dev.as<qsa_bf16>(), 512,
                       pos_dev.as<std::int32_t>(), appended, stream.stream);
    stream.sync();

    const std::size_t plane_bytes =
        static_cast<std::size_t>(qsa::qsa_kv_page_bytes(KvFormat::Q4_0)) * 64;
    std::vector<std::uint8_t> kplane(plane_bytes), vplane(plane_bytes);
    check_hip(hipMemcpy(kplane.data(), hot.hot_k(0), plane_bytes, hipMemcpyDeviceToHost),
              "read K plane");
    check_hip(hipMemcpy(vplane.data(), hot.hot_v(0), plane_bytes, hipMemcpyDeviceToHost),
              "read V plane");

    // ---- dense, single split (32 tokens at positions 0..31 -> nb <= 8)
    {
        std::vector<std::int32_t> p(32);
        std::iota(p.begin(), p.end(), 0);
        const AttentionCase test_case = make_case(rng, p, false);
        run_attention_case(hot, kplane, vplane, test_case, "attention dense T=32", true, nullptr,
                           nullptr);
    }

    // ---- dense, split-K + merge (8 tokens at positions 8..15)
    {
        std::vector<std::int32_t> p(8);
        std::iota(p.begin(), p.end(), 8);
        const AttentionCase test_case = make_case(rng, p, false);
        run_attention_case(hot, kplane, vplane, test_case, "attention dense T=8 split-K", true,
                           nullptr, nullptr);
    }

    // ---- sparse: 1024 blocks > 512, so 2048 selected keys plus the 4-token tail (<= 2051)
    {
        std::vector<std::int32_t> p(8);
        for (int i = 0; i < 8; ++i) p[static_cast<std::size_t>(i)] = 4088 + i;
        const AttentionCase test_case = make_case(rng, p, true);
        std::vector<float> hot_f32, cold_f32;
        std::vector<qsa_bf16> hot_bf16, cold_bf16;
        run_attention_case(hot, kplane, vplane, test_case, "attention sparse T=8 (2051 keys)", true,
                           &hot_f32, &hot_bf16);
        run_attention_case(cold, kplane, vplane, test_case, "attention sparse cold", false,
                           &cold_f32, &cold_bf16);

        // Bit-exact hot vs cold: same page bytes, same arithmetic, only the base pointer differs.
        require_eq<std::size_t>(hot_f32.size(), cold_f32.size(), "hot/cold: same output size");
        require(std::memcmp(hot_f32.data(), cold_f32.data(), hot_f32.size() * sizeof(float)) == 0,
                "hot/cold: FP32 outputs are bit exact");
        require(std::memcmp(hot_bf16.data(), cold_bf16.data(),
                            hot_bf16.size() * sizeof(qsa_bf16)) == 0,
                "hot/cold: BF16 outputs are bit exact");
    }

    // ---- sparse, single split (T > 16): exercises the prefill kernel at 2051 keys.
    {
        std::vector<std::int32_t> p(20);
        for (int i = 0; i < 20; ++i) p[static_cast<std::size_t>(i)] = 4076 + i;
        const AttentionCase test_case = make_case(rng, p, true);
        run_attention_case(hot, kplane, vplane, test_case, "attention sparse T=20 prefill", true,
                           nullptr, nullptr);
    }

    // Page tier bookkeeping.
    require(hot.page_tier(0) == qwr::model::KvCache::PageTier::Hot, "hot cache: page 0 is hot");
    require(cold.page_tier(0) == qwr::model::KvCache::PageTier::Cold, "cold cache: page 0 is cold");
    require(cold.page_tier(4095) == qwr::model::KvCache::PageTier::Hot,
            "cold cache: the last page is hot");
    require_eq(cold.page_index(0), 0, "cold cache: first cold page index");
    require_eq(cold.page_index(4095), 31, "cold cache: last hot page index");
}

// =============================================================================================
// 6. MTP glue.
// =============================================================================================
void test_mtp() {
    Rng rng;
    const std::int32_t rows = 2;
    const int cols          = 8192;
    std::vector<float> x(static_cast<std::size_t>(rows) * cols);
    std::vector<float> mult(cols);
    rng.fill(x);
    rng.fill(mult, 0.5f, 1.5f);

    DevBuffer x_dev(x.size() * sizeof(float));
    DevBuffer mult_dev(cols * sizeof(float));
    DevBuffer out_dev(static_cast<std::size_t>(rows) * cols * sizeof(qsa_bf16));
    x_dev.upload(x.data(), x.size() * sizeof(float));
    mult_dev.upload(mult.data(), cols * sizeof(float));

    Stream stream;
    qsa::rmsnorm_bf16(x_dev.as<float>(), rows, cols, mult_dev.as<float>(),
                      out_dev.as<qsa_bf16>(), stream.stream);
    stream.sync();
    std::vector<qsa_bf16> got(static_cast<std::size_t>(rows) * cols);
    out_dev.download(got.data(), got.size() * sizeof(qsa_bf16));

    double worst = 0.0;
    for (std::int32_t r = 0; r < rows; ++r) {
        // FP32 input: the kernel normalizes the raw activations, not a BF16 copy of them.
        double sum = 0.0;
        for (int i = 0; i < cols; ++i) {
            const double value = x[static_cast<std::size_t>(r) * cols + i];
            sum += value * value;
        }
        const double scale = 1.0 / std::sqrt(sum / cols + 1e-6);
        std::vector<double> want(cols);
        std::vector<float> got_row(cols);
        for (int i = 0; i < cols; ++i) {
            const double value = x[static_cast<std::size_t>(r) * cols + i];
            want[i] = bf16_value(
                bf16_bits(static_cast<float>(value * scale * mult[static_cast<std::size_t>(i)])));
            got_row[static_cast<std::size_t>(i)] =
                bf16_value(got[static_cast<std::size_t>(r) * cols + i]);
        }
        worst = std::max(worst, rel_rms(got_row, want));
    }
    require_le(worst, 1e-4, "mtp: rmsnorm_bf16 vs FP64 oracle");

    // Merge streams: h + e rounded through bf16, in FP32 -- bit exact against the same formula.
    const std::int32_t tokens = 2;
    const int stream_hidden   = 4 * 2048;
    std::vector<float> hf(static_cast<std::size_t>(tokens) * stream_hidden);
    std::vector<float> ef(static_cast<std::size_t>(tokens) * 2048);
    rng.fill(hf);
    rng.fill(ef);
    const std::vector<qsa_bf16> h = to_bf16(hf);
    const std::vector<qsa_bf16> e = to_bf16(ef);
    DevBuffer h_dev(h.size() * sizeof(qsa_bf16));
    DevBuffer e_dev(e.size() * sizeof(qsa_bf16));
    DevBuffer merge_dev(static_cast<std::size_t>(tokens) * stream_hidden * sizeof(float));
    h_dev.upload(h.data(), h.size() * sizeof(qsa_bf16));
    e_dev.upload(e.data(), e.size() * sizeof(qsa_bf16));
    qsa::mtp_merge_streams(h_dev.as<qsa_bf16>(), e_dev.as<qsa_bf16>(), tokens,
                           merge_dev.as<float>(), stream.stream);
    stream.sync();
    std::vector<float> merged(static_cast<std::size_t>(tokens) * stream_hidden);
    merge_dev.download(merged.data(), merged.size() * sizeof(float));
    bool exact = true;
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int i = 0; i < stream_hidden; ++i) {
            const float want = bf16_value(bf16_bits(
                bf16_value(h[static_cast<std::size_t>(t) * stream_hidden + i]) +
                bf16_value(e[static_cast<std::size_t>(t) * 2048 + i % 2048])));
            exact &= merged[static_cast<std::size_t>(t) * stream_hidden + i] == want;
        }
    }
    require(exact, "mtp: merge_streams is bit exact");
}

// =============================================================================================
// 7. Recurrent-depth loop ops.
//
// src/kernels/loop is only added to the build when QWR_ENABLE_LOOP=ON (root CMakeLists option,
// default OFF), so these symbols do not exist in the default configuration. This directory's
// CMakeLists adds QWR_TEST_LOOP_OPS=1 to the loop area's interface, so enabling the option enables
// the case below automatically; loop_ops.cu is compile-verified for gfx1101 in both configurations.
// =============================================================================================
#if QWR_TEST_LOOP_OPS
void test_loop() {
    Rng rng;
    const std::int32_t tokens = 2;
    const int stream_hidden   = 4 * 2048;
    const std::size_t count   = static_cast<std::size_t>(tokens) * stream_hidden;

    std::vector<float> anchor(count), s_prev(count), norm_s(stream_hidden), norm_a(stream_hidden),
        gs(stream_hidden), gm(stream_hidden), dk(stream_hidden), gamma(stream_hidden);
    rng.fill(anchor);
    rng.fill(s_prev);
    rng.fill(norm_s, 0.5f, 1.5f);
    rng.fill(norm_a, 0.5f, 1.5f);
    rng.fill(gs, 0.0f, 1.0f);
    rng.fill(gm, 0.5f, 1.5f);
    rng.fill(dk, 0.5f, 1.5f);
    rng.fill(gamma, 0.5f, 1.5f);
    std::vector<float> delta_f(count);
    rng.fill(delta_f);
    const std::vector<qsa_bf16> delta = to_bf16(delta_f);

    DevBuffer anchor_dev(count * sizeof(float)), sprev_dev(count * sizeof(float));
    DevBuffer norms_dev(stream_hidden * sizeof(float)), norma_dev(stream_hidden * sizeof(float));
    DevBuffer gs_dev(stream_hidden * sizeof(float)), gm_dev(stream_hidden * sizeof(float));
    DevBuffer dk_dev(stream_hidden * sizeof(float)), gamma_dev(stream_hidden * sizeof(float));
    DevBuffer delta_dev(count * sizeof(qsa_bf16));
    DevBuffer cat_dev(count * 2 * sizeof(qsa_bf16));
    DevBuffer mixed_dev(count * sizeof(float));
    DevBuffer x_dev(count * sizeof(float));
    DevBuffer sref_dev(count * sizeof(float));
    anchor_dev.upload(anchor.data(), count * sizeof(float));
    sprev_dev.upload(s_prev.data(), count * sizeof(float));
    norms_dev.upload(norm_s.data(), stream_hidden * sizeof(float));
    norma_dev.upload(norm_a.data(), stream_hidden * sizeof(float));
    gs_dev.upload(gs.data(), stream_hidden * sizeof(float));
    gm_dev.upload(gm.data(), stream_hidden * sizeof(float));
    dk_dev.upload(dk.data(), stream_hidden * sizeof(float));
    gamma_dev.upload(gamma.data(), stream_hidden * sizeof(float));
    delta_dev.upload(delta.data(), delta.size() * sizeof(qsa_bf16));

    Stream stream;
    qsa::loop_workspace_entry_prep(anchor_dev.as<float>(), sprev_dev.as<float>(),
                                   norms_dev.as<float>(), norma_dev.as<float>(), gs_dev.as<float>(),
                                   /*mul_ref_rms=*/true, tokens, cat_dev.as<qsa_bf16>(),
                                   mixed_dev.as<float>(), stream.stream);
    qsa::loop_workspace_entry_finish(anchor_dev.as<float>(), mixed_dev.as<float>(),
                                     delta_dev.as<qsa_bf16>(), gm_dev.as<float>(),
                                     /*delta_rms_match=*/false, tokens, x_dev.as<float>(),
                                     stream.stream);
    stream.sync();

    std::vector<float> mixed(count), x_out(count);
    mixed_dev.download(mixed.data(), mixed.size() * sizeof(float));
    x_dev.download(x_out.data(), x_out.size() * sizeof(float));

    std::vector<double> mixed_ref(count), x_ref(count);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int s = 0; s < 4; ++s) {
            const std::size_t base = static_cast<std::size_t>(t) * stream_hidden +
                                     static_cast<std::size_t>(s) * 2048;
            double sum_a = 0.0;
            double sum_s = 0.0;
            for (int d = 0; d < 2048; ++d) {
                sum_a += static_cast<double>(anchor[base + d]) * anchor[base + d];
                sum_s += static_cast<double>(s_prev[base + d]) * s_prev[base + d];
            }
            const double rms_a = std::sqrt(sum_a / 2048.0 + 1e-6);
            const double inv_s = 1.0 / std::sqrt(sum_s / 2048.0 + 1e-6);
            for (int d = 0; d < 2048; ++d) {
                const std::size_t index = base + d;
                const std::size_t weight = static_cast<std::size_t>(s) * 2048 + d;
                const double ns          = s_prev[index] * inv_s * norm_s[weight];
                mixed_ref[index] = anchor[index] + gs[weight] * (ns * rms_a - anchor[index]);
                x_ref[index]     = mixed_ref[index] + gm[weight] * bf16_value(delta[index]);
            }
        }
    }
    require_le(rel_rms(mixed, mixed_ref), 1e-5, "loop: workspace_entry_prep mixed_f32");
    require_le(rel_rms(x_out, x_ref), 1e-5, "loop: workspace_entry_finish");

    // CrossPassMixer finish: one fused multiply-add, exact in FP32.
    std::vector<float> x2(count);
    rng.fill(x2);
    x_dev.upload(x2.data(), x2.size() * sizeof(float));
    qsa::loop_mixer_finish(x_dev.as<float>(), delta_dev.as<qsa_bf16>(), dk_dev.as<float>(),
                           gamma_dev.as<float>(), /*delta_rms_match=*/false, tokens, stream.stream);
    stream.sync();
    std::vector<float> x2_out(count);
    x_dev.download(x2_out.data(), x2_out.size() * sizeof(float));
    // One fused multiply-add; the device compiler may contract it, so allow 1 FP32 ulp.
    std::vector<float> mixed_got(count);
    std::vector<double> mixed_want(count);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < 2048; ++d) {
                const std::size_t index = static_cast<std::size_t>(t) * stream_hidden +
                                          static_cast<std::size_t>(s) * 2048 + d;
                const std::size_t weight = static_cast<std::size_t>(s) * 2048 + d;
                mixed_got[index]         = x2_out[index];
                mixed_want[index] =
                    static_cast<double>(dk[weight]) * x2[index] +
                    static_cast<double>(gamma[weight]) * bf16_value(delta[index]);
            }
        }
    }
    require_le(rel_rms(mixed_got, mixed_want), 1e-6, "loop: mixer_finish");

    // LoopCD-Hidden (per stream): raw = x + omega (x - x_ref), rescaled to the original rms.
    std::vector<float> s_final(count), s_ref(count);
    rng.fill(s_final);
    rng.fill(s_ref);
    x_dev.upload(s_final.data(), count * sizeof(float));
    sref_dev.upload(s_ref.data(), count * sizeof(float));
    qsa::loop_cd_hidden(x_dev.as<float>(), sref_dev.as<float>(), 0.5f, /*global_rms=*/false,
                        tokens, stream.stream);
    stream.sync();
    std::vector<float> cd_out(count);
    x_dev.download(cd_out.data(), cd_out.size() * sizeof(float));
    std::vector<double> cd_ref(count);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int s = 0; s < 4; ++s) {
            const std::size_t base = static_cast<std::size_t>(t) * stream_hidden +
                                     static_cast<std::size_t>(s) * 2048;
            double sum_m = 0.0;
            double sum_r = 0.0;
            for (int d = 0; d < 2048; ++d) {
                const double m   = s_final[base + d];
                const double raw = m + 0.5 * (m - s_ref[base + d]);
                sum_m += m * m;
                sum_r += raw * raw;
            }
            const double scale =
                std::sqrt(sum_m / 2048.0 + 1e-6) / std::sqrt(sum_r / 2048.0 + 1e-6);
            for (int d = 0; d < 2048; ++d) {
                const double m   = s_final[base + d];
                cd_ref[base + d] = (m + 0.5 * (m - s_ref[base + d])) * scale;
            }
        }
    }
    require_le(rel_rms(cd_out, cd_ref), 1e-5, "loop: cd_hidden per stream");
}
#endif  // QWR_TEST_LOOP_OPS

// =============================================================================================
// 8. Optional microbenchmark (QWR_QSA_BENCH=1): T=512 prefill-shaped attention plus the old vs new
// staging path, event-timed on the same cache. Not part of the pass/fail contract.
// =============================================================================================
// Compare the complete selection (including radix fallback) on a long prompt.
// The same deterministic inputs and output fingerprint are used for all variants.
void test_tree_index() {
    constexpr int blocks = 1024, capacity = 4*blocks, plane = capacity * 288;
    Rng rng;
    Stream s;
    DevBuffer idx(4*640*2), norm(128*4), pos(4*4), branch(4), kv(plane*2), stage(576);
    DevBuffer raw(4*512*2), q(4*4096*2), gate(4*8192*2);
    auto randomize = [&](DevBuffer& buf) {
        std::vector<float> f(buf.bytes/2);
        rng.fill(f);
        buf.upload(to_bf16(f).data(), buf.bytes);
    };
    randomize(q);
    randomize(gate);
    randomize(raw);
    norm.upload(std::vector<float>(128,1.f).data(), norm.bytes);
    qsa::QsaKvCache c;
    c.capacity_tokens = capacity;
    c.hot_pages = capacity/64;
    c.row_bytes = 144;
    c.page_bytes = 18432;
    c.k_hot = kv.p;
    c.v_hot = kv.as<char>() + plane;
    c.k_tree = stage.p;
    c.v_tree = stage.as<char>() + 288;
    DevBuffer ring(16*256), keys(blocks*256), queries(4*512*2);
    DevBuffer sel(4*512*4), cnt(16), out(4*4096*2);
    DevBuffer ws(std::max(qsa::indexer_score_workspace_bytes(4, blocks),
                          qsa::qsa_attention_workspace_bytes(16)));
    auto data = [](DevBuffer& b, int offset, int n) {
        std::vector<char> v(n);
        check_hip(hipMemcpy(v.data(), b.as<char>() + offset, n, hipMemcpyDeviceToHost), "read");
        return v;
    };
    const int win = 1;
    branch.upload(&win, 4);
    int differing = 0;
    for (int p = 3056; p < 3072; ++p) {
        randomize(idx);
        randomize(keys);
        randomize(ring);
        const auto initial = data(ring,0,ring.bytes);
        const auto orig = data(keys,0,keys.bytes);
        int positions[4] = {p,p+1,p+2,p+1};
        pos.upload(positions,16);
        auto* pp = pos.as<int>();
        auto* x = idx.as<qsa_bf16>();
        auto* r = ring.as<qsa_bf16>();
        auto* k = keys.as<qsa_bf16>();
        auto* qi = queries.as<qsa_bf16>();
        auto* w = norm.as<float>();
        auto* v = raw.as<qsa_bf16>();
        auto run = [&](bool tree) {
            qsa::indexer_score_topk(qi,k,pp,4,blocks,ws.p,ws.bytes,sel.as<int>(),cnt.as<int>(),
                                    s.stream,tree ? r : nullptr);
            qsa::qsa_attention(c,q.as<qsa_bf16>(),gate.as<qsa_bf16>(),pp,sel.as<int>(),
                               cnt.as<int>(),4,ws.p,ws.bytes,out.as<qsa_bf16>(),s.stream,8192,tree);
            s.sync();
        };
        check_hip(hipMemset(kv.p,0,kv.bytes), "clear");
        qsa::qsa_kv_append(c,v,v,512,pp,4,s.stream,true);
        qsa::indexer_prepare_tree4(x,pp,w,w,r,k,qi,s.stream);
        run(true);
        const auto tree_q = data(queries,0,queries.bytes);
        const auto tree_sel = data(sel,0,sel.bytes);
        const auto tree_out = data(out,0,out.bytes);
        differing += std::memcmp(tree_sel.data()+2048,tree_sel.data()+6144,2048) != 0;
        const auto a_key = data(keys,0,((p+3)/4)*256);
        qsa::qsa_commit_tree4(c,pp,branch.as<int>(),s.stream,r,k);
        s.sync();
        const auto b_key = data(keys,0,((p+2)/4)*256);
        const auto b_raw = data(ring,((p+1)%16)*256,256);
        ring.upload(initial.data(),initial.size());
        keys.upload(orig.data(),orig.size());
        qsa::indexer_prepare(x,pp,3,w,w,r,k,qi,s.stream);
        qsa::qsa_kv_append(c,v,v,512,pp,3,s.stream);
        run(false);
        require(a_key == data(keys,0,a_key.size()),"A keys");
        require(!std::memcmp(tree_sel.data(),data(sel,0,6144).data(),6144),"A selected");
        require(!std::memcmp(tree_out.data(),data(out,0,24576).data(),24576),"A attention");
        ring.upload(initial.data(),initial.size());
        keys.upload(orig.data(),orig.size());
        qsa::indexer_prepare(x,pp,1,w,w,r,k,qi,s.stream);
        qsa::indexer_prepare(x+3*640,pp+3,1,w,w,r,k,qi+3*512,s.stream);
        qsa::qsa_kv_append(c,v+3*512,v+3*512,512,pp+3,1,s.stream);
        run(false);
        require(tree_q == data(queries,0,queries.bytes),"B rotated query");
        require(b_key == data(keys,0,b_key.size()),"B pooled keys");
        require(b_raw == data(ring,((p+1)%16)*256,256),"B raw key");
        require(!std::memcmp(tree_sel.data()+6144,data(sel,6144,2048).data(),2048),"B selection");
        require(!std::memcmp(tree_out.data()+24576,data(out,24576,8192).data(),8192),"B attention");
    }
    require(differing > 0,"sibling selection differs");
    std::cout << "  tree4 serial parity across 16 ring offsets, different sibling lists "
              << differing << "/16\n";
}

void bench_astra_index() {
    constexpr int tokens = 512, blocks = 65536;
    Rng rng;
    std::vector<float> q(tokens * 512), keys(blocks * 128);
    rng.fill(q);
    rng.fill(keys);
    DevBuffer query(q.size()*2), key(keys.size()*2), pos(tokens*4);
    query.upload(to_bf16(q).data(), q.size()*2);
    key.upload(to_bf16(keys).data(), keys.size()*2);
    DevBuffer sel(tokens*512*4), cnt(tokens*4);
    const auto bytes = qsa::indexer_score_workspace_bytes(tokens, blocks);
    DevBuffer ws(bytes);
    Stream stream;
    std::vector<int> positions(tokens), selected(tokens*512);
    for (int length : {16384, 65536, 131072, 196608, 262144}) {
        for (int i = 0; i < tokens; ++i) positions[i] = length - tokens + i;
        pos.upload(positions.data(), tokens*4);
        auto run = [&] {
            qsa::indexer_score_topk(query.as<qsa_bf16>(), key.as<qsa_bf16>(),
                                    pos.as<int>(), tokens, blocks, ws.p, bytes,
                                    sel.as<int>(), cnt.as<int>(), stream.stream);
        };
        for (int i = 0; i < 5; ++i) run();
        stream.sync();
        hipEvent_t begin, end;
        check_hip(hipEventCreate(&begin), "event");
        check_hip(hipEventCreate(&end), "event");
        check_hip(hipEventRecord(begin, stream.stream), "record");
        for (int i = 0; i < 16; ++i) run();
        check_hip(hipEventRecord(end, stream.stream), "record");
        check_hip(hipEventSynchronize(end), "sync");
        float ms = 0;
        check_hip(hipEventElapsedTime(&ms, begin, end), "elapsed");
        check_hip(hipEventDestroy(begin), "destroy");
        check_hip(hipEventDestroy(end), "destroy");
        sel.download(selected.data(), selected.size()*4);
        std::uint64_t hash = 14695981039346656037ull;
        for (int v : selected) hash = (hash ^ static_cast<unsigned>(v)) * 1099511628211ull;
        std::printf("astra-index length=%d ms=%.5f hash=%016llx\n", length,
                    ms/16., static_cast<unsigned long long>(hash));
    }
}

void bench_qsa() {
    constexpr std::int32_t kTokens = 512;
    const std::int32_t first_position = 2048;
    Rng rng;

    const std::int32_t appended = 4096;
    std::vector<float> kf(static_cast<std::size_t>(appended) * 512);
    std::vector<float> vf(kf.size());
    rng.fill(kf);
    rng.fill(vf);
    const std::vector<qsa_bf16> kb = to_bf16(kf);
    const std::vector<qsa_bf16> vb = to_bf16(vf);
    std::vector<std::int32_t> append_positions(static_cast<std::size_t>(appended));
    std::iota(append_positions.begin(), append_positions.end(), 0);

    qwr::model::KvCacheOptions options;
    options.format          = KvFormat::Q4_0;
    options.capacity_tokens = static_cast<std::uint32_t>(appended);
    options.layers          = 1;
    options.cold_kv         = 0;
    qwr::model::KvCache cache(options);

    DevBuffer kb_dev(kb.size() * sizeof(qsa_bf16));
    DevBuffer vb_dev(vb.size() * sizeof(qsa_bf16));
    DevBuffer pos_dev(append_positions.size() * sizeof(std::int32_t));
    kb_dev.upload(kb.data(), kb.size() * sizeof(qsa_bf16));
    vb_dev.upload(vb.data(), vb.size() * sizeof(qsa_bf16));
    pos_dev.upload(append_positions.data(), append_positions.size() * sizeof(std::int32_t));
    Stream stream;
    qsa::qsa_kv_append(cache.layer_view(0), kb_dev.as<qsa_bf16>(), vb_dev.as<qsa_bf16>(), 512,
                       pos_dev.as<std::int32_t>(), appended, stream.stream);
    stream.sync();

    std::vector<std::int32_t> positions(kTokens);
    std::vector<std::int32_t> selected(static_cast<std::size_t>(kTokens) * 512);
    std::vector<std::int32_t> counts(kTokens, 512);
    for (std::int32_t t = 0; t < kTokens; ++t) {
        positions[static_cast<std::size_t>(t)] = first_position + t;
        for (int i = 0; i < 512; ++i)
            selected[static_cast<std::size_t>(t) * 512 + i] = i;  // 2048 selected keys + tail
    }
    std::vector<float> qf(static_cast<std::size_t>(kTokens) * 16 * 256);
    rng.fill(qf);
    const std::vector<qsa_bf16> q = to_bf16(qf);
    std::vector<float> qkvf(static_cast<std::size_t>(kTokens) * 9216);
    for (float& value : qkvf) value = bf16_value(bf16_bits(rng.uniform(-3.0f, 3.0f)));
    const std::vector<qsa_bf16> qkv = to_bf16(qkvf);

    DevBuffer q_dev(q.size() * sizeof(qsa_bf16));
    DevBuffer qkv_dev(qkv.size() * sizeof(qsa_bf16));
    DevBuffer attn_pos_dev(positions.size() * sizeof(std::int32_t));
    DevBuffer sel_dev(selected.size() * sizeof(std::int32_t));
    DevBuffer cnt_dev(counts.size() * sizeof(std::int32_t));
    DevBuffer out_dev(q.size() * sizeof(qsa_bf16));
    q_dev.upload(q.data(), q.size() * sizeof(qsa_bf16));
    qkv_dev.upload(qkv.data(), qkv.size() * sizeof(qsa_bf16));
    attn_pos_dev.upload(positions.data(), positions.size() * sizeof(std::int32_t));
    sel_dev.upload(selected.data(), selected.size() * sizeof(std::int32_t));
    cnt_dev.upload(counts.data(), counts.size() * sizeof(std::int32_t));

    const auto timed = [&](const char* label, int iterations, auto&& run) {
        run();  // warm
        stream.sync();
        hipEvent_t begin, end;
        check_hip(hipEventCreate(&begin), "event");
        check_hip(hipEventCreate(&end), "event");
        check_hip(hipEventRecord(begin, stream.stream), "record");
        for (int i = 0; i < iterations; ++i) run();
        check_hip(hipEventRecord(end, stream.stream), "record");
        check_hip(hipEventSynchronize(end), "sync");
        float ms = 0.0f;
        check_hip(hipEventElapsedTime(&ms, begin, end), "elapsed");
        std::printf("  %-34s %8.3f ms\n", label, static_cast<double>(ms) / iterations);
        (void)hipEventDestroy(begin);
        (void)hipEventDestroy(end);
    };

    const std::size_t workspace_bytes = qsa::qsa_attention_workspace_bytes(16);
    DevBuffer workspace(workspace_bytes);
    std::vector<std::int32_t> dense_positions(kTokens);
    std::iota(dense_positions.begin(), dense_positions.end(), 0);
    DevBuffer dense_pos_dev(dense_positions.size() * sizeof(std::int32_t));
    dense_pos_dev.upload(dense_positions.data(), dense_positions.size() * sizeof(std::int32_t));
    // Warm the clocks on both kernels, then time them back-to-back in one process so the shared
    // GPU's load affects both variants alike: the legacy kernel is reachable through
    // QWR_QSA_LEGACY=1 (see attention.cu) and the new prefill kernel is the default.
    const auto run_dense = [&] {
        qsa::qsa_attention(cache.layer_view(0), q_dev.as<qsa_bf16>(), qkv_dev.as<qsa_bf16>(),
                           dense_pos_dev.as<std::int32_t>(), sel_dev.as<std::int32_t>(),
                           cnt_dev.as<std::int32_t>(), kTokens, workspace.p, workspace_bytes,
                           out_dev.as<qsa_bf16>(), stream.stream);
    };
    const auto run_sparse = [&] {
        qsa::qsa_attention(cache.layer_view(0), q_dev.as<qsa_bf16>(), qkv_dev.as<qsa_bf16>(),
                           attn_pos_dev.as<std::int32_t>(), sel_dev.as<std::int32_t>(),
                           cnt_dev.as<std::int32_t>(), kTokens, workspace.p, workspace_bytes,
                           out_dev.as<qsa_bf16>(), stream.stream);
    };
    set_test_env("QWR_QSA_LEGACY", "1");
    run_dense();
    run_sparse();
    set_test_env("QWR_QSA_LEGACY", "");
    run_dense();
    run_sparse();
    stream.sync();
    set_test_env("QWR_QSA_LEGACY", "1");
    timed("attention T=512 dense old kernel", 10, run_dense);
    timed("attention T=512 sparse old kernel", 10, run_sparse);
    set_test_env("QWR_QSA_LEGACY", "");
    timed("attention T=512 dense new kernel", 10, run_dense);
    timed("attention T=512 sparse new kernel", 10, run_sparse);
    if (std::getenv("QWR_ASTRA_QSA_AB")) {
        std::vector<qsa_bf16> ref(q.size()), result(q.size());
        auto compare = [&](auto&& run, const char* label) {
            set_test_env("QWR_ASTRA_QSA_PIPE", "");
            run(); stream.sync();
            out_dev.download(ref.data(), ref.size() * sizeof(qsa_bf16));
            set_test_env("QWR_ASTRA_QSA_PIPE", "1");
            run(); stream.sync();
            out_dev.download(result.data(), result.size() * sizeof(qsa_bf16));
            require(!std::memcmp(ref.data(), result.data(), ref.size()*sizeof(qsa_bf16)), label);
        };
        compare(run_dense, "exact dense pipe");
        compare(run_sparse, "exact sparse pipe");
        for (int pass = 0; pass < 4; ++pass) {
            const bool pipe = pass == 0 || pass == 3;
            set_test_env("QWR_ASTRA_QSA_PIPE", pipe ? "1" : "");
            timed(pipe ? "dense pipe" : "dense reference", 32, run_dense);
            timed(pipe ? "sparse pipe" : "sparse reference", 24, run_sparse);
        }
        set_test_env("QWR_ASTRA_QSA_PIPE", "");
    }
    set_test_env("QWR_QSA_LEGACY", "1");
    timed("attention T=512 dense old kernel (warm)", 10, run_dense);
    timed("attention T=512 sparse old kernel (warm)", 10, run_sparse);
    set_test_env("QWR_QSA_LEGACY", "");

    // Staging: packed qkv + norm/rope/append (old) vs the split-input fused kernel (new).
    std::vector<float> qstagef(static_cast<std::size_t>(kTokens) * 8192);
    std::vector<float> krawf(static_cast<std::size_t>(kTokens) * 512);
    std::vector<float> vrawf(static_cast<std::size_t>(kTokens) * 512);
    rng.fill(qstagef);
    rng.fill(krawf);
    rng.fill(vrawf);
    const std::vector<qsa_bf16> qstage = to_bf16(qstagef);
    const std::vector<qsa_bf16> kraw = to_bf16(krawf);
    const std::vector<qsa_bf16> vraw = to_bf16(vrawf);
    std::vector<float> q_norm(256), k_norm(256);
    rng.fill(q_norm, 0.5f, 1.5f);
    rng.fill(k_norm, 0.5f, 1.5f);

    DevBuffer qs_dev(qstage.size() * sizeof(qsa_bf16));
    DevBuffer kr_dev(kraw.size() * sizeof(qsa_bf16));
    DevBuffer vr_dev(vraw.size() * sizeof(qsa_bf16));
    DevBuffer qn_dev(q_norm.size() * sizeof(float));
    DevBuffer kn_dev(k_norm.size() * sizeof(float));
    DevBuffer packed_dev(static_cast<std::size_t>(kTokens) * 9216 * sizeof(qsa_bf16));
    DevBuffer qout_dev(static_cast<std::size_t>(kTokens) * 16 * 256 * sizeof(qsa_bf16));
    DevBuffer kout_dev(static_cast<std::size_t>(kTokens) * 2 * 256 * sizeof(qsa_bf16));
    qs_dev.upload(qstage.data(), qstage.size() * sizeof(qsa_bf16));
    kr_dev.upload(kraw.data(), kraw.size() * sizeof(qsa_bf16));
    vr_dev.upload(vraw.data(), vraw.size() * sizeof(qsa_bf16));
    qn_dev.upload(q_norm.data(), q_norm.size() * sizeof(float));
    kn_dev.upload(k_norm.data(), k_norm.size() * sizeof(float));

    timed("stage old: pack + rope/append", 10, [&] {
        k::dflash_pack_qkv(qs_dev.as<qsa_bf16>(), kr_dev.as<qsa_bf16>(), vr_dev.as<qsa_bf16>(),
                           packed_dev.as<qsa_bf16>(), kTokens, stream.stream);
        qsa::qsa_qk_norm_rope_kv_append(cache.layer_view(0), packed_dev.as<qsa_bf16>(),
                                        qn_dev.as<float>(), kn_dev.as<float>(),
                                        attn_pos_dev.as<std::int32_t>(), kTokens,
                                        qout_dev.as<qsa_bf16>(), kout_dev.as<qsa_bf16>(),
                                        stream.stream);
    });
    timed("stage new: split fused", 10, [&] {
        qsa::qsa_qk_norm_rope_kv_append_split(
            cache.layer_view(0), qs_dev.as<qsa_bf16>(), 8192, kr_dev.as<qsa_bf16>(), 512,
            vr_dev.as<qsa_bf16>(), 512, qn_dev.as<float>(), kn_dev.as<float>(),
            attn_pos_dev.as<std::int32_t>(), kTokens, qout_dev.as<qsa_bf16>(),
            kout_dev.as<qsa_bf16>(), stream.stream);
    });
    stream.sync();
}

}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::cout << "SKIP: no HIP device\n";
        return 0;
    }
    check_hip(hipSetDevice(0), "hipSetDevice");

    try {
        test_kv_plan();
        test_kv_append();
        test_qk_norm_rope();
        test_indexer_prepare();
        test_indexer();
        if (qsa::indexer_tree4_enabled()) test_tree_index();
        if (std::getenv("QWR_ASTRA_INDEX_BENCH")) bench_astra_index();
        if (std::getenv("QWR_ASTRA_INDEX")) {
            test_indexer(129);
            test_indexer(259);
        }
        test_attention();
        test_mtp();
#if QWR_TEST_LOOP_OPS
        test_loop();
#endif
        if (std::getenv("QWR_QSA_BENCH") != nullptr) bench_qsa();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS: QSA / KV / MTP / loop\n";
    return 0;
}
