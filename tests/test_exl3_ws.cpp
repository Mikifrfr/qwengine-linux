// Weight-stationary prefill GEMM (gemm_prefill_ws_kernel) acceptance + timing test.
//
// The WS kernel activates at tokens >= 64 and n >= 2048, which no other test in the suite reaches,
// so this one pins its numerics explicitly: one T=128 (and T=512) call through the WS kernel must
// be bit-identical to the row-chunked 16-token WMMA prefill path (same 16x16x16 WMMA sequence and
// the same FP32 accumulation order per output element, only the staging and the eplilogue store
// width differ).
//
// The timing section is the measuring stick for the K-stage experiments: min-of-N over a handful
// of real projection shapes, no model load, so two builds can be compared back to back.
#include "kernels/exl3/exl3.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace qwr::kernels;

int g_failures = 0;
void check(bool ok, const std::string& what, int line) {
    if (!ok) {
        std::printf("FAIL (line %d): %s\n", line, what.c_str());
        ++g_failures;
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

// --------------------------------------------------------------------------------- fp16 helpers
std::uint16_t f32_to_h(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::int32_t exp   = static_cast<std::int32_t>((x >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant       = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) {
        return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 0x1f) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int sh           = 14 - exp;
        std::uint32_t half     = mant >> sh;
        const std::uint32_t rm = mant & ((1u << sh) - 1u);
        const std::uint32_t hv = 1u << (sh - 1);
        if (rm > hv || (rm == hv && (half & 1u))) ++half;
        return static_cast<std::uint16_t>(sign | half);
    }
    std::uint16_t half = static_cast<std::uint16_t>(sign |
                                                    (static_cast<std::uint32_t>(exp) << 10) |
                                                    (mant >> 13));
    const std::uint32_t rm = mant & 0x1fffu;
    if (rm > 0x1000u || (rm == 0x1000u && (half & 1u))) ++half;
    return half;
}

std::uint16_t bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t r = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<std::uint16_t>((u + r) >> 16);
}

// --------------------------------------------------------------------------------- device buffers
struct DevBuf {
    void* p   = nullptr;
    std::size_t sz = 0;
    ~DevBuf() {
        if (p != nullptr) (void)hipFree(p);
    }
    void alloc(std::size_t bytes) {
        if (p != nullptr) (void)hipFree(p);
        p  = nullptr;
        sz = bytes;
        CHECK(hipMalloc(&p, bytes) == hipSuccess && p != nullptr);
    }
    void upload(const void* src, std::size_t bytes) {
        if (p == nullptr) alloc(bytes);
        CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) == hipSuccess);
    }
    void download(void* dst, std::size_t bytes) const {
        CHECK(hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost) == hipSuccess);
    }
    void fill_zeros() const { CHECK(hipMemset(p, 0, sz) == hipSuccess); }
    template <class T>
    T* as() {
        return static_cast<T*>(p);
    }
};

struct CpuWeight {
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh, svh;
    int bits = 0, n = 0, k = 0;
};

CpuWeight make_weight(int n, int k, int bits, unsigned seed) {
    CpuWeight m;
    m.bits = bits;
    m.n    = n;
    m.k    = k;
    m.trellis.resize(static_cast<std::size_t>(k / 16) * (n / 16) * 16 * bits);
    std::mt19937 rng(seed);
    for (auto& v : m.trellis) v = static_cast<std::uint16_t>(rng() & 0xffffu);
    // The real checkpoint's sign vectors are +-1; keep the same magnitude regime.
    auto fill_signs = [&](std::vector<std::uint16_t>& s, int count) {
        s.resize(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) s[i] = f32_to_h((i & 1) ? -1.0f : 1.0f);
    };
    fill_signs(m.suh, k);
    fill_signs(m.svh, n);
    return m;
}

Exl3Weight bind(const CpuWeight& m, DevBuf& tr, DevBuf& suh, DevBuf& svh) {
    tr.alloc(m.trellis.size() * 2);
    suh.alloc(m.suh.size() * 2);
    svh.alloc(m.svh.size() * 2);
    tr.upload(m.trellis.data(), m.trellis.size() * 2);
    suh.upload(m.suh.data(), m.suh.size() * 2);
    svh.upload(m.svh.data(), m.svh.size() * 2);
    return Exl3Weight{tr.as<std::uint16_t>(),
                      reinterpret_cast<const __half*>(suh.as<std::uint16_t>()),
                      reinterpret_cast<const __half*>(svh.as<std::uint16_t>()), m.bits, m.n, m.k};
}

std::vector<Bf16> make_x(int rows, int k, unsigned seed) {
    std::vector<Bf16> x(static_cast<std::size_t>(rows) * k);
    std::mt19937 rng(seed);
    for (auto& v : x) {
        const float f = (static_cast<float>(rng() % 2001) - 1000.0f) / 1000.0f;
        v             = bf16_from_bits(bf16_bits(f));
    }
    return x;
}

void run(Exl3Weight w, const Bf16* x, int tokens, float* out, void* ws, std::size_t ws_bytes,
         hipStream_t stream) {
    exl3_linear(x, tokens, w, linear_store_f32(out), ws, ws_bytes, stream);
}

// One WS-sized call must equal the concatenation of 16-row calls (non-WS WMMA path), bit for bit.
void verify_shape(int n, int k, int bits, int tokens) {
    CpuWeight m = make_weight(n, k, bits, 0xabc000u + static_cast<unsigned>(bits) * 131u +
                                                static_cast<unsigned>(tokens));
    DevBuf tr, suh, svh;
    const Exl3Weight w = bind(m, tr, suh, svh);

    const std::vector<Bf16> xh = make_x(tokens, k, 7u + static_cast<unsigned>(tokens));
    DevBuf dx;
    dx.upload(xh.data(), xh.size() * sizeof(Bf16));

    DevBuf ws;
    ws.alloc(exl3_linear_workspace_bytes(w, tokens));
    DevBuf got, want;
    got.alloc(static_cast<std::size_t>(tokens) * n * sizeof(float));
    want.alloc(static_cast<std::size_t>(tokens) * n * sizeof(float));

    run(w, dx.as<Bf16>(), tokens, got.as<float>(), ws.p, ws.sz, nullptr);
    for (int t = 0; t < tokens; t += 16) {
        run(w, dx.as<Bf16>() + static_cast<std::size_t>(t) * k, 16,
            want.as<float>() + static_cast<std::size_t>(t) * n, ws.p, ws.sz, nullptr);
    }
    CHECK(hipStreamSynchronize(nullptr) == hipSuccess);

    std::vector<float> g(static_cast<std::size_t>(tokens) * n), r(g.size());
    got.download(g.data(), g.size() * 4);
    want.download(r.data(), r.size() * 4);
    std::size_t bad = 0, first = 0;
    double sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        if (std::memcmp(&g[i], &r[i], sizeof(float)) != 0) {
            if (bad == 0) first = i;
            ++bad;
        }
        sq += static_cast<double>(g[i]) * g[i];
        ref_sq += static_cast<double>(r[i]) * r[i];
    }
    std::printf("    n=%d k=%d bits=%d T=%3d: bit-exact %s", n, k, bits, tokens,
                bad == 0 ? "yes" : "NO");
    if (bad != 0) {
        std::printf(" (%zu/%zu differ, first at %zu: %.9g vs %.9g)", bad, g.size(), first,
                    static_cast<double>(g[first]), static_cast<double>(r[first]));
    } else {
        std::printf(" (rms %.4g)", std::sqrt(sq / static_cast<double>(g.size())));
    }
    std::printf("\n");
    CHECK(bad == 0);
    CHECK(ref_sq >= 0.0);

    // The bf16 epilogue path uses a 4-wide vector store in the WS kernel and scalar stores in the
    // 16-row kernel; both must round identically.
    DevBuf got16, want16;
    got16.alloc(static_cast<std::size_t>(tokens) * n * 2);
    want16.alloc(static_cast<std::size_t>(tokens) * n * 2);
    exl3_linear(dx.as<Bf16>(), tokens, w, linear_store_bf16(reinterpret_cast<Bf16*>(got16.p)),
                ws.p, ws.sz, nullptr);
    for (int t = 0; t < tokens; t += 16) {
        exl3_linear(dx.as<Bf16>() + static_cast<std::size_t>(t) * k, 16, w,
                    linear_store_bf16(reinterpret_cast<Bf16*>(want16.p) +
                                      static_cast<std::size_t>(t) * n),
                    ws.p, ws.sz, nullptr);
    }
    CHECK(hipStreamSynchronize(nullptr) == hipSuccess);
    std::vector<std::uint16_t> gb(static_cast<std::size_t>(tokens) * n),
        rb(static_cast<std::size_t>(tokens) * n);
    got16.download(gb.data(), gb.size() * 2);
    want16.download(rb.data(), rb.size() * 2);
    CHECK(std::memcmp(gb.data(), rb.data(), gb.size() * 2) == 0);
}

struct TimedShape {
    const char* name;
    int n, k, bits, tokens;
};

// One big allocation carved by hand: repeated hipMalloc of the multi-MB trellis/activation buffers
// can land in shared system memory under WDDM, which makes timings jump 2x between shapes.
struct Arena {
    void* base     = nullptr;
    std::size_t cap = 0;
    std::size_t used = 0;
    ~Arena() {
        if (base != nullptr) (void)hipFree(base);
    }
    void init(std::size_t bytes) {
        CHECK(hipMalloc(&base, bytes) == hipSuccess);
        cap = bytes;
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, base) == hipSuccess) {
            std::printf("    arena %zu MiB memoryType=%d managed=%d\n", bytes >> 20, int(attr.type),
                        int(attr.isManaged));
        }
    }
    void reset() { used = 0; }
    void* take(std::size_t bytes, std::size_t align = 256) {
        used = (used + align - 1) & ~(align - 1);
        CHECK(base != nullptr && used + bytes <= cap);
        void* p = static_cast<char*>(base) + used;
        used += bytes;
        return p;
    }
};

double time_shape(const TimedShape& s, int iters, Arena& arena) {
    CpuWeight m = make_weight(s.n, s.k, s.bits, 0x51de0000u + static_cast<unsigned>(s.n + s.k));
    arena.reset();
    std::uint16_t* tr = static_cast<std::uint16_t*>(arena.take(m.trellis.size() * 2));
    std::uint16_t* suh = static_cast<std::uint16_t*>(arena.take(m.suh.size() * 2));
    std::uint16_t* svh = static_cast<std::uint16_t*>(arena.take(m.svh.size() * 2));
    CHECK(hipMemcpy(tr, m.trellis.data(), m.trellis.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(suh, m.suh.data(), m.suh.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(svh, m.svh.data(), m.svh.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    const Exl3Weight w{tr, reinterpret_cast<const __half*>(suh),
                       reinterpret_cast<const __half*>(svh), m.bits, m.n, m.k};
    const std::vector<Bf16> xh = make_x(s.tokens, s.k, 3u);
    Bf16* dx = static_cast<Bf16*>(arena.take(xh.size() * sizeof(Bf16)));
    CHECK(hipMemcpy(dx, xh.data(), xh.size() * sizeof(Bf16), hipMemcpyHostToDevice) == hipSuccess);
    float* out = static_cast<float*>(arena.take(static_cast<std::size_t>(s.tokens) * s.n * 4));
    CHECK(hipMemset(out, 0, static_cast<std::size_t>(s.tokens) * s.n * 4) == hipSuccess);
    const std::size_t ws_bytes = exl3_linear_workspace_bytes(w, s.tokens);
    void* ws = arena.take(ws_bytes);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);

    const auto launch = [&] { run(w, dx, s.tokens, out, ws, ws_bytes, stream); };
    for (int i = 0; i < 5; ++i) launch();
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<double> ms;
    ms.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        launch();
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%-22s T=%3d  min %7.3f  p50 %7.3f  max %7.3f ms\n", s.name, s.tokens, ms.front(),
                ms[ms.size() / 2], ms.back());
    (void)hipStreamDestroy(stream);

    // The launch above is rot_rows + gemm; time the rotation alone so the K-loop numbers can be
    // separated from it.
    std::uint16_t* xr = static_cast<std::uint16_t*>(arena.take(static_cast<std::size_t>(s.tokens) * s.k * 2));
    const auto rot = [&] {
        exl3_had128(dx, s.tokens, s.k, w.suh, xr, nullptr);
    };
    rot();
    CHECK(hipStreamSynchronize(nullptr) == hipSuccess);
    std::vector<double> rms;
    for (int i = 0; i < 7; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        rot();
        CHECK(hipStreamSynchronize(nullptr) == hipSuccess);
        const auto t1 = std::chrono::steady_clock::now();
        rms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(rms.begin(), rms.end());
    std::printf("%-22s T=%3d  rot min %7.3f ms\n", s.name, s.tokens, rms.front());
    return ms.front();
}

}  // namespace

int main() {
    // The WS dispatch thresholds are static-initialised on the first exl3_linear call; make sure an
    // experiment left in the environment cannot change what this test measures.
#ifdef _WIN32
    (void)_putenv_s("QWR_EXL3_PREFILL_WS", "64");
    (void)_putenv_s("QWR_EXL3_WS_NMIN", "2048");
#else
    (void)setenv("QWR_EXL3_PREFILL_WS", "64", 1);
    (void)setenv("QWR_EXL3_WS_NMIN", "2048", 1);
#endif

    std::printf("[1] WS prefill vs 16-row WMMA prefill (bit-exact)\n");
    verify_shape(2048, 1024, 3, 128);
    verify_shape(2048, 1024, 6, 128);
    verify_shape(2048, 1024, 6, 512);
    // Partial 128-row tiles exercise the epilogue phase count.
    verify_shape(2048, 1024, 6, 64);
    verify_shape(2048, 1024, 6, 96);
    verify_shape(2048, 1024, 6, 200);

    std::printf("[2] timing (min of 25)\n");
    {
        hipDeviceProp_t dp{};
        if (hipGetDeviceProperties(&dp, 0) == hipSuccess) {
            std::printf("    device: %s  CUs=%d  smem/block=%zu smem/CU=%zu regs/CU=%d\n", dp.name,
                        dp.multiProcessorCount, static_cast<std::size_t>(dp.sharedMemPerBlock),
                        static_cast<std::size_t>(dp.sharedMemPerMultiprocessor),
                        dp.regsPerMultiprocessor);
        }
    }
    const TimedShape shapes[] = {
        {"gdn.qkv  2048x8192", 2048, 8192, 6, 512},
        {"gdn.z    2048x4096", 2048, 4096, 6, 512},
        {"gdn.out  4096x2048", 4096, 2048, 6, 512},
        {"qsa.q    2048x8192", 2048, 8192, 6, 512},
        {"gr.up     256x8192", 256, 8192, 8, 512},
        {"gdn.qkv  2048x8192", 2048, 8192, 6, 128},
    };
    Arena arena;
    arena.init(std::size_t(128) << 20);
    for (const auto& s : shapes) (void)time_shape(s, 25, arena);

    if (g_failures != 0) {
        std::printf("%d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
