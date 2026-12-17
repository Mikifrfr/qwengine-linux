// EXL3 kernel acceptance test: the device kernels against an independent CPU reference of the
// same math, on synthetic trellis data (random 16-bit states, which is what the real quantizer
// emits: the trellis bits are the Viterbi states of the mcg hash, so they are uniformly random).
//
//   1. reconstruct_tile (original basis = suh*H*W_hat*H*svh) for K = 2, 3, 4, 6
//   2. H128 rotation (exl3_had128)
//   3. exl3_linear for T = 1, 8, 32 (wave32 GEMV + WMMA prefill), StoreF32 / StoreBf16 / GrWrite
//   4. exl3_moe for T = 1, 8, 16 (up decode, down+combine; T=16 checks every output row) and
//      prefill vs decode
//
// The CPU reference reads the trellis bit by bit (state p = the 16-bit window ending at bit
// (p+1)*K of the tile read MSB-first) and scatters with the (lane, j) -> (r, c) map; the kernels
// extract the same window with a three-word funnel shift. They agree only if both are right.
#include "kernels/exl3/exl3.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gr/gr.h"
#include "kernels/moe/moe.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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

// ---------------------------------------------------------------------------------- fp16 helpers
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

float h_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x3ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e           = -1;
            std::uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++e;
            }
            m    = m & 0x3ffu;
            bits = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float f16r(float x) { return h_to_f32(f32_to_h(x)); }

std::uint16_t bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t r = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<std::uint16_t>((u + r) >> 16);
}

float bf16_round(float f) {
    const std::uint32_t u = static_cast<std::uint32_t>(bf16_bits(f)) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float bf16_host(Bf16 v) { return bf16_to_float(v); }
float bf16_host_bits(std::uint16_t b) { return bf16_to_float(bf16_from_bits(b)); }

// -------------------------------------------------------------------------------- mcg + trellis
float mcg_decode(std::uint16_t state) {
    std::uint32_t u = static_cast<std::uint32_t>(state) * 0xCBAC1FEDu;
    u               = (u & 0x8fff8fffu) ^ 0x3b603b60u;
    const float lo  = h_to_f32(static_cast<std::uint16_t>(u & 0xffffu));
    const float hi  = h_to_f32(static_cast<std::uint16_t>(u >> 16));
    return f16r(lo + hi);
}

// Tile bit t (MSB-first inside each 32-bit word; the trellis is a little-endian uint16 array).
bool tile_bit(const std::uint16_t* tile, int t, int bits) {
    const int span = 256 * bits;
    t              = ((t % span) + span) % span;
    const std::uint32_t w = static_cast<std::uint32_t>(tile[2 * (t >> 5)]) |
                            (static_cast<std::uint32_t>(tile[2 * (t >> 5) + 1]) << 16);
    return ((w >> (31 - (t & 31))) & 1u) != 0u;
}

// The 16-bit codebook state of step p: the window that ends at bit (p+1)*bits, first bit = MSB.
std::uint16_t tile_state(const std::uint16_t* tile, int p, int bits) {
    const int end   = (p + 1) * bits;
    std::uint32_t v = 0;
    for (int k = 0; k < 16; ++k) v = (v << 1) | (tile_bit(tile, end - 16 + k, bits) ? 1u : 0u);
    return static_cast<std::uint16_t>(v);
}

// Pack 256 states: state p's K bits are the tile's bits (p*K .. p*K+K-1), most significant first.
void pack_tile(std::uint16_t* tile, const std::uint16_t* states, int bits) {
    const int span = 256 * bits;
    for (int i = 0; i < span / 16; ++i) tile[i] = 0;
    for (int p = 0; p < 256; ++p) {
        for (int k = 0; k < bits; ++k) {
            if (((states[p] >> (bits - 1 - k)) & 1u) == 0u) continue;
            const int t        = p * bits + k;
            const int w        = t >> 5;
            const int b        = 31 - (t & 31);
            std::uint32_t word = static_cast<std::uint32_t>(tile[2 * w]) |
                                 (static_cast<std::uint32_t>(tile[2 * w + 1]) << 16);
            word |= (1u << b);
            tile[2 * w]     = static_cast<std::uint16_t>(word & 0xffffu);
            tile[2 * w + 1] = static_cast<std::uint16_t>(word >> 16);
        }
    }
}

// W_hat[r][c] of one 16x16 tile, straight from the bit stream.
void tile_weights(const std::uint16_t* tile, int bits, float (&w)[16][16]) {
    for (int p = 0; p < 256; ++p) {
        const int lane = p >> 3;
        const int j    = p & 7;
        const int r    = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
        const int c    = (lane >> 2) + 8 * (j >> 2);
        w[r][c]        = mcg_decode(tile_state(tile, p, bits));
    }
}

// ------------------------------------------------------------------------------------ hadamard
void had128_ref(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]                    = a + b;
                v[j + h]                = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

// ------------------------------------------------------------------------------------- matrices
struct CpuMatrix {
    int k = 0, n = 0, bits = 0;
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh, svh;
    std::vector<float> what;  // [k][n] rotated-basis weights
};

void build_matrix(CpuMatrix& m, int k, int n, int bits, std::mt19937& rng, int sign_seed) {
    m.k    = k;
    m.n    = n;
    m.bits = bits;
    const int tile16 = 16 * bits;
    m.trellis.assign(static_cast<std::size_t>(k / 16) * (n / 16) * tile16, 0);
    std::uniform_int_distribution<int> st(0, 65535);
    std::uniform_int_distribution<int> sg(0, 1);
    std::mt19937 rng_sign(static_cast<unsigned>(sign_seed));
    m.suh.resize(k);
    m.svh.resize(n);
    for (int i = 0; i < k; ++i) m.suh[i] = f32_to_h(sg(rng_sign) ? -1.0f : 1.0f);
    for (int i = 0; i < n; ++i) m.svh[i] = f32_to_h(sg(rng_sign) ? -1.0f : 1.0f);

    m.what.assign(static_cast<std::size_t>(k) * n, 0.0f);
    std::vector<std::uint16_t> states(256);
    for (int kt = 0; kt < k / 16; ++kt) {
        for (int nt = 0; nt < n / 16; ++nt) {
            std::uint16_t* tile =
                m.trellis.data() + (static_cast<std::size_t>(kt) * (n / 16) + nt) * tile16;
            for (int p = 0; p < 256; ++p) states[p] = static_cast<std::uint16_t>(st(rng));
            pack_tile(tile, states.data(), bits);
            float w[16][16];
            tile_weights(tile, bits, w);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    m.what[static_cast<std::size_t>(kt * 16 + r) * n + nt * 16 + c] = w[r][c];
        }
    }
}

// y = H128(H128(x*suh) W_hat) * svh for one row (x and y in FP32).
void ref_mv(const CpuMatrix& m, const float* x, float* y) {
    std::vector<float> xr(m.k);
    for (int c0 = 0; c0 < m.k; c0 += 128) {
        for (int i = 0; i < 128; ++i) xr[c0 + i] = x[c0 + i] * h_to_f32(m.suh[c0 + i]);
        had128_ref(&xr[c0]);
        for (int i = 0; i < 128; ++i) xr[c0 + i] = f16r(xr[c0 + i]);  // the device holds fp16
    }
    std::vector<double> acc(m.n, 0.0);
    for (int r = 0; r < m.k; ++r) {
        const double xv  = xr[r];
        const float* row = m.what.data() + static_cast<std::size_t>(r) * m.n;
        for (int c = 0; c < m.n; ++c) acc[c] += xv * row[c];
    }
    for (int c0 = 0; c0 < m.n; c0 += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = static_cast<float>(acc[c0 + i]);
        had128_ref(v);
        for (int i = 0; i < 128; ++i) y[c0 + i] = v[i] * h_to_f32(m.svh[c0 + i]);
    }
}

// y = H128(xr @ what) * svh for an already rotated (fp16, sampled) input row.
void ref_mv_rot(const CpuMatrix& m, const float* xr, float* y) {
    std::vector<double> acc(m.n, 0.0);
    for (int r = 0; r < m.k; ++r) {
        const double xv  = xr[r];
        const float* row = m.what.data() + static_cast<std::size_t>(r) * m.n;
        for (int c = 0; c < m.n; ++c) acc[c] += xv * row[c];
    }
    for (int c0 = 0; c0 < m.n; c0 += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = static_cast<float>(acc[c0 + i]);
        had128_ref(v);
        for (int i = 0; i < 128; ++i) y[c0 + i] = v[i] * h_to_f32(m.svh[c0 + i]);
    }
}

double rel_rms(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num / a.size());
}

double rms_of(const float* p, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(p[i]) * p[i];
    return std::sqrt(s / std::max(1, n));
}

double row_err_rms(const float* got, const float* want, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        s += d * d;
    }
    return std::sqrt(s / std::max(1, n));
}

// ------------------------------------------------------------------------------------- device buf
struct DevBuf {
    void* p        = nullptr;
    std::size_t sz = 0;
    DevBuf()       = default;
    explicit DevBuf(std::size_t n) { alloc(n); }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { release(); }
    void alloc(std::size_t n) {
        release();
        sz = n ? n : 1;
        if (hipMalloc(&p, sz) != hipSuccess) {
            std::printf("FAIL: hipMalloc(%zu)\n", sz);
            std::exit(1);
        }
    }
    void release() {
        if (p) hipFree(p);
        p  = nullptr;
        sz = 0;
    }
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
    void upload(const void* src, std::size_t bytes) {
        if (p == nullptr) alloc(bytes);
        if (hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) != hipSuccess) std::printf("FAIL: upload\n");
    }
    void download(void* dst, std::size_t bytes) const {
        if (hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost) != hipSuccess) std::printf("FAIL: download\n");
    }
};

Exl3Weight bind(const CpuMatrix& m, DevBuf& tr, DevBuf& suh, DevBuf& svh) {
    tr.alloc(m.trellis.size() * 2);
    suh.alloc(m.suh.size() * 2);
    svh.alloc(m.svh.size() * 2);
    tr.upload(m.trellis.data(), m.trellis.size() * 2);
    suh.upload(m.suh.data(), m.suh.size() * 2);
    svh.upload(m.svh.data(), m.svh.size() * 2);
    return Exl3Weight{tr.as<std::uint16_t>(), reinterpret_cast<const __half*>(suh.as<std::uint16_t>()),
                      reinterpret_cast<const __half*>(svh.as<std::uint16_t>()), m.bits, m.n, m.k};
}

// -------------------------------------------------------------------------------------- 1. tiles
void test_reconstruct() {
    std::printf("[1] reconstruct_tile (original basis, K = 2, 3, 4, 6)\n");
    for (int bits : {2, 3, 4, 6}) {
        std::mt19937 rng(static_cast<unsigned>(0x1234 + bits));
        CpuMatrix m;
        build_matrix(m, 256, 256, bits, rng, 99 + bits);
        DevBuf tr, suh, svh, out;
        const Exl3Weight w = bind(m, tr, suh, svh);
        out.alloc(static_cast<std::size_t>(m.k) * m.n * 2);
        exl3_reconstruct_f16(w, out.as<std::uint16_t>(), 0, m.n, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);

        std::vector<std::uint16_t> got(out.sz / 2);
        out.download(got.data(), got.size() * 2);
        double num = 0.0, den = 0.0;
        int exact  = 0;
        // Reference: row transform over n fused with svh, then the column transform over k fused
        // with suh (suh cannot be applied before the k transform: that one mixes rows).
        std::vector<float> want(static_cast<std::size_t>(m.k) * m.n);
        for (int r = 0; r < m.k; ++r) {
            for (int c = 0; c < m.n; c += 128) {
                float row[128];
                for (int i = 0; i < 128; ++i)
                    row[i] = m.what[static_cast<std::size_t>(r) * m.n + c + i];
                had128_ref(row);
                for (int i = 0; i < 128; ++i)
                    want[static_cast<std::size_t>(r) * m.n + c + i] = row[i] * h_to_f32(m.svh[c + i]);
            }
        }
        for (int kb = 0; kb < m.k; kb += 128) {
            for (int c = 0; c < m.n; ++c) {
                float col[128];
                for (int i = 0; i < 128; ++i)
                    col[i] = want[static_cast<std::size_t>(kb + i) * m.n + c];
                had128_ref(col);
                for (int i = 0; i < 128; ++i)
                    want[static_cast<std::size_t>(kb + i) * m.n + c] =
                        col[i] * h_to_f32(m.suh[kb + i]);
            }
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            const float g = h_to_f32(got[i]);
            num += (static_cast<double>(g) - want[i]) * (static_cast<double>(g) - want[i]);
            den += static_cast<double>(want[i]) * want[i];
            exact += (got[i] == f32_to_h(f16r(want[i]))) ? 1 : 0;
        }
        const double rr = std::sqrt(num / den);
        std::printf("    K=%d  rel_rms %.3e  exact %d/%d\n", bits, rr, exact, m.k * m.n);
        CHECK(rr <= 1e-3);
        CHECK(exact == m.k * m.n);

        // Cross-check against the (already verified) linear path: a one-hot input row r yields
        // W_orig[r][:] exactly like reconstruct does.
        {
            const int rows = 4;
            std::vector<Bf16> xh(static_cast<std::size_t>(rows) * m.k, bf16_from_bits(0));
            for (int r = 0; r < rows; ++r) xh[static_cast<std::size_t>(r) * m.k + r] = float_to_bf16(1.0f);
            DevBuf dx, dout, dws;
            dx.upload(xh.data(), xh.size() * 2);
            dout.alloc(static_cast<std::size_t>(rows) * m.n * 4);
            dws.alloc(exl3_linear_workspace_bytes(w, rows));
            exl3_linear(dx.as<Bf16>(), rows, w, linear_store_f32(dout.as<float>()), dws.p, dws.sz,
                        nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<float> lin(static_cast<std::size_t>(rows) * m.n);
            dout.download(lin.data(), lin.size() * 4);
            std::vector<float> a(static_cast<std::size_t>(rows) * m.n), b = a;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < m.n; ++c) {
                    a[static_cast<std::size_t>(r) * m.n + c] =
                        h_to_f32(got[static_cast<std::size_t>(r) * m.n + c]);
                    b[static_cast<std::size_t>(r) * m.n + c] = lin[static_cast<std::size_t>(r) * m.n + c];
                }
            const double rl = rel_rms(a, b);
            std::printf("    K=%d  reconstruct vs linear rel_rms %.3e\n", bits, rl);
            CHECK(rl <= 2e-3);

            // Both against the already-verified CPU matvec on the same one-hot rows.
            std::vector<float> cref(static_cast<std::size_t>(rows) * m.n);
            for (int r = 0; r < rows; ++r) {
                std::vector<float> xf(static_cast<std::size_t>(m.k), 0.0f);
                xf[static_cast<std::size_t>(r)] = 1.0f;
                ref_mv(m, xf.data(), &cref[static_cast<std::size_t>(r) * m.n]);
            }
            std::printf("    K=%d  reconstruct vs ref rel_rms %.3e, linear vs ref rel_rms %.3e\n",
                        bits, rel_rms(a, cref), rel_rms(b, cref));
        }
    }
}

// ---------------------------------------------------------------------------------------- 2. H128
void test_had128() {
    std::printf("[2] exl3_had128\n");
    const int k = 384, rows = 5;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> sg(0, 1);
    std::vector<std::uint16_t> suh(k);
    std::vector<Bf16> x(static_cast<std::size_t>(rows) * k);
    for (int i = 0; i < k; ++i) suh[i] = f32_to_h(sg(rng) ? -1.0f : 1.0f);
    for (auto& v : x) v = float_to_bf16(u(rng));

    DevBuf dx, dsuh, dout;
    dx.upload(x.data(), x.size() * 2);
    dsuh.upload(suh.data(), suh.size() * 2);
    dout.alloc(static_cast<std::size_t>(16) * k * 2);
    exl3_had128(dx.as<Bf16>(), rows, k, reinterpret_cast<const __half*>(dsuh.as<std::uint16_t>()),
                dout.as<std::uint16_t>(), nullptr);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<std::uint16_t> got(static_cast<std::size_t>(16) * k);
    dout.download(got.data(), got.size() * 2);

    std::vector<float> a, b;
    for (int t = 0; t < rows; ++t) {
        for (int c0 = 0; c0 < k; c0 += 128) {
            float v[128];
            for (int i = 0; i < 128; ++i)
                v[i] = bf16_host(x[static_cast<std::size_t>(t) * k + c0 + i]) *
                       h_to_f32(suh[c0 + i]);
            had128_ref(v);
            for (int i = 0; i < 128; ++i) {
                a.push_back(h_to_f32(got[static_cast<std::size_t>(t) * k + c0 + i]));
                b.push_back(f16r(v[i]));
            }
        }
    }
    const double rr = rel_rms(a, b);
    std::printf("    rel_rms %.3e\n", rr);
    CHECK(rr <= 1e-3);
    bool pad_zero = true;
    for (int t = rows; t < 16; ++t)
        for (int c = 0; c < k; ++c) pad_zero &= got[static_cast<std::size_t>(t) * k + c] == 0;
    CHECK(pad_zero);
}

// --------------------------------------------------------------------------------------- 3. linear
void test_linear() {
    std::printf("[3] exl3_linear (T = 1, 8, 32)\n");
    const int k = 512, n = 256;
    for (int bits : {2, 3, 4, 6}) {
        std::mt19937 rng(static_cast<unsigned>(0x500 + bits));
        CpuMatrix m;
        build_matrix(m, k, n, bits, rng, 11 * bits);
        DevBuf tr, suh, svh;
        const Exl3Weight w = bind(m, tr, suh, svh);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);

        for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 32}) {
            std::vector<Bf16> x(static_cast<std::size_t>(tokens) * k);
            for (auto& v : x) v = float_to_bf16(u(rng));
            std::vector<float> want(static_cast<std::size_t>(tokens) * n);
            for (int t = 0; t < tokens; ++t) {
                std::vector<float> xf(k);
                for (int i = 0; i < k; ++i) xf[i] = bf16_host(x[static_cast<std::size_t>(t) * k + i]);
                ref_mv(m, xf.data(), &want[static_cast<std::size_t>(t) * n]);
            }

            DevBuf dx, dout, dws;
            dx.upload(x.data(), x.size() * 2);
            dws.alloc(exl3_linear_workspace_bytes(w, tokens));

            dout.alloc(static_cast<std::size_t>(tokens) * n * 4);
            exl3_linear(dx.as<Bf16>(), tokens, w, linear_store_f32(dout.as<float>()), dws.p, dws.sz,
                        nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<float> got(static_cast<std::size_t>(tokens) * n);
            dout.download(got.data(), got.size() * 4);
            const double rr = rel_rms(got, want);
            std::printf("    K=%d T=%2d store_f32  rel_rms %.3e\n", bits, tokens, rr);
            CHECK(rr <= 1e-3);

            // BF16 output: compare against the same values rounded to BF16.
            std::vector<float> want16(want.size());
            for (std::size_t i = 0; i < want.size(); ++i) want16[i] = bf16_round(want[i]);
            dout.alloc(static_cast<std::size_t>(tokens) * n * 2);
            exl3_linear(dx.as<Bf16>(), tokens, w,
                        linear_store_bf16(reinterpret_cast<Bf16*>(dout.as<float>())), dws.p, dws.sz,
                        nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<std::uint16_t> got16(static_cast<std::size_t>(tokens) * n);
            dout.download(got16.data(), got16.size() * 2);
            std::vector<float> as_f(got16.size());
            for (std::size_t i = 0; i < got16.size(); ++i) as_f[i] = bf16_host_bits(got16[i]);
            const double rr16 = rel_rms(as_f, want16);
            std::printf("    K=%d T=%2d store_bf16 rel_rms %.3e\n", bits, tokens, rr16);
            CHECK(rr16 <= 1e-3);
        }

        // GrWrite: X[t][s] += inj[t][s] * y, one token (T = 1).
        {
            const int tokens = 1;
            std::vector<Bf16> x(static_cast<std::size_t>(k));
            for (auto& v : x) v = float_to_bf16(u(rng));
            std::vector<float> want(n), xf(k);
            for (int i = 0; i < k; ++i) xf[i] = bf16_host(x[static_cast<std::size_t>(i)]);
            ref_mv(m, xf.data(), want.data());

            std::vector<float> X(4 * static_cast<std::size_t>(n));
            const std::vector<float> inj{0.5f, -1.25f, 2.0f, 0.125f};
            for (auto& v : X) v = u(rng);
            std::vector<float> wantX = X;
            for (int s = 0; s < 4; ++s)
                for (int c = 0; c < n; ++c)
                    wantX[static_cast<std::size_t>(s) * n + c] +=
                        inj[s] * want[static_cast<std::size_t>(c)];

            DevBuf dx, dX, dinj, dws;
            dx.upload(x.data(), x.size() * 2);
            dX.upload(X.data(), X.size() * 4);
            dinj.upload(inj.data(), inj.size() * 4);
            dws.alloc(exl3_linear_workspace_bytes(w, tokens));
            exl3_linear(dx.as<Bf16>(), tokens, w, linear_gr_write(dX.as<float>(), dinj.as<float>()),
                        dws.p, dws.sz, nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<float> got(X.size());
            dX.download(got.data(), got.size() * 4);
            const double rr = rel_rms(got, wantX);
            std::printf("    K=%d T= 1 gr_write   rel_rms %.3e\n", bits, rr);
            CHECK(rr <= 1e-3);
        }
    }
}

// ------------------------------------------------------------- 3b. GR projection shapes (8 bit)
// The two hyper-connection projections are the extreme GEMV shapes of the model: `down` is
// 8192 x 256 (4 column blocks x 512 k tiles) and `up` is 256 x 8192 (128 column blocks x 16 k
// tiles). They drive the slice geometry to opposite ends - `down` needs many k slices to reach the
// DRAM knee, `up` must not be k-split at all - and `up` is the shape that used to be handed one more
// slice than it has k tiles: the extra slice returned without writing its fp32 partial plane, which
// out_had then summed into every output element.
void test_gr_shapes() {
    std::printf("[3b] exl3_linear on the GR projection shapes\n");
    const int bits = 8;  // both GR matrices are 8-bit in the checkpoint
    struct Shape {
        int k, n;
        const char* name;
    };
    for (const Shape& s : {Shape{8192, 256, "down 8192x256"}, Shape{256, 8192, "up 256x8192"}}) {
        std::mt19937 rng(static_cast<unsigned>(0x600 + s.n));
        CpuMatrix m;
        build_matrix(m, s.k, s.n, bits, rng, 7 + s.n);
        DevBuf tr, suh, svh;
        const Exl3Weight w = bind(m, tr, suh, svh);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (int tokens : {1, 5}) {
            std::vector<Bf16> x(static_cast<std::size_t>(tokens) * s.k);
            for (auto& v : x) v = float_to_bf16(u(rng));
            std::vector<float> want(static_cast<std::size_t>(tokens) * s.n);
            for (int t = 0; t < tokens; ++t) {
                std::vector<float> xf(static_cast<std::size_t>(s.k));
                for (int i = 0; i < s.k; ++i)
                    xf[static_cast<std::size_t>(i)] =
                        bf16_host(x[static_cast<std::size_t>(t) * s.k + i]);
                ref_mv(m, xf.data(), &want[static_cast<std::size_t>(t) * s.n]);
            }

            DevBuf dx, dout, dws;
            dx.upload(x.data(), x.size() * 2);
            dws.alloc(exl3_linear_workspace_bytes(w, tokens));
            dout.alloc(static_cast<std::size_t>(tokens) * s.n * 4);
            exl3_linear(dx.as<Bf16>(), tokens, w, linear_store_f32(dout.as<float>()), dws.p, dws.sz,
                        nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            std::vector<float> got(static_cast<std::size_t>(tokens) * s.n);
            dout.download(got.data(), got.size() * 4);
            const double rr = rel_rms(got, want);
            std::printf("    %s T=%d rel_rms %.3e\n", s.name, tokens, rr);
            CHECK(rr <= 1e-3);
        }
    }
}

// ---------------------------------------------- 3c. T=1 pair-decode GEMV (QWR_GEMV_DWORD)
// The pair kernel is a layout-preserving T=1 rewrite, so it must be bit-identical to the legacy
// gemv_kernel and must not affect T=2. The selftest covers the host field math (bits 1..8, no GPU
// needed: test_exl3 --host-field-only) and the full exl3_linear output for bits 2/3/4/6/8.
void test_gemv_pair() {
    CHECK(exl3_gemv_pair_selftest() == 0);
}

// ------------------------------------------------------------------------------------------ 4. MoE
struct CpuExpert {
    CpuMatrix gate, up, down;
};

void pack_slab(std::vector<std::uint16_t>& dst, std::vector<std::uint16_t>& suh_dst,
               std::vector<std::uint16_t>& svh_dst, const std::vector<const CpuMatrix*>& src) {
    dst.clear();
    suh_dst.clear();
    svh_dst.clear();
    for (auto* m : src) {
        dst.insert(dst.end(), m->trellis.begin(), m->trellis.end());
        suh_dst.insert(suh_dst.end(), m->suh.begin(), m->suh.end());
        svh_dst.insert(svh_dst.end(), m->svh.begin(), m->svh.end());
    }
}

void test_moe() {
    std::printf("[4] exl3_moe (T = 1, 8, 16)\n");
    // This section builds canonical (legacy) trellis bytes itself, so it must read them with the
    // legacy layout even if the process environment requests the load-time repack.
    exl3_trellis_set_layout(kExl3TrellisLayoutLegacy);
    const int kHid = kMoeHidden, kInt = kMoeInter, kE = 16, topk = kMoeTopK;
    std::mt19937 rng(0xbeef);

    std::vector<CpuExpert> exps(kE);
    for (int e = 0; e < kE; ++e) {
        build_matrix(exps[e].gate, kHid, kInt, 3, rng, 1000 + e);
        build_matrix(exps[e].up, kHid, kInt, 3, rng, 2000 + e);
        build_matrix(exps[e].down, kInt, kHid, 3, rng, 3000 + e);
    }
    std::vector<const CpuMatrix*> g, up, dn;
    for (int e = 0; e < kE; ++e) {
        g.push_back(&exps[e].gate);
        up.push_back(&exps[e].up);
        dn.push_back(&exps[e].down);
    }
    std::vector<std::uint16_t> gtr, gsu, gsv, utr, usu, usv, dtr, dsu, dsv;
    pack_slab(gtr, gsu, gsv, g);
    pack_slab(utr, usu, usv, up);
    pack_slab(dtr, dsu, dsv, dn);

    DevBuf dgtr, dgsu, dgsv, dutr, dusu, dusv, ddtr, ddsu, ddsv;
    dgtr.upload(gtr.data(), gtr.size() * 2);
    dgsu.upload(gsu.data(), gsu.size() * 2);
    dgsv.upload(gsv.data(), gsv.size() * 2);
    dutr.upload(utr.data(), utr.size() * 2);
    dusu.upload(usu.data(), usu.size() * 2);
    dusv.upload(usv.data(), usv.size() * 2);
    ddtr.upload(dtr.data(), dtr.size() * 2);
    ddsu.upload(dsu.data(), dsu.size() * 2);
    ddsv.upload(dsv.data(), dsv.size() * 2);

    auto view = [](const DevBuf& tr, const DevBuf& su, const DevBuf& sv, int kk, int nn) {
        return Exl3Weight{tr.as<std::uint16_t>(), reinterpret_cast<const __half*>(su.as<std::uint16_t>()),
                          reinterpret_cast<const __half*>(sv.as<std::uint16_t>()), 3, nn, kk};
    };
    const Exl3Experts dev = exl3_experts_separate(view(dgtr, dgsu, dgsv, kHid, kInt),
                                                  view(dutr, dusu, dusv, kHid, kInt),
                                                  view(ddtr, ddsu, ddsv, kInt, kHid), kE);

    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const int max_tokens = 128;
    DevBuf dws;
    dws.alloc(exl3_moe_workspace_bytes(max_tokens));
    Exl3MoeWorkspace ws = make_exl3_moe_workspace(dws.p, max_tokens);

    struct Routing {
        const char* name;
        int M;
        std::vector<std::int32_t> idx;
    };
    std::vector<Routing> routings;
    auto recirc = [&](int M) {
        Routing r{"recirc", M, std::vector<std::int32_t>(std::size_t(M) * topk)};
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < topk; ++k) {
                int e = (t * 3 + k * 2 + 1) % kE;
                int bumps = 0;
                while (std::find(r.idx.begin() + t * topk, r.idx.begin() + t * topk + k, e) !=
                       r.idx.begin() + t * topk + k) {
                    e = (e + 1) % kE;
                    ++bumps;
                    if (bumps > 64) break;
                }
                r.idx[static_cast<std::size_t>(t * topk + k)] = e;
            }
        }
        return r;
    };
    // 128-slot mask stress: tokens 0..7 route experts 0..7, tokens 8..15 route experts 4..11.
    // Experts 0..3 appear only in mask word 0, 8..11 only in word 1, and 4..7 in both words; each
    // of 4..7 is routed by all 16 tokens, exercising the >8-slot epilogue too.
    auto split_half = [&](int M) {
        Routing r{"split-half", M, std::vector<std::int32_t>(std::size_t(M) * topk)};
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < topk; ++k) {
                const int base = t < 8 ? 0 : 4;
                r.idx[static_cast<std::size_t>(t * topk + k)] = base + ((t + k) % 8);
            }
        }
        return r;
    };
    routings.push_back(recirc(1));
    routings.push_back(recirc(8));
    routings.push_back(split_half(16));

    for (const Routing& routing : routings) {
        const int M         = routing.M;
        const auto& idx     = routing.idx;
        const int slots     = M * topk;
        std::vector<float> wts(slots), sh_gate(M), inj(M * 4),
            y_shared(static_cast<std::size_t>(M) * kHid);
        for (auto& w : wts) w = 1.0f / topk;
        std::vector<Bf16> x(static_cast<std::size_t>(M) * kHid);
        for (auto& v : x) v = float_to_bf16(u(rng));
        // The kernel contract reads ws.sh_gate as an already-sigmoided value.
        for (auto& v : sh_gate) {
            const float logit = 0.25f + 0.1f * u(rng);
            v                 = 1.0f / (1.0f + expf(-logit));
        }
        for (auto& v : inj) v = u(rng);
        for (auto& v : y_shared) v = u(rng);
        std::vector<float> X(static_cast<std::size_t>(M) * 4 * kHid);
        for (auto& v : X) v = u(rng);

        // ---- CPU reference
        std::vector<float> ref_act(static_cast<std::size_t>(slots) * kInt);
        std::vector<float> ref_yrot(static_cast<std::size_t>(slots) * kHid);
        for (int s = 0; s < slots; ++s) {
            const int e = idx[s];
            const int t = s / topk;
            std::vector<float> xf(kHid);
            for (int i = 0; i < kHid; ++i)
                xf[i] = bf16_host(x[static_cast<std::size_t>(t) * kHid + i]);
            std::vector<float> g(kInt), uu(kInt);
            ref_mv(exps[e].gate, xf.data(), g.data());
            ref_mv(exps[e].up, xf.data(), uu.data());
            for (int c = 0; c < kInt; ++c) {
                const float gv = g[c];
                ref_act[static_cast<std::size_t>(s) * kInt + c] =
                    bf16_round(gv / (1.0f + expf(-gv)) * uu[c]);
            }
            std::vector<float> ar(kInt);
            for (int c0 = 0; c0 < kInt; c0 += 128) {
                for (int i = 0; i < 128; ++i)
                    ar[c0 + i] = ref_act[static_cast<std::size_t>(s) * kInt + c0 + i] *
                                 h_to_f32(exps[e].down.suh[c0 + i]);
                had128_ref(&ar[c0]);
                for (int i = 0; i < 128; ++i) ar[c0 + i] = f16r(ar[c0 + i]);
            }
            ref_mv_rot(exps[e].down, ar.data(), &ref_yrot[static_cast<std::size_t>(s) * kHid]);
        }
        std::vector<float> refX = X;
        for (int t = 0; t < M; ++t) {
            for (int c = 0; c < kHid; ++c) {
                double acc = 0.0;
                for (int k = 0; k < topk; ++k) {
                    const int s = t * topk + k;
                    acc += static_cast<double>(wts[s]) *
                           ref_yrot[static_cast<std::size_t>(s) * kHid + c];
                }
                acc += static_cast<double>(sh_gate[t]) *
                       y_shared[static_cast<std::size_t>(t) * kHid + c];
                const float y = static_cast<float>(acc);
                for (int st = 0; st < 4; ++st)
                    refX[(static_cast<std::size_t>(t) * 4 + st) * kHid + c] += inj[t * 4 + st] * y;
            }
        }

        // ---- device
        DevBuf dx, dX, dinj, dsh, dys;
        dx.upload(x.data(), x.size() * 2);
        dX.upload(X.data(), X.size() * 4);
        dinj.upload(inj.data(), inj.size() * 4);
        dsh.upload(sh_gate.data(), sh_gate.size() * 4);
        dys.upload(y_shared.data(), y_shared.size() * 4);
        hipMemcpy(ws.idx, idx.data(), sizeof(std::int32_t) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.wts, wts.data(), sizeof(float) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.sh_gate, sh_gate.data(), sizeof(float) * M, hipMemcpyHostToDevice);

        exl3_moe_up_decode(dx.as<Bf16>(), M, dev, ws, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::uint16_t> dact(static_cast<std::size_t>(slots) * kInt);
        hipMemcpy(dact.data(), ws.act, dact.size() * 2, hipMemcpyDeviceToHost);
        std::vector<float> act_f(dact.size());
        for (std::size_t i = 0; i < dact.size(); ++i) act_f[i] = bf16_host_bits(dact[i]);
        const double rr_act = rel_rms(act_f, ref_act);
        std::printf("    T=%d %-10s act     rel_rms %.3e\n", M, routing.name, rr_act);

        CHECK(rr_act <= 1e-3);
        if (M == 16) {
            // Per-row tripwire for a dropped or misrouted slot: every row's error RMS must stay
            // within 1% of the whole reference RMS. A dropped row is off by ~100% and fails; the
            // aggregate 1e-3 bound above still enforces the actual precision (the residual
            // 1..2e-3 rows here are single bf16-ulp differences on large elements).
            constexpr double kRowBind = 1e-2;
            const double ref_scale = rms_of(ref_act.data(), static_cast<int>(ref_act.size()));
            int bad_rows = 0;
            double worst = 0.0;
            int worst_row = -1;
            for (int s = 0; s < slots; ++s) {
                const double e = row_err_rms(&act_f[static_cast<std::size_t>(s) * kInt],
                                             &ref_act[static_cast<std::size_t>(s) * kInt], kInt);
                if (e / ref_scale > worst) {
                    worst     = e / ref_scale;
                    worst_row = s;
                }
                if (!(e <= kRowBind * ref_scale)) ++bad_rows;
            }
            std::printf("    T=16 act per-row: %d/%d rows within 1%% of global (worst row %d: "
                        "%.3e)\n",
                        slots - bad_rows, slots, worst_row, worst);
            CHECK(bad_rows == 0);
        }

        exl3_moe_down_combine_decode(M, dev, dys.as<float>(), dinj.as<float>(), dX.as<float>(), ws,
                                     nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        {
            std::vector<float> dyrot(static_cast<std::size_t>(slots) * kHid);
            hipMemcpy((void*)dyrot.data(), (const void*)ws.yrot, dyrot.size() * 4,
                      hipMemcpyDeviceToHost);
            const double rr_y = rel_rms(dyrot, ref_yrot);
            std::printf("    T=%d %-10s yrot    rel_rms %.3e\n", M, routing.name, rr_y);
            CHECK(rr_y <= 1e-3);
            if (M == 16) {
                constexpr double kRowBind = 1e-2;
                const double ref_scale = rms_of(ref_yrot.data(), static_cast<int>(ref_yrot.size()));
                int bad_rows = 0;
                double worst = 0.0;
                int worst_row = -1;
                for (int s = 0; s < slots; ++s) {
                    const double e =
                        row_err_rms(&dyrot[static_cast<std::size_t>(s) * kHid],
                                    &ref_yrot[static_cast<std::size_t>(s) * kHid], kHid);
                    if (e / ref_scale > worst) {
                        worst     = e / ref_scale;
                        worst_row = s;
                    }
                    if (!(e <= kRowBind * ref_scale)) ++bad_rows;
                }
                std::printf(
                    "    T=16 yrot per-row: %d/%d rows within 1%% of global (worst row %d: "
                    "%.3e)\n",
                    slots - bad_rows, slots, worst_row, worst);
                CHECK(bad_rows == 0);
            }
        }
        std::vector<float> gotX(X.size());
        dX.download(gotX.data(), gotX.size() * 4);
        const double rr_x = rel_rms(gotX, refX);
        std::printf("    T=%d %-10s X       rel_rms %.3e\n", M, routing.name, rr_x);
        CHECK(rr_x <= 1e-3);
        if (M == 16) {
            constexpr double kRowBind = 1e-2;
            const double ref_scale = rms_of(refX.data(), static_cast<int>(refX.size()));
            int bad_rows = 0;
            double worst = 0.0;
            int worst_row = -1;
            for (int t = 0; t < M; ++t) {
                const double e =
                    row_err_rms(&gotX[static_cast<std::size_t>(t) * 4 * kHid],
                                &refX[static_cast<std::size_t>(t) * 4 * kHid], 4 * kHid);
                if (e / ref_scale > worst) {
                    worst     = e / ref_scale;
                    worst_row = t;
                }
                if (!(e <= kRowBind * ref_scale)) ++bad_rows;
            }
            std::printf(
                "    T=16 X per-token: %d/%d rows within 1%% of global (worst token %d: %.3e)\n",
                M - bad_rows, M, worst_row, worst);
            CHECK(bad_rows == 0);
        }
    }

    // [4b] w4-moefuse-b: the fused small-MoE path (QWR_MOE_FUSE_T1) must be bit-identical to the
    // split block at M = 1..4. Both run the same GEMV body and the same slice geometry; the fused
    // epilogue sums the k-slice partials in the same fixed order and keeps the SwiGLU activation in
    // registers for the down-input rotation. The gate is read per call (no cached static), so the
    // test can toggle it between the two runs of the same input.
    {
        const char* a3 = std::getenv("QWR_MOE_WMMA_VERIFY");
        if (a3 != nullptr && std::atoi(a3) != 0) {
            // A3 replaces the M >= 2 split-K reference with a different fp32 accumulation order,
            // so a bit-exact fused-vs-split comparison is only meaningful with A3 off.
            std::printf("    [4b] skipped: QWR_MOE_WMMA_VERIFY=1 is not bit-exact\n");
        } else {
            auto set_env = [](const char* name, const char* value) {
#ifdef _WIN32
                (void)_putenv_s(name, value);
#else
                if (value[0] != '\0')
                    (void)setenv(name, value, 1);
                else
                    (void)unsetenv(name);
#endif
            };
            std::printf("    [4b] fused T=1..4 vs split block (bit-exact)\n");
            for (int M = 1; M <= 4; ++M) {
                Routing routing = recirc(M);
                // M > 1: repeat token 0's 8 experts for every token so each unique expert carries M
                // slots. That is the duplicate-slot case the mask/dedup path exists for, and it
                // exercises the winner's multi-slot epilogue at Tokens = 2 and 4.
                if (M > 1) {
                    for (int t = 1; t < M; ++t)
                        for (int k = 0; k < topk; ++k)
                            routing.idx[static_cast<std::size_t>(t * topk + k)] = routing.idx[k];
                }
                const int slots       = M * topk;
                std::vector<float> wts(slots, 1.0f / topk), sh_gate(M, 0.5f), inj(std::size_t(M) * 4,
                                                                                0.25f),
                    y_shared(std::size_t(M) * kHid, 0.125f);
                std::vector<Bf16> x(std::size_t(M) * kHid);
                for (auto& v : x) v = float_to_bf16(u(rng));
                std::vector<float> X0(std::size_t(M) * 4 * kHid);
                for (auto& v : X0) v = u(rng);

                hipMemcpy(ws.idx, routing.idx.data(), sizeof(std::int32_t) * slots,
                          hipMemcpyHostToDevice);
                hipMemcpy(ws.wts, wts.data(), sizeof(float) * slots, hipMemcpyHostToDevice);
                hipMemcpy(ws.sh_gate, sh_gate.data(), sizeof(float) * M, hipMemcpyHostToDevice);

                auto run = [&](std::vector<std::uint16_t>& act, std::vector<float>& yrot,
                               std::vector<float>& X) {
                    DevBuf dx, dinj, dsh, dys, dX;
                    dx.upload(x.data(), x.size() * 2);
                    dinj.upload(inj.data(), inj.size() * 4);
                    dsh.upload(sh_gate.data(), sh_gate.size() * 4);
                    dys.upload(y_shared.data(), y_shared.size() * 4);
                    dX.upload(X0.data(), X0.size() * 4);
                    exl3_moe_up_decode(dx.as<Bf16>(), M, dev, ws, nullptr);
                    CHECK(hipDeviceSynchronize() == hipSuccess);
                    act.resize(std::size_t(slots) * kInt);
                    hipMemcpy(act.data(), ws.act, act.size() * 2, hipMemcpyDeviceToHost);
                    exl3_moe_down_combine_decode(M, dev, dys.as<float>(), dinj.as<float>(),
                                                 dX.as<float>(), ws, nullptr);
                    CHECK(hipDeviceSynchronize() == hipSuccess);
                    yrot.resize(std::size_t(slots) * kHid);
                    hipMemcpy(yrot.data(), ws.yrot, yrot.size() * 4, hipMemcpyDeviceToHost);
                    X.resize(X0.size());
                    dX.download(X.data(), X.size() * 4);
                };

                set_env("QWR_MOE_FUSE_T1", "0");
                std::vector<std::uint16_t> act0;
                std::vector<float> yrot0, Xa;
                run(act0, yrot0, Xa);
                set_env("QWR_MOE_FUSE_T1", "1");
                std::vector<std::uint16_t> act1;
                std::vector<float> yrot1, Xb;
                run(act1, yrot1, Xb);
                set_env("QWR_MOE_FUSE_T1", "");

                CHECK(act1.size() == act0.size() &&
                      std::memcmp(act0.data(), act1.data(), act0.size() * 2) == 0);
                CHECK(yrot1.size() == yrot0.size() &&
                      std::memcmp(yrot0.data(), yrot1.data(), yrot0.size() * 4) == 0);
                CHECK(Xa.size() == Xb.size() &&
                      std::memcmp(Xa.data(), Xb.data(), Xa.size() * 4) == 0);
                std::printf("    T=%d fused == split (act/yrot/X bit-exact)\n", M);
            }
        }
    }

    // [4c] QWR_SHEXP_BW: the split-K shared-expert decode must reproduce the dense path's gate
    // dot exactly (same gr_gate_f32 math) and its BF16 SwiGLU activation / down output to the same
    // fp32-rounding class as the routed QWR_MOE_TK_SPLIT path (the k grouping changes, not the
    // dot products). The fused scratch is run twice: the last-arrival counters are
    // atomicInc(slices - 1), so the second pass only starts at zero if the winner wrapped them.
    {
        std::printf("    [4c] shared-expert T=1 fusion vs dense (exact gate, split-K tolerance)\n");
        std::mt19937 rng(0x5c01);
        CpuMatrix mg, mu, md;
        build_matrix(mg, 2048, 512, 6, rng, 71);
        build_matrix(mu, 2048, 512, 6, rng, 72);
        build_matrix(md, 512, 2048, 6, rng, 73);
        DevBuf trg, sug, svg, tru, suu, svu, trd, sud, svd;
        const Exl3Weight wg = bind(mg, trg, sug, svg);
        const Exl3Weight wu = bind(mu, tru, suu, svu);
        const Exl3Weight wd = bind(md, trd, sud, svd);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<Bf16> x(2048);
        for (auto& v : x) v = float_to_bf16(u(rng));
        std::vector<float> gw(2048);
        for (auto& v : gw) v = 0.5f * u(rng);

        DevBuf dx, dgw, dws;
        dx.upload(x.data(), x.size() * 2);
        dgw.upload(gw.data(), gw.size() * 4);
        dws.alloc(std::max({exl3_linear_workspace_bytes(wg, 1), exl3_linear_workspace_bytes(wu, 1),
                            exl3_linear_workspace_bytes(wd, 1)}));

        // dense reference: gr_gate_f32 -> gate/up out_had -> swiglu -> down out_had
        DevBuf dgate, dact, dup, dys;
        dgate.alloc(4);
        dact.alloc(512 * 2);
        dup.alloc(512 * 2);
        dys.alloc(2048 * 4);
        gr_gate_f32(dgw.as<float>(), dx.as<Bf16>(), 1, dgate.as<float>(), nullptr);
        exl3_linear(dx.as<Bf16>(), 1, wg, linear_store_bf16(dact.as<Bf16>()), dws.p, dws.sz,
                    nullptr);
        exl3_linear(dx.as<Bf16>(), 1, wu, linear_store_bf16(dup.as<Bf16>()), dws.p, dws.sz,
                    nullptr);
        dflash_swiglu(dact.as<Bf16>(), dup.as<Bf16>(), 1, 512, dact.as<Bf16>(), nullptr);
        exl3_linear(dact.as<Bf16>(), 1, wd, linear_store_f32(dys.as<float>()), dws.p, dws.sz,
                    nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);

        // fused: rotate+gate dot, fused gate/up+SwiGLU+down rotate, down GEMV, out_had(down)
        DevBuf dst1;
        dst1.alloc(exl3_shared_t1_workspace_bytes());
        CHECK(hipMemset(dst1.p, 0, dst1.sz) == hipSuccess);
        const Exl3SharedT1Workspace st1 = make_exl3_shared_t1_workspace(dst1.p);
        DevBuf dgate_f, dact_f;
        dgate_f.alloc(4);
        dact_f.alloc(512 * 2);
        constexpr int down_slices = 8;  // Exl3SharedT1Workspace::part_down
        std::vector<float> partials(down_slices * md.n);
        auto run_fused = [&] {
            const int slices = exl3_shared_t1_pre(
                dx.as<Bf16>(), dgw.as<float>(), wg, wu, wd,
                reinterpret_cast<std::uint16_t*>(dact_f.p), st1, dgate_f.as<float>(), nullptr);
            CHECK(slices == down_slices);
            CHECK(hipDeviceSynchronize() == hipSuccess);
        };
        auto read_out = [&](float& g, std::vector<std::uint16_t>& act, std::vector<float>& y) {
            g = 0.0f;
            dgate_f.download(&g, sizeof(g));
            act.resize(512);
            dact_f.download(act.data(), act.size() * 2);
            // The dense epilogue infers two slices for this shape. The shared
            // producer instead returns eight to the MoE combine. Independently
            // reconstruct its output from all eight planes, then H128 and svh.
            CHECK(hipMemcpy(partials.data(), st1.part_down, partials.size() * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess);
            y.assign(md.n, 0.0f);
            for (int s = 0; s < down_slices; ++s) {
                for (int j = 0; j < md.n; ++j) y[j] += partials[s * md.n + j];
            }
            for (int j = 0; j < md.n; j += 128) had128_ref(y.data() + j);
            for (int j = 0; j < md.n; ++j) y[j] *= h_to_f32(md.svh[j]);
        };
        float g_fused0 = 0.0f, g_fused1 = 0.0f;
        std::vector<std::uint16_t> act0, act1;
        std::vector<float> y0, y1;
        run_fused();
        read_out(g_fused0, act0, y0);
        run_fused();
        read_out(g_fused1, act1, y1);

        float g_ref = 0.0f;
        dgate.download(&g_ref, sizeof(g_ref));
        std::vector<std::uint16_t> act_ref(512);
        dact.download(act_ref.data(), act_ref.size() * 2);
        std::vector<float> y_ref(2048);
        dys.download(y_ref.data(), y_ref.size() * 4);

        const bool gate_ok = std::memcmp(&g_ref, &g_fused0, sizeof(g_ref)) == 0 &&
                             std::memcmp(&g_fused0, &g_fused1, sizeof(g_fused0)) == 0;
        const bool det_ok = std::memcmp(act0.data(), act1.data(), act0.size() * 2) == 0 &&
                            std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0;
        std::vector<float> act_f(act0.size()), act_r(act_ref.size());
        for (std::size_t i = 0; i < act0.size(); ++i) {
            act_f[i] = bf16_host_bits(act0[i]);
            act_r[i] = bf16_host_bits(act_ref[i]);
        }
        const double rr_act = rel_rms(act_f, act_r);
        const double rr_y   = rel_rms(y0, y_ref);
        std::printf("    gate dot %s, act rel_rms %.3e, down rel_rms %.3e, rerun %s\n",
                    gate_ok ? "bit-identical" : "DIFF", rr_act, rr_y,
                    det_ok ? "deterministic" : "DIFF");
        CHECK(gate_ok);
        CHECK(det_ok);
        CHECK(rr_act <= 1e-3);
        CHECK(rr_y <= 1e-3);
    }

    // Prefill (expert-grouped WMMA) must agree with the decode path on the same tokens, including
    // with more slots per expert than the 16-wide prefill tile (T = 32 -> 256 slots).
    for (int T : {8, 32, 96}) {
        const int slots = T * topk;
        std::vector<std::int32_t> idx(slots);
        std::vector<float> wts(slots, 1.0f / topk), sh_gate(T, 0.5f);
        std::vector<float> inj(T * 4, 0.5f), y_shared(static_cast<std::size_t>(T) * kHid, 0.25f);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < topk; ++k) idx[t * topk + k] = (t + k) % kE;
        std::vector<Bf16> x(static_cast<std::size_t>(T) * kHid);
        for (auto& v : x) v = float_to_bf16(u(rng));
        std::vector<float> X(static_cast<std::size_t>(T) * 4 * kHid, 0.0f);

        DevBuf dx, dinj, dsh, dys, dX;
        dx.upload(x.data(), x.size() * 2);
        dinj.upload(inj.data(), inj.size() * 4);
        dsh.upload(sh_gate.data(), sh_gate.size() * 4);
        dys.upload(y_shared.data(), y_shared.size() * 4);
        dX.upload(X.data(), X.size() * 4);
        hipMemcpy(ws.idx, idx.data(), sizeof(std::int32_t) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.wts, wts.data(), sizeof(float) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.sh_gate, sh_gate.data(), sizeof(float) * T, hipMemcpyHostToDevice);

        // Decode reference on the first 8 tokens (the only path the decode kernels cover).
        exl3_moe_up_decode(dx.as<Bf16>(), 8, dev, ws, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::uint16_t> act_dec(static_cast<std::size_t>(8 * topk) * kInt);
        hipMemcpy((void*)act_dec.data(), (const void*)ws.act, act_dec.size() * 2,
                  hipMemcpyDeviceToHost);

        exl3_moe_prefill(dx.as<Bf16>(), T, dev, dys.as<float>(), dinj.as<float>(), dX.as<float>(),
                         ws, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::uint16_t> act_pre(static_cast<std::size_t>(8 * topk) * kInt);
        hipMemcpy((void*)act_pre.data(), (const void*)ws.act, act_pre.size() * 2,
                  hipMemcpyDeviceToHost);
        std::vector<float> a(act_dec.size()), b(act_dec.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = bf16_host_bits(act_dec[i]);
            b[i] = bf16_host_bits(act_pre[i]);
        }
        const double rr = rel_rms(a, b);
        std::printf("    T=%d prefill vs decode act rel_rms %.3e\n", T, rr);
        CHECK(rr <= 1e-3);
        CHECK(hipMemset(dX.p, 0, dX.sz) == hipSuccess);
    }

    // 64-slot hot tiles must be bit-identical to the 16-slot cold path: the k order and the output
    // transform are unchanged, only the tile grouping differs. Every token routes to the same eight
    // experts here, so each of them has exactly T slots: T=63 stays cold, T=64 is one full hot tile
    // per expert, and T=79/96/128 add cold remainders (79 -> +15, 128 -> 2 hot tiles).
    std::printf("hot vs cold prefill (bitwise):\n");
    for (int T : {8, 32, 63, 64, 79, 96, 128}) {
        const int slots = T * topk;
        std::vector<std::int32_t> idx(slots);
        std::vector<float> wts(slots, 1.0f / topk), sh_gate(T, 0.5f);
        std::vector<float> inj(static_cast<std::size_t>(T) * 4, 0.5f);
        std::vector<float> y_shared(static_cast<std::size_t>(T) * kHid, 0.25f);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < topk; ++k) idx[t * topk + k] = k;
        std::vector<Bf16> x(static_cast<std::size_t>(T) * kHid);
        for (auto& v : x) v = float_to_bf16(u(rng));
        std::vector<float> X0(static_cast<std::size_t>(T) * 4 * kHid);
        for (auto& v : X0) v = u(rng);

        DevBuf dx, dinj, dsh, dys, dX;
        dx.upload(x.data(), x.size() * 2);
        dinj.upload(inj.data(), inj.size() * 4);
        dsh.upload(sh_gate.data(), sh_gate.size() * 4);
        dys.upload(y_shared.data(), y_shared.size() * 4);
        hipMemcpy(ws.idx, idx.data(), sizeof(std::int32_t) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.wts, wts.data(), sizeof(float) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.sh_gate, sh_gate.data(), sizeof(float) * T, hipMemcpyHostToDevice);

        auto run = [&](std::int32_t hot_min, std::vector<std::uint16_t>& act,
                       std::vector<float>& yrot, std::vector<float>& X) {
            ws.hot_min = hot_min;
            dX.upload(X0.data(), X0.size() * 4);
            exl3_moe_prefill(dx.as<Bf16>(), T, dev, dys.as<float>(), dinj.as<float>(),
                             dX.as<float>(), ws, nullptr);
            CHECK(hipDeviceSynchronize() == hipSuccess);
            act.resize(static_cast<std::size_t>(slots) * kInt);
            yrot.resize(static_cast<std::size_t>(slots) * kHid);
            X.resize(X0.size());
            hipMemcpy(act.data(), ws.act, act.size() * 2, hipMemcpyDeviceToHost);
            hipMemcpy(yrot.data(), ws.yrot, yrot.size() * 4, hipMemcpyDeviceToHost);
            dX.download(X.data(), X.size() * 4);
            std::int32_t hn = 0;
            hipMemcpy(&hn, ws.hot_tiles_n, sizeof(hn), hipMemcpyDeviceToHost);
            return hn;
        };
        std::vector<std::uint16_t> act_c, act_h;
        std::vector<float> y_c, y_h, X_c, X_h;
        const int hn_c = run(0, act_c, y_c, X_c);
        const int hn_h = run(64, act_h, y_h, X_h);
        const bool same_act = std::memcmp(act_c.data(), act_h.data(), act_c.size() * 2) == 0;
        const bool same_y   = std::memcmp(y_c.data(), y_h.data(), y_c.size() * 4) == 0;
        const bool same_x   = std::memcmp(X_c.data(), X_h.data(), X_c.size() * 4) == 0;
        std::printf("    T=%3d hot=%d (cold run 0) act %s yrot %s X %s\n", T, hn_h,
                    same_act ? "same" : "DIFF", same_y ? "same" : "DIFF",
                    same_x ? "same" : "DIFF");
        CHECK(hn_c == 0);
        CHECK(hn_h == topk * (T / 64));
        CHECK(same_act);
        CHECK(same_y);
        CHECK(same_x);
    }
    ws.hot_min = 64;
}

// ------------------------------------------------------------------------ 5. load-time repack
// QWR_TRELLIS_REPACK moves the routed-expert trellis bytes to strip-v1 at load. The only
// acceptable outcome is *bit-identical* decode, so this test:
//   a) checks the host permutation for every bitrate (size neutral, every tile's bytes preserved,
//      16-byte tile starts, a pure permutation of the words);
//   b) runs the device reader A/B (all bits 1..8, every lane, padded expert slabs);
//   c) runs the real up / down+combine / prefill path twice, once on the canonical bytes with the
//      legacy layout and once on the repacked bytes with the strip layout, and memcmps act / yrot
//      / X. A third run (repacked bytes, legacy layout) must differ, otherwise the layout switch
//      would be untested.
void test_moe_repack() {
    std::printf("[5] trellis repack (strip-v1 load layout)\n");
    std::mt19937 rng(0x5eed);

    // ---- a) host permutation contract, every bitrate.
    for (int bits = 1; bits <= 8; ++bits) {
        const int kb = 4, nb = 16;  // 4 k tiles, 2 strips of 8 n tiles
        const int k = kb * 16, n = nb * 16;
        const std::size_t tile_words = 8 * static_cast<std::size_t>(bits);  // u32 per tile
        // A trellis tile is 16*k_bits uint16 elements (twice its u32 word count); the buffer must
        // hold the full tensor or the permutation below writes past its end.
        std::vector<std::uint16_t> src(static_cast<std::size_t>(kb) * nb * 16 * bits);
        std::uniform_int_distribution<int> rnd(0, 65535);
        for (auto& v : src) v = static_cast<std::uint16_t>(rnd(rng));
        std::vector<std::uint16_t> dst(src.size(), 0);
        exl3_trellis_strip_permute(dst.data(), src.data(), k, n, bits);
        CHECK(exl3_trellis_strip_shape_ok(k, n, bits));
        CHECK(exl3_trellis_tile_bytes(bits) == 32u * static_cast<std::size_t>(bits));
        int bad_tiles = 0;
        for (int kt = 0; kt < kb; ++kt) {
            for (int nt = 0; nt < nb; ++nt) {
                const std::size_t li = exl3_trellis_legacy_tile_index(kt, nt, nb, bits);
                const std::size_t si = exl3_trellis_strip_tile_index(kt, nt, kb, bits);
                CHECK((si * 4) % 16 == 0);  // every tile is dwordx4 aligned
                CHECK((li + tile_words) * 4 <= src.size() * 2);
                if (std::memcmp(src.data() + li * 2, dst.data() + si * 2, tile_words * 4) != 0) {
                    ++bad_tiles;
                }
            }
        }
        auto sorted_src = src;
        auto sorted_dst = dst;
        std::sort(sorted_src.begin(), sorted_src.end());
        std::sort(sorted_dst.begin(), sorted_dst.end());
        if (bad_tiles != 0 || sorted_src != sorted_dst) {
            std::printf("    bits=%d permutation %s (%d bad tiles)\n", bits,
                        sorted_src == sorted_dst ? "bijective" : "NOT bijective", bad_tiles);
        }
        CHECK(bad_tiles == 0);
        CHECK(sorted_src == sorted_dst);
    }

    // ---- b) device reader A/B over every bitrate / lane / padded expert slab.
    const int reader_bad = exl3_moe_repack_selftest();
    CHECK(reader_bad == 0);

    // ---- c) real decode path, canonical bytes vs repacked bytes.
    // 8 experts so a token's 8 routed slots are 8 *distinct* experts (the top-k contract). Every
    // expert then carries exactly M slots at M tokens, which is also the widest case the fused
    // T=1..4 epilogue serves (one slot per token), so fused+strip can be compared bit-for-bit.
    const int kHid = kMoeHidden, kInt = kMoeInter, kE = 8, topk = kMoeTopK;
    std::vector<CpuExpert> exps(kE);
    for (int e = 0; e < kE; ++e) {
        build_matrix(exps[e].gate, kHid, kInt, 2, rng, 4000 + e);  // the checkpoint's 2-bit layers
        build_matrix(exps[e].up, kHid, kInt, 2, rng, 5000 + e);
        build_matrix(exps[e].down, kInt, kHid, 3, rng, 6000 + e);  // and 3-bit down
    }
    std::vector<const CpuMatrix*> g, up, dn;
    for (int e = 0; e < kE; ++e) {
        g.push_back(&exps[e].gate);
        up.push_back(&exps[e].up);
        dn.push_back(&exps[e].down);
    }
    std::vector<std::uint16_t> gtr, gsu, gsv, utr, usu, usv, dtr, dsu, dsv;
    pack_slab(gtr, gsu, gsv, g);
    pack_slab(utr, usu, usv, up);
    pack_slab(dtr, dsu, dsv, dn);
    std::vector<std::uint16_t> gtr_s, utr_s, dtr_s;
    auto strip_pack = [](std::vector<std::uint16_t>& dst, const std::vector<const CpuMatrix*>& src,
                         int k, int n) {
        const std::size_t per = src[0]->trellis.size();
        dst.assign(per * src.size(), 0);
        for (std::size_t e = 0; e < src.size(); ++e) {
            exl3_trellis_strip_permute(dst.data() + e * per, src[e]->trellis.data(), k, n,
                                       src[e]->bits);
        }
    };
    strip_pack(gtr_s, g, kHid, kInt);
    strip_pack(utr_s, up, kHid, kInt);
    strip_pack(dtr_s, dn, kInt, kHid);

    auto view = [](const DevBuf& tr, const DevBuf& su, const DevBuf& sv, int bits, int kk, int nn) {
        return Exl3Weight{tr.as<std::uint16_t>(),
                          reinterpret_cast<const __half*>(su.as<std::uint16_t>()),
                          reinterpret_cast<const __half*>(sv.as<std::uint16_t>()), bits, nn, kk};
    };
    auto make_dev = [&](std::vector<std::uint16_t>& tr, std::vector<std::uint16_t>& su,
                        std::vector<std::uint16_t>& sv, int bits, int kk, int nn, DevBuf& dtr,
                        DevBuf& dsu, DevBuf& dsv, int e) {
        dtr.upload(tr.data(), tr.size() * 2);
        dsu.upload(su.data(), su.size() * 2);
        dsv.upload(sv.data(), sv.size() * 2);
        (void)e;
        return view(dtr, dsu, dsv, bits, kk, nn);
    };
    DevBuf lgtr, lgsu, lgsv, lutr, lusu, lusv, ldtr, ldsu, ldsv;
    DevBuf sgtr, sgsu, sgsv, sutr, susu, susv, sdtr, sdsu, sdsv;
    const Exl3Experts dev_legacy = exl3_experts_separate(
        make_dev(gtr, gsu, gsv, 2, kHid, kInt, lgtr, lgsu, lgsv, 0),
        make_dev(utr, usu, usv, 2, kHid, kInt, lutr, lusu, lusv, 0),
        make_dev(dtr, dsu, dsv, 3, kInt, kHid, ldtr, ldsu, ldsv, 0), kE);
    const Exl3Experts dev_strip = exl3_experts_separate(
        make_dev(gtr_s, gsu, gsv, 2, kHid, kInt, sgtr, sgsu, sgsv, 0),
        make_dev(utr_s, usu, usv, 2, kHid, kInt, sutr, susu, susv, 0),
        make_dev(dtr_s, dsu, dsv, 3, kInt, kHid, sdtr, sdsu, sdsv, 0), kE);

    const int max_tokens = 16;
    DevBuf dws;
    dws.alloc(exl3_moe_workspace_bytes(max_tokens));
    Exl3MoeWorkspace ws = make_exl3_moe_workspace(dws.p, max_tokens);

    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> inj(max_tokens * 4), sh_gate(max_tokens),
        y_shared(static_cast<std::size_t>(max_tokens) * kHid);
    for (auto& v : inj) v = u(rng);
    for (auto& v : sh_gate) v = 0.5f + 0.1f * u(rng);
    for (auto& v : y_shared) v = u(rng);
    std::vector<Bf16> x(static_cast<std::size_t>(max_tokens) * kHid);
    for (auto& v : x) v = float_to_bf16(u(rng));
    DevBuf dx, dinj, dsh, dys;
    dx.upload(x.data(), x.size() * 2);
    dinj.upload(inj.data(), inj.size() * 4);
    dsh.upload(sh_gate.data(), sh_gate.size() * 4);
    dys.upload(y_shared.data(), y_shared.size() * 4);

    for (int M : {1, 8, 16}) {
        const int slots = M * topk;
        std::vector<std::int32_t> idx(slots);
        std::vector<float> wts(slots, 1.0f / topk);
        // Every token routes all kE experts once: valid top-k (distinct within a token) and each
        // expert carries exactly M slots, the shape the fused epilogue supports.
        for (int s = 0; s < slots; ++s) idx[s] = s % kE;
        std::vector<float> X0(static_cast<std::size_t>(M) * 4 * kHid);
        for (auto& v : X0) v = u(rng);
        hipMemcpy(ws.idx, idx.data(), sizeof(std::int32_t) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.wts, wts.data(), sizeof(float) * slots, hipMemcpyHostToDevice);
        hipMemcpy(ws.sh_gate, sh_gate.data(), sizeof(float) * M, hipMemcpyHostToDevice);

        struct Run {
            std::vector<std::uint16_t> act;
            std::vector<float> yrot, X;
        };
        auto run = [&](const Exl3Experts& dev, std::uint32_t layout, bool prefill) {
            exl3_trellis_set_layout(layout);
            Run r;
            DevBuf dX;
            dX.upload(X0.data(), X0.size() * 4);
            if (prefill) {
                exl3_moe_prefill(dx.as<Bf16>(), M, dev, dys.as<float>(), dinj.as<float>(),
                                 dX.as<float>(), ws, nullptr);
            } else {
                exl3_moe_up_decode(dx.as<Bf16>(), M, dev, ws, nullptr);
                exl3_moe_down_combine_decode(M, dev, dys.as<float>(), dinj.as<float>(),
                                             dX.as<float>(), ws, nullptr);
            }
            CHECK(hipDeviceSynchronize() == hipSuccess);
            r.act.resize(static_cast<std::size_t>(slots) * kInt);
            r.yrot.resize(static_cast<std::size_t>(slots) * kHid);
            r.X.resize(X0.size());
            hipMemcpy(r.act.data(), ws.act, r.act.size() * 2, hipMemcpyDeviceToHost);
            hipMemcpy(r.yrot.data(), ws.yrot, r.yrot.size() * 4, hipMemcpyDeviceToHost);
            dX.download(r.X.data(), r.X.size() * 4);
            return r;
        };
        for (bool prefill : {false, true}) {
            const Run a = run(dev_legacy, kExl3TrellisLayoutLegacy, prefill);
            const Run b = run(dev_strip, kExl3TrellisLayoutStrip, prefill);
            const Run c = run(dev_strip, kExl3TrellisLayoutLegacy, prefill);
            const bool ab = std::memcmp(a.act.data(), b.act.data(), a.act.size() * 2) == 0 &&
                            std::memcmp(a.yrot.data(), b.yrot.data(), a.yrot.size() * 4) == 0 &&
                            std::memcmp(a.X.data(), b.X.data(), a.X.size() * 4) == 0;
            const bool ac = std::memcmp(a.act.data(), c.act.data(), a.act.size() * 2) == 0 &&
                            std::memcmp(a.X.data(), c.X.data(), a.X.size() * 4) == 0;
            // w4-moefuse-b x strip-v1: the fused T=1..4 pass must understand the strip layout and
            // stay bit-identical to the split legacy block, so both flags can be enabled together.
            auto set_env = [](const char* name, const char* value) {
#ifdef _WIN32
                (void)_putenv_s(name, value);
#else
                if (value[0] != '\0')
                    (void)setenv(name, value, 1);
                else
                    (void)unsetenv(name);
#endif
            };
            bool ad = true;
            if (!prefill && M <= 4) {
                set_env("QWR_MOE_FUSE_T1", "1");
                const Run d = run(dev_strip, kExl3TrellisLayoutStrip, false);
                set_env("QWR_MOE_FUSE_T1", "");
                ad = std::memcmp(a.act.data(), d.act.data(), a.act.size() * 2) == 0 &&
                     std::memcmp(a.yrot.data(), d.yrot.data(), a.yrot.size() * 4) == 0 &&
                     std::memcmp(a.X.data(), d.X.data(), a.X.size() * 4) == 0;
            }
            // [4c] w6-moe-t1-bw: the T = 1 bandwidth kernel in dicts LDS rotation + last-arrival
            // reduce. Mode 2 keeps the deployed 8/4 slice geometry, so it must be bit-identical to
            // the split/fused block; mode 1 (16/8 slices) regroups the FP32 slice sums, so it is
            // deterministic (two runs equal) and within the same 1e-3 relative gate as the rest.
            bool ae2 = true, ae1 = true, det = true;
            if (!prefill && M == 1) {
                set_env("QWR_MOE_T1_BW", "2");
                const Run e2 = run(dev_strip, kExl3TrellisLayoutStrip, false);
                set_env("QWR_MOE_T1_BW", "1");
                const Run e1 = run(dev_strip, kExl3TrellisLayoutStrip, false);
                const Run f1 = run(dev_strip, kExl3TrellisLayoutStrip, false);
                set_env("QWR_MOE_T1_BW", "");
                ae2 = std::memcmp(b.act.data(), e2.act.data(), b.act.size() * 2) == 0 &&
                      std::memcmp(b.yrot.data(), e2.yrot.data(), b.yrot.size() * 4) == 0 &&
                      std::memcmp(b.X.data(), e2.X.data(), b.X.size() * 4) == 0;
                det = std::memcmp(e1.act.data(), f1.act.data(), e1.act.size() * 2) == 0 &&
                      std::memcmp(e1.yrot.data(), f1.yrot.data(), e1.yrot.size() * 4) == 0 &&
                      std::memcmp(e1.X.data(), f1.X.data(), e1.X.size() * 4) == 0;
                std::vector<float> e1_act(e1.act.size()), b_act(b.act.size());
                for (std::size_t i = 0; i < e1_act.size(); ++i) e1_act[i] = bf16_host_bits(e1.act[i]);
                for (std::size_t i = 0; i < b_act.size(); ++i) b_act[i] = bf16_host_bits(b.act[i]);
                ae1 = rel_rms(e1_act, b_act) <= 1e-3 && rel_rms(e1.yrot, b.yrot) <= 1e-3 &&
                      rel_rms(e1.X, b.X) <= 1e-3;
            }
            std::printf("    T=%2d %-7s legacy-vs-strip %s, layout sensitivity %s, fused+strip %s, "
                        "bw-exact %s, bw-mode1 %s, deterministic %s\n",
                        M, prefill ? "prefill" : "decode", ab ? "bit-identical" : "DIFF",
                        ac ? "NOT SENSITIVE" : "ok", ad ? "bit-identical" : "DIFF",
                        ae2 ? "bit-identical" : "DIFF", ae1 ? "within 1e-3" : "DIFF",
                        det ? "yes" : "NO");
            CHECK(ab);
            CHECK(!ac);
            CHECK(ad);
            CHECK(ae2);
            CHECK(ae1);
            CHECK(det);
        }
    }
    exl3_trellis_set_layout(kExl3TrellisLayoutLegacy);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--host-field-only") == 0) {
        return exl3_gemv_pair_field_selftest_host();
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("FAIL: no HIP device\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, 0);
    std::printf("EXL3 kernels on %s\n", prop.name);
    std::fflush(stdout);
    try {
        test_reconstruct();
        test_had128();
        test_linear();
        test_gr_shapes();
        test_gemv_pair();
        test_moe();
        test_moe_repack();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    std::fflush(stdout);
    if (g_failures == 0) {
        std::printf("test_exl3: all passed\n");
        return 0;
    }
    std::printf("test_exl3: %d failure(s)\n", g_failures);
    return 1;
}
