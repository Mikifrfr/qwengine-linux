// EXL3 checkpoint binding. See model/exl3_weights.h for the tensor contracts and the HF -> engine
// conversions (norm +1, A_log -> -exp, GDN value-head permutation, expert packing).
#include "model/exl3_weights.h"

#include "core/device.h"
#include "kernels/exl3/exl3.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwr::model {
namespace {

constexpr std::size_t kAlign      = 32;
constexpr std::size_t kStagingMiB = 32;
constexpr std::uint32_t kMcgBits  = 0xCBAC1FEDu;
// QWR_EXL3_V2=1 (default OFF): load-path support for exllamav3 v1.7+ checkpoints with the `mul1`
// codebook (cb=2) and half-integer bitrates (16*k_bits+8 u16 per 16x16 tile, `.mul1` scalar tensor
// carrying the multiplier 0x83DCD12D). The default (unset) path stays byte-for-byte the mcg path.
constexpr std::uint32_t kMul1Bits = 0x83DCD12Du;

bool v2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_EXL3_V2");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool v2_load_only_requested() {
    const char* v = std::getenv("QWR_EXL3_V2_LOAD_ONLY");
    return v != nullptr && std::atoi(v) != 0;
}

std::uint16_t float_to_bf16_bits(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

// QWR_TRELLIS_REPACK load-time expert-trellis repack (kernels/exl3/exl3.h "strip-v1"):
// `g_expert_repack` is final *before* binding (a metadata pre-scan of every expert tensor),
// because the transforms baked into the upload list must agree with the layout the kernels read;
// a checkpoint that fails the contract keeps the legacy bytes everywhere.
bool g_expert_repack = false;

bool expert_repack_requested() {
    const char* v = std::getenv("QWR_TRELLIS_REPACK");
    return v != nullptr && std::atoi(v) != 0;
}

// QWR_ROUTER_BF16: bind `mlp.gate.weight` as the source BF16 tensor (42 MB for the 40 layers)
// instead of the 84 MB F32 expansion. Read at binding time like the repack flag so the planning
// pass and the upload pass agree; the default (unset) keeps the F32 bytes unchanged.
bool router_bf16_requested() {
    const char* v = std::getenv("QWR_ROUTER_BF16");
    return v != nullptr && std::atoi(v) != 0;
}

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("exl3_weights: " + what);
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) fail(std::string("size overflow in ") + what);
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        fail(std::string("size overflow in ") + what);
    }
    return a * b;
}

float bf16_bits_to_float(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &wide, sizeof(f));
    return f;
}

// IEEE binary16 -> binary32 (covers subnormals, inf and NaN).
float f16_bits_to_float(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    std::uint32_t exp        = (h >> 10) & 0x1Fu;
    std::uint32_t man        = h & 0x3FFu;
    std::uint32_t bits       = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            man &= 0x3FFu;
            bits = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void require_finite_count(std::uint64_t n, const char* who) {
    if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        fail(std::string(who) + " is too large");
    }
}

// Reads a tensor into host FP32 values, accepting the three float dtypes this checkpoint uses.
std::vector<float> read_f32(const io::SafetensorsSet& set, const io::StTensorInfo& info,
                            std::uint64_t count) {
    if (info.elements() != count) {
        fail("'" + info.name + "' has " + std::to_string(info.elements()) + " values, expected " +
             std::to_string(count));
    }
    std::vector<float> out(static_cast<std::size_t>(count));
    switch (info.dtype) {
    case io::StDtype::F32: {
        set.read_tensor(info, out.data());
        break;
    }
    case io::StDtype::BF16: {
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(count));
        set.read_tensor(info, raw.data());
        for (std::size_t i = 0; i < raw.size(); ++i) out[i] = bf16_bits_to_float(raw[i]);
        break;
    }
    case io::StDtype::F16: {
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(count));
        set.read_tensor(info, raw.data());
        for (std::size_t i = 0; i < raw.size(); ++i) out[i] = f16_bits_to_float(raw[i]);
        break;
    }
    default:
        fail("'" + info.name + "' is " + io::st_dtype_name(info.dtype) + ", expected F32/BF16/F16");
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// GDN value-head permutation.  `map[g]` is the HF value head that GGUF/engine head `g` holds.
// ---------------------------------------------------------------------------------------------
std::vector<std::int32_t> value_head_map(std::int32_t heads, std::int32_t key_heads,
                                         std::int32_t prefix_groups) {
    std::vector<std::int32_t> map(static_cast<std::size_t>(prefix_groups + heads));
    for (std::int32_t g = 0; g < prefix_groups; ++g) map[static_cast<std::size_t>(g)] = g;
    for (std::int32_t g = 0; g < heads; ++g) {
        // dst[prefix + g] = hf[prefix + 2*(g % key_heads) + g / key_heads]
        map[static_cast<std::size_t>(prefix_groups + g)] =
            prefix_groups + 2 * (g % key_heads) + g / key_heads;
    }
    return map;
}

// ---------------------------------------------------------------------------------------------
// Host-side tensor transforms. Each receives a pinned output buffer of the reserved size.
// ---------------------------------------------------------------------------------------------
using Transform = std::function<void(const io::SafetensorsSet&, std::uint8_t*)>;

Transform make_f32_transform(const io::StTensorInfo* info, std::uint64_t count, bool add_one,
                             bool neg_exp, std::vector<std::int32_t> map) {
    return [info, count, add_one, neg_exp, map = std::move(map)](
               const io::SafetensorsSet& set, std::uint8_t* dst) {
        auto values = read_f32(set, *info, count);
        auto* out    = reinterpret_cast<float*>(dst);
        if (map.empty()) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                float v = values[i];
                if (add_one) v += 1.0f;
                if (neg_exp) v = -std::exp(v);
                out[i] = v;
            }
        } else {
            for (std::size_t g = 0; g < map.size(); ++g) {
                float v = values[static_cast<std::size_t>(map[g])];
                if (add_one) v += 1.0f;
                if (neg_exp) v = -std::exp(v);
                out[g] = v;
            }
        }
    };
}

Transform make_ab_transform(const io::StTensorInfo* beta, const io::StTensorInfo* alpha,
                            std::int32_t heads, std::int32_t dim, std::vector<std::int32_t> map) {
    return [beta, alpha, heads, dim, map = std::move(map)](
               const io::SafetensorsSet& set, std::uint8_t* dst) {
        const auto b = read_f32(set, *beta, static_cast<std::uint64_t>(heads) * dim);
        const auto a = read_f32(set, *alpha, static_cast<std::uint64_t>(heads) * dim);
        auto* out    = reinterpret_cast<float*>(dst);
        for (std::int32_t g = 0; g < heads; ++g) {
            const auto src = static_cast<std::size_t>(map[static_cast<std::size_t>(g)]);
            std::memcpy(out + static_cast<std::size_t>(g) * dim,
                        b.data() + src * static_cast<std::size_t>(dim),
                        static_cast<std::size_t>(dim) * sizeof(float));
        }
        for (std::int32_t g = 0; g < heads; ++g) {
            const auto src = static_cast<std::size_t>(map[static_cast<std::size_t>(g)]);
            std::memcpy(out + static_cast<std::size_t>(heads + g) * dim,
                        a.data() + src * static_cast<std::size_t>(dim),
                        static_cast<std::size_t>(dim) * sizeof(float));
        }
    };
}

// conv1d: HF `[channels, 1, taps]` BF16 -> F32 `[channels][taps]`, optionally permuting 128-wide
// value-head channel groups starting at `value_offset`.
Transform make_conv_transform(const io::StTensorInfo* info, std::int32_t channels,
                              std::int32_t taps, std::int32_t value_offset,
                              std::vector<std::int32_t> value_map) {
    return [info, channels, taps, value_offset, map = std::move(value_map)](
               const io::SafetensorsSet& set, std::uint8_t* dst) {
        const auto values = read_f32(set, *info, static_cast<std::uint64_t>(channels) * taps);
        auto* out         = reinterpret_cast<float*>(dst);
        for (std::int32_t c = 0; c < channels; ++c) {
            std::int32_t src = c;
            if (c >= value_offset && !map.empty()) {
                const std::int32_t local = c - value_offset;
                const std::int32_t head  = local / 128;
                src = value_offset + map[static_cast<std::size_t>(head)] * 128 + local % 128;
            }
            std::memcpy(out + static_cast<std::size_t>(c) * taps,
                        values.data() + static_cast<std::size_t>(src) * taps,
                        static_cast<std::size_t>(taps) * sizeof(float));
        }
    };
}

// Permutes 128-element chunks of an f16 vector.
Transform make_f16_chunk_permute(const io::StTensorInfo* info,
                                 std::vector<std::int32_t> map) {
    return [info, map = std::move(map)](const io::SafetensorsSet& set, std::uint8_t* dst) {
        const std::uint64_t n = info->elements();
        std::vector<std::uint16_t> src(static_cast<std::size_t>(n));
        set.read_tensor(*info, src.data());
        auto* out = reinterpret_cast<std::uint16_t*>(dst);
        for (std::size_t g = 0; g < map.size(); ++g) {
            std::memcpy(out + g * 128,
                        src.data() + static_cast<std::size_t>(map[g]) * 128,
                        128 * sizeof(std::uint16_t));
        }
    };
}

// Converts an F16 tensor to BF16 (round-to-nearest-even) for the views that the engine consumes as
// Bf16View. Only used for QWR_EXL3_V2 checkpoints whose unquantized GR/mixer tensors are F16.
Transform make_bf16_from_f16(const io::StTensorInfo* info, std::uint64_t count) {
    return [info, count](const io::SafetensorsSet& set, std::uint8_t* dst) {
        if (info->elements() != count) {
            fail("'" + info->name + "' has " + std::to_string(info->elements()) + " values, expected " +
                 std::to_string(count));
        }
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(count));
        set.read_tensor(*info, raw.data());
        auto* out = reinterpret_cast<std::uint16_t*>(dst);
        for (std::size_t i = 0; i < raw.size(); ++i) {
            out[i] = float_to_bf16_bits(f16_bits_to_float(raw[i]));
        }
    };
}

// Parses trellis.shape[2]: 16*bits for integer bitrates, or 16*bits + 8 for half-integer
// (`mul1` only, bits >= 1). Returns bits (integer truncated for half), sets *half.
std::uint64_t parse_trellis_bits(std::uint64_t dim2, const std::string& name, bool v2,
                                 bool mul1, bool* half) {
    *half = false;
    if (dim2 == 0) fail("'" + name + "' has an invalid trellis shape [., ., 0]");
    if (dim2 % 16 == 0) {
        const std::uint64_t bits = dim2 / 16;
        if (bits == 0 || bits > 16) fail("'" + name + "' has an invalid trellis bitrate");
        return bits;
    }
    if (dim2 >= 24 && (dim2 - 8) % 16 == 0) {
        const std::uint64_t bits = (dim2 - 8) / 16;
        if (!v2) {
            fail("'" + name + "' is a half-integer EXL3 trellis (shape[2]=" + std::to_string(dim2) +
                 "); set QWR_EXL3_V2=1 for exllamav3 v1.7+ checkpoints");
        }
        if (!mul1) {
            fail("'" + name + "' is a half-integer EXL3 trellis but not quantized with `mul1`");
        }
        if (bits == 0 || bits > 7) fail("'" + name + "' has an invalid half trellis bitrate");
        *half = true;
        return bits;
    }
    fail("'" + name + "' has an invalid trellis shape[2]=" + std::to_string(dim2));
}

// Permutes 128-wide blocks of the trellis, along K (dim 0) or N (dim 1).
Transform make_trellis_permute(const io::StTensorInfo* info, std::int32_t kb, std::int32_t nb,
                               std::int32_t bits, bool along_k, std::vector<std::int32_t> map) {
    return [info, kb, nb, bits, along_k, map = std::move(map)](
               const io::SafetensorsSet& set, std::uint8_t* dst) {
        const std::size_t tiles = static_cast<std::size_t>(kb) * nb;
        std::vector<std::uint16_t> src(tiles * static_cast<std::size_t>(16 * bits));
        set.read_tensor(*info, src.data());
        auto* out = reinterpret_cast<std::uint16_t*>(dst);
        const std::size_t el = static_cast<std::size_t>(16 * bits);  // uint16 per 16x16 tile

        if (along_k) {
            // K block g is 8 tile rows (128 values); dim 1 stays in order.
            for (std::size_t g = 0; g < map.size(); ++g) {
                const std::size_t sg = static_cast<std::size_t>(map[g]);
                for (std::size_t u = 0; u < 8; ++u) {
                    const std::size_t dr = (g * 8 + u) * static_cast<std::size_t>(nb);
                    const std::size_t sr = (sg * 8 + u) * static_cast<std::size_t>(nb);
                    std::memcpy(out + dr * el, src.data() + sr * el,
                                static_cast<std::size_t>(nb) * el * sizeof(std::uint16_t));
                }
            }
        } else {
            // N block g is 8 tile columns; dim 0 stays in order.
            for (std::size_t r = 0; r < static_cast<std::size_t>(kb); ++r) {
                for (std::size_t g = 0; g < map.size(); ++g) {
                    const std::size_t sg = static_cast<std::size_t>(map[g]);
                    const std::size_t dr = r * static_cast<std::size_t>(nb) + g * 8;
                    const std::size_t sr = r * static_cast<std::size_t>(nb) + sg * 8;
                    std::memcpy(out + dr * el, src.data() + sr * el,
                                8 * el * sizeof(std::uint16_t));
                }
            }
        }
    };
}

// Load-time strip-v1 repack of one routed-expert trellis tensor: a pure tile permutation (see
// kernels/exl3/exl3.h), so the decoded weights are bit-identical and the byte size is unchanged.
Transform make_trellis_strip(const io::StTensorInfo* info, std::int32_t kb, std::int32_t nb,
                             std::int32_t bits) {
    return [info, kb, nb, bits](const io::SafetensorsSet& set, std::uint8_t* dst) {
        if (!kernels::exl3_trellis_strip_shape_ok(kb * 16, nb * 16, bits)) {
            fail("'" + info->name + "' violates the strip-v1 trellis contract");
        }
        std::vector<std::uint16_t> src(static_cast<std::size_t>(kb) *
                                       static_cast<std::size_t>(nb) *
                                       static_cast<std::size_t>(16 * bits));
        set.read_tensor(*info, src.data());
        kernels::exl3_trellis_strip_permute(dst, src.data(), kb * 16, nb * 16, bits);
    };
}

// ---------------------------------------------------------------------------------------------
// Binding plan: one aligned arena, raw reads for most tensors, host rewrites for the rest.
// ---------------------------------------------------------------------------------------------
struct Upload {
    const io::StTensorInfo* info = nullptr;
    std::uint64_t off            = 0;        // offset inside `dst`'s region (arena map order)
    std::uint8_t* dst            = nullptr;  // resolved device pointer (null in the planning pass)
    std::uint64_t out_bytes      = 0;
    bool cold                    = false;    // sparse-expert / embedding region
    Transform transform;                     // empty => raw copy of info->bytes
};

// One aligned arena in two placement groups:
//   * dense (front): every tensor a decode token reads, ~1.7 GiB, allocated first;
//   * cold (back): the 10.9 GiB sparse expert slabs and the 1 GiB embedding table, allocated last.
// Offsets live in one global space whose cold region starts at `cold_bias` (= the dense size from
// the planning pass), so `ptr()` resolves either group from the recorded offset alone.
// This exists because the WDDM driver demotes the *tail* of the last big allocation to shared
// system memory when the VRAM budget is tight (see README): the tail must be the sparse slab, not
// the always-read dense set. Tensor contents and sizes are unchanged; only the offsets move.
class Binder {
public:
    Binder(const io::SafetensorsSet& set, std::uint8_t* base, std::uint8_t* cold_base = nullptr,
           std::uint64_t cold_bias = 0)
        : set_(set), base_(base), cold_base_(cold_base), cold_bias_(cold_bias) {}

    [[nodiscard]] const io::StTensorInfo& get(std::string_view name) const {
        const io::StTensorInfo* t = set_.find(name);
        if (t == nullptr) fail("missing tensor '" + std::string(name) + "'");
        return *t;
    }
    [[nodiscard]] bool has(std::string_view name) const noexcept {
        return set_.find(name) != nullptr;
    }
    [[nodiscard]] io::StDtype find_dtype(std::string_view name) const noexcept {
        const io::StTensorInfo* t = set_.find(name);
        return t == nullptr ? io::StDtype::F32 : t->dtype;
    }

    [[nodiscard]] std::uint64_t total() const noexcept { return dense_cursor_ + cold_cursor_; }
    [[nodiscard]] std::uint64_t dense_bytes() const noexcept { return dense_cursor_; }
    [[nodiscard]] std::uint64_t cold_bytes() const noexcept { return cold_cursor_; }
    [[nodiscard]] std::uint64_t cold_bias() const noexcept { return cold_bias_; }
    [[nodiscard]] bool assign() const noexcept { return base_ != nullptr; }
    [[nodiscard]] const std::vector<Upload>& uploads() const noexcept { return uploads_; }
    [[nodiscard]] std::uint32_t upload_count() const noexcept { return upload_count_; }

    [[nodiscard]] void* ptr(std::uint64_t offset) const noexcept {
        if (base_ == nullptr && cold_base_ == nullptr) return nullptr;
        if (cold_base_ != nullptr && offset >= cold_bias_) {
            return cold_base_ + (offset - cold_bias_);
        }
        return base_ == nullptr ? nullptr : base_ + offset;
    }

    [[nodiscard]] std::uint64_t reserve(std::uint64_t bytes) {
        dense_cursor_ = (dense_cursor_ + (kAlign - 1)) & ~static_cast<std::uint64_t>(kAlign - 1);
        const std::uint64_t at = dense_cursor_;
        dense_cursor_ = checked_add(dense_cursor_, bytes, "arena");
        return at;
    }

    [[nodiscard]] std::uint64_t reserve_cold(std::uint64_t bytes) {
        cold_cursor_ = (cold_cursor_ + (kAlign - 1)) & ~static_cast<std::uint64_t>(kAlign - 1);
        const std::uint64_t at = cold_bias_ + cold_cursor_;
        cold_cursor_ = checked_add(cold_cursor_, bytes, "cold arena");
        return at;
    }

    [[nodiscard]] std::uint64_t direct(const io::StTensorInfo& info, bool cold = false) {
        const std::uint64_t at = cold ? reserve_cold(info.bytes) : reserve(info.bytes);
        record(info, at, info.bytes, cold, {});
        return at;
    }

    [[nodiscard]] std::uint64_t transformed(const io::StTensorInfo& info, std::uint64_t out_bytes,
                                            Transform fn, bool cold = false) {
        const std::uint64_t at = cold ? reserve_cold(out_bytes) : reserve(out_bytes);
        record(info, at, out_bytes, cold, std::move(fn));
        return at;
    }

    void raw_at(const io::StTensorInfo& info, std::uint64_t dst, bool cold = false) {
        record(info, dst, info.bytes, cold, {});
    }

    // Host transform into an already-reserved destination (the expert slab copies tiles in, one
    // tensor at a time; the repack transform rewrites those tiles in place in the same span).
    void transformed_at(const io::StTensorInfo& info, std::uint64_t dst, Transform fn,
                        bool cold = false) {
        record(info, dst, info.bytes, cold, std::move(fn));
    }

    // Strong validation helpers.
    const io::StTensorInfo& expect(std::string_view name, io::StDtype dtype,
                                   std::initializer_list<std::uint64_t> shape) const {
        const io::StTensorInfo& t = get(name);
        if (t.dtype != dtype) {
            fail("'" + t.name + "' is " + io::st_dtype_name(t.dtype) + ", expected " +
                 io::st_dtype_name(dtype));
        }
        std::string want = "[";
        bool first = true;
        for (std::uint64_t v : shape) {
            if (!first) want += ", ";
            first = false;
            want += std::to_string(v);
        }
        want += "]";
        if (!t.has_shape(shape)) {
            fail("'" + t.name + "' has shape " + t.shape_string() + ", expected " + want);
        }
        return t;
    }

    // Returns the EXL3 codebook id encoded by the tensor suffix: 1 = `mcg` (.mcg, 0xCBAC1FED),
    // 2 = `mul1` (.mul1, 0x83DCD12D). With QWR_EXL3_V2 unset only `.mcg` is recognized, preserving
    // the historical validation/errors.
    [[nodiscard]] std::uint32_t exl3_codebook(std::string_view prefix) const {
        const std::string base(prefix);
        const std::string mcg_name = base + ".mcg";
        const std::string mul1_name = base + ".mul1";
        const bool has_mcg  = set_.find(mcg_name) != nullptr;
        const bool has_mul1 = set_.find(mul1_name) != nullptr;
        if (has_mcg && has_mul1) {
            fail("'" + base + "' carries both .mcg and .mul1 codebook markers");
        }
        if (!has_mcg && has_mul1) {
            if (!v2_enabled()) {
                fail("'" + base + "' uses the `mul1` codebook (.mul1 marker); set QWR_EXL3_V2=1");
            }
            const io::StTensorInfo& t = expect(mul1_name, io::StDtype::I32, {});
            std::uint32_t value = 0;
            set_.read_tensor(t, &value);
            if (value == kMul1Bits) return 2;
            std::ostringstream out;
            out << "'" << t.name << "' has an unknown EXL3 mul1 codebook word 0x" << std::hex
                << std::setw(8) << std::setfill('0') << value << " (expected 0x" << kMul1Bits
                << ")";
            fail(out.str());
        }
        if (!has_mcg) {
            // Keep the old missing-tensor error for the default path.
            const io::StTensorInfo& t = expect(mcg_name, io::StDtype::I32, {});
            (void)t;
        }
        const io::StTensorInfo& t = expect(mcg_name, io::StDtype::I32, {});
        std::uint32_t value = 0;
        set_.read_tensor(t, &value);
        if (value == kMcgBits) return 1;
        if (value == 0) return 0;
        std::ostringstream out;
        out << "'" << t.name << "' has an unknown EXL3 codebook word 0x" << std::hex << std::setw(8)
            << std::setfill('0') << value;
        fail(out.str());
    }

private:
    void record(const io::StTensorInfo& info, std::uint64_t at, std::uint64_t bytes, bool cold,
                Transform fn) {
        ++upload_count_;
        if (!assign()) return;
        auto* base = static_cast<std::uint8_t*>(ptr(at));
        uploads_.push_back({&info, cold ? at - cold_bias_ : at, base, bytes, cold, std::move(fn)});
    }

    const io::SafetensorsSet& set_;
    std::uint8_t* base_      = nullptr;
    std::uint8_t* cold_base_ = nullptr;
    std::uint64_t cold_bias_ = 0;
    std::uint64_t dense_cursor_ = 0;
    std::uint64_t cold_cursor_  = 0;
    std::uint32_t upload_count_ = 0;
    std::vector<Upload> uploads_;
};

// ---------------------------------------------------------------------------------------------
// EXL3 views
// ---------------------------------------------------------------------------------------------
Exl3Weight bind_exl3(Binder& b, const std::string& prefix,
                     const std::vector<std::int32_t>* perm_k,
                     const std::vector<std::int32_t>* perm_n) {
    const std::string trellis_name = prefix + ".trellis";
    const std::string suh_name     = prefix + ".suh";
    const std::string svh_name     = prefix + ".svh";

    const io::StTensorInfo& trellis = b.get(trellis_name);
    if (trellis.dtype != io::StDtype::I16 || trellis.ndim != 3) {
        fail("'" + trellis.name + "' must be I16 with rank 3");
    }
    const std::uint64_t kb   = trellis.shape[0];
    const std::uint64_t nb   = trellis.shape[1];
    if (kb == 0 || nb == 0) {
        fail("'" + trellis.name + "' has an invalid trellis shape " + trellis.shape_string());
    }
    const std::uint32_t cb = b.exl3_codebook(prefix);
    if (cb != 1 && cb != 2) {
        fail("'" + prefix + "' is not quantized with a supported EXL3 codebook");
    }
    bool half = false;
    const std::uint64_t bits = parse_trellis_bits(trellis.shape[2], trellis.name, v2_enabled(),
                                                   cb == 2, &half);
    if (bits == 0 || bits > 16) {
        fail("'" + trellis.name + "' has an invalid trellis shape " + trellis.shape_string());
    }
    const std::uint64_t k = kb * 16;
    const std::uint64_t n = nb * 16;
    require_finite_count(k, trellis.name.c_str());
    require_finite_count(n, trellis.name.c_str());

    const io::StTensorInfo& suh = b.expect(suh_name, io::StDtype::F16, {k});
    const io::StTensorInfo& svh = b.expect(svh_name, io::StDtype::F16, {n});

    Exl3Weight w;
    w.k_bits   = static_cast<std::int32_t>(bits);
    w.n        = static_cast<std::int32_t>(n);
    w.k        = static_cast<std::int32_t>(k);
    w.mul1     = cb == 2 ? 1 : 0;
    w.half_k   = half ? 1 : 0;

    const bool permute_k = perm_k != nullptr && !perm_k->empty();
    const bool permute_n = perm_n != nullptr && !perm_n->empty();
    if (permute_k && permute_n) {
        fail("'" + trellis.name + "' requests both K and N permutation");
    }
    if (half && (permute_k || permute_n)) {
        fail("'" + trellis.name + "' half-bitrate trellis permutation is not supported");
    }
    if (permute_k) {
        if (static_cast<std::uint64_t>(perm_k->size()) != k / 128) {
            fail("'" + trellis.name + "' K permutation covers " +
                 std::to_string(perm_k->size()) + " blocks, tensor has " + std::to_string(k / 128));
        }
        auto fn = make_trellis_permute(&trellis, static_cast<std::int32_t>(kb),
                                       static_cast<std::int32_t>(nb), static_cast<std::int32_t>(bits),
                                       true, *perm_k);
        w.trellis = reinterpret_cast<const std::uint16_t*>(
            b.ptr(b.transformed(trellis, trellis.bytes, std::move(fn))));
        auto fn_suh = make_f16_chunk_permute(&suh, *perm_k);
        w.suh = reinterpret_cast<const Exl3Half*>(
            b.ptr(b.transformed(suh, suh.bytes, std::move(fn_suh))));
    } else if (permute_n) {
        if (static_cast<std::uint64_t>(perm_n->size()) != n / 128) {
            fail("'" + trellis.name + "' N permutation covers " +
                 std::to_string(perm_n->size()) + " blocks, tensor has " + std::to_string(n / 128));
        }
        auto fn = make_trellis_permute(&trellis, static_cast<std::int32_t>(kb),
                                       static_cast<std::int32_t>(nb), static_cast<std::int32_t>(bits),
                                       false, *perm_n);
        w.trellis = reinterpret_cast<const std::uint16_t*>(
            b.ptr(b.transformed(trellis, trellis.bytes, std::move(fn))));
        auto fn_svh = make_f16_chunk_permute(&svh, *perm_n);
        w.svh = reinterpret_cast<const Exl3Half*>(
            b.ptr(b.transformed(svh, svh.bytes, std::move(fn_svh))));
        w.suh = reinterpret_cast<const Exl3Half*>(b.ptr(b.direct(suh)));
    } else {
        w.trellis = reinterpret_cast<const std::uint16_t*>(b.ptr(b.direct(trellis)));
        w.suh     = reinterpret_cast<const Exl3Half*>(b.ptr(b.direct(suh)));
        w.svh     = reinterpret_cast<const Exl3Half*>(b.ptr(b.direct(svh)));
    }
    if (permute_k) {
        w.svh = reinterpret_cast<const Exl3Half*>(b.ptr(b.direct(svh)));
    }

    // Keep the 4-byte codebook word in the arena for completeness; `codebook` above carries the
    // decoded form used by the kernels (old `.mcg` or v2 `.mul1` marker).
    static_cast<void>(b.direct(b.get(prefix + (cb == 2 ? ".mul1" : ".mcg"))));
    return w;
}

Exl3Weight bind_exl3_plain(Binder& b, const std::string& prefix) {
    return bind_exl3(b, prefix, nullptr, nullptr);
}

void require_dims(const Exl3Weight& w, std::int32_t k, std::int32_t n, const char* label) {
    if (w.k != k || w.n != n) {
        fail(std::string(label) + " binds k=" + std::to_string(w.k) + " n=" + std::to_string(w.n) +
             ", expected k=" + std::to_string(k) + " n=" + std::to_string(n));
    }
}

F32View bind_f32_view(Binder& b, const std::string& name, std::int32_t count, bool add_one,
                      bool neg_exp = false,
                      const std::vector<std::int32_t>* perm = nullptr) {
    const io::StTensorInfo& t = b.get(name);
    if (t.elements() != static_cast<std::uint64_t>(count)) {
        fail("'" + name + "' has " + std::to_string(t.elements()) + " values, expected " +
             std::to_string(count));
    }
    std::vector<std::int32_t> map;
    if (perm != nullptr) {
        if (static_cast<std::int32_t>(perm->size()) != count) {
            fail("'" + name + "' permutation has " + std::to_string(perm->size()) +
                 " entries, expected " + std::to_string(count));
        }
        map = *perm;
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(count) * sizeof(float);
    auto fn                   = make_f32_transform(&t, static_cast<std::uint64_t>(count), add_one,
                                                   neg_exp, std::move(map));
    return {reinterpret_cast<const float*>(b.ptr(b.transformed(t, bytes, std::move(fn)))), count};
}

Bf16View bind_bf16_view(Binder& b, const std::string& name, std::int32_t count) {
    const io::StTensorInfo& t = b.get(name);
    if (t.dtype == io::StDtype::F16 && v2_enabled()) {
        if (t.elements() != static_cast<std::uint64_t>(count)) {
            fail("'" + name + "' has " + std::to_string(t.elements()) + " values, expected " +
                 std::to_string(count));
        }
        const std::uint64_t bytes = static_cast<std::uint64_t>(count) * 2;
        auto fn = make_bf16_from_f16(&t, static_cast<std::uint64_t>(count));
        return {reinterpret_cast<const Bf16*>(b.ptr(b.transformed(t, bytes, std::move(fn)))), count};
    }
    if (t.dtype != io::StDtype::BF16) {
        fail("'" + name + "' is " + io::st_dtype_name(t.dtype) + ", expected BF16");
    }
    if (t.elements() != static_cast<std::uint64_t>(count)) {
        fail("'" + name + "' has " + std::to_string(t.elements()) + " values, expected " +
             std::to_string(count));
    }
    return {reinterpret_cast<const Bf16*>(b.ptr(b.direct(t))), count};
}

// ---------------------------------------------------------------------------------------------
void bind_experts(Binder& b, const std::string& prefix, Exl3Experts& ex) {
    struct Shape {
        std::int32_t kb = 0, nb = 0, bits = 0;
        bool half = false;
        std::uint64_t trellis_bytes = 0, suh_bytes = 0, svh_bytes = 0;
    };
    auto shape_of = [&](const std::string& proj, int expert) {
        const std::string p = prefix + "mlp.experts." + std::to_string(expert) + "." + proj;
        const io::StTensorInfo& trellis = b.get(p + ".trellis");
        if (trellis.dtype != io::StDtype::I16 || trellis.ndim != 3) {
            fail("'" + trellis.name + "' must be I16 rank 3");
        }
        Shape s;
        s.kb = static_cast<std::int32_t>(trellis.shape[0]);
        s.nb = static_cast<std::int32_t>(trellis.shape[1]);
        if (s.kb <= 0 || s.nb <= 0) {
            fail("'" + trellis.name + "' has an invalid trellis shape");
        }
        const std::uint32_t cb = b.exl3_codebook(p);
        if (cb != 1 && cb != 2) {
            fail("'" + trellis.name + "' has an unsupported EXL3 codebook");
        }
        s.bits = static_cast<std::int32_t>(
            parse_trellis_bits(trellis.shape[2], trellis.name, v2_enabled(), cb == 2, &s.half));
        const io::StTensorInfo& suh = b.expect(p + ".suh", io::StDtype::F16,
                                               {static_cast<std::uint64_t>(s.kb) * 16});
        const io::StTensorInfo& svh = b.expect(p + ".svh", io::StDtype::F16,
                                               {static_cast<std::uint64_t>(s.nb) * 16});
        s.trellis_bytes = trellis.bytes;
        s.suh_bytes     = suh.bytes;
        s.svh_bytes     = svh.bytes;
        static_cast<void>(b.get(p + (cb == 2 ? ".mul1" : ".mcg")));
        return s;
    };

    constexpr std::int32_t kExperts = dims::kExperts;
    const std::string projs[3]      = {"gate_proj", "up_proj", "down_proj"};
    Shape shape[3];
    for (int i = 0; i < 3; ++i) shape[i] = shape_of(projs[i], 0);
    if (shape[0].kb * 16 != dims::kHidden || shape[0].nb * 16 != dims::kExpertInter ||
        shape[1].kb * 16 != dims::kHidden || shape[1].nb * 16 != dims::kExpertInter ||
        shape[2].kb * 16 != dims::kExpertInter || shape[2].nb * 16 != dims::kHidden) {
        fail(prefix + "expert dimensions are not the expected 2048->512 / 512->2048");
    }
    // QWR_TRELLIS_REPACK per-weight audit (metadata half): every expert tensor must have a whole
    // number of 128-column strips and 16-byte tiles. The decision is made once for the whole model
    // before binding, so a rejection here is a programming error, not a fallback path.
    const bool strip = g_expert_repack;
    if (strip) {
        for (int i = 0; i < 3; ++i) {
            if (shape[i].half ||
                !kernels::exl3_trellis_strip_shape_ok(shape[i].kb * 16, shape[i].nb * 16,
                                                      shape[i].bits)) {
                fail("'" + prefix + "' expert trellis tensors do not meet the strip-v1 contract");
            }
        }
    }

    const std::uint32_t codebook_gate = b.exl3_codebook(prefix + "mlp.experts.0.gate_proj");
    const std::uint32_t codebook_up   = b.exl3_codebook(prefix + "mlp.experts.0.up_proj");
    const std::uint32_t codebook_down = b.exl3_codebook(prefix + "mlp.experts.0.down_proj");
    if (codebook_gate == 0 || codebook_up == 0 || codebook_down == 0 ||
        codebook_gate != codebook_up || codebook_gate != codebook_down) {
        fail(prefix + "expert codebook is not a single supported EXL3 codebook");
    }
    // Spot-check the last expert too: the slab layout assumes every expert uses the same codebook.
    if (b.exl3_codebook(prefix + "mlp.experts.255.gate_proj") != codebook_gate ||
        b.exl3_codebook(prefix + "mlp.experts.255.up_proj") != codebook_up ||
        b.exl3_codebook(prefix + "mlp.experts.255.down_proj") != codebook_down) {
        fail(prefix + "expert 255 uses a different EXL3 codebook than expert 0");
    }
    if (shape[0].half != shape[1].half || shape[0].half != shape[2].half) {
        fail(prefix + " expert projections mix half-integer and integer bitrates");
    }

    const std::uint64_t up_trellis_off   = shape[0].trellis_bytes;
    const std::uint64_t down_trellis_off = up_trellis_off + shape[1].trellis_bytes;
    const std::uint64_t trellis_stride   = down_trellis_off + shape[2].trellis_bytes;
    const std::uint64_t up_suh_off       = shape[0].suh_bytes;
    const std::uint64_t down_suh_off     = up_suh_off + shape[1].suh_bytes;
    const std::uint64_t suh_stride       = down_suh_off + shape[2].suh_bytes;
    const std::uint64_t up_svh_off       = shape[0].svh_bytes;
    const std::uint64_t down_svh_off     = up_svh_off + shape[1].svh_bytes;
    const std::uint64_t svh_stride       = down_svh_off + shape[2].svh_bytes;

    // The 10.9 GiB expert slab goes to the *back* of the placement order: it is sparse (8 of 256
    // experts per token), so if the driver demotes the tail of the arena to shared memory the loss
    // lands on reads that are already mostly cache misses on distinct experts.
    const std::uint64_t trellis_base =
        b.reserve_cold(checked_mul(trellis_stride, kExperts, "expert trellis"));
    const std::uint64_t suh_base = b.reserve_cold(checked_mul(suh_stride, kExperts, "expert suh"));
    const std::uint64_t svh_base = b.reserve_cold(checked_mul(svh_stride, kExperts, "expert svh"));

    for (std::int32_t e = 0; e < kExperts; ++e) {
        const std::string ep = prefix + "mlp.experts." + std::to_string(e) + ".";
        for (int i = 0; i < 3; ++i) {
            const std::string p = ep + projs[i];
            const io::StTensorInfo& trellis = b.get(p + ".trellis");
            const io::StTensorInfo& suh     = b.get(p + ".suh");
            const io::StTensorInfo& svh     = b.get(p + ".svh");
            if (trellis.bytes != shape[i].trellis_bytes || suh.bytes != shape[i].suh_bytes ||
                svh.bytes != shape[i].svh_bytes || trellis.ndim != 3 ||
                trellis.shape[0] != static_cast<std::uint64_t>(shape[i].kb) ||
                trellis.shape[1] != static_cast<std::uint64_t>(shape[i].nb) ||
                trellis.shape[2] != static_cast<std::uint64_t>(shape[i].bits) * 16 +
                                        (shape[i].half ? 8u : 0u) ||
                suh.elements() != static_cast<std::uint64_t>(shape[i].kb) * 16 ||
                svh.elements() != static_cast<std::uint64_t>(shape[i].nb) * 16) {
                fail("'" + trellis.name + "' shape differs from expert 0; a mixed expert layout "
                     "cannot be packed into contiguous slabs");
            }
            const std::uint64_t toff = trellis_base + static_cast<std::uint64_t>(e) * trellis_stride +
                                       (i == 0 ? 0 : i == 1 ? up_trellis_off : down_trellis_off);
            const std::uint64_t soff = suh_base + static_cast<std::uint64_t>(e) * suh_stride +
                                       (i == 0 ? 0 : i == 1 ? up_suh_off : down_suh_off);
            const std::uint64_t voff = svh_base + static_cast<std::uint64_t>(e) * svh_stride +
                                       (i == 0 ? 0 : i == 1 ? up_svh_off : down_svh_off);
            if (strip) {
                b.transformed_at(trellis, toff,
                                 make_trellis_strip(&trellis, shape[i].kb, shape[i].nb, shape[i].bits),
                                 true);
            } else {
                b.raw_at(trellis, toff, true);
            }
            b.raw_at(suh, soff, true);
            b.raw_at(svh, voff, true);
        }
        const char* marker = codebook_gate == 2 ? ".mul1" : ".mcg";
        static_cast<void>(b.get(ep + "gate_proj" + marker));
        static_cast<void>(b.get(ep + "up_proj" + marker));
        static_cast<void>(b.get(ep + "down_proj" + marker));
    }

    auto make = [&](const Shape& s, std::uint64_t base, std::uint64_t proj_off) {
        Exl3Weight w;
        w.trellis = reinterpret_cast<const std::uint16_t*>(b.ptr(base + proj_off));
        w.k_bits  = s.bits;
        w.k       = s.kb * 16;
        w.n       = s.nb * 16;
        w.mul1    = codebook_gate == 2 ? 1 : 0;
        w.half_k  = s.half ? 1 : 0;
        return w;
    };
    ex.gate = make(shape[0], trellis_base, 0);
    ex.up   = make(shape[1], trellis_base, up_trellis_off);
    ex.down = make(shape[2], trellis_base, down_trellis_off);
    ex.gate.suh = reinterpret_cast<const Exl3Half*>(b.ptr(suh_base));
    ex.up.suh   = reinterpret_cast<const Exl3Half*>(b.ptr(suh_base + up_suh_off));
    ex.down.suh = reinterpret_cast<const Exl3Half*>(b.ptr(suh_base + down_suh_off));
    ex.gate.svh = reinterpret_cast<const Exl3Half*>(b.ptr(svh_base));
    ex.up.svh   = reinterpret_cast<const Exl3Half*>(b.ptr(svh_base + up_svh_off));
    ex.down.svh = reinterpret_cast<const Exl3Half*>(b.ptr(svh_base + down_svh_off));
}

// ---------------------------------------------------------------------------------------------
void bind_gr(Binder& b, const std::string& prefix, Exl3GrWeights& gr) {
    gr.hc_norm = bind_f32_view(b, prefix + "hc_norm.weight", dims::kStreamHidden, true);
    const bool dense_v2 =
        v2_enabled() && b.has(prefix + "input_mix_weight_down.weight") &&
        !b.has(prefix + "input_mix_weight_down.trellis");
    if (dense_v2) {
        const io::StTensorInfo& dn = b.expect(prefix + "input_mix_weight_down.weight",
                                              io::StDtype::F16,
                                              {static_cast<std::uint64_t>(dims::kGrLowRank),
                                               static_cast<std::uint64_t>(dims::kStreamHidden)});
        const io::StTensorInfo& up = b.expect(prefix + "input_mix_weight_up.weight",
                                              io::StDtype::F16,
                                              {static_cast<std::uint64_t>(dims::kStreamHidden),
                                               static_cast<std::uint64_t>(dims::kGrLowRank)});
        gr.dense_f16 = true;
        gr.down_f16  = b.ptr(b.direct(dn));
        gr.up_f16    = b.ptr(b.direct(up));
    } else {
        gr.down = bind_exl3_plain(b, prefix + "input_mix_weight_down");
        gr.up   = bind_exl3_plain(b, prefix + "input_mix_weight_up");
        require_dims(gr.down, dims::kStreamHidden, dims::kGrLowRank, "hyper-connection down");
        require_dims(gr.up, dims::kGrLowRank, dims::kStreamHidden, "hyper-connection up");
    }
    gr.inject  = bind_bf16_view(b, prefix + "block_inject_weight.weight",
                                dims::kGrInjectRows * dims::kStreamHidden);
}

void bind_gdn(Binder& b, const std::string& prefix, Exl3GdnWeights& g) {
    const std::string p = prefix + "linear_attn.";

    auto map_v = value_head_map(dims::kGdnValueHeads, dims::kGdnQkHeads, 0);
    // qkv: q 16 heads | k 16 heads | v 32 heads; only the v region is permuted.
    auto map_qkv = value_head_map(dims::kGdnValueHeads, dims::kGdnQkHeads, 2 * dims::kGdnQkHeads);
    auto map_out = value_head_map(dims::kGdnValueHeads, dims::kGdnQkHeads, 0);

    g.qkv = bind_exl3(b, p + "in_proj_qkv", nullptr, &map_qkv);
    g.z   = bind_exl3(b, p + "in_proj_z", nullptr, &map_v);
    g.out = bind_exl3(b, p + "out_proj", &map_out, nullptr);
    require_dims(g.qkv, dims::kHidden, dims::kGdnConvChannels, "GDN in_proj_qkv");
    require_dims(g.z, dims::kHidden, dims::kGdnValueDim, "GDN in_proj_z");
    require_dims(g.out, dims::kGdnValueDim, dims::kHidden, "GDN out_proj");

    const io::StTensorInfo& beta  = b.get(p + "in_proj_b.weight");
    const io::StTensorInfo& alpha = b.get(p + "in_proj_a.weight");
    if (beta.elements() != static_cast<std::uint64_t>(dims::kGdnValueHeads) * dims::kHidden ||
        alpha.elements() != beta.elements()) {
        fail("GDN in_proj_a/b has an unexpected shape");
    }
    const std::uint64_t ab_bytes = 2ull * dims::kGdnValueHeads * dims::kHidden * sizeof(float);
    auto ab_fn = make_ab_transform(&beta, &alpha, dims::kGdnValueHeads, dims::kHidden, map_v);
    g.ab = {reinterpret_cast<const float*>(b.ptr(b.transformed(beta, ab_bytes, std::move(ab_fn)))),
            2 * dims::kGdnValueHeads * dims::kHidden};

    const io::StTensorInfo& conv = b.get(p + "conv1d.weight");
    if (!conv.has_shape({static_cast<std::uint64_t>(dims::kGdnConvChannels), 1,
                         static_cast<std::uint64_t>(dims::kGdnConvWidth)})) {
        fail("'" + conv.name + "' has shape " + conv.shape_string() + ", expected [8192, 1, 4]");
    }
    const std::uint64_t conv_bytes =
        static_cast<std::uint64_t>(dims::kGdnConvChannels) * dims::kGdnConvWidth * sizeof(float);
    auto conv_fn = make_conv_transform(&conv, dims::kGdnConvChannels, dims::kGdnConvWidth,
                                       dims::kGdnKeyDim * 2, map_v);
    g.conv = {reinterpret_cast<const float*>(
                  b.ptr(b.transformed(conv, conv_bytes, std::move(conv_fn)))),
              dims::kGdnConvChannels * dims::kGdnConvWidth};

    g.A_log   = bind_f32_view(b, p + "A_log", dims::kGdnValueHeads, false, true, &map_v);
    g.dt_bias = bind_f32_view(b, p + "dt_bias", dims::kGdnValueHeads, false, false, &map_v);
    // RMSNormGated: HF uses this weight raw (initialised to ones), unlike the 1 + w RMSNorm.
    g.norm = bind_f32_view(b, p + "norm.weight", dims::kGdnHeadDim, false);
}

void bind_qsa(Binder& b, const std::string& prefix, Exl3QsaWeights& a) {
    const std::string p = prefix + "self_attn.";
    a.q = bind_exl3_plain(b, p + "q_proj");
    a.k = bind_exl3_plain(b, p + "k_proj");
    a.v = bind_exl3_plain(b, p + "v_proj");
    a.o = bind_exl3_plain(b, p + "o_proj");
    a.q_norm = bind_f32_view(b, p + "q_norm.weight", dims::kQsaHeadDim, true);
    a.k_norm = bind_f32_view(b, p + "k_norm.weight", dims::kQsaHeadDim, true);
    a.idx_qk = bind_exl3_plain(b, p + "indexer.index_qk_proj");
    require_dims(a.q, dims::kHidden, dims::kQsaQProjRows, "QSA q_proj");
    require_dims(a.k, dims::kHidden, dims::kQsaKvHeads * dims::kQsaHeadDim, "QSA k_proj");
    require_dims(a.v, dims::kHidden, dims::kQsaKvHeads * dims::kQsaHeadDim, "QSA v_proj");
    require_dims(a.o, dims::kQsaAttnOut, dims::kHidden, "QSA o_proj");
    require_dims(a.idx_qk, dims::kHidden, dims::kIndexerRows, "QSA indexer qk_proj");
    a.idx_q_norm = bind_f32_view(b, p + "indexer.q_layernorm.weight", dims::kIndexerHeadDim, true);
    a.idx_k_norm = bind_f32_view(b, p + "indexer.k_layernorm.weight", dims::kIndexerHeadDim, true);
}

void bind_moe(Binder& b, const std::string& prefix, Exl3MoeWeights& m) {
    const std::string p = prefix + "mlp.";
    if (router_bf16_requested()) {
        m.router_bf16 = bind_bf16_view(b, p + "gate.weight", dims::kExperts * dims::kHidden);
    } else {
        m.router      = bind_f32_view(b, p + "gate.weight", dims::kExperts * dims::kHidden, false);
    }
    m.shared_gate = bind_f32_view(b, p + "shared_expert_gate.weight", dims::kHidden, false);
    m.shared_gate_w = bind_exl3_plain(b, p + "shared_expert.gate_proj");
    m.shared_up_w   = bind_exl3_plain(b, p + "shared_expert.up_proj");
    m.shared_down_w = bind_exl3_plain(b, p + "shared_expert.down_proj");
    require_dims(m.shared_gate_w, dims::kHidden, dims::kSharedInter, "shared expert gate_proj");
    require_dims(m.shared_up_w, dims::kHidden, dims::kSharedInter, "shared expert up_proj");
    require_dims(m.shared_down_w, dims::kSharedInter, dims::kHidden, "shared expert down_proj");
    bind_experts(b, prefix, m.experts);
}

void bind_layer(Binder& b, const std::string& p, bool qsa, Exl3LayerWeights& layer) {
    layer.qsa = qsa;
    bind_gr(b, p + "attn_hyper_connection.", layer.attn_gr);
    bind_gr(b, p + "mlp_hyper_connection.", layer.mlp_gr);
    if (qsa) {
        bind_qsa(b, p, layer.attn);
    } else {
        bind_gdn(b, p, layer.gdn);
    }
    bind_moe(b, p, layer.moe);
}

void bind_ple(Binder& b, const std::string& prefix, Exl3PleWeights& ple) {
    const std::string p = prefix + "ple.";
    ple.present    = true;
    const bool dense_v2 = v2_enabled() && b.has(p + "key_proj.weight") &&
                          !b.has(p + "key_proj.trellis");
    if (dense_v2) {
        const io::StTensorInfo& key = b.expect(
            p + "key_proj.weight", io::StDtype::F16,
            {static_cast<std::uint64_t>(dims::kStreamHidden),
             static_cast<std::uint64_t>(dims::kHidden)});
        const io::StTensorInfo& val = b.expect(
            p + "value_proj.weight", io::StDtype::F16,
            {static_cast<std::uint64_t>(dims::kHidden),
             static_cast<std::uint64_t>(dims::kHidden)});
        ple.dense_f16 = true;
        ple.key_f16   = b.ptr(b.direct(key));
        ple.value_f16 = b.ptr(b.direct(val));
    } else {
        ple.key   = bind_exl3_plain(b, p + "key_proj");
        ple.value = bind_exl3_plain(b, p + "value_proj");
        require_dims(ple.key, dims::kHidden, dims::kStreamHidden, "PLE key_proj");
        require_dims(ple.value, dims::kHidden, dims::kHidden, "PLE value_proj");
    }
    ple.norm_key   = bind_f32_view(b, p + "norm_key.weight", dims::kStreamHidden, true);
    ple.norm_query = bind_f32_view(b, p + "norm_query.weight", dims::kStreamHidden, true);
    ple.norm_conv  = bind_f32_view(b, p + "norm_conv.weight", dims::kStreamHidden, true);

    const io::StTensorInfo& conv = b.get(p + "conv1d.weight");
    if (!conv.has_shape({static_cast<std::uint64_t>(dims::kStreamHidden), 1,
                         static_cast<std::uint64_t>(dims::kPleConvTaps)})) {
        fail("'" + conv.name + "' has shape " + conv.shape_string() + ", expected [8192, 1, 4]");
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(dims::kStreamHidden) * dims::kPleConvTaps * sizeof(float);
    auto fn = make_conv_transform(&conv, dims::kStreamHidden, dims::kPleConvTaps, 0, {});
    ple.conv = {reinterpret_cast<const float*>(b.ptr(b.transformed(conv, bytes, std::move(fn)))),
                dims::kStreamHidden * dims::kPleConvTaps};
}

void bind_mixer(Binder& b, const std::string& prefix, Exl3MixerWeights& mixer) {
    mixer.hc_norm = bind_f32_view(b, prefix + "hc_norm.weight", dims::kStreamHidden, true);
    const bool dense_f16 = v2_enabled() &&
                           b.has(prefix + "input_mix_weight_down.weight") &&
                           b.find_dtype(prefix + "input_mix_weight_down.weight") ==
                               io::StDtype::F16;
    if (dense_f16) {
        const io::StTensorInfo& dn = b.expect(prefix + "input_mix_weight_down.weight",
                                              io::StDtype::F16,
                                              {static_cast<std::uint64_t>(dims::kGrLowRank),
                                               static_cast<std::uint64_t>(dims::kStreamHidden)});
        const io::StTensorInfo& up = b.expect(prefix + "input_mix_weight_up.weight",
                                              io::StDtype::F16,
                                              {static_cast<std::uint64_t>(dims::kStreamHidden),
                                               static_cast<std::uint64_t>(dims::kGrLowRank)});
        mixer.dense_f16 = true;
        mixer.down_f16  = b.ptr(b.direct(dn));
        mixer.up_f16    = b.ptr(b.direct(up));
    } else {
        mixer.down = bind_bf16_view(b, prefix + "input_mix_weight_down.weight",
                                    dims::kGrLowRank * dims::kStreamHidden);
        mixer.up   = bind_bf16_view(b, prefix + "input_mix_weight_up.weight",
                                    dims::kStreamHidden * dims::kGrLowRank);
    }
}

void bind_mtp(Binder& b, Exl3Weights& w) {
    Exl3MtpWeights& mtp = w.mtp();
    mtp.present         = true;
    if (b.has("mtp.fc_embedding.trellis")) {
        if (!v2_enabled()) {
            fail("QWR_EXL3_V2: v2 MTP stores fc_embedding/fc_hidden as EXL3 trellises; "
                 "set QWR_EXL3_V2=1 or run without QWR_MTP");
        }
        mtp.fc_exl3           = true;
        mtp.fc_embedding_exl3 = bind_exl3_plain(b, "mtp.fc_embedding");
        mtp.fc_hidden_exl3    = bind_exl3_plain(b, "mtp.fc_hidden");
        require_dims(mtp.fc_embedding_exl3, dims::kHidden, dims::kHidden, "mtp fc_embedding");
        require_dims(mtp.fc_hidden_exl3, dims::kHidden, dims::kHidden, "mtp fc_hidden");
    } else {
        mtp.fc_embedding    = bind_bf16_view(b, "mtp.fc_embedding.weight",
                                             dims::kHidden * dims::kHidden);
        mtp.fc_hidden       = bind_bf16_view(b, "mtp.fc_hidden.weight",
                                             dims::kHidden * dims::kHidden);
    }
    mtp.enorm           = bind_f32_view(b, "mtp.pre_fc_norm_embedding.weight", dims::kHidden, true);
    mtp.hnorm           = bind_f32_view(b, "mtp.pre_fc_norm_hidden.weight", dims::kStreamHidden, true);
    bind_mixer(b, "mtp.hyper_connection_mixer.", mtp.mixer);
    bind_layer(b, "mtp.layers.0.", true, mtp.layer);
}

void bind_all(const io::SafetensorsSet& set, Binder& b, const Exl3ModelMeta& meta,
              const Exl3WeightsOptions& options, Exl3Weights& w) {
    // Both planning and upload must use the same order. WDDM can demote the
    // tail of the cold slab. Prefer spilling embedding rows to the MTP experts
    // read twice per round. Mode 2 keeps the decoder offsets fixed as a control.
    // Mode 3 keeps MTP in VRAM (same as Mode 2) and moves the 970 MB BF16
    // embed_tokens table into pinned host-mapped memory (zero VRAM).
    static const int placement = [] {
        const char* v = std::getenv("QWR_ASTRA_RESIDENT");
        return v ? std::atoi(v) : 0;
    }();
    if (options.include_mtp && placement == 1) bind_mtp(b, w);
    for (int i = 0; i < dims::kLayers; ++i) {
        Exl3LayerWeights& layer = w.layer(i);
        bind_layer(b, "model.language_model.layers." + std::to_string(i) + ".", dims::is_qsa_layer(i),
                   layer);
        if (i == meta.ple_layer) {
            bind_ple(b, "model.language_model.layers." + std::to_string(i) + ".", w.ple());
        }
    }

    bind_mixer(b, "model.language_model.hyper_connection_mixer.", w.mixer());
    w.lm_head() = bind_exl3_plain(b, "lm_head");
    require_dims(w.lm_head(), dims::kHidden, dims::kVocab, "lm_head");

    if (options.include_mtp && (placement == 2 || placement == 3)) bind_mtp(b, w);
    const io::StTensorInfo& embed = b.get("model.language_model.embed_tokens.weight");
    if (embed.dtype != io::StDtype::BF16) {
        fail("'" + embed.name + "' is not BF16");
    }
    if (!embed.has_shape({static_cast<std::uint64_t>(dims::kVocab),
                          static_cast<std::uint64_t>(dims::kHidden)})) {
        fail("'" + embed.name + "' has shape " + embed.shape_string() + ", expected [248320, 2048]");
    }
    auto& table           = w.embedding();
    // Cold group: the 1.0 GiB BF16 table is touched with four row gathers per token, so a demoted
    // page there costs one shared-memory round trip, not the 382 MB lm_head sweep.
    if (placement == 3) {
        table.data          = nullptr;
        table.host_resident = true;
    } else {
        table.data          = b.ptr(b.direct(embed, true));
        table.host_resident = false;
    }
    table.type            = to_ggml(io::GgmlType::BF16);
    table.rows            = dims::kVocab;
    table.cols            = dims::kHidden;
    table.row_bytes       = static_cast<std::uint32_t>(dims::kHidden) * 2;
    static_cast<void>(set);

    if (options.include_mtp && placement != 1 && placement != 2 && placement != 3) bind_mtp(b, w);
}

// ---------------------------------------------------------------------------------------------
// QWR_TRELLIS_REPACK: decide the expert layout before any upload is recorded.
// ---------------------------------------------------------------------------------------------
bool expert_repack_supported(const io::SafetensorsSet& set, const Exl3ModelMeta& meta,
                             const Exl3WeightsOptions& options) {
    (void)meta;  // the binding pass covers every engine layer; a missing tensor fails there
    const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
    auto layer_ok = [&](const std::string& prefix) {
        for (int i = 0; i < 3; ++i) {
            const io::StTensorInfo* t = set.find(prefix + "mlp.experts.0." + projs[i] + ".trellis");
            if (t == nullptr || t->dtype != io::StDtype::I16 || t->ndim != 3 ||
                t->shape[2] % 16 != 0) {
                return false;
            }
            const std::int32_t k    = static_cast<std::int32_t>(t->shape[0] * 16);
            const std::int32_t n    = static_cast<std::int32_t>(t->shape[1] * 16);
            const std::int32_t bits = static_cast<std::int32_t>(t->shape[2] / 16);
            if (!kernels::exl3_trellis_strip_shape_ok(k, n, bits)) return false;
        }
        return true;
    };
    for (int i = 0; i < dims::kLayers; ++i) {
        if (!layer_ok("model.language_model.layers." + std::to_string(i) + ".")) return false;
    }
    if (options.include_mtp && !layer_ok("mtp.layers.0.")) return false;
    return true;
}

// Called once before binding: final `g_expert_repack` + the layout the kernels must read. With
// QWR_TRELLIS_REPACK unset this publishes Legacy and every byte of the checkpoint stays canonical.
void init_expert_repack(const io::SafetensorsSet& set, const Exl3ModelMeta& meta,
                        const Exl3WeightsOptions& options) {
    const bool requested = expert_repack_requested();
    g_expert_repack      = requested && expert_repack_supported(set, meta, options);
    kernels::exl3_trellis_set_layout(g_expert_repack ? kernels::kExl3TrellisLayoutStrip
                                                     : kernels::kExl3TrellisLayoutLegacy);
    if (requested && !g_expert_repack) {
        std::printf("[exl3 trellis] QWR_TRELLIS_REPACK requested but the expert tensors do not "
                    "meet the strip-v1 contract; keeping the legacy layout\n");
    }
}

// Post-bind per-weight audit: every bound expert trellis (all layers, all 256 experts, all three
// projections, optional MTP) must satisfy the strip contract when the repack is active. Also the
// source of the layout line's counters; the byte count is the logical tensor size, which the
// repack does not change (1.000x).
void audit_expert_repack(Exl3Weights& w, bool include_mtp) {
    std::uint32_t tensors = 0;
    std::uint64_t tiles   = 0;
    std::uint64_t bytes   = 0;
    auto one = [&](const Exl3Experts& ex, int layer) {
        if (g_expert_repack) {
            if ((ex.trellis_expert_stride() % kernels::kExl3TrellisTileAlign) != 0 ||
                (ex.trellis_up_offset() % kernels::kExl3TrellisTileAlign) != 0 ||
                (ex.trellis_down_offset() % kernels::kExl3TrellisTileAlign) != 0) {
                fail("expert slab stride breaks the strip-v1 16-byte tile contract at layer " +
                     std::to_string(layer));
            }
        }
        const Exl3Weight* views[3] = {&ex.gate, &ex.up, &ex.down};
        for (const Exl3Weight* v : views) {
            if (g_expert_repack &&
                (!kernels::exl3_trellis_strip_shape_ok(v->k, v->n, v->k_bits) ||
                 !kernels::exl3_trellis_strip_ptr_ok(v->trellis))) {
                fail("expert trellis violates the strip-v1 contract after binding at layer " +
                     std::to_string(layer));
            }
            ++tensors;
            tiles += static_cast<std::uint64_t>(v->k / 16) * static_cast<std::uint64_t>(v->n / 16);
            bytes += v->trellis_bytes();
        }
    };
    for (int i = 0; i < dims::kLayers; ++i) one(w.layer(i).moe.experts, i);
    if (include_mtp && w.mtp().present) one(w.mtp().layer.moe.experts, -1);
    Exl3LoadStats& s        = w.stats();
    s.trellis_layout_version =
        g_expert_repack ? kernels::kExl3TrellisLayoutStrip : kernels::kExl3TrellisLayoutLegacy;
    s.trellis_tensors = tensors;
    s.trellis_tiles   = tiles;
    s.trellis_bytes   = bytes;
    if (g_expert_repack) {
        std::printf("[exl3 trellis] layout=strip-v1(tensors=%u, tiles=%llu, %.3f GiB, "
                    "tile=32*k_bits B, size=1.000x)\n",
                    tensors, static_cast<unsigned long long>(tiles),
                    static_cast<double>(bytes) / double(1ull << 30));
    } else if (expert_repack_requested()) {
        std::printf("[exl3 trellis] layout=legacy(tensors=%u, tiles=%llu, %.3f GiB)\n", tensors,
                    static_cast<unsigned long long>(tiles),
                    static_cast<double>(bytes) / double(1ull << 30));
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------
Exl3ModelMeta read_meta(const std::filesystem::path& dir) {
    Exl3ModelMeta meta;
    const std::filesystem::path config_path = dir / "config.json";
    if (!std::filesystem::exists(config_path)) return meta;

    std::ifstream in(config_path, std::ios::binary);
    if (!in) fail("cannot open '" + config_path.string() + "'");
    nlohmann::json config;
    try {
        in >> config;
    } catch (const std::exception& e) {
        fail("config.json is not valid JSON: " + std::string(e.what()));
    }

    const nlohmann::json* text = &config;
    if (config.contains("text_config") && config["text_config"].is_object()) {
        text = &config["text_config"];
    }
    auto get_i = [](const nlohmann::json& j, const char* key, std::int32_t def) {
        if (!j.contains(key) || !j[key].is_number_integer()) return def;
        return j[key].get<std::int32_t>();
    };
    meta.model_type = text->value("model_type", std::string{});
    meta.layers     = get_i(*text, "num_hidden_layers", 0);
    meta.hidden     = get_i(*text, "hidden_size", 0);
    meta.streams    = get_i(*text, "hc_count", 0);
    meta.experts    = get_i(*text, "num_experts", 0);
    meta.top_k      = get_i(*text, "num_experts_per_tok", 0);
    meta.vocab      = get_i(*text, "vocab_size", 0);

    if (text->contains("ple_layer_ids") && (*text)["ple_layer_ids"].is_array() &&
        !(*text)["ple_layer_ids"].empty()) {
        // HF ids are one-based (configuration_qwen4_exp.py); the engine is zero-based.
        meta.ple_layer = (*text)["ple_layer_ids"][0].get<std::int32_t>() - 1;
    }

    if (text->contains("layer_types") && (*text)["layer_types"].is_array()) {
        const auto& types = (*text)["layer_types"];
        for (std::int32_t i = 0; i < meta.layers && i < static_cast<std::int32_t>(types.size()); ++i) {
            const bool qsa = types[static_cast<std::size_t>(i)].get<std::string>() == "full_attention";
            if (qsa != dims::is_qsa_layer(i)) {
                fail("config.json layer_types disagrees with the engine's every-4th QSA schedule at "
                     "layer " + std::to_string(i));
            }
        }
    }

    if (config.contains("quantization_config") && config["quantization_config"].is_object()) {
        const auto& q = config["quantization_config"];
        meta.quantization     = q.value("quant_method", std::string{});
        meta.codebook         = q.value("codebook", std::string{});
        meta.out_scales_always = q.value("out_scales", std::string{}) == "always";
        meta.mtp_quantized    = q.value("mtp_quantized", false);
        meta.bits             = get_i(q, "bits", 0);
        meta.head_bits        = get_i(q, "head_bits", 0);
        if (q.contains("expert_bpw") && q["expert_bpw"].is_number()) {
            meta.expert_bpw = q["expert_bpw"].get<float>();
        }
    }
    if (meta.quantization != "exl3") {
        fail("config.json quantization_method is '" + meta.quantization + "', expected 'exl3'");
    }
    const bool mul1_meta = meta.codebook == "mul1";
    if (mul1_meta) {
        if (!v2_enabled()) {
            fail("config.json EXL3 codebook is 'mul1'; set QWR_EXL3_V2=1 for exllamav3 v1.7+ "
                 "checkpoints");
        }
    } else if (!meta.codebook.empty() && meta.codebook != "mcg") {
        fail("config.json EXL3 codebook is '" + meta.codebook + "', expected 'mcg'");
    }
    bool out_scales_auto = false;
    if (config.contains("quantization_config") && config["quantization_config"].is_object()) {
        const auto& q = config["quantization_config"];
        out_scales_auto = q.value("out_scales", std::string{}) == "auto";
    }
    if (meta.out_scales_always == false) {
        // `out_scales: always` guarantees every svh vector is present. v2 (QWR_EXL3_V2=1) emits
        // `out_scales: auto`; the binder still requires `.svh` on every quantized tensor below, so
        // coverage is validated tensor by tensor rather than trusted from the config string.
        if (!(v2_enabled() && mul1_meta && out_scales_auto)) {
            fail("config.json does not say out_scales=always; svh coverage cannot be guaranteed");
        }
    }
    return meta;
}

Exl3ModelMeta resolve_meta(const io::SafetensorsSet& set, const std::filesystem::path& dir) {
    Exl3ModelMeta meta = read_meta(dir);
    if (meta.layers != 0 && meta.layers != dims::kLayers) {
        fail("config.json has " + std::to_string(meta.layers) + " layers, engine expects " +
             std::to_string(dims::kLayers));
    }
    if (meta.hidden != 0 && meta.hidden != dims::kHidden) {
        fail("config.json hidden_size is " + std::to_string(meta.hidden) + ", engine expects " +
             std::to_string(dims::kHidden));
    }
    if (meta.streams != 0 && meta.streams != dims::kStreams) {
        fail("config.json hc_count is " + std::to_string(meta.streams) + ", engine expects " +
             std::to_string(dims::kStreams));
    }
    if (meta.experts != 0 && meta.experts != dims::kExperts) {
        fail("config.json num_experts is " + std::to_string(meta.experts) + ", engine expects " +
             std::to_string(dims::kExperts));
    }
    if (meta.vocab != 0 && meta.vocab != dims::kVocab) {
        fail("config.json vocab_size is " + std::to_string(meta.vocab) + ", engine expects " +
             std::to_string(dims::kVocab));
    }
    if (meta.ple_layer < 0) {
        // config.json missing or without ple_layer_ids: locate the PLE module from the tensor names.
        for (int i = 0; i < dims::kLayers; ++i) {
            const std::string base = "model.language_model.layers." + std::to_string(i) +
                                     ".ple.key_proj";
            if (set.find(base + ".trellis") != nullptr ||
                (v2_enabled() && set.find(base + ".weight") != nullptr)) {
                meta.ple_layer = i;
                break;
            }
        }
    }
    if (meta.ple_layer >= 0) {
        // HF uses one-based ple_layer_ids; the engine's PLE tensors are only representable on a
        // linear-attention layer (configuration_qwen4_exp.py enforces the same rule).
        if (meta.ple_layer >= dims::kLayers || dims::is_qsa_layer(meta.ple_layer)) {
            fail("PLE layer " + std::to_string(meta.ple_layer) +
                 " is not a linear-attention decoder layer");
        }
        const std::string ple_base = "model.language_model.layers." +
                                     std::to_string(meta.ple_layer) + ".ple.key_proj";
        if (set.find(ple_base + ".trellis") == nullptr &&
            !(v2_enabled() && set.find(ple_base + ".weight") != nullptr)) {
            fail("config.json points at PLE layer " + std::to_string(meta.ple_layer) +
                 " but its tensors are absent");
        }
    }
    return meta;
}

std::uint64_t expert_bytes_of(const Exl3Weights& w, bool include_mtp) {
    std::uint64_t bytes = 0;
    for (int i = 0; i < dims::kLayers; ++i) {
        const Exl3Experts& ex = w.layer(i).moe.experts;
        bytes += ex.trellis_expert_stride() * static_cast<std::uint64_t>(dims::kExperts);
        bytes += ex.suh_expert_stride() * static_cast<std::uint64_t>(dims::kExperts);
        bytes += ex.svh_expert_stride() * static_cast<std::uint64_t>(dims::kExperts);
    }
    if (include_mtp) {
        const Exl3Experts& ex = w.mtp().layer.moe.experts;
        bytes += (ex.trellis_expert_stride() + ex.suh_expert_stride() + ex.svh_expert_stride()) *
                 static_cast<std::uint64_t>(dims::kExperts);
    }
    return bytes;
}

std::uint32_t count_exl3(const Exl3Weights& w, bool include_mtp) {
    std::uint32_t count = 0;
    auto add = [&](const Exl3Weight& x) {
        // In the planning pass the pointers are null; count by the derived GEMM dimensions.
        if (x.k > 0 && x.n > 0) ++count;
    };
    for (int i = 0; i < dims::kLayers; ++i) {
        const Exl3LayerWeights& l = w.layer(i);
        add(l.attn_gr.down);
        add(l.attn_gr.up);
        add(l.mlp_gr.down);
        add(l.mlp_gr.up);
        add(l.moe.shared_gate_w);
        add(l.moe.shared_up_w);
        add(l.moe.shared_down_w);
        if (l.qsa) {
            add(l.attn.q);
            add(l.attn.k);
            add(l.attn.v);
            add(l.attn.o);
            add(l.attn.idx_qk);
        } else {
            add(l.gdn.qkv);
            add(l.gdn.z);
            add(l.gdn.out);
        }
        count += static_cast<std::uint32_t>(dims::kExperts) * 3u;
    }
    if (w.ple().present) count += 2;
    add(w.lm_head());
    if (include_mtp) {
        const Exl3LayerWeights& l = w.mtp().layer;
        add(l.attn_gr.down);
        add(l.attn_gr.up);
        add(l.mlp_gr.down);
        add(l.mlp_gr.up);
        add(l.moe.shared_gate_w);
        add(l.moe.shared_up_w);
        add(l.moe.shared_down_w);
        add(l.attn.q);
        add(l.attn.k);
        add(l.attn.v);
        add(l.attn.o);
        add(l.attn.idx_qk);
        count += static_cast<std::uint32_t>(dims::kExperts) * 3u;
    }
    return count;
}

// QWR_EXL3_ARENA_MAP=1: dump the arena placement order. The pages this WDDM driver demotes to
// shared system memory are the tail of the last big allocation, so this is the diagnostic for
// "what does a demoted tail cost". The dense group prints tensor by tensor; the 92k expert slab
// copies collapse to one span per layer (QWR_EXL3_ARENA_MAP=full prints those too).
void arena_map(const Binder& b) {
    const char* env = std::getenv("QWR_EXL3_ARENA_MAP");
    if (env == nullptr || env[0] == '\0' || env[0] == '0') return;
    const bool full = std::string(env) == "full";

    struct Span {
        std::string name;
        std::uint64_t off = 0, end = 0, bytes = 0;
        std::uint32_t count = 0;
    };
    std::vector<Span> rows;
    std::unordered_map<std::string, std::size_t> index;
    auto add = [&](const std::string& name, std::uint64_t off, std::uint64_t bytes) {
        auto it = index.find(name);
        if (it != index.end()) {
            Span& s = rows[it->second];
            s.off   = std::min(s.off, off);
            s.end   = std::max(s.end, off + bytes);
            s.bytes += bytes;
            ++s.count;
            return;
        }
        index.emplace(name, rows.size());
        rows.push_back({name, off, off + bytes, bytes, 1});
    };
    for (const Upload& u : b.uploads()) {
        std::string name = u.info != nullptr ? u.info->name : std::string("?");
        const std::uint64_t off = u.cold ? b.cold_bias() + u.off : u.off;
        if (!u.cold || full) {
            add(name, off, u.out_bytes);
            continue;
        }
        // One span per layer's expert slab: every per-expert copy shares this prefix.
        const std::size_t at = name.find(".mlp.experts.");
        add(at == std::string::npos ? name : name.substr(0, at) + ".mlp.experts.*", off,
            u.out_bytes);
    }
    std::sort(rows.begin(), rows.end(),
              [](const Span& x, const Span& y) { return x.off < y.off; });
    std::printf("[exl3 arena] dense %.3f GiB first, cold %.3f GiB last, %zu uploads -> %zu rows\n",
                double(b.dense_bytes()) / double(1ull << 30),
                double(b.cold_bytes()) / double(1ull << 30), b.uploads().size(), rows.size());
    for (const Span& s : rows) {
        std::printf("[exl3 arena] off %13llu end %13llu bytes %11llu x%-4u %s\n",
                    static_cast<unsigned long long>(s.off),
                    static_cast<unsigned long long>(s.end),
                    static_cast<unsigned long long>(s.bytes), s.count, s.name.c_str());
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------
void upload_all(const io::SafetensorsSet& set, const std::vector<Upload>& uploads,
                hipStream_t stream, int read_threads, Exl3LoadStats& stats) {
    const int threads = std::max(1, read_threads);
    const std::size_t staging_bytes = kStagingMiB << 20;
    if (!uploads.empty() && uploads.front().dst == nullptr) fail("upload without an arena");

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    std::atomic<std::uint64_t> bytes_read{0};
    std::atomic<std::uint64_t> h2d{0};
    std::atomic<std::uint64_t> transform_bytes{0};
    std::exception_ptr first_error;
    std::mutex error_mu;

    for (int worker = 0; worker < threads; ++worker) {
        workers.emplace_back([&, worker] {
            try {
                PinnedHostBuffer staging(staging_bytes);
                auto* buf = static_cast<std::uint8_t*>(staging.data());
                hipEvent_t copy_done = nullptr;
                QWR_HIP_CHECK(hipEventCreateWithFlags(&copy_done, hipEventDisableTiming));
                std::uint64_t local_read = 0;
                std::uint64_t local_h2d  = 0;
                std::uint64_t local_tr   = 0;

                auto copy = [&](std::uint8_t* dst, const void* src, std::size_t bytes) {
                    if (bytes == 0) return;
                    QWR_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
                    QWR_HIP_CHECK(hipEventRecord(copy_done, stream));
                    QWR_HIP_CHECK(hipEventSynchronize(copy_done));
                    local_h2d += bytes;
                };

                for (std::size_t i = static_cast<std::size_t>(worker); i < uploads.size();
                     i += static_cast<std::size_t>(threads)) {
                    const Upload& u = uploads[i];
                    if (!u.transform) {
                        const std::uint64_t base =
                            set.shard(u.info->shard).tensor_file_offset(*u.info);
                        for (std::uint64_t off = 0; off < u.info->bytes; off += staging_bytes) {
                            const std::size_t n = static_cast<std::size_t>(
                                std::min<std::uint64_t>(staging_bytes, u.info->bytes - off));
                            set.read_at(u.info->shard, base + off, buf, n);
                            copy(u.dst + off, buf, n);
                            local_read += n;
                        }
                        continue;
                    }

                    if (u.out_bytes > staging.size()) {
                        // No transform in this checkpoint exceeds 32 MB, but stay correct anyway.
                        std::vector<std::uint8_t> out(static_cast<std::size_t>(u.out_bytes));
                        u.transform(set, out.data());
                        copy(u.dst, out.data(), static_cast<std::size_t>(u.out_bytes));
                    } else {
                        u.transform(set, buf);
                        copy(u.dst, buf, static_cast<std::size_t>(u.out_bytes));
                    }
                    local_read += u.info->bytes;
                    local_tr += u.out_bytes;
                }
                QWR_HIP_CHECK(hipEventDestroy(copy_done));
                bytes_read.fetch_add(local_read);
                h2d.fetch_add(local_h2d);
                transform_bytes.fetch_add(local_tr);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mu);
                if (!first_error) first_error = std::current_exception();
            }
        });
    }
    for (auto& t : workers) t.join();
    if (first_error) std::rethrow_exception(first_error);
    stats.bytes_read      = bytes_read.load();
    stats.h2d_bytes       = h2d.load();
    stats.transform_bytes = transform_bytes.load();
    QWR_HIP_CHECK(hipStreamSynchronize(stream));
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------
std::uint64_t Exl3Weight::trellis_bytes() const noexcept {
    if (k <= 0 || n <= 0 || k_bits <= 0) return 0;
    return static_cast<std::uint64_t>(k / 16) * static_cast<std::uint64_t>(n / 16) *
           (static_cast<std::uint64_t>(16 * k_bits) + (half_k ? 8u : 0u)) * 2;
}
std::uint64_t Exl3Weight::suh_bytes() const noexcept {
    return k > 0 ? static_cast<std::uint64_t>(k) * 2 : 0;
}
std::uint64_t Exl3Weight::svh_bytes() const noexcept {
    return n > 0 ? static_cast<std::uint64_t>(n) * 2 : 0;
}

std::uint64_t Exl3Experts::trellis_expert_stride() const noexcept {
    return gate.trellis_bytes() + up.trellis_bytes() + down.trellis_bytes();
}
std::uint64_t Exl3Experts::suh_expert_stride() const noexcept {
    return gate.suh_bytes() + up.suh_bytes() + down.suh_bytes();
}
std::uint64_t Exl3Experts::svh_expert_stride() const noexcept {
    return gate.svh_bytes() + up.svh_bytes() + down.svh_bytes();
}
std::uint64_t Exl3Experts::trellis_up_offset() const noexcept { return gate.trellis_bytes(); }
std::uint64_t Exl3Experts::trellis_down_offset() const noexcept {
    return gate.trellis_bytes() + up.trellis_bytes();
}
std::uint64_t Exl3Experts::suh_up_offset() const noexcept { return gate.suh_bytes(); }
std::uint64_t Exl3Experts::suh_down_offset() const noexcept {
    return gate.suh_bytes() + up.suh_bytes();
}
std::uint64_t Exl3Experts::svh_up_offset() const noexcept { return gate.svh_bytes(); }
std::uint64_t Exl3Experts::svh_down_offset() const noexcept {
    return gate.svh_bytes() + up.svh_bytes();
}

namespace {
Exl3Weight shift_expert(const Exl3Weight& base, std::int32_t e, std::uint64_t trellis_stride,
                        std::uint64_t suh_stride, std::uint64_t svh_stride) noexcept {
    Exl3Weight w = base;
    if (w.trellis != nullptr) {
        w.trellis = reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(w.trellis) +
            static_cast<std::uint64_t>(e) * trellis_stride);
    }
    if (w.suh != nullptr) {
        w.suh = reinterpret_cast<const Exl3Half*>(
            reinterpret_cast<const std::uint8_t*>(w.suh) +
            static_cast<std::uint64_t>(e) * suh_stride);
    }
    if (w.svh != nullptr) {
        w.svh = reinterpret_cast<const Exl3Half*>(
            reinterpret_cast<const std::uint8_t*>(w.svh) +
            static_cast<std::uint64_t>(e) * svh_stride);
    }
    return w;
}
}  // namespace

Exl3Weight Exl3Experts::gate_of(std::int32_t e) const noexcept {
    return shift_expert(gate, e, trellis_expert_stride(), suh_expert_stride(), svh_expert_stride());
}
Exl3Weight Exl3Experts::up_of(std::int32_t e) const noexcept {
    return shift_expert(up, e, trellis_expert_stride(), suh_expert_stride(), svh_expert_stride());
}
Exl3Weight Exl3Experts::down_of(std::int32_t e) const noexcept {
    return shift_expert(down, e, trellis_expert_stride(), suh_expert_stride(), svh_expert_stride());
}

Exl3Weights Exl3Weights::load(const std::filesystem::path& model_dir, hipStream_t stream,
                              const Exl3WeightsOptions& options) {
    const auto started = std::chrono::steady_clock::now();

    const io::SafetensorsSet set = io::SafetensorsSet::open_dir(model_dir, options.index_file);
    if (set.empty()) fail("no safetensors shards found in '" + model_dir.string() + "'");
    // The PLE engram shards and the visual encoder are not needed by the text model.
    set.require_complete({"ngram_embedding", "model.visual."});

    Exl3ModelMeta meta = resolve_meta(set, model_dir);
    init_expert_repack(set, meta, options);

    Exl3Weights plan;
    std::uint64_t dense_bytes = 0;
    std::uint64_t cold_bytes  = 0;
    std::uint32_t uploads     = 0;
    {
        Binder binder(set, nullptr);
        bind_all(set, binder, meta, options, plan);
        plan.stats_.arena_bytes = binder.total();
        dense_bytes             = binder.dense_bytes();
        cold_bytes              = binder.cold_bytes();
        uploads                 = binder.upload_count();
    }
    if (meta.codebook == "mul1") {
        std::printf("[exl3 v2] QWR_EXL3_V2=1 codebook=mul1 (cb=2, 0x83DCD12D): arena %.3f GiB "
                    "(dense %.3f + cold %.3f), %u uploads\n",
                    double(plan.stats_.arena_bytes) / double(1ull << 30),
                    double(dense_bytes) / double(1ull << 30),
                    double(cold_bytes) / double(1ull << 30), uploads);
        std::fflush(stdout);
        (void)v2_load_only_requested;
    }

    Exl3Weights w;
    w.meta_ = meta;
    // Two allocations, always-read group first. On this WDDM driver the pages that get demoted to
    // shared memory are the tail of the last big allocation, so the dense set is allocated before
    // the 10.9 GiB sparse expert slab and both are laid out dense-front / cold-back. The dense
    // allocation is padded to kAlign so the cold region starts aligned.
    const std::uint64_t dense_alloc = (dense_bytes + (kAlign - 1)) & ~std::uint64_t(kAlign - 1);
    w.arena_      = DeviceBuffer(static_cast<std::size_t>(dense_alloc));
    w.cold_arena_ = DeviceBuffer(static_cast<std::size_t>(cold_bytes));

    Binder binder(set, static_cast<std::uint8_t*>(w.arena_.p),
                  static_cast<std::uint8_t*>(w.cold_arena_.p), dense_alloc);
    bind_all(set, binder, meta, options, w);
    if (binder.total() != plan.stats_.arena_bytes) {
        fail("binding is not deterministic: " + std::to_string(binder.total()) + " vs " +
             std::to_string(plan.stats_.arena_bytes) + " bytes");
    }
    if (binder.dense_bytes() > w.arena_.bytes || binder.cold_bytes() > w.cold_arena_.bytes) {
        fail("placement does not fit: dense " + std::to_string(binder.dense_bytes()) + "/" +
             std::to_string(w.arena_.bytes) + ", cold " + std::to_string(binder.cold_bytes()) +
             "/" + std::to_string(w.cold_arena_.bytes));
    }
    if (router_bf16_requested()) {
        std::printf("[exl3 router] weights=BF16 source (QWR_ROUTER_BF16=1); 42 MB F32 expansion "
                    "skipped\n");
        std::fflush(stdout);
    }
    arena_map(binder);

    upload_all(set, binder.uploads(), stream, options.read_threads, w.stats_);
    if (w.embedding().host_resident && w.embedding().data == nullptr) {
        const io::StTensorInfo& embed = binder.get("model.language_model.embed_tokens.weight");
        w.host_embed_ = MappedHostBuffer(static_cast<std::size_t>(embed.bytes));
        const std::uint64_t foff = set.shard(embed.shard).tensor_file_offset(embed);
        set.read_at(embed.shard, foff, w.host_embed_.data(),
                    static_cast<std::size_t>(embed.bytes));
        w.embedding().data = w.host_embed_.device_ptr();
        std::printf("[exl3 embed] host-mapped %.1f MiB (QWR_ASTRA_RESIDENT=3)\n",
                    double(embed.bytes) / double(1ull << 20));
        std::fflush(stdout);
    }
    w.stats_.arena_bytes = w.arena_.bytes + w.cold_arena_.bytes;
    w.stats_.tensors_bound = binder.upload_count();
    w.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    w.stats_.expert_bytes = expert_bytes_of(w, options.include_mtp);
    w.stats_.dense_bytes  = w.stats_.arena_bytes > w.stats_.expert_bytes
                                ? w.stats_.arena_bytes - w.stats_.expert_bytes
                                : 0;
    w.stats_.exl3_tensors = count_exl3(w, options.include_mtp);
    audit_expert_repack(w, options.include_mtp);
    return w;
}

Exl3Plan Exl3Weights::plan(const std::filesystem::path& model_dir,
                           const Exl3WeightsOptions& options) {
    const io::SafetensorsSet set = io::SafetensorsSet::open_dir(model_dir, options.index_file);
    if (set.empty()) fail("no safetensors shards found in '" + model_dir.string() + "'");
    set.require_complete({"ngram_embedding", "model.visual."});

    Exl3Plan out;
    out.meta = resolve_meta(set, model_dir);
    out.tensors_in_set = static_cast<std::uint32_t>(set.tensor_count());

    // Planning only needs the decision (upload sizes are identical in both layouts); the public
    // plan() does not publish a kernel layout because it does not bind any bytes.
    g_expert_repack = expert_repack_requested() && expert_repack_supported(set, out.meta, options);

    Exl3Weights temp;
    Binder binder(set, nullptr);
    bind_all(set, binder, out.meta, options, temp);
    out.arena_bytes  = binder.total();
    out.dense_bytes  = binder.dense_bytes();
    out.cold_bytes   = binder.cold_bytes();
    out.uploads      = binder.upload_count();
    out.exl3_weights = count_exl3(temp, options.include_mtp);
    for (const io::StTensorInfo& t : set.all()) {
        if (t.name.size() >= 5 && t.name.compare(t.name.size() - 5, 5, ".mul1") == 0) {
            ++out.mul1_markers;
        }
        if (t.name.size() >= 8 && t.name.compare(t.name.size() - 8, 8, ".trellis") == 0 &&
            t.ndim == 3 && t.shape[2] >= 24 && (t.shape[2] - 8) % 16 == 0) {
            ++out.half_trellises;
        }
        if (t.dtype == io::StDtype::F16 && t.name.size() >= 7 &&
            t.name.compare(t.name.size() - 7, 7, ".weight") == 0 &&
            t.name.rfind("model.visual.", 0) != 0 &&
            t.name.find(".ple.") == std::string::npos) {
            ++out.f16_dense_weights;
        }
    }
    return out;
}

}  // namespace qwr::model

