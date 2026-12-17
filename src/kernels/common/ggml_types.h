// ggml block geometry, layouts and host-visible metadata.
//
// Split out of ggml_dequant.cuh so host-only translation units (the model loader, tests) can name
// the types, block structs and row sizes without seeing any `__device__` code.
#pragma once

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels::ggml {

inline constexpr int QK_K         = 256;
inline constexpr int K_SCALE_SIZE = 12;
inline constexpr int QK4_0        = 32;
inline constexpr int QK4_NL       = 32;
inline constexpr int QK8_0        = 32;
inline constexpr int QK8_1        = 32;

inline constexpr int QI8_1 = QK8_1 / 4;  // 8 int32 words per Q8_1 block

enum class GgmlType : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, BF16 = 30,
};

// ---------------------------------------------------------------------------------------------
// Block layouts (byte-identical to the GGUF payload)

struct block_q4_0 {
    __half d;
    std::uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 2 + QK4_0 / 2);

struct block_q8_0 {
    __half d;
    std::int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 2 + QK8_0);

struct block_q8_1 {
    __half d;  // delta
    __half s;  // d * sum(qs[i])
    std::int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 4 + QK8_1);

struct block_q2_K {
    std::uint8_t scales[QK_K / 16];
    std::uint8_t qs[QK_K / 4];
    __half d;
    __half dmin;
};
static_assert(sizeof(block_q2_K) == 2 * sizeof(__half) + QK_K / 16 + QK_K / 4);

struct block_q4_K {
    __half d;
    __half dmin;
    std::uint8_t scales[K_SCALE_SIZE];
    std::uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 2 * sizeof(__half) + K_SCALE_SIZE + QK_K / 2);

struct block_q5_K {
    __half d;
    __half dmin;
    std::uint8_t scales[K_SCALE_SIZE];
    std::uint8_t qh[QK_K / 8];
    std::uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 2 * sizeof(__half) + K_SCALE_SIZE + QK_K / 8 + QK_K / 2);

struct block_iq4_nl {
    __half d;
    std::uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 2 + QK4_NL / 2);

struct block_iq2_xxs {
    __half d;
    std::uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 2 + QK_K / 8 * 2);

struct block_iq2_xs {
    __half d;
    std::uint16_t qs[QK_K / 8];
    std::uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 2 + QK_K / 8 * 2 + QK_K / 32);

struct block_iq2_s {
    __half d;
    std::uint8_t qs[QK_K / 4];
    std::uint8_t qh[QK_K / 32];
    std::uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 2 + QK_K / 4 + QK_K / 16);

struct block_iq3_xxs {
    __half d;
    std::uint8_t qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 2 + 3 * (QK_K / 8));

// ---------------------------------------------------------------------------------------------
// Per-type traits

template <GgmlType T>
struct Traits;

#define QWR_TRAITS_32(TYPE, BLOCK_T)                                   \
    template <>                                                        \
    struct Traits<GgmlType::TYPE> {                                    \
        static constexpr int kValuesPerBlock = 32;                     \
        static constexpr int kBytesPerBlock  = sizeof(BLOCK_T);        \
        static constexpr int kChunksPerBlock = 1;                      \
        static constexpr bool kQuantized     = true;                   \
    }

QWR_TRAITS_32(Q4_0, block_q4_0);
QWR_TRAITS_32(Q8_0, block_q8_0);
QWR_TRAITS_32(IQ4_NL, block_iq4_nl);

#undef QWR_TRAITS_32

#define QWR_TRAITS_256(TYPE, BLOCK_T)                                  \
    template <>                                                        \
    struct Traits<GgmlType::TYPE> {                                    \
        static constexpr int kValuesPerBlock = QK_K;                   \
        static constexpr int kBytesPerBlock  = sizeof(BLOCK_T);        \
        static constexpr int kChunksPerBlock = QK_K / 32;              \
        static constexpr bool kQuantized     = true;                   \
    }

QWR_TRAITS_256(Q2_K, block_q2_K);
QWR_TRAITS_256(Q4_K, block_q4_K);
QWR_TRAITS_256(Q5_K, block_q5_K);
QWR_TRAITS_256(IQ2_XXS, block_iq2_xxs);
QWR_TRAITS_256(IQ2_XS, block_iq2_xs);
QWR_TRAITS_256(IQ2_S, block_iq2_s);
QWR_TRAITS_256(IQ3_XXS, block_iq3_xxs);

#undef QWR_TRAITS_256

template <>
struct Traits<GgmlType::F32> {
    static constexpr int kValuesPerBlock = 1;
    static constexpr int kBytesPerBlock  = 4;
    static constexpr int kChunksPerBlock = 1;
    static constexpr bool kQuantized     = false;
};
template <>
struct Traits<GgmlType::F16> {
    static constexpr int kValuesPerBlock = 1;
    static constexpr int kBytesPerBlock  = 2;
    static constexpr int kChunksPerBlock = 1;
    static constexpr bool kQuantized     = false;
};
template <>
struct Traits<GgmlType::BF16> {
    static constexpr int kValuesPerBlock = 1;
    static constexpr int kBytesPerBlock  = 2;
    static constexpr int kChunksPerBlock = 1;
    static constexpr bool kQuantized     = false;
};

template <GgmlType T>
inline constexpr bool is_quantized = Traits<T>::kQuantized;

// Bytes of one output row holding `k` values of `type` (0 for an unsupported type).
[[nodiscard]] inline std::size_t row_bytes(GgmlType type, std::int64_t k) {
    switch (type) {
    case GgmlType::F32: return static_cast<std::size_t>(k) * 4;
    case GgmlType::F16:
    case GgmlType::BF16: return static_cast<std::size_t>(k) * 2;
    case GgmlType::Q4_0: return static_cast<std::size_t>(k / 32) * sizeof(block_q4_0);
    case GgmlType::Q8_0: return static_cast<std::size_t>(k / 32) * sizeof(block_q8_0);
    case GgmlType::IQ4_NL: return static_cast<std::size_t>(k / 32) * sizeof(block_iq4_nl);
    case GgmlType::Q2_K: return static_cast<std::size_t>(k / 256) * sizeof(block_q2_K);
    case GgmlType::Q4_K: return static_cast<std::size_t>(k / 256) * sizeof(block_q4_K);
    case GgmlType::Q5_K: return static_cast<std::size_t>(k / 256) * sizeof(block_q5_K);
    case GgmlType::IQ2_XXS: return static_cast<std::size_t>(k / 256) * sizeof(block_iq2_xxs);
    case GgmlType::IQ2_XS: return static_cast<std::size_t>(k / 256) * sizeof(block_iq2_xs);
    case GgmlType::IQ2_S: return static_cast<std::size_t>(k / 256) * sizeof(block_iq2_s);
    case GgmlType::IQ3_XXS: return static_cast<std::size_t>(k / 256) * sizeof(block_iq3_xxs);
    default: return 0;
    }
}

// Values per block (1 for the unquantized types).
[[nodiscard]] inline constexpr int type_block_values(GgmlType type) {
    switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16: return 1;
    case GgmlType::Q4_0:
    case GgmlType::Q8_0:
    case GgmlType::IQ4_NL: return 32;
    default: return 256;
    }
}

}  // namespace qwr::kernels::ggml
