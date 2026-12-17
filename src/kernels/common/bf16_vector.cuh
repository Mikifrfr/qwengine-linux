// Port of ext/qwengine/src/kernels/common/bf16_vector.cuh to HIP.
//
// Narrow private BF16 vector storage shared by elementwise kernels. Arithmetic remains
// Op-specific so each contract keeps its exact FP32 operation order and BF16 rounding boundary.
//
// This SDK has no `hip_bfloat162` vector type, so a "pair pack" is simply 2*Pairs Bf16 values
// with the same size and alignment as the CUDA original.
#pragma once

#include "kernels/common/gpu_types.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

template <int Pairs>
struct alignas(Pairs * 4) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    Bf16 pair[Pairs * 2];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

inline constexpr std::int64_t kBf16x8CacheSizedMaxElements = 32LL * 1024LL * 1024LL;

static_assert(sizeof(Bf16x4Pack) == 8);
static_assert(sizeof(Bf16x8Pack) == 16);

}  // namespace qwr::kernels
