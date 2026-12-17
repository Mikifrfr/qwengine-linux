// GDN causal depthwise conv4 + SiLU launchers (qwen4exp `ssm_conv1d` layout, 8192 channels).

#include "kernels/gdn/causal_conv1d.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_common(const hip_bfloat16* qkvz, const float* conv_w, const hip_bfloat16* conv_out,
                    const char* op) {
    require(aligned(qkvz, 16) && aligned(conv_w, 16) && aligned(conv_out, 16), op,
            "invalid tensor pointer");
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(aligned(pool.conv, 16) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "invalid control pointer");
}

constexpr int kThreads       = 256;
constexpr int kDecodeThreads = 64;

}  // namespace

void gdn_conv_decode(const hip_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, hip_bfloat16* conv_out,
                     hipStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    gdn::conv_decode_kernel<<<dim3(gdn_dims::kConvChannels / kDecodeThreads), dim3(kDecodeThreads),
                              0, stream>>>(qkvz, conv_w, pool.conv, layer, control, conv_out);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_conv_record(const hip_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, hip_bfloat16* conv_out, hipStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(aligned(records.conv, 16), kOp, "invalid conv record");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    const dim3 grid(gdn_dims::kConvChannels / kDecodeThreads);
    const dim3 block(kDecodeThreads);
    auto launch = [&](auto tag) {
        constexpr int kExactT = decltype(tag)::value;
        gdn::conv_record_kernel<kExactT><<<grid, block, 0, stream>>>(
            qkvz, conv_w, pool.conv, layer, control, records.conv, conv_out, tokens);
    };
    switch (tokens) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
    }
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_conv_prefill(const hip_bfloat16* qkvz, const float* conv_w,
                      const hip_bfloat16* state_in, hip_bfloat16* state_out,
                      hip_bfloat16* conv_out, std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_conv_prefill";
    require_common(qkvz, conv_w, conv_out, kOp);
    require(aligned(state_in, 16) && aligned(state_out, 16), kOp, "invalid state pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    constexpr std::int64_t kPairBlocks =
        (gdn_dims::kConvChannels / 2 + kThreads - 1) / kThreads;
    const std::int64_t blocks = kPairBlocks * tokens;
    require(blocks <= 0x7fffffff, kOp, "grid too large");
    gdn::conv_prefill_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        qkvz, conv_w, state_in, conv_out, tokens);
    QWR_HIP_CHECK(hipGetLastError());
    gdn::conv_prefill_state_kernel<<<gdn_dims::kConvChannels / kThreads, kThreads, 0, stream>>>(
        qkvz, state_in, state_out, tokens);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
