// output.weight projection (Q5_K / Q4_K / Q8_0): logits = hidden . W^T.
//
// 333 MiB of Q5_K read once per plain decode step (17.5% of a T=1 token) and once per verify
// round for T <= 8. QWR_LMHEAD_TOPK stays 0: the only sound pruning bound is
// d * sum|q_i| * max|x|, which is ~100x loose and never prunes, so the full read is the honest
// option until profiling says otherwise (Q4 blueprint 4.3).
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/ggml_dequant.cuh"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <stdexcept>

namespace qwr::kernels {

void lm_head(const hip_bfloat16* hidden, std::int32_t tokens, const QWeight& output_weight,
             float* logits, void* workspace, std::size_t workspace_bytes, hipStream_t stream) {
    if (tokens <= 0) return;
    if (logits == nullptr || hidden == nullptr) {
        throw std::invalid_argument("lm_head: null logits or hidden");
    }
    switch (output_weight.type) {
    case GgmlType::Q5_K:
    case GgmlType::Q4_K:
    case GgmlType::Q8_0:
    case GgmlType::Q4_0:
    case GgmlType::IQ4_NL:
    case GgmlType::BF16:
    case GgmlType::F16:
    case GgmlType::F32:
        break;
    default:
        throw std::invalid_argument("lm_head: unsupported output.weight type");
    }
    const LinearEpilogueParams ep = linear_store_f32(logits);
    linear_q(hidden, tokens, output_weight, ep, workspace, workspace_bytes, stream);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
