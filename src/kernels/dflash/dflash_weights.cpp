#include "kernels/dflash/dflash_weights.h"

#include "core/device.h"
#include "core/log.h"
#include "kernels/common/gpu_types.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwr::kernels {
namespace {

DFType map_type(io::GgmlType t) {
    switch (t) {
    case io::GgmlType::F32: return DFType::F32;
    case io::GgmlType::F16: return DFType::F16;
    case io::GgmlType::BF16: return DFType::BF16;
    case io::GgmlType::Q4_0: return DFType::Q4_0;
    case io::GgmlType::Q8_0: return DFType::Q8_0;
    case io::GgmlType::Q4_K: return DFType::Q4_K;
    case io::GgmlType::Q5_K: return DFType::Q5_K;
    case io::GgmlType::IQ4_NL: return DFType::IQ4_NL;
    default: throw std::runtime_error("dflash: unsupported GGML type " + std::to_string(int(t)));
    }
}

constexpr std::size_t align_up(std::size_t v, std::size_t a = 256) { return (v + a - 1) / a * a; }

}  // namespace

DFlashWeights DFlashWeights::load(const io::GgufFile& file, hipStream_t stream) {
    DFlashWeights w;
    const auto& tensors = file.tensors();

    w.cfg_.rms_norm_eps = float(file.get_f("dflash.attention.layer_norm_rms_epsilon", 1e-6));
    w.cfg_.sliding_window = int32_t(file.get_i("dflash.attention.sliding_window", kDflashSlidingWindow));
    w.cfg_.is_causal = file.get_bool("dflash.attention.causal", true);
    w.cfg_.block_size = int32_t(file.get_i("dflash.block_size", kDflashBlockSize));
    w.cfg_.num_layers = int32_t(file.get_i("dflash.block_count", kDflashLayers));
    w.cfg_.mask_token_id = int32_t(file.get_i("tokenizer.ggml.mask_token_id", 248077));
    w.cfg_ex_.rms_norm_eps = w.cfg_.rms_norm_eps;
    w.cfg_ex_.sliding_window = w.cfg_.sliding_window;
    w.cfg_ex_.is_causal = w.cfg_.is_causal;
    w.cfg_ex_.block_size = w.cfg_.block_size;
    w.cfg_ex_.num_layers = w.cfg_.num_layers;
    w.cfg_ex_.mask_token_id = w.cfg_.mask_token_id;
    if (file.has("dflash.target_layers")) {
        const auto ids = file.get_iarr("dflash.target_layers");
        for (std::size_t i = 0; i < ids.size() && i < kDflashNumTaps; ++i) {
            w.cfg_ex_.target_layer_ids[i] = int32_t(ids[i]) - 1;
        }
    }

    // Layout pass.
    std::size_t dev_bytes = 0;
    std::size_t bf16_elems = 0;
    for (const auto& t : tensors) {
        if (t.type == io::GgmlType::F32) {
            bf16_elems += std::size_t(t.bytes / 4);
        } else {
            dev_bytes = align_up(dev_bytes + std::size_t(t.bytes));
        }
    }
    w.device_ = DeviceBuffer(dev_bytes);
    w.bf16_   = DeviceBuffer(align_up(bf16_elems * sizeof(hip_bfloat16)));
    w.bytes_  = dev_bytes + w.bf16_.bytes;
    auto* dev  = static_cast<std::uint8_t*>(w.device_.p);
    auto* bf   = static_cast<hip_bfloat16*>(w.bf16_.p);
    std::size_t dev_off  = 0;
    std::size_t bf16_off = 0;

    const std::uint8_t* mapped = file.mapped();
    const std::uint64_t data0  = file.data_offset();

    auto copy_tensor = [&](const io::TensorInfo& t, void* dst) {
        const std::size_t n = std::size_t(t.bytes);
        if (mapped) {
            QWR_HIP_CHECK(hipMemcpyAsync(dst, mapped + data0 + t.offset, n,
                                         hipMemcpyHostToDevice, stream));
        } else {
            std::vector<std::uint8_t> tmp(n);
            file.read_tensor(t, tmp.data());
            QWR_HIP_CHECK(hipMemcpy(dst, tmp.data(), n, hipMemcpyHostToDevice));
        }
        w.bytes_read_ += n;
    };
    auto convert_f32 = [&](const io::TensorInfo& t) -> const hip_bfloat16* {
        const std::size_t count = std::size_t(t.bytes / 4);
        hip_bfloat16* dst     = bf + bf16_off;
        std::vector<float> src(count);
        if (mapped) {
            std::memcpy(src.data(), mapped + data0 + t.offset, std::size_t(t.bytes));
        } else {
            file.read_tensor(t, src.data());
        }
        std::vector<hip_bfloat16> tmp(count);
        for (std::size_t i = 0; i < count; ++i) tmp[i] = qwr::kernels::float_to_bf16(src[i]);
        QWR_HIP_CHECK(hipMemcpyAsync(dst, tmp.data(), count * sizeof(hip_bfloat16),
                                     hipMemcpyHostToDevice, stream));
        // The host staging must outlive the asynchronous copy; synchronize the small norm copy.
        QWR_HIP_CHECK(hipStreamSynchronize(stream));
        w.bytes_read_ += std::size_t(t.bytes);
        bf16_off += count;
        return dst;
    };
    auto tensor = [&](std::string_view name) -> const io::TensorInfo* {
        const io::TensorInfo* t = file.find(name);
        if (!t) throw std::runtime_error("dflash: missing tensor " + std::string(name));
        return t;
    };
    auto make_mat = [&](std::string_view name) -> DFMat {
        const io::TensorInfo* t = tensor(name);
        DFMat m;
        m.type      = map_type(t->type);
        m.k         = int32_t(t->ne[0]);
        const std::uint64_t n64 = t->ne[1] * t->ne[2] * t->ne[3];
        m.n         = int32_t(n64);
        m.row_bytes = uint32_t(t->bytes / n64);
        m.data      = dev + dev_off;
        copy_tensor(*t, dev + dev_off);
        dev_off = align_up(dev_off + std::size_t(t->bytes));
        return m;
    };

    w.fc_             = make_mat("fc.weight");
    w.hidden_norm_    = convert_f32(*tensor("enc.output_norm.weight"));
    w.norm_           = convert_f32(*tensor("output_norm.weight"));
    w.selector_.hidden_projection     = make_mat("selector_hidden.weight");
    w.selector_.predecessor_codebook  = make_mat("selector_predecessor.weight");
    w.selector_.successor_codebook    = make_mat("selector_successor.weight");

    for (int l = 0; l < kDflashLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        DFlashLayerWeights& L = w.layers_[std::size_t(l)];
        L.input_layernorm          = convert_f32(*tensor(b + "attn_norm.weight"));
        L.post_attention_layernorm = convert_f32(*tensor(b + "ffn_norm.weight"));
        L.q_norm                   = convert_f32(*tensor(b + "attn_q_norm.weight"));
        L.k_norm                   = convert_f32(*tensor(b + "attn_k_norm.weight"));
        L.attention_conv.base_kernel = convert_f32(*tensor(b + "attn_conv_base"));
        L.mlp_conv.base_kernel       = convert_f32(*tensor(b + "ffn_conv_base"));
        L.attention_conv.kernel_projection = make_mat(b + "attn_conv_proj.weight");
        L.mlp_conv.kernel_projection       = make_mat(b + "ffn_conv_proj.weight");
        L.qkv_proj  = make_mat(b + "attn_q.weight");  // q only; q/k/v are separate in the GGUF
        L.q_proj    = L.qkv_proj;
        L.k_proj    = make_mat(b + "attn_k.weight");
        L.v_proj    = make_mat(b + "attn_v.weight");
        L.o_proj    = make_mat(b + "attn_output.weight");
        L.gate_proj = make_mat(b + "ffn_gate.weight");
        L.up_proj   = make_mat(b + "ffn_up.weight");
        L.down_proj = make_mat(b + "ffn_down.weight");
    }

    QWR_HIP_CHECK(hipStreamSynchronize(stream));
    spdlog::info("dflash2 loaded: {} tensors, {:.1f} MiB device, eps {:.1e}, window {}",
                 tensors.size(), double(w.bytes_) / (1024.0 * 1024.0), w.cfg_.rms_norm_eps,
                 w.cfg_.sliding_window);
    return w;
}

}  // namespace qwr::kernels
