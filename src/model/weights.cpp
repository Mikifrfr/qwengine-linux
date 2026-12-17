// GGUF weight binding (Q4 blueprint 2.3.2: bind, do not convert).
//
// All 911 shard-1 tensors are bound to typed views inside one device arena and uploaded with
// `read_threads` workers: each worker streams tensor slices through its own pinned staging buffer
// and issues hipMemcpy on the loader stream. The PLE engram never enters this path.
#include "model/weights.h"

#include "core/device.h"
#include "kernels/common/ggml_types.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace qwr::model {
namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("weights: " + what);
}

constexpr std::size_t kAlign       = 32;
constexpr std::size_t kStagingMiB  = 32;

struct Upload {
    const io::GgufFile* file = nullptr;
    const io::TensorInfo* tensor = nullptr;
    std::uint8_t* dst       = nullptr;  // device pointer (device tensors) or host pointer
    bool host               = false;
};

class Binder {
public:
    Binder(const io::GgufSet& set, std::uint8_t* dev_base, std::size_t dev_cap,
           std::uint8_t* host_base, std::size_t host_cap)
        : set_(set), dev_base_(dev_base), dev_cap_(dev_cap), host_base_(host_base),
          host_cap_(host_cap) {}

    void set_host_mode(bool enabled) { host_mode_ = enabled; }
    [[nodiscard]] bool host_mode() const noexcept { return host_mode_; }

    // Selects the mapped host region used while host_mode is on, plus its device alias.
    void set_host_region(void* base, std::size_t cap, void* alias) {
        host_base_  = static_cast<std::uint8_t*>(base);
        host_cap_   = cap;
        host_alias_ = alias;
        host_cursor_ = 0;
    }

    [[nodiscard]] const io::TensorInfo& find(std::string_view name) const {
        const io::TensorInfo* t = set_.find(name);
        if (t == nullptr) fail("missing tensor '" + std::string(name) + "'");
        return *t;
    }

    [[nodiscard]] QWeight matrix(std::string_view name, std::int32_t n, std::int32_t k) {
        const io::TensorInfo& t = find(name);
        if (t.ne[0] != static_cast<std::uint64_t>(k) ||
            t.ne[1] != static_cast<std::uint64_t>(n)) {
            fail("'" + std::string(name) + "' has shape ne0=" + std::to_string(t.ne[0]) +
                 " ne1=" + std::to_string(t.ne[1]) + ", expected k=" + std::to_string(k) +
                 " n=" + std::to_string(n));
        }
        const GgmlType type = to_ggml(t.type);
        const std::uint32_t row_bytes =
            static_cast<std::uint32_t>(kernels::ggml::row_bytes(type, k));
        if (row_bytes == 0) fail("'" + std::string(name) + "' has an unsupported ggml type");
        const std::uint64_t expect = static_cast<std::uint64_t>(row_bytes) * n;
        if (t.bytes != expect) {
            fail("'" + std::string(name) + "' byte size " + std::to_string(t.bytes) +
                 " != rows*row_bytes " + std::to_string(expect));
        }
        auto [host_ptr, dev_ptr] = place(t);
        QWeight q;
        q.type      = type;
        q.n         = n;
        q.k         = k;
        q.row_bytes = row_bytes;
        q.data      = host_mode_ ? dev_ptr : dev_ptr;
        if (type == GgmlType::F32) q.f32 = reinterpret_cast<const float*>(q.data);
        if (type == GgmlType::BF16) {
            q.bf16 = reinterpret_cast<const hip_bfloat16*>(q.data);
        }
        static_cast<void>(host_ptr);
        return q;
    }

    [[nodiscard]] F32View vector_f32(std::string_view name, std::int32_t count) {
        const io::TensorInfo& t = find(name);
        if (t.type != io::GgmlType::F32) fail("'" + std::string(name) + "' is not F32");
        const std::uint64_t elements =
            t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        if (elements != static_cast<std::uint64_t>(count)) {
            fail("'" + std::string(name) + "' has " + std::to_string(elements) +
                 " values, expected " + std::to_string(count));
        }
        auto [host_ptr, dev_ptr] = place(t);
        static_cast<void>(host_ptr);
        return {reinterpret_cast<const float*>(dev_ptr), count};
    }

    [[nodiscard]] IqExperts experts(std::string_view prefix, std::int32_t gate_n,
                                    std::int32_t k, std::int32_t down_n,
                                    std::int32_t down_k) {
        IqExperts ex;
        const std::string p(prefix);
        const io::TensorInfo& gate = find(p + "ffn_gate_exps.weight");
        const io::TensorInfo& up   = find(p + "ffn_up_exps.weight");
        const io::TensorInfo& down = find(p + "ffn_down_exps.weight");

        if (gate.ne[0] != static_cast<std::uint64_t>(k) ||
            gate.ne[1] != static_cast<std::uint64_t>(gate_n) ||
            gate.ne[2] != static_cast<std::uint64_t>(dims::kExperts)) {
            fail("'" + p + "ffn_gate_exps.weight' shape is not [k][n][256]");
        }
        if (down.ne[0] != static_cast<std::uint64_t>(down_k) ||
            down.ne[1] != static_cast<std::uint64_t>(down_n) ||
            down.ne[2] != static_cast<std::uint64_t>(dims::kExperts)) {
            fail("'" + p + "ffn_down_exps.weight' shape is not [k][n][256]");
        }

        ex.gate_type = to_ggml(gate.type);
        ex.up_type   = to_ggml(up.type);
        ex.down_type = to_ggml(down.type);
        for (auto t : {ex.gate_type, ex.up_type, ex.down_type}) {
            if (t != GgmlType::IQ2_XXS && t != GgmlType::IQ2_XS && t != GgmlType::IQ2_S &&
                t != GgmlType::IQ3_XXS && t != GgmlType::Q2_K && t != GgmlType::Q4_K) {
                fail("expert projection type must be IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q2_K/Q4_K");
            }
        }

        ex.gate_k = k;
        ex.gate_n = gate_n;
        ex.down_k = down_k;
        ex.down_n = down_n;
        ex.gate_row_bytes = static_cast<std::uint32_t>(kernels::ggml::row_bytes(ex.gate_type, k));
        ex.up_row_bytes   = static_cast<std::uint32_t>(kernels::ggml::row_bytes(ex.up_type, k));
        ex.down_row_bytes = static_cast<std::uint32_t>(kernels::ggml::row_bytes(ex.down_type, down_k));
        ex.gate_expert_bytes = ex.gate_row_bytes * static_cast<std::uint32_t>(gate_n);
        ex.up_expert_bytes   = ex.up_row_bytes * static_cast<std::uint32_t>(gate_n);
        ex.down_expert_bytes = ex.down_row_bytes * static_cast<std::uint32_t>(down_n);

        if (gate.bytes != static_cast<std::uint64_t>(ex.gate_expert_bytes) * dims::kExperts ||
            down.bytes != static_cast<std::uint64_t>(ex.down_expert_bytes) * dims::kExperts) {
            fail("'" + p + "ffn_*_exps.weight' byte size does not match the expert layout");
        }

        const auto g = place(gate);
        const auto u = place(up);
        const auto d = place(down);
        ex.gate      = g.second;
        ex.up        = u.second;
        ex.down      = d.second;
        return ex;
    }

    [[nodiscard]] std::size_t device_used() const noexcept { return dev_cursor_; }
    [[nodiscard]] std::size_t host_used() const noexcept { return host_cursor_; }
    [[nodiscard]] const std::vector<Upload>& uploads() const noexcept { return uploads_; }

private:
    std::pair<void*, std::uint8_t*> place(const io::TensorInfo& t) {
        std::uint8_t* base = host_mode_ ? host_base_ : dev_base_;
        std::size_t& cursor = host_mode_ ? host_cursor_ : dev_cursor_;
        const std::size_t cap = host_mode_ ? host_cap_ : dev_cap_;
        cursor = (cursor + (kAlign - 1)) & ~(kAlign - 1);
        if (cursor + t.bytes > cap) {
            fail("arena exhausted binding '" + t.name + "'");
        }
        std::uint8_t* host_ptr = base + cursor;
        std::uint8_t* dev_ptr  = host_ptr;
        if (host_mode_) {
            // MappedHostBuffer is hipHostMalloc(MAPPED): the device alias may differ.
            dev_ptr = static_cast<std::uint8_t*>(host_alias_) + cursor;
        }
        cursor += t.bytes;
        uploads_.push_back({&set_.shard(t.shard), &t, host_ptr, host_mode_});
        return {host_ptr, dev_ptr};
    }

public:
    void set_host_alias(void* alias) { host_alias_ = alias; }

private:    const io::GgufSet& set_;
    std::uint8_t* dev_base_ = nullptr;
    std::size_t dev_cap_    = 0;
    std::size_t dev_cursor_ = 0;
    std::uint8_t* host_base_ = nullptr;
    std::size_t host_cap_    = 0;
    std::size_t host_cursor_ = 0;
    void* host_alias_        = nullptr;
    bool host_mode_          = false;
    std::vector<Upload> uploads_;
};

// Streams every collected upload through `threads` workers.
void upload_all(Binder& binder, hipStream_t stream, int read_threads,
                WeightsLoadStats& stats) {
    const auto& uploads = binder.uploads();
    const int threads   = std::max(1, read_threads);
    const std::size_t staging_bytes = kStagingMiB << 20;

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    std::atomic<std::uint64_t> bytes_read{0};
    std::atomic<std::uint64_t> h2d_bytes{0};
    std::exception_ptr first_error;
    std::mutex error_mu;

    for (int worker = 0; worker < threads; ++worker) {
        workers.emplace_back([&, worker] {
            try {
                PinnedHostBuffer stage(staging_bytes);
                std::uint8_t* buf = static_cast<std::uint8_t*>(stage.data());
                hipEvent_t copy_done = nullptr;
                QWR_HIP_CHECK(hipEventCreateWithFlags(&copy_done, hipEventDisableTiming));
                std::uint64_t local_read = 0;
                std::uint64_t local_h2d  = 0;
                for (std::size_t i = static_cast<std::size_t>(worker); i < uploads.size();
                     i += static_cast<std::size_t>(threads)) {
                    const Upload& u = uploads[i];
                    const io::TensorInfo& t = *u.tensor;
                    const std::uint64_t base =
                        u.file->data_offset() + static_cast<std::uint64_t>(t.offset);
                    if (u.host) {
                        // Host-resident: read straight into the mapped buffer.
                        if (t.bytes != 0) {
                            u.file->read_at(base, u.dst, static_cast<std::size_t>(t.bytes));
                        }
                        local_read += t.bytes;
                        continue;
                    }
                    for (std::size_t off = 0; off < t.bytes; off += staging_bytes) {
                        const std::size_t n = std::min<std::size_t>(staging_bytes, t.bytes - off);
                        u.file->read_at(base + off, buf, n);
                        QWR_HIP_CHECK(hipMemcpyAsync(u.dst + off, buf, n, hipMemcpyHostToDevice,
                                                     stream));
                        QWR_HIP_CHECK(hipEventRecord(copy_done, stream));
                        QWR_HIP_CHECK(hipEventSynchronize(copy_done));
                        local_read += n;
                        local_h2d += n;
                    }
                }
                QWR_HIP_CHECK(hipEventDestroy(copy_done));
                bytes_read.fetch_add(local_read);
                h2d_bytes.fetch_add(local_h2d);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mu);
                if (!first_error) first_error = std::current_exception();
            }
        });
    }
    for (auto& t : workers) t.join();
    if (first_error) std::rethrow_exception(first_error);

    stats.bytes_read = bytes_read.load();
    stats.h2d_bytes  = h2d_bytes.load();
    QWR_HIP_CHECK(hipStreamSynchronize(stream));
}

std::uint64_t sum_prefix_bytes(const io::GgufSet& set, std::string_view prefix) {
    std::uint64_t total = 0;
    for (const auto& t : set.all()) {
        if (t.name.rfind(prefix, 0) == 0) total += t.bytes;
    }
    return total;
}

void bind_common(Binder& b, LayerWeights& layer, const std::string& p) {
    GrWeights& attn = layer.attn_gr;
    attn.hc_norm    = b.vector_f32(p + "hc_attn_norm.weight", dims::kStreamHidden);
    // GGUF ne = [k, n]: the fused 260-row matrix reduces 8192 stream values.
    attn.down_inject = b.matrix(p + "hc_attn_down_inject.weight", dims::kGrDownInjectRows,
                                dims::kStreamHidden);
    attn.up = b.matrix(p + "hc_attn_up.weight", dims::kStreamHidden, dims::kGrLowRankPadded);

    GrWeights& mlp = layer.mlp_gr;
    mlp.hc_norm    = b.vector_f32(p + "hc_ffn_norm.weight", dims::kStreamHidden);
    mlp.down_inject = b.matrix(p + "hc_ffn_down_inject.weight", dims::kGrDownInjectRows,
                               dims::kStreamHidden);
    mlp.up = b.matrix(p + "hc_ffn_up.weight", dims::kStreamHidden, dims::kGrLowRankPadded);

    MoeWeights& moe     = layer.moe;
    moe.router          = b.vector_f32(p + "ffn_gate_inp.weight", dims::kHidden * dims::kExperts);
    moe.shared_gate     = b.vector_f32(p + "ffn_gate_inp_shexp.weight", dims::kHidden);
    moe.shared_gate_w   = b.matrix(p + "ffn_gate_shexp.weight", dims::kSharedInter, dims::kHidden);
    moe.shared_up_w     = b.matrix(p + "ffn_up_shexp.weight", dims::kSharedInter, dims::kHidden);
    moe.shared_down_w   = b.matrix(p + "ffn_down_shexp.weight", dims::kHidden, dims::kSharedInter);

    layer.experts = b.experts(p, dims::kExpertInter, dims::kHidden, dims::kHidden,
                              dims::kExpertInter);
}

void bind_gdn(Binder& b, GdnWeights& g, const std::string& p) {
    g.qkvz   = b.matrix(p + "attn_qkv_gate.weight", dims::kGdnQkvzRows, dims::kHidden);
    g.ab     = b.matrix(p + "ssm_beta_alpha.weight", 64, dims::kHidden);
    g.conv   = b.vector_f32(p + "ssm_conv1d.weight", dims::kGdnConvWidth * dims::kGdnConvChannels);
    g.A_log  = b.vector_f32(p + "ssm_a", dims::kGdnValueHeads);
    g.dt_bias = b.vector_f32(p + "ssm_dt.bias", dims::kGdnValueHeads);
    g.norm   = b.vector_f32(p + "ssm_norm.weight", dims::kGdnHeadDim);
    g.out    = b.matrix(p + "ssm_out.weight", dims::kHidden, dims::kGdnValueDim);
}

void bind_qsa(Binder& b, QsaWeights& a, const std::string& p) {
    a.q   = b.matrix(p + "attn_q.weight", dims::kQsaQProjRows, dims::kHidden);
    a.k   = b.matrix(p + "attn_k.weight", dims::kQsaKvHeads * dims::kQsaHeadDim, dims::kHidden);
    a.v   = b.matrix(p + "attn_v.weight", dims::kQsaKvHeads * dims::kQsaHeadDim, dims::kHidden);
    a.o   = b.matrix(p + "attn_output.weight", dims::kHidden, dims::kQsaAttnOut);
    a.q_norm = b.vector_f32(p + "attn_q_norm.weight", dims::kQsaHeadDim);
    a.k_norm = b.vector_f32(p + "attn_k_norm.weight", dims::kQsaHeadDim);
    a.idx_q  = b.matrix(p + "indexer.q_proj.weight", dims::kIndexerHeads * dims::kIndexerHeadDim,
                        dims::kHidden);
    a.idx_k  = b.matrix(p + "indexer.k_proj.weight", dims::kIndexerHeadDim, dims::kHidden);
    a.idx_q_norm = b.vector_f32(p + "indexer.q_norm.weight", dims::kIndexerHeadDim);
    a.idx_k_norm = b.vector_f32(p + "indexer.k_norm.weight", dims::kIndexerHeadDim);
}

void bind_ple(Binder& b, PleWeights& ple, const std::string& p) {
    ple.key   = b.matrix(p + "ple_key.weight", dims::kStreamHidden, dims::kHidden);
    ple.value = b.matrix(p + "ple_value.weight", dims::kHidden, dims::kHidden);
    ple.norm_key   = b.vector_f32(p + "ple_norm_key.weight", dims::kStreamHidden);
    ple.norm_query = b.vector_f32(p + "ple_norm_query.weight", dims::kStreamHidden);
    ple.norm_conv  = b.vector_f32(p + "ple_norm_conv.weight", dims::kStreamHidden);
    // ple_conv1d is F16 [4, 8192]: bound as a matrix so the GDN conv kernel reads it directly.
    ple.conv = b.matrix(p + "ple_conv1d.weight", dims::kStreamHidden, dims::kPleConvTaps);
}

}  // namespace

ModelWeights ModelWeights::load(const io::GgufSet& gguf, hipStream_t stream,
                                const WeightsOptions& options) {
    const auto started = std::chrono::steady_clock::now();

    if (gguf.size() == 0) fail("empty GgufSet");
    const auto& all = gguf.all();
    if (all.size() != 911) {
        fail("expected 911 shard-1 tensors, got " + std::to_string(all.size()));
    }

    ModelWeights w;
    w.config_ = ModelConfig::from_gguf(gguf);

    // Arena sizing: every tensor except the optional host-resident ones.
    std::uint64_t device_bytes = 0;
    for (const auto& t : all) {
        const bool host = (options.host_token_embd && t.name == "token_embd.weight") ||
                          (options.host_mtp && t.name.rfind("blk.40.", 0) == 0);
        if (!host) device_bytes += t.bytes;
    }
    const std::uint64_t host_token_bytes =
        options.host_token_embd ? sum_prefix_bytes(gguf, "token_embd.") : 0;
    const std::uint64_t host_mtp_bytes =
        options.host_mtp ? sum_prefix_bytes(gguf, "blk.40.") : 0;

    w.arena_ = DeviceBuffer(static_cast<std::size_t>(device_bytes));
    if (host_token_bytes != 0) {
        w.host_token_embd_.emplace(static_cast<std::size_t>(host_token_bytes));
    }
    if (host_mtp_bytes != 0) {
        w.host_mtp_.emplace(static_cast<std::size_t>(host_mtp_bytes));
    }

    // The binder writes into the two host regions one at a time; set_host_region redirects the
    // device-visible alias for the region currently in use.
    Binder b(gguf, static_cast<std::uint8_t*>(w.arena_.p), w.arena_.bytes, nullptr, 0);
    if (w.host_token_embd_) {
        b.set_host_region(w.host_token_embd_->data(), w.host_token_embd_->size(),
                          w.host_token_embd_->device_ptr());
    }

    // Decoder layers 0..39.
    for (int i = 0; i < dims::kLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        LayerWeights& layer = w.layers_[static_cast<std::size_t>(i)];
        layer.qsa           = w.config_.qsa_layer[static_cast<std::size_t>(i)];

        bind_common(b, layer, p);
        if (layer.qsa) {
            bind_qsa(b, layer.attn, p);
        } else {
            bind_gdn(b, layer.gdn, p);
        }
        if (i == w.config_.ple_layer) { bind_ple(b, w.ple_, p); }
    }

    // MTP layer (blk.40) plus the nextn extraction head.
    {
        const std::string p = "blk.40.";
        if (options.host_mtp) {
            if (!w.host_mtp_) fail("host_mtp requested without a host region");
            b.set_host_region(w.host_mtp_->data(), w.host_mtp_->size(),
                              w.host_mtp_->device_ptr());
            b.set_host_mode(true);
        }
        MtpWeights& mtp = w.mtp_;
        mtp.present     = true;
        mtp.layer.qsa   = w.config_.qsa_layer[static_cast<std::size_t>(dims::kLayers)];

        bind_common(b, mtp.layer, p);
        bind_qsa(b, mtp.layer.attn, p);

        mtp.eh_proj = b.matrix(p + "nextn.eh_proj.weight", dims::kHidden, 2 * dims::kHidden);
        mtp.enorm   = b.vector_f32(p + "nextn.enorm.weight", dims::kHidden);
        mtp.hnorm   = b.vector_f32(p + "nextn.hnorm.weight", dims::kStreamHidden);
        mtp.head_gr.hc_norm =
            b.vector_f32(p + "nextn.hc_head_norm.weight", dims::kStreamHidden);
        mtp.head_gr.down_inject =
            b.matrix(p + "nextn.hc_head_down.weight", dims::kGrLowRankPadded, dims::kStreamHidden);
        mtp.head_gr.up =
            b.matrix(p + "nextn.hc_head_up.weight", dims::kStreamHidden, dims::kGrLowRankPadded);

        if (options.host_mtp) {
            b.set_host_mode(false);
            if (w.host_token_embd_) {
                b.set_host_region(w.host_token_embd_->data(), w.host_token_embd_->size(),
                                  w.host_token_embd_->device_ptr());
            } else {
                b.set_host_region(nullptr, 0, nullptr);
            }
        }
    }

    // Final mixer and head.
    w.mixer_.hc_norm = b.vector_f32("output_hc_norm.weight", dims::kStreamHidden);
    w.mixer_.down    = b.matrix("output_hc_down.weight", dims::kGrLowRankPadded, dims::kStreamHidden);
    w.mixer_.up      = b.matrix("output_hc_up.weight", dims::kStreamHidden, dims::kGrLowRankPadded);
    w.lm_head_       = b.matrix("output.weight", dims::kVocab, dims::kHidden);

    {
        const io::TensorInfo& t = b.find("token_embd.weight");
        if (options.host_token_embd) {
            if (!w.host_token_embd_) fail("host_token_embd requested without a host region");
            b.set_host_region(w.host_token_embd_->data(), w.host_token_embd_->size(),
                              w.host_token_embd_->device_ptr());
            b.set_host_mode(true);
        }
        const QWeight q = b.matrix("token_embd.weight", dims::kVocab, dims::kHidden);
        if (options.host_token_embd) b.set_host_mode(false);

        w.embedding_.data   = q.data;
        w.embedding_.type   = to_ggml(t.type);
        w.embedding_.rows   = dims::kVocab;
        w.embedding_.cols   = dims::kHidden;
        w.embedding_.row_bytes =
            static_cast<std::uint32_t>(kernels::ggml::row_bytes(w.embedding_.type, dims::kHidden));
        w.embedding_.host_resident = options.host_token_embd;
    }

    if (b.device_used() != device_bytes) {
        fail("arena cursor " + std::to_string(b.device_used()) + " != tensor byte sum " +
             std::to_string(device_bytes));
    }

    upload_all(b, stream, options.read_threads, w.stats_);

    std::uint64_t expert_bytes = 0;
    for (const auto& t : all) {
        if (t.name.size() >= 11 && t.name.compare(t.name.size() - 11, 11, "_exps.weight") == 0) {
            const bool host = options.host_mtp && t.name.rfind("blk.40.", 0) == 0;
            if (!host) expert_bytes += t.bytes;
        }
    }

    w.vram_bytes_ = device_bytes;
    w.host_bytes_ = options.host_token_embd
                        ? static_cast<std::uint64_t>(w.embedding_.row_bytes) * dims::kVocab
                        : 0;
    w.host_bytes_ += host_mtp_bytes;
    w.stats_.tensors_bound = static_cast<std::uint32_t>(all.size());
    w.stats_.experts_vram  = expert_bytes;
    w.stats_.dense_vram    = device_bytes - expert_bytes;
    w.stats_.host_bytes    = w.host_bytes_;
    w.stats_.load_seconds  =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    if (!options.host_token_embd && !options.host_mtp && w.vram_bytes_ != kShard1TensorBytes) {
        fail("vram_bytes " + std::to_string(w.vram_bytes_) + " != expected " +
             std::to_string(kShard1TensorBytes));
    }
    return w;
}

}  // namespace qwr::model
