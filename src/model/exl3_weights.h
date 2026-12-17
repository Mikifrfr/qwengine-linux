#pragma once

// Device-resident weights of `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` (EXL3, `mcg` codebook, 2.67 bpw).
//
// The checkpoint is a Hugging Face safetensors set:
//   * shards 00001..00008: BF16 `ngram_embedding` only (the 11.5 GB PLE table; never loaded here)
//   * shard  00009: 14 `ngram_embedding` shards + `layers.0.attn_hyper_connection.hc_norm.weight`
//   * shards 00010..00013: every non-ngram tensor (40 layers, 256 x 10,240x3 experts, lm_head,
//     embed_tokens, PLE projections on layer 1, MTP, and the (unused) visual encoder)
//
// `tools/download_mia_exl3_16gb.py` fetches 00010..00013 and carves the single 32 KB shard-9 norm
// into `layer0_hc_norm.safetensors`, so the PLE engram can be taken from the existing GGUF
// `UD-IQ2_XXS-00002-of-00002.gguf` (`io::PleStore`) instead of downloaded as 56 GB of BF16.
//
// ---------------------------------------------------------------------------------------------
// EXL3 weight layout (frozen field order; `kernels/exl3/exl3.h` declares the same six fields):
//   trellis  uint16 [k/16][n/16][16*k_bits]   trellis indices, K-major (dim 0 is K)
//   suh      f16    [k]                       input sign/scale vector (per K element)
//   svh      f16    [n]                       output sign/scale vector (per N element)
//   k_bits                                   2, 3, 4, 6, 8 in this checkpoint (per tensor!)
// The codebook is `mcg` (`0xCBAC1FED`) for every tensor; it is validated once at load and is not a
// per-weight field, so the struct stays exactly the six members the EXL1 kernel header declares.
// Effective weight: `W = diag(suh) . H128 . W_hat . H128 . diag(svh)`.
//
// Unlike the GGUF-Q4 path, the expert projections in this checkpoint do NOT all share a bitrate:
// e.g. layer 0's gate/up are 2 bits and down is 3 bits, while later layers use 3 bits for gate/up.
// Every `Exl3Weight` therefore carries its own `k_bits`, and the loader derives `k`, `n` and
// `k_bits` from the trellis shape instead of assuming constants.
//
// ---------------------------------------------------------------------------------------------
// HF -> engine conversions performed once, at load (verified against the GGUF qwen4exp reference):
//
// 1. RMSNorm gammas.  HF `Qwen4ExpTextRMSNorm` computes `out * (1 + weight)` and initialises
//    `weight` to zero; the GGUF converter folds that into `1 + w`. Every plain RMSNorm tensor
//    (`hc_norm`, `q_norm`, `k_norm`, `q_layernorm`, `k_layernorm`, PLE norms, mixer/MTP norms) is
//    stored F32 with `1 + w` already applied, so the engine's existing kernels need no flag.
//    `linear_attn.norm` is `Qwen4ExpTextRMSNormGated`, which uses its weight *raw* (initialised to
//    ones) and is stored raw here.
//
// 2. GDN decay.  HF stores `A_log` and computes `g = -exp(A_log) * softplus(a + dt_bias)`.
//    `kernels::gdn_gating` expects the already-negated/exponentiated vector, so `A_log` is stored
//    as `-exp(A_log)`. `dt_bias` is copied (F32).
//
// 3. GDN beta/alpha.  HF keeps `in_proj_b` (beta logits) and `in_proj_a` (alpha logits) separate;
//    the engine's `ab` matrix is `[64][2048]` with rows `0..31 = beta`, `32..63 = alpha`.
//
// 4. GDN value-head permutation (CRITICAL).  HF has 16 key heads and 32 value heads and pairs
//    value head `p` with key head `p / 2` (`repeat_interleave(2)`). The GGUF/llama.cpp graph
//    (and therefore every existing `kernels::gdn_*` kernel) indexes value head `g` with key head
//    `g % 16`, which means the HF value rows are stored transposed across the 2x16 head grid:
//
//        dst_head[g] = hf_head[ 2 * (g % 16) + (g / 16) ]
//
//    or, in the other direction, HF head `p` lands in GGUF slot `(p / 2) + 16 * (p % 2)`.
//    This was confirmed byte-exactly against the GGUF `ssm_conv1d` / `ssm_a` / `ssm_dt.bias`
//    tensors. The loader applies it to every per-value-head quantity:
//      * `in_proj_qkv` value rows (rows 4096..8191)          -> N blocks of the EXL3 weight
//      * `in_proj_z` rows (4096)                             -> N blocks
//      * `out_proj` input columns (K = 4096)                 -> K blocks
//      * `conv1d` value channels (channels 4096..8191)
//      * `in_proj_a` / `in_proj_b` rows, `A_log`, `dt_bias`
//    A 128-wide value head is exactly one EXL3 H128 block, so permuting whole 128-element blocks
//    commutes with the trellis + H128 representation: the permutation is bit-exact.
//
// 5. Hyper-connection injection.  HF stores `block_inject_weight` as a separate BF16 `[4][8192]`
//    matrix. The GGUF converter fuses it as 4 extra rows of the 260-row `hc_*_down_inject` Q4_K
//    matrix; the EXL3 path cannot fuse a different codebook into an EXL3 matrix, so `inject` is
//    exposed separately (BF16) and `down` is the 256-row EXL3 matrix. A GR epilogue for EXL3 is
//    engine work outside this file; the existing `gr_norm_down` Q4_K kernel does not apply.
//
// 6. QSA (full attention).  HF `q_proj` output is per-head `[query 256 | gate 256]`, exactly the
//    interleaved layout `kernels::qsa_qk_norm_rope` documents; K/V and the indexer `[4*128 | 128]`
//    projection need no permutation.
//
// 7. Expert packing.  The 256 per-expert `gate_proj`/`up_proj`/`down_proj` EXL3 tensors of each
//    layer are copied into three contiguous per-layer slabs (`trellis`, `suh`, `svh`), expert-major
//    with the projections concatenated in gate, up, down order. Per-expert strides and projection
//    offsets are exposed by `Exl3Experts`; the tensors are raw copies, no requantisation.
//
// 8. PLE.  `ngram_embedding` is never loaded: reuse `io::PleStore` over the GGUF engram shard.
//    `key_proj`/`value_proj` are EXL3, the three norms are `1 + w`, and `conv1d` is converted
//    BF16 -> F32 `[8192][4]` (tap 0 oldest), matching `kernels::ple_mix`.
//
// 9. `embed_tokens.weight` is a plain BF16 table and is bound as-is; `lm_head` is EXL3 with 6 bits
//    and N = 248320 (the largest trellis in the model).
// ---------------------------------------------------------------------------------------------

#include "core/arena.h"
#include "core/model_dims.h"
#include "io/safetensors.h"
#include "kernels/common/gpu_types.h"
#include "kernels/linear/linear.h"
#include "model/weights.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace qwr::model {

using kernels::Bf16;
using Exl3Half = __half;

// BF16 vector/matrix view used for the tensors this checkpoint leaves unquantized.
struct Bf16View {
    const Bf16* data   = nullptr;
    std::int32_t count = 0;
    [[nodiscard]] bool valid() const noexcept { return data != nullptr; }
};

// POD EXL3 matrix view. The six members are the frozen layout EXL1's `Exl3Weight` uses; do not add
// trailing fields (the kernels take this by value). Every tensor in this checkpoint uses the `mcg`
// codebook; the loader validates the `.mcg` scalar (`0xCBAC1FED`) and rejects anything else.
struct Exl3Weight {
    const std::uint16_t* trellis = nullptr;  // [k/16][n/16][16*k_bits (+8 if half_k)]
    const Exl3Half* suh          = nullptr;  // [k]
    const Exl3Half* svh          = nullptr;  // [n]
    std::int32_t k_bits          = 0;        // integer part (2.5 bpw -> k_bits=2, half_k=1)
    std::int32_t n               = 0;
    std::int32_t k               = 0;
    std::uint8_t mul1            = 0;  // QWR_EXL3_V2: `mul1` codebook (cb=2), else `mcg` (cb=1)
    std::uint8_t half_k          = 0;  // QWR_EXL3_V2: bits + 0.5 bpw (16*k_bits + 8 u16 / tile)

    [[nodiscard]] bool valid() const noexcept { return trellis != nullptr; }
    [[nodiscard]] std::uint64_t trellis_bytes() const noexcept;
    [[nodiscard]] std::uint64_t suh_bytes() const noexcept;
    [[nodiscard]] std::uint64_t svh_bytes() const noexcept;
};

static_assert(sizeof(Exl3Half) == 2);
static_assert(std::is_standard_layout_v<Exl3Weight> && std::is_trivially_copyable_v<Exl3Weight>);

// Three contiguous per-layer expert slabs. `gate`/`up`/`down` are the expert-0 views and each
// view's `suh`/`svh` pointers already point at that projection's region of the expert-0 slot.
//
// Slab layout (expert-major, gate|up|down concatenated):
//   trellis: [expert][gate bytes | up bytes | down bytes]
//   suh:     [expert][gate k | up k | down k] f16
//   svh:     [expert][gate n | up n | down n] f16
// The per-expert stride is the sum of the three views' byte sizes, so the kernels need no extra
// fields: `gate_of(e)` and friends derive every offset from `k`, `n`, `k_bits`. All slab pointers
// are inside the same DeviceBuffer arena.
struct Exl3Experts {
    Exl3Weight gate;
    Exl3Weight up;
    Exl3Weight down;

    [[nodiscard]] std::uint64_t trellis_expert_stride() const noexcept;
    [[nodiscard]] std::uint64_t suh_expert_stride() const noexcept;
    [[nodiscard]] std::uint64_t svh_expert_stride() const noexcept;
    [[nodiscard]] std::uint64_t trellis_up_offset() const noexcept;
    [[nodiscard]] std::uint64_t trellis_down_offset() const noexcept;
    [[nodiscard]] std::uint64_t suh_up_offset() const noexcept;
    [[nodiscard]] std::uint64_t suh_down_offset() const noexcept;
    [[nodiscard]] std::uint64_t svh_up_offset() const noexcept;
    [[nodiscard]] std::uint64_t svh_down_offset() const noexcept;

    [[nodiscard]] Exl3Weight gate_of(std::int32_t e) const noexcept;
    [[nodiscard]] Exl3Weight up_of(std::int32_t e) const noexcept;
    [[nodiscard]] Exl3Weight down_of(std::int32_t e) const noexcept;
};

static_assert(std::is_standard_layout_v<Exl3Experts> &&
              std::is_trivially_copyable_v<Exl3Experts>);

// Gated-residual (hyper-connection) mixer weights.
struct Exl3GrWeights {
    F32View hc_norm;        // [8192] (1 + w)
    Exl3Weight down;        // [8192 -> 256]
    Exl3Weight up;          // [256 -> 8192]
    Bf16View inject;        // [4][8192] raw `block_inject_weight` (see note 5)
    // QWR_EXL3_V2: the v2 checkpoint stores the GR low-rank pair as dense F16 [out][in] weights
    // instead of an EXL3 trellis (down [256][8192], up [8192][256]).
    bool dense_f16          = false;
    const void* down_f16    = nullptr;
    const void* up_f16      = nullptr;
};

// Gated DeltaNet (30 linear-attention layers), all value-head quantities already permuted.
struct Exl3GdnWeights {
    Exl3Weight qkv;         // [2048 -> 8192] = q 2048 | k 2048 | v 4096
    Exl3Weight z;           // [2048 -> 4096]
    Exl3Weight out;         // [4096 -> 2048], K blocks permuted
    F32View ab;             // [64][2048] rows beta 0..31 | alpha 32..63
    F32View conv;           // [8192][4] tap 0 oldest, v channels permuted
    F32View A_log;          // [32] = -exp(HF A_log), head-permuted
    F32View dt_bias;        // [32] head-permuted
    F32View norm;           // [128] raw RMSNormGated weight
};

// Sparse attention (10 full-attention layers).
struct Exl3QsaWeights {
    Exl3Weight q;           // [2048 -> 8192] per-head [query 256 | gate 256]
    Exl3Weight k;           // [2048 -> 512]
    Exl3Weight v;           // [2048 -> 512]
    Exl3Weight o;           // [4096 -> 2048]
    F32View q_norm;         // [256] (1 + w)
    F32View k_norm;         // [256] (1 + w)
    Exl3Weight idx_qk;      // [2048 -> 640] = 4 query heads | 1 key head
    F32View idx_q_norm;     // [128] (1 + w)
    F32View idx_k_norm;     // [128] (1 + w)
};

struct Exl3MoeWeights {
    F32View router;            // [256][2048] raw BF16 -> F32 (empty under QWR_ROUTER_BF16=1)
    // QWR_ROUTER_BF16=1 binds the checkpoint's BF16 router bytes directly instead of the F32
    // expansion (the source is BF16, so the values are exactly the same and the 42 MB F32 copy is
    // never materialized). The decode GEMV then reads half the bytes.
    Bf16View router_bf16;      // [256][2048] source BF16 router
    F32View shared_gate;       // [2048] `shared_expert_gate` raw BF16 -> F32
    Exl3Weight shared_gate_w;  // [2048 -> 512]
    Exl3Weight shared_up_w;    // [2048 -> 512]
    Exl3Weight shared_down_w;  // [512 -> 2048]
    Exl3Experts experts;
};

struct Exl3LayerWeights {
    bool qsa = false;
    Exl3GrWeights attn_gr;
    Exl3GrWeights mlp_gr;
    Exl3GdnWeights gdn;
    Exl3QsaWeights attn;
    Exl3MoeWeights moe;
};

// PLE weights of layer 1. The n-gram table itself is not part of this struct (see note 8).
struct Exl3PleWeights {
    bool present = false;
    Exl3Weight key;          // [2048 -> 8192]
    Exl3Weight value;        // [2048 -> 2048]
    // QWR_EXL3_V2: v2 stores key_proj/value_proj as dense F16 [out][in] weights
    // (key [8192][2048], value [2048][2048]) instead of EXL3 trellises.
    bool dense_f16            = false;
    const void* key_f16       = nullptr;
    const void* value_f16     = nullptr;
    F32View norm_key;        // [8192] (1 + w)
    F32View norm_query;      // [8192] (1 + w)
    F32View norm_conv;       // [8192] (1 + w)
    F32View conv;            // [8192][4] tap 0 oldest, dilation handled by ple_mix
};

// Final hyper-connection mixer (there is no separate output norm). Both matrices are BF16 in this
// checkpoint, not EXL3.
struct Exl3MixerWeights {
    F32View hc_norm;         // [8192] (1 + w)
    Bf16View down;           // [256][8192]
    Bf16View up;             // [8192][256]
    // QWR_EXL3_V2: v2 stores the final mixer pair as dense F16 [out][in].
    bool dense_f16           = false;
    const void* down_f16     = nullptr;
    const void* up_f16       = nullptr;
};

// Optional MTP block (`mtp.*`). Disabled by default: +0.28 GiB is not affordable next to the
// 12.8 GiB text model on a 16 GB card. The HF tensors are `fc_embedding` [2048][2048] and
// `fc_hidden` [2048][2048], with `pre_fc_norm_embedding` [2048] and `pre_fc_norm_hidden` [8192].
struct Exl3MtpWeights {
    bool present = false;
    Bf16View fc_embedding;   // [2048][2048] (v1; v2 uses the EXL3 views below)
    Bf16View fc_hidden;      // [2048][2048]
    // QWR_EXL3_V2: v2 stores fc_embedding/fc_hidden as integer-bit `mul1` EXL3 trellises.
    bool fc_exl3 = false;
    Exl3Weight fc_embedding_exl3;
    Exl3Weight fc_hidden_exl3;
    F32View enorm;           // [2048] (1 + w)
    F32View hnorm;           // [8192] (1 + w)
    Exl3MixerWeights mixer;  // mtp.hyper_connection_mixer
    Exl3LayerWeights layer;  // mtp.layers.0
};

struct Exl3ModelMeta {
    std::string quantization = "exl3";
    std::string codebook     = "mcg";
    std::string model_type;
    std::int32_t layers      = 0;
    std::int32_t hidden      = 0;
    std::int32_t streams     = 0;
    std::int32_t experts     = 0;
    std::int32_t top_k       = 0;
    std::int32_t vocab       = 0;
    std::int32_t ple_layer   = -1;  // 0-based
    std::int32_t bits        = 0;
    std::int32_t head_bits   = 0;
    float expert_bpw         = 0.0f;
    bool out_scales_always   = false;
    bool mtp_quantized       = false;
};

struct Exl3WeightsOptions {
    // Bind `mtp.*` into the arena. Off by default (16 GB cards).
    bool include_mtp = false;
    int read_threads = 8;
    std::string index_file = "model.safetensors.index.json";
};

struct Exl3LoadStats {
    double load_seconds       = 0.0;
    std::uint64_t bytes_read  = 0;
    std::uint64_t h2d_bytes   = 0;
    std::uint64_t arena_bytes = 0;
    std::uint64_t expert_bytes = 0;
    std::uint64_t dense_bytes = 0;
    std::uint64_t transform_bytes = 0;  // host-side rewritten tensors
    std::uint32_t tensors_bound = 0;
    std::uint32_t expert_tensors = 0;
    std::uint32_t exl3_tensors = 0;
    // Routed-expert trellis audit (kernels/exl3/exl3.h): kExl3TrellisLayoutStrip when
    // QWR_TRELLIS_REPACK physically reordered every expert trellis into strip-v1, legacy (0)
    // otherwise. The byte count is unchanged by the repack (1.000x); there are
    // k/16 * n/16 tiles per expert tensor.
    std::uint32_t trellis_layout_version = 0;
    std::uint32_t trellis_tensors        = 0;
    std::uint64_t trellis_tiles          = 0;
    std::uint64_t trellis_bytes          = 0;
};

// Result of the read-only planning pass: validates the whole checkpoint and reports the exact
// arena size without allocating VRAM. Used by tools/tests and as a cheap preflight check.
struct Exl3Plan {
    Exl3ModelMeta meta;
    std::uint64_t arena_bytes    = 0;
    std::uint64_t dense_bytes    = 0;
    std::uint64_t cold_bytes     = 0;
    std::uint32_t uploads         = 0;
    std::uint32_t tensors_in_set  = 0;
    std::uint32_t exl3_weights    = 0;
    // QWR_EXL3_V2 load-path diagnostics (counted from the tensor table / bound weights).
    std::uint32_t mul1_markers     = 0;
    std::uint32_t half_trellises   = 0;
    std::uint32_t f16_dense_weights = 0;
};

class Exl3Weights {
public:
    static Exl3Weights load(const std::filesystem::path& model_dir, hipStream_t stream,
                            const Exl3WeightsOptions& options = {});
    static Exl3Plan plan(const std::filesystem::path& model_dir,
                         const Exl3WeightsOptions& options = {});

    Exl3Weights()                                      = default;
    Exl3Weights(Exl3Weights&&) noexcept                = default;
    Exl3Weights& operator=(Exl3Weights&&) noexcept     = default;

    [[nodiscard]] const Exl3LayerWeights& layer(int i) const { return layers_.at(std::size_t(i)); }
    Exl3LayerWeights& layer(int i) { return layers_.at(std::size_t(i)); }
    [[nodiscard]] const Exl3MtpWeights& mtp() const noexcept { return mtp_; }
    Exl3MtpWeights& mtp() noexcept { return mtp_; }
    [[nodiscard]] const Exl3MixerWeights& mixer() const noexcept { return mixer_; }
    Exl3MixerWeights& mixer() noexcept { return mixer_; }
    [[nodiscard]] const Exl3PleWeights& ple() const noexcept { return ple_; }
    Exl3PleWeights& ple() noexcept { return ple_; }
    [[nodiscard]] const Exl3Weight& lm_head() const noexcept { return lm_head_; }
    Exl3Weight& lm_head() noexcept { return lm_head_; }
    [[nodiscard]] const EmbeddingTable& embedding() const noexcept { return embedding_; }
    EmbeddingTable& embedding() noexcept { return embedding_; }
    [[nodiscard]] const Exl3ModelMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] const Exl3LoadStats& stats() const noexcept { return stats_; }
    [[nodiscard]] Exl3LoadStats& stats() noexcept { return stats_; }
    [[nodiscard]] std::uint64_t arena_bytes() const noexcept {
        return arena_.bytes + cold_arena_.bytes;
    }
    // Placement groups: the dense (always-read) set is the first allocation, the sparse expert
    // slab and the embedding table are the second one (last allocated, so a demoted tail lands on
    // reads that are mostly cold).
    [[nodiscard]] std::uint64_t dense_arena_bytes() const noexcept { return arena_.bytes; }
    [[nodiscard]] std::uint64_t cold_arena_bytes() const noexcept { return cold_arena_.bytes; }
    [[nodiscard]] void* arena_base() const noexcept { return arena_.p; }

private:
    Exl3ModelMeta meta_;
    std::array<Exl3LayerWeights, dims::kLayers> layers_{};
    Exl3MtpWeights mtp_;
    Exl3MixerWeights mixer_;
    Exl3PleWeights ple_;
    Exl3Weight lm_head_;
    EmbeddingTable embedding_;
    DeviceBuffer arena_;       // dense group, allocated first
    DeviceBuffer cold_arena_;  // sparse experts + embedding, allocated last
    MappedHostBuffer host_embed_;  // QWR_ASTRA_RESIDENT=3: host-mapped embed_tokens (-970 MB VRAM)
    Exl3LoadStats stats_;
};

}  // namespace qwr::model
