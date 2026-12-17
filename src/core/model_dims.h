#pragma once

// Fixed dimensions of the Qwen4-35B-A3B (qwen4exp) text model, as carried by the GGUF.
// This header is authoritative; several upstream prose comments still describe the older
// Qwen3.8-Flash-Next dimensions and are wrong (Q4 blueprint §1.6).
#include <cstdint>

namespace qwr::dims {

inline constexpr int32_t kHidden      = 2048;
inline constexpr int32_t kStreams     = 4;
inline constexpr int32_t kStreamHidden = kStreams * kHidden;  // 8192
inline constexpr int32_t kLayers      = 40;                   // decoder layers 0..39
inline constexpr int32_t kBlockCount  = 41;                   // + MTP layer 40
inline constexpr int32_t kVocab       = 248320;
inline constexpr float kRmsEps        = 1e-6f;

// Layer i is sparse attention (QSA) when (i + 1) % 4 == 0; the other 30 are GDN.
inline constexpr int32_t kAttentionInterval = 4;
inline constexpr int32_t kQsaLayers         = 10;
inline constexpr int32_t kGdnLayers         = 30;
constexpr bool is_qsa_layer(int32_t layer) { return (layer + 1) % kAttentionInterval == 0; }
constexpr int32_t qsa_index(int32_t layer) { return layer / kAttentionInterval; }
constexpr int32_t gdn_index(int32_t layer) { return layer - layer / kAttentionInterval; }

// Gated residual (hyper-connection) mixing. The GGUF fuses down+inject into one 260-row GEMV.
inline constexpr int32_t kGrLowRank       = 256;
inline constexpr int32_t kGrLowRankPadded = 256;
inline constexpr int32_t kGrInjectRows    = 4;
inline constexpr int32_t kGrDownInjectRows = kGrLowRank + kGrInjectRows;  // 260

// Gated DeltaNet.
inline constexpr int32_t kGdnQkHeads     = 16;
inline constexpr int32_t kGdnValueHeads  = 32;
inline constexpr int32_t kGdnHeadDim     = 128;
inline constexpr int32_t kGdnKeyDim      = kGdnQkHeads * kGdnHeadDim;         // 2048
inline constexpr int32_t kGdnValueDim    = kGdnValueHeads * kGdnHeadDim;      // 4096
inline constexpr int32_t kGdnConvChannels = 2 * kGdnKeyDim + kGdnValueDim;    // 8192
inline constexpr int32_t kGdnConvWidth   = 4;
inline constexpr int32_t kGdnQkvzRows    = kGdnConvChannels + kGdnValueDim;   // 12288

// Sparse attention (QSA).
inline constexpr int32_t kQsaHeads       = 16;
inline constexpr int32_t kQsaKvHeads     = 2;
inline constexpr int32_t kQsaHeadDim     = 256;
inline constexpr int32_t kQsaRotaryDim   = 64;
inline constexpr float kRopeTheta        = 1e7f;
inline constexpr int32_t kQsaQProjRows   = kQsaHeads * kQsaHeadDim * 2;   // 8192 (query|gate)
inline constexpr int32_t kQsaQkvRows     = kQsaQProjRows + 2 * kQsaKvHeads * kQsaHeadDim;  // 9216
inline constexpr int32_t kQsaAttnOut     = kQsaHeads * kQsaHeadDim;       // 4096
inline constexpr int32_t kIndexerHeads   = 4;
inline constexpr int32_t kIndexerHeadDim = 128;
inline constexpr int32_t kIndexerRows    = (kIndexerHeads + 1) * kIndexerHeadDim;  // 640
inline constexpr int32_t kIndexerBlock   = 4;      // compress ratio
inline constexpr int32_t kIndexerTopBlocks = 512;  // budget 2048 / 4
inline constexpr int32_t kIndexerRawRing = 16;
inline constexpr int32_t kQsaMaxKeys =
    kIndexerTopBlocks * kIndexerBlock + kIndexerBlock - 1;  // 2051

// Mixture of experts. GGUF keeps the shared-expert gate separate from the router.
inline constexpr int32_t kExperts       = 256;
inline constexpr int32_t kTopK          = 8;
inline constexpr int32_t kExpertInter   = 512;
inline constexpr int32_t kSharedInter   = 512;
inline constexpr int32_t kRouterRows    = kExperts;  // router only; shexp gate is [2048]

// Per-layer n-gram embedding (PLE), applied before layer 1's attention GR.
// GGUF: IQ4_NL [128, 160003584] -> 72 B per 128-dim head row (4 x 18 B q4 blocks).
inline constexpr int32_t kPleLayer        = 1;
inline constexpr int32_t kPleHeads        = 16;
inline constexpr int32_t kPleHeadDim      = 128;
inline constexpr int32_t kPleRowValues    = kPleHeadDim;  // 128 fp values
inline constexpr int32_t kPleRowBytes     = 72;           // IQ4_NL: 4 * 18 B
inline constexpr std::uint64_t kPleRows   = 160003584ULL;
inline constexpr int32_t kPleConvTaps     = 4;
inline constexpr int32_t kPleConvDilation = 3;
inline constexpr int32_t kPleConvState    = (kPleConvTaps - 1) * kPleConvDilation;  // 9
inline constexpr int32_t kEosToken        = 248044;

// DFlash2 drafter.
inline constexpr int32_t kDflashLayers     = 5;
inline constexpr int32_t kDflashBlockSize  = 8;
inline constexpr int32_t kDflashWindow     = 2048;
inline constexpr int32_t kDflashSelectorRank = 256;
inline constexpr int32_t kDflashSelectorTopK = 16;

// Decode/verify step widths captured as HIP graphs (anchor + up to 15 drafts = 16 tokens).
// The steady-state verify width is still 8 (anchor + 7 drafts) until the second DFlash2 block
// lands; 16 is the capacity needed by two chained 8-row draft blocks.
inline constexpr int32_t kMaxStepTokens = 16;
inline constexpr int32_t kMaxGraphWidth = 16;
inline constexpr int32_t kMaxDrafts     = kMaxStepTokens - 1;                    // 15
inline constexpr int32_t kDflashDraftsPerBlock = kDflashBlockSize - 1;          // 7
inline constexpr int32_t kDflashMaxDrafts      = 2 * kDflashDraftsPerBlock;     // 14

}  // namespace qwr::dims
