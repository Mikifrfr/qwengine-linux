// QSA sparse attention: the selected 4-token blocks plus the causal tail (or the whole causal prefix
// when the indexer is dense), FP32 online softmax, gated BF16 output, reading the Q4_0 paged KV
// cache directly (hot VRAM or cold pinned host memory).
//
// Structure lifted from the verified gfx1101 fork (hydrogen_qsa_mega.cuh:384-444,
// hydrogen_launch_qsa_sparse_fattn_q4_0): one workgroup per (token, KV head, split), the query's
// selected Q4_0 cells consumed in place, keys/values gathered into LDS, online softmax, sigmoid
// gate. The Blackwell m16n8k16 fragment path is replaced by Wave32 SIMT: the workgroup's 8 waves
// own the 8 query heads of the KV head, lane = key for Q.K and lane = output dim for P.V, so no
// cross-lane reduction is needed anywhere except the 32-lane softmax.
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps   = kAttnThreads / kWarpSize;  // 8 == kQsaGroup
constexpr int kRows        = kQsaGroup;                 // 8 query heads per KV head
static_assert(kAttnWarps == kRows, "one wave per query head of the KV head");
constexpr int kD           = kQsaHeadDim;               // 256
constexpr int kChunkKeys   = 24;                        // keys gathered per LDS round
constexpr int kVStride     = kD + 4;                    // floats per dequantized V row
constexpr int kSplitTokenLimit = 16;  // decode/verify widths use split-K + merge
constexpr int kMaxSplits       = 33;  // warp 0 of the merge reads two split states per lane
constexpr float kScaleLog2     = 0.0625f * 1.4426950408889634f;  // 1/16 * log2(e)

// ---------------------------------------------------------------------------------------------
// Selected-block union (verify widths only).
//
// At T = 2..8 the rows of a verify batch sit at consecutive positions and read almost the same
// sparse blocks (at short contexts they are literally the same complete blocks). The split kernel
// is one workgroup per (token, KV head, split), so every row reads and dequantizes those K/V rows
// again; once the pages live in the pinned cold tier that is a PCIe bandwidth cost, not an ALU
// cost. The union pass walks the selected blocks once and stages their raw rows into a compact
// VRAM buffer, after which every row reads the staged copy instead of the cache. The math is
// untouched (verbatim row bytes, same key order, same chunk boundaries), so tokens stay identical.
//
//   U1 qsa_union_build_kernel   one workgroup: dense rows select 0..nb-1, sparse rows their
//                               selected[] list; block -> compact rank in slot_of.
//   U2 qsa_union_stage_kernel   copy the union blocks' K/V rows (both KV heads) to VRAM.
//   attention                   slot = slot_of[block] * 4 + (key in block); tails stay direct.
//
// Empty/failed slots are -1, so a key whose block is not staged (or the union overflowed the cap)
// falls back to the paged cache per key. QWR_QSA_UNION=0 bypasses both passes.
constexpr int   kUnionMaxTokens  = 8;      // wider verify batches keep the direct path
constexpr int   kUnionStageCap   = 2048;   // compact blocks staged; covers 4x512 TREE6 rows
constexpr int   kUnionMapBlocks  = 131072; // block -> rank table covers 512K context (131072 blocks)
constexpr int   kStageRowsPerKey = 4;      // 2 KV heads * (K plane, V plane)
constexpr int   kStageSlotStride = kStageRowsPerKey * kQ4_0HeadBytes;  // 576 B per staged key
constexpr int   kStageKeys       = kUnionStageCap * kIdxBlock;
constexpr std::size_t kStageBytes =
    static_cast<std::size_t>(kStageKeys) * kStageSlotStride;             // 4.5 MiB
constexpr std::size_t kSlotOfBytes = static_cast<std::size_t>(kUnionMapBlocks) * sizeof(std::int32_t);
constexpr std::size_t kUnionBytes  = kStageBytes + kSlotOfBytes + sizeof(std::int32_t);
constexpr int   kUnionBuildThreads = 512;
constexpr int   kUnionStageThreads = 128;
constexpr int   kUnionStageBlocks  = 256;

// Offsets inside the attention workspace: split partials, then the union stage (16-aligned), the
// block -> rank table and the staged-block counter.
[[nodiscard]] constexpr std::size_t align16(std::size_t value) noexcept {
    return (value + 15) & ~static_cast<std::size_t>(15);
}

template <KvFormat Format>
struct AttnLayout {
    static constexpr int row_bytes = Format == KvFormat::BF16 ? kBf16HeadBytes : kQ4_0HeadBytes;
    static constexpr int q         = 0;                                 // float [8][256]
    static constexpr int kraw      = q + kRows * kD * 4;                // u8 [24][row_bytes]
    static constexpr int vraw      = kraw + kChunkKeys * row_bytes;     // u8 [24][row_bytes]
    static constexpr int v         = vraw + kChunkKeys * row_bytes;     // float [24][260]
    static constexpr int pos       = v + kChunkKeys * kVStride * 4;     // int [24]
    static constexpr int slot      = pos + kChunkKeys * 4;              // int [24] (union rank)
    static constexpr int bytes     = slot + kChunkKeys * 4;
};
static_assert(AttnLayout<KvFormat::Q4_0>::bytes < 64 * 1024, "QSA attention LDS must fit 64 KB");
static_assert(AttnLayout<KvFormat::BF16>::bytes < 64 * 1024, "QSA attention LDS must fit 64 KB");

// Attended key list of one query: dense (all of 0..p) or the selected blocks then the tail.
struct KeyList {
    int keys;
    int selected_keys;  // 4 * selected blocks (0 when dense)
    int tail_start;
    bool dense;
    __device__ int position(const std::int32_t* __restrict__ sel, int i) const {
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * kIdxBlock + (i & (kIdxBlock - 1));
        return tail_start + (i - selected_keys);
    }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t position, std::int32_t count) {
    const int nb = (position + 1) / kIdxBlock;
    KeyList list{};
    list.dense = nb <= kIdxTopBlocks;
    if (list.dense) {
        list.keys          = position + 1;
        list.selected_keys = 0;
        list.tail_start    = 0;
    } else {
        list.selected_keys = count * kIdxBlock;
        list.tail_start    = nb * kIdxBlock;
        list.keys          = list.selected_keys + (position + 1 - list.tail_start);
    }
    return list;
}

// Number of keys of a row that live inside selected complete blocks. Dense rows cover only the
// complete blocks; the partial last block (positions [4*nb, p]) is read straight from the cache.
__device__ __forceinline__ int covered_keys(const KeyList& list, std::int32_t position) {
    if (!list.dense) return list.selected_keys;
    return ((position + 1) / kIdxBlock) * kIdxBlock;
}

// Reserve one rank per distinct block: -1 = neither seen nor staged, -2 = staged out of budget.
__device__ __forceinline__ void union_reserve(std::int32_t* slot_of, std::int32_t* count, int block) {
    if (atomicCAS(slot_of + block, -1, -2) == -1) {
        const int rank = atomicAdd(count, 1);
        slot_of[block] = rank < kUnionStageCap ? rank : -2;
    }
}

// U1: map every block that any row of the batch attends to a compact [0, count) rank.
__global__ __launch_bounds__(kUnionBuildThreads) void qsa_union_build_kernel(
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t tokens, std::int32_t* __restrict__ slot_of,
    std::int32_t* __restrict__ union_count) {
    __shared__ int s_nb;
    const int thread = static_cast<int>(threadIdx.x);
    if (thread == 0) {
        int nb_max = 0;
        for (int t = 0; t < tokens; ++t) {
            const int nb = (positions[t] + 1) / kIdxBlock;
            nb_max       = nb > nb_max ? nb : nb_max;
        }
        s_nb         = nb_max;
        *union_count = 0;
    }
    __syncthreads();
    const int nb_max = s_nb;
    for (int block = thread; block < nb_max; block += kUnionBuildThreads) slot_of[block] = -1;
    __syncthreads();
    for (int t = 0; t < tokens; ++t) {
        const int nb = (positions[t] + 1) / kIdxBlock;
        if (nb <= kIdxTopBlocks) {  // dense: every complete block is attended
            for (int block = thread; block < nb; block += kUnionBuildThreads)
                union_reserve(slot_of, union_count, block);
        } else {
            const std::int32_t* sel = selected + static_cast<std::int64_t>(t) * kIdxTopBlocks;
            const int n             = min(counts[t], kIdxTopBlocks);
            for (int i = thread; i < n; i += kUnionBuildThreads) {
                const int block = sel[i];
                if (static_cast<unsigned>(block) < static_cast<unsigned>(nb))
                    union_reserve(slot_of, union_count, block);
            }
        }
    }
}

// U2: copy each staged block's four K/V rows of both KV heads (raw bytes) into the compact buffer.
__global__ __launch_bounds__(kUnionStageThreads) void qsa_union_stage_kernel(
    QsaKvCache cache, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_of, std::int32_t tokens,
    unsigned char* __restrict__ stage) {
    const int thread = static_cast<int>(threadIdx.x);
    int nb_max       = 0;
    for (int t = 0; t < tokens; ++t) {
        const int nb = (positions[t] + 1) / kIdxBlock;
        nb_max       = nb > nb_max ? nb : nb_max;
    }
    const int per     = (nb_max + kUnionStageBlocks - 1) / kUnionStageBlocks;
    const int begin   = static_cast<int>(blockIdx.x) * per;
    const int end     = min(nb_max, begin + per);
    constexpr int kParts = kQ4_0HeadBytes / 16;  // 9 int4 per row
    for (int block = begin; block < end; ++block) {
        const int rank = slot_of[block];
        if (rank < 0) continue;
        for (int u = thread; u < kIdxBlock * kStageRowsPerKey * kParts;
             u += kUnionStageThreads) {
            const int part  = u % kParts;
            const int row   = u / kParts;   // key * kStageRowsPerKey + kv_head * 2 + plane
            const int key   = row / kStageRowsPerKey;
            const int which = row - key * kStageRowsPerKey;
            const int kv_head = which >> 1;
            const bool value  = (which & 1) != 0;
            int4 bytes;
            __builtin_memcpy(&bytes, kv_row(cache, kv_head, block * kIdxBlock + key, value) + part * 16,
                             sizeof(bytes));
            __builtin_memcpy(stage + static_cast<std::size_t>(rank * kIdxBlock + key) *
                                         kStageSlotStride +
                                 which * kQ4_0HeadBytes + part * 16,
                             &bytes, sizeof(bytes));
        }
    }
}

// Q.K for one key row: the row is dequantized on the fly from its 8 Q4_0 blocks, so the score keeps
// the full FP32 precision of the stored values (a bf16/fp16 staging would cost 1e-3 relative).
__device__ __forceinline__ float dot_q4_0_row(const unsigned char* __restrict__ row,
                                              const float* __restrict__ qh) {
    float dot = 0.0f;
#pragma unroll
    for (int block = 0; block < kQ4_0HeadBlocks; ++block) {
        const float d           = q4_0_scale(row, block);
        const unsigned char* qs = row + block * kQ4_0BlockBytes + 2;
        const float* qb         = qh + block * kQ4_0BlockValues;
        float acc               = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned word;
            __builtin_memcpy(&word, qs + 4 * w, sizeof(word));
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int j  = 4 * w + m;
                const int lo = static_cast<int>((word >> (8 * m)) & 0x0fu) - 8;
                const int hi = static_cast<int>((word >> (8 * m + 4)) & 0x0fu) - 8;
                acc          = __fmaf_rn(static_cast<float>(lo), qb[j], acc);
                acc          = __fmaf_rn(static_cast<float>(hi), qb[j + 16], acc);
            }
        }
        dot = __fmaf_rn(d, acc, dot);
    }
    return dot;
}

__device__ __forceinline__ float dot_bf16_row(const unsigned char* __restrict__ row,
                                              const float* __restrict__ qh) {
    float dot = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < kD / 8; ++chunk) {
        unsigned words[4];
        __builtin_memcpy(words, row + chunk * 16, sizeof(words));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int dim = chunk * 8 + 2 * w;
            dot = __fmaf_rn(__uint_as_float((words[w] & 0xffffu) << 16), qh[dim], dot);
            dot = __fmaf_rn(__uint_as_float(words[w] & 0xffff0000u), qh[dim + 1], dot);
        }
    }
    return dot;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Appended key of the T = 4 tree's branch-b row: not a cache position, the staged row instead.
constexpr int kTreeKey = -2;

// Staged T = 4 tree row of one (kv head, plane), laid out like one page row:
// [kv_head][row_bytes] inside cache.k_tree / cache.v_tree.
__device__ __forceinline__ const unsigned char* tree_row(const QsaKvCache& cache, int kv_head,
                                                         bool value_plane, int staged_idx = 0) {
    const unsigned char* base =
        static_cast<const unsigned char*>(value_plane ? cache.v_tree : cache.k_tree);
    return base + static_cast<std::ptrdiff_t>(staged_idx * kQsaKvHeads + kv_head) * cache.row_bytes;
}

// Writes one query head's 256 output dims after the merge/normalization: optional inverse Hadamard,
// sigmoid gate from the fused qkv projection (or the q projection buffer directly, see `gate_ld`),
// BF16 or FP32 store.
template <bool StoreF32>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 const hip_bfloat16* __restrict__ gate_src,
                                                 std::int32_t gate_ld, void* __restrict__ out,
                                                 int lane) {
    const hip_bfloat16* gate =
        gate_src + static_cast<std::int64_t>(token) * gate_ld + head * 2 * kD + kD;
    const std::int64_t base =
        static_cast<std::int64_t>(token) * kQsaOutLd + static_cast<std::int64_t>(head) * kD;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + kWarpSize * r;
        const float g = sigmoid(bf16_to_float(gate[d]));
        const float value = values[r] * g;
        if constexpr (StoreF32) {
            static_cast<float*>(out)[base + d] = value;
        } else {
            static_cast<hip_bfloat16*>(out)[base + d] = float_to_bf16(value);
        }
    }
}

template <KvFormat Format, bool Split, bool StoreF32>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ qkv,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    std::int32_t splits, float* __restrict__ part_o, float* __restrict__ part_ml,
    const std::int32_t* __restrict__ slot_of, const unsigned char* __restrict__ stage,
    void* __restrict__ out, bool tree, bool exact_tree) {
    using Layout = AttnLayout<Format>;
    constexpr int kRowBytes = Layout::row_bytes;
    __shared__ __align__(16) unsigned char smem[Layout::bytes];
    float* sq          = reinterpret_cast<float*>(smem + Layout::q);
    unsigned char* sk  = smem + Layout::kraw;
    unsigned char* svr = smem + Layout::vraw;
    float* sv          = reinterpret_cast<float*>(smem + Layout::v);
    int* spos          = reinterpret_cast<int*>(smem + Layout::pos);
    int* sslot         = reinterpret_cast<int*>(smem + Layout::slot);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;   // == query head row
    const int lane    = thread & 31;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);

    // T = 4 tree, slot 3 (the branch-b sibling of slot 1, same position): the cache rows at its own
    // position and at +1 belong to the rejected slots, so its key list is the one of position
    // positions[3] - 1 (i.e. 0..p0) with its own staged row appended as the last key.
    const int branch_base = (static_cast<int>(gridDim.z) == 6) ? 4 : 3;
    const bool tree_slot  = tree && token >= branch_base;
    const int staged_idx  = tree_slot ? (token - branch_base) : 0;
    const std::int32_t position = positions[token];
    // At a four-token boundary, a sparse selection can include or omit
    // the just-completed block. Never append an unconditional extra tail.
    KeyList list = make_key_list(tree_slot && !exact_tree ? position - 1 : position, counts[token]);
    if (tree_slot && !exact_tree) list.keys += 1;
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;
    const int covered       = covered_keys(list, position);
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int per_split     = (chunks + splits - 1) / splits;
    const int chunk_begin   = split * per_split;
    const int chunk_end     = min(chunks, chunk_begin + per_split);
    const std::int64_t unit =
        (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * splits + split;

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; the merge skips part_o
            if (thread < kRows) {
                part_ml[(unit * kRows + thread) * 2]     = -INFINITY;
                part_ml[(unit * kRows + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Query row of this wave's head, as FP32 (optionally rotated).
    {
        const hip_bfloat16* src =
            q + (static_cast<std::int64_t>(token) * kQsaHeads + kv_head * kQsaGroup + warp) * kD;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) sq[warp * kD + lane + kWarpSize * r] = values[r];
    }
    __syncthreads();
    const float* qh = sq + warp * kD;

    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        __syncthreads();  // previous chunk's P.V reads of sv/sk are done
        if (thread < kChunkKeys) {
            if (thread < valid) {
                const int index = key_base + thread;
                if (tree_slot && (exact_tree ? list.position(sel, index) == position
                                              : index == list.keys - 1)) {
                    spos[thread]  = kTreeKey;  // its own staged row, appended last
                    sslot[thread] = -1;
                } else {
                    spos[thread] = list.position(sel, index);
                    int slot     = -1;
                    if (slot_of != nullptr && index < covered) {
                        const int block = list.dense ? (index >> 2) : sel[index >> 2];
                        const int rank  = slot_of[block];
                        if (rank >= 0) slot = rank * kIdxBlock + (index & (kIdxBlock - 1));
                    }
                    sslot[thread] = slot;
                }
            } else {
                spos[thread]  = -1;
                sslot[thread] = -1;
            }
        }
        __syncthreads();

        // Stage this chunk's K/V rows (16 bytes per access; every row is 16-byte aligned). A staged
        // key reads the union buffer, the tree's appended key its staged row, and a tail key or an
        // unavailable slot falls back to the cache.
        constexpr int kChunksPerRow = kRowBytes / 16;
        for (int u = thread; u < kChunkKeys * kChunksPerRow; u += kAttnThreads) {
            const int key  = u / kChunksPerRow;
            const int part = u - key * kChunksPerRow;
            const int p    = spos[key];
            int4 kpacked   = make_int4(0, 0, 0, 0);
            int4 vpacked   = make_int4(0, 0, 0, 0);
            if (p == kTreeKey) {
                __builtin_memcpy(&kpacked, tree_row(cache, kv_head, false, staged_idx) + part * 16,
                                 sizeof(kpacked));
                __builtin_memcpy(&vpacked, tree_row(cache, kv_head, true, staged_idx) + part * 16,
                                 sizeof(vpacked));
            } else if (p >= 0) {
                const int slot = sslot[key];
                const unsigned char* kbase;
                const unsigned char* vbase;
                if (slot >= 0) {
                    kbase = stage + static_cast<std::size_t>(slot) * kStageSlotStride +
                            static_cast<std::size_t>(kv_head * 2) * kRowBytes;
                    vbase = kbase + kRowBytes;
                } else {
                    kbase = kv_row(cache, kv_head, p, false);
                    vbase = kv_row(cache, kv_head, p, true);
                }
                __builtin_memcpy(&kpacked, kbase + part * 16, sizeof(kpacked));
                __builtin_memcpy(&vpacked, vbase + part * 16, sizeof(vpacked));
            }
            __builtin_memcpy(sk + key * kRowBytes + part * 16, &kpacked, sizeof(kpacked));
            __builtin_memcpy(svr + key * kRowBytes + part * 16, &vpacked, sizeof(vpacked));
        }
        __syncthreads();

        // V rows into FP32 LDS with a stride that keeps every lane's reads conflict-free.
        for (int i = thread; i < kChunkKeys * kD; i += kAttnThreads) {
            const int key = i / kD;
            const int dim = i - key * kD;
            if constexpr (Format == KvFormat::Q4_0) {
                const unsigned char* row = svr + key * kRowBytes;
                const int block          = dim >> 5;
                const int j              = dim & 31;
                const unsigned char* qs  = row + block * kQ4_0BlockBytes + 2;
                const int packed         = static_cast<int>(qs[j & 15]);
                const int nibble         = (j & 16) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                sv[key * kVStride + dim] =
                    static_cast<float>(nibble - 8) * q4_0_scale(row, block);
            } else {
                unsigned short bits;
                __builtin_memcpy(&bits, svr + key * kRowBytes + dim * 2, sizeof(bits));
                sv[key * kVStride + dim] = __uint_as_float(static_cast<unsigned>(bits) << 16);
            }
        }
        __syncthreads();

        // S = Q K^T: lane = key (only the first `kChunkKeys` of the 32 lanes carry a key).
        float score = -INFINITY;
        if (lane < kChunkKeys) {
            const unsigned char* row = sk + lane * kRowBytes;
            const float dot          = (Format == KvFormat::Q4_0) ? dot_q4_0_row(row, qh)
                                                                  : dot_bf16_row(row, qh);
            score = lane < valid ? dot * kScaleLog2 : -INFINITY;
        }

        // FP32 online softmax over the chunk (one wave per query head).
        const float chunk_max = warp_max(score);
        const float m_new     = fmaxf(m_run, chunk_max);
        const float alpha     = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - m_new);
        const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
        l_run                 = l_run * alpha + warp_sum(p);
        m_run                 = m_new;

        // O = alpha * O + P V. Lane l owns dims l + 32 r of this wave's head.
#pragma unroll
        for (int r = 0; r < 8; ++r) o[r] *= alpha;
        for (int key = 0; key < valid; ++key) {
            const float pk = __shfl_sync(kFullWarpMask, p, key);
            if (pk == 0.0f) continue;
            const float* vrow = sv + key * kVStride + lane;
#pragma unroll
            for (int r = 0; r < 8; ++r) o[r] = __fmaf_rn(pk, vrow[kWarpSize * r], o[r]);
        }
        __syncthreads();
    }

    const int head = kv_head * kQsaGroup + warp;
    if constexpr (Split) {
        (void)head;
        if (lane == 0) {
            part_ml[(unit * kRows + warp) * 2]     = m_run;
            part_ml[(unit * kRows + warp) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * kRows * kD + warp * kD;
#pragma unroll
        for (int r = 0; r < 8; ++r) dst[lane + kWarpSize * r] = o[r];
    } else {
        const float inv = l_run > 0.0f ? 1.0f / l_run : 0.0f;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = o[r] * inv;
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
        store_output_row<StoreF32>(values, token, head, qkv, gate_ld, out, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Token-grouped verify attention (QWR_W12_CITADEL_MTP=1, QWR_W12_CM1_QSA_GDN_T4=1 or
// QWR_W12_OV2_QSA_GDN=1, default OFF).
//
// At T = 2..8 the rows of a verify batch sit at consecutive positions, so their selected block sets
// overlap almost completely. The split kernel above launches one workgroup per (token, KV head,
// split), so every shared K/V row is read from VRAM and unpacked T times. This kernel puts T rows of
// the batch into one workgroup per (KV head, split): the 24-key chunk of every token is split into
// its 6 rank-aligned blocks (kIdxBlock = 4 keys per block, and 24 is a multiple of 4), the blocks of
// the pass are deduplicated in LDS (the common case is 6 blocks for 4 tokens instead of 6 per
// token), the union is staged into LDS once, and every token then walks its own chunk in its own
// rank order through the same staged rows. T = 5..8 runs as two 4-token passes so the query window,
// the ranked union and the softmax accumulators keep the exact shape of the T = 4 kernel.
//
// Rounding is untouched: the per-token chunk sequence, the key order inside a chunk, the FP32
// online softmax and the Q4_0 dot order are the ones of qsa_attention_kernel. Only the split count
// differs (one partial per (KV head, ~3 chunks) instead of ~9, so the merge folds 30 partials in
// ascending chunk order), which keeps each token's key order intact across the merge.
constexpr int kGroupTokens    = 8;   // widest grouped verify batch (SpecInfer tree T = 2..8)
constexpr int kGroupSegment   = 4;   // tokens per LDS query window / per ranked chunk stage
constexpr int kBlocksPerChunk = kChunkKeys / kIdxBlock;   // 6 blocks of 4 keys per 24-key chunk
static_assert(kChunkKeys % kIdxBlock == 0, "chunk must be block aligned");
static_assert(kBlocksPerChunk * kIdxBlock == kChunkKeys);

template <bool StoreF32, bool Tree = false>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_verify_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ qkv,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    std::int32_t tokens, std::int32_t splits, float* __restrict__ part_o,
    float* __restrict__ part_ml, void* __restrict__ out, bool exact_tree = false) {
    (void)qkv;
    (void)gate_ld;
    (void)out;
    constexpr int kEntries = kGroupSegment * kBlocksPerChunk;  // (token, block) pairs of one pass
    constexpr int kRowCap  = kEntries * kIdxBlock;             // worst-case union rows of one pass
    constexpr int kParts   = kQ4_0HeadBytes / 16;              // 9 int4 per Q4_0 row
    // T = 4 has one staged tree row (slot 3), T = 6 has two (slots 4 and 5).
    constexpr int kTreeRows = 2;
    constexpr std::size_t kTreeLds =
        Tree ? kTreeRows * (2 * kQ4_0HeadBytes + sizeof(float) * kQ4_0HeadBlocks) : 0;
    constexpr std::size_t kLdsBytes =
        sizeof(float) * kAttnWarps * kGroupSegment * kD + 2 * std::size_t(kRowCap * kQ4_0HeadBytes) +
        sizeof(float) * kRowCap * kQ4_0HeadBlocks +
        sizeof(int) * (3 * kEntries + 5 * kGroupSegment + 2) + kTreeLds;
    static_assert(kLdsBytes <= 64 * 1024, "grouped verify attention must fit the 64 KiB LDS budget");

    __shared__ float sq[kAttnWarps * kGroupSegment * kD];  // [wave][pass token][dim]
    __shared__ __align__(16) unsigned char sk[kRowCap * kQ4_0HeadBytes];
    __shared__ __align__(16) unsigned char svr[kRowCap * kQ4_0HeadBytes];
    __shared__ float s_scale[kRowCap * kQ4_0HeadBlocks];   // FP32 scale per (union row, block)
    __shared__ __align__(16) unsigned char sk_tree[Tree ? kTreeRows * kQ4_0HeadBytes : 16];
    __shared__ __align__(16) unsigned char svr_tree[Tree ? kTreeRows * kQ4_0HeadBytes : 16];
    __shared__ float s_scale_tree[Tree ? kTreeRows * kQ4_0HeadBlocks : 1];
    __shared__ int s_block[kEntries];                      // block id of a (token, block) entry, -1 = past the end
    __shared__ int s_rank[kEntries];                       // union rank of the entry (-1 = invalid)
    __shared__ int s_ubid[kEntries];                       // block id of a union rank
    __shared__ int s_meta[5][kGroupSegment];               // keys, selected_keys, tail_start, chunks, position
    __shared__ int s_ublocks;                              // number of distinct blocks in this chunk
    __shared__ unsigned s_mask;                            // first-occurrence mask of the entry lanes

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;   // == query head row
    const int lane    = thread & 31;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int branch_base = (tokens == 6) ? 4 : 3;

    if constexpr (Tree) {
        const int tree_rows = (tokens == 6) ? 2 : 1;
        if (thread < tree_rows * kParts) {
            const int tree_slot = thread / kParts;
            const int part      = thread - tree_slot * kParts;
            int4 kp, vp;
            __builtin_memcpy(&kp, tree_row(cache, kv_head, false, tree_slot) + part * 16,
                             sizeof(kp));
            __builtin_memcpy(&vp, tree_row(cache, kv_head, true, tree_slot) + part * 16,
                             sizeof(vp));
            __builtin_memcpy(sk_tree + tree_slot * kQ4_0HeadBytes + part * 16, &kp, sizeof(kp));
            __builtin_memcpy(svr_tree + tree_slot * kQ4_0HeadBytes + part * 16, &vp, sizeof(vp));
            if (part < kQ4_0HeadBlocks) {
                unsigned short bits;
                __builtin_memcpy(&bits, reinterpret_cast<const unsigned char*>(&vp) + 2 * part,
                                 sizeof(bits));
                s_scale_tree[tree_slot * kQ4_0HeadBlocks + part] = half_bits_to_float(bits);
            }
        }
    }

    // Wide verify batches (T = 5..8, SpecInfer tree) run as ceil(T / kGroupSegment) passes over the
    // LDS query window: a pass owns at most 4 tokens, so the query stage, the ranked union and the
    // FP32 online-softmax accumulators keep exactly the shape of the T = 4 kernel and the pass fits
    // the 64 KiB budget. Every pass re-derives its own 24-entry dedup, so a shared K/V row is still
    // read and unpacked once per pass instead of once per token.
    for (std::int32_t base = 0; base < tokens; base += kGroupSegment) {
        const int seg = min(kGroupSegment, tokens - base);

        // Key list of every row of the pass (same arithmetic as make_key_list/covered_keys, but a
        // dense list is the sparse one with selected_keys == 0 and tail_start == 0, so one formula
        // covers both). Padding slots stay empty: no chunks, no scores, no partials.
        if (thread < kGroupSegment) {
            if (thread < seg) {
                const int position  = positions[base + thread];
                const bool tree_row = Tree && (base + thread >= branch_base);
                const int eff_pos   = (tree_row && !exact_tree) ? (position - 1) : position;
                const int nb        = (eff_pos + 1) / kIdxBlock;
                int keys, selkeys, tail;
                if (nb <= kIdxTopBlocks) {
                    keys    = eff_pos + 1;
                    selkeys = 0;
                    tail    = 0;
                } else {
                    selkeys = counts[base + thread] * kIdxBlock;
                    tail    = nb * kIdxBlock;
                    keys    = selkeys + (eff_pos + 1 - tail);
                }
                if (tree_row && !exact_tree) keys += 1;
                s_meta[0][thread] = keys;
                s_meta[1][thread] = selkeys;
                s_meta[2][thread] = tail;
                s_meta[3][thread] = (keys + kChunkKeys - 1) / kChunkKeys;
                s_meta[4][thread] = position;
            } else {
                s_meta[0][thread] = 0;
                s_meta[1][thread] = 0;
                s_meta[2][thread] = 0;
                s_meta[3][thread] = 0;
                s_meta[4][thread] = 0;
            }
        }
        // Query row of this wave's head for every row of the pass (same staging as the split kernel).
#pragma unroll
        for (int t = 0; t < kGroupSegment; ++t) {
            if (t < seg) {
                const std::int64_t row_base =
                    static_cast<std::int64_t>(base + t) * kQsaHeads + kv_head * kQsaGroup + warp;
                const hip_bfloat16* src = q + row_base * kD;
                float values[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
                if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sq[(warp * kGroupSegment + t) * kD + lane + kWarpSize * r] = values[r];
                }
            }
        }
        __syncthreads();

        int chunks_max = s_meta[3][0];
#pragma unroll
        for (int t = 1; t < kGroupSegment; ++t) chunks_max = max(chunks_max, s_meta[3][t]);
        const int per_split   = (chunks_max + splits - 1) / splits;
        const int chunk_begin = split * per_split;
        const int chunk_end   = min(chunks_max, chunk_begin + per_split);
        int pos_last = s_meta[4][0];
#pragma unroll
        for (int t = 1; t < kGroupSegment; ++t) {
            if (t < seg) pos_last = max(pos_last, s_meta[4][t]);
        }

        if (chunk_begin >= chunk_end) {  // no keys: publish empty partials for the pass
            if (thread < kRows) {
#pragma unroll
                for (int t = 0; t < kGroupSegment; ++t) {
                    if (t < seg) {
                        const std::int64_t unit =
                            (static_cast<std::int64_t>(base + t) * kQsaKvHeads + kv_head) * splits +
                            split;
                        part_ml[(unit * kRows + thread) * 2]     = -INFINITY;
                        part_ml[(unit * kRows + thread) * 2 + 1] = 0.0f;
                    }
                }
            }
            continue;
        }

        float o[kGroupSegment][8];
        float m_run[kGroupSegment];
        float l_run[kGroupSegment];
#pragma unroll
        for (int t = 0; t < kGroupSegment; ++t) {
            m_run[t] = -INFINITY;
            l_run[t] = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) o[t][r] = 0.0f;
        }

        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const int key_base = chunk * kChunkKeys;
            // A: block id of every (token, block) entry of this chunk -- one wave per token, lane = rank.
            if (warp < kGroupSegment && lane < kBlocksPerChunk) {
                const int index = key_base + lane * kIdxBlock;
                int block       = -1;
                if (index < s_meta[0][warp]) {
                    const int selkeys = s_meta[1][warp];
                    if (index < selkeys) {
                        block = selected[static_cast<std::int64_t>(base + warp) * kIdxTopBlocks +
                                         (index >> 2)];
                    } else {
                        block = (s_meta[2][warp] + (index - selkeys)) >> 2;
                    }
                }
                s_block[warp * kBlocksPerChunk + lane] = block;
            }
            __syncthreads();

            // B: deduplicate the <= 24 blocks of the batch (warp 0, lane = entry). The ballot of the first
            // occurrences gives every owner its compact rank; non-owners recover theirs in phase C.
            if (thread < 32) {
                bool duplicate = true;
                if (lane < kEntries) {
                    const int block = s_block[lane];
                    if (block >= 0) {
                        duplicate = false;
                        for (int prior = 0; prior < lane; ++prior) {
                            if (s_block[prior] == block) {
                                duplicate = true;
                                break;
                            }
                        }
                    }
                }
                const unsigned long long ballot = __ballot_sync(kFullWarpMask, !duplicate);
                const unsigned mask              = static_cast<unsigned>(ballot);
                if (!duplicate) s_ubid[__popc(mask & ((1u << lane) - 1u))] = s_block[lane];
                if (lane == 0) {
                    s_mask    = mask;
                    s_ublocks = __popc(mask);
                }
            }
            __syncthreads();

            // C: resolve every entry's union rank, stage the union's K/V rows once, cache the V scales.
            if (thread < kEntries) {
                const int block = s_block[thread];
                int first       = thread;
                for (int prior = 0; prior < thread; ++prior) {
                    if (s_block[prior] == block) {
                        first = prior;
                        break;
                    }
                }
                s_rank[thread] = block >= 0 ? __popc(s_mask & ((1u << first) - 1u)) : -1;
            }
            const int rows = s_ublocks * kIdxBlock;
            for (int u = thread; u < rows * kParts; u += kAttnThreads) {
                const int row  = u / kParts;
                const int part = u - row * kParts;
                const int rank = row >> 2;
                const int key  = row & (kIdxBlock - 1);
                const int pos  = min(s_ubid[rank] * kIdxBlock + key, pos_last);
                int4 kpacked, vpacked;
                __builtin_memcpy(&kpacked, kv_row(cache, kv_head, pos, false) + part * 16, sizeof(kpacked));
                __builtin_memcpy(&vpacked, kv_row(cache, kv_head, pos, true) + part * 16, sizeof(vpacked));
                __builtin_memcpy(sk + row * kQ4_0HeadBytes + part * 16, &kpacked, sizeof(kpacked));
                __builtin_memcpy(svr + row * kQ4_0HeadBytes + part * 16, &vpacked, sizeof(vpacked));
                if (part < kQ4_0HeadBlocks) {  // block b's fp16 scale lives inside 16-byte part b
                    unsigned short bits;
                    __builtin_memcpy(&bits, reinterpret_cast<const unsigned char*>(&vpacked) + 2 * part,
                                     sizeof(bits));
                    s_scale[row * kQ4_0HeadBlocks + part] = half_bits_to_float(bits);
                }
            }
            __syncthreads();

            // D: every token consumes its own chunk in its own rank order from the shared staged rows.
    #pragma unroll
            for (int t = 0; t < kGroupSegment; ++t) {
                const int valid = max(0, min(kChunkKeys, s_meta[0][t] - key_base));
                const bool tree_t = Tree && (base + t >= branch_base);
                float score     = -INFINITY;
                if (lane < kChunkKeys && lane < valid) {
                    const int rk   = s_rank[t * kBlocksPerChunk + (lane >> 2)];
                    const int slot = rk * kIdxBlock + (lane & 3);
                    bool is_tk     = false;
                    if constexpr (Tree) {
                        if (tree_t) {
                            if (exact_tree) {
                                is_tk = (s_ubid[rk] * kIdxBlock + (lane & 3) == s_meta[4][t]);
                            } else {
                                is_tk = (key_base + lane == s_meta[0][t] - 1);
                            }
                        }
                    }
                    const unsigned char* krow =
                        is_tk ? sk_tree + (base + t - branch_base) * kQ4_0HeadBytes
                              : (sk + slot * kQ4_0HeadBytes);
                    score = dot_q4_0_row(krow, sq + (warp * kGroupSegment + t) * kD) * kScaleLog2;
                }

                const float chunk_max = warp_max(score);
                const float m_new     = fmaxf(m_run[t], chunk_max);
                const float alpha     = (m_run[t] == -INFINITY) ? 0.0f : exp2f(m_run[t] - m_new);
                const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
                l_run[t]              = l_run[t] * alpha + warp_sum(p);
                m_run[t]              = m_new;

    #pragma unroll
                for (int r = 0; r < 8; ++r) o[t][r] *= alpha;
                for (int key = 0; key < valid; ++key) {
                    const float pk = __shfl_sync(kFullWarpMask, p, key);
                    if (pk == 0.0f) continue;
                    const int rk   = s_rank[t * kBlocksPerChunk + (key >> 2)];
                    const int slot = rk * kIdxBlock + (key & (kIdxBlock - 1));
                    bool is_tk     = false;
                    if constexpr (Tree) {
                        if (tree_t) {
                            if (exact_tree) {
                                is_tk = (s_ubid[rk] * kIdxBlock + (key & (kIdxBlock - 1)) ==
                                         s_meta[4][t]);
                            } else {
                                is_tk = (key_base + key == s_meta[0][t] - 1);
                            }
                        }
                    }
                    const int tree_slot = tree_t ? (base + t - branch_base) : 0;
                    const unsigned char* row =
                        is_tk ? svr_tree + tree_slot * kQ4_0HeadBytes
                              : (svr + slot * kQ4_0HeadBytes);
                    const float* scale =
                        is_tk ? s_scale_tree + tree_slot * kQ4_0HeadBlocks
                              : (s_scale + slot * kQ4_0HeadBlocks);
                    const unsigned char* qs  = row + 2 + (lane & 15);
    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int packed = static_cast<int>(qs[r * kQ4_0BlockBytes]);
                        const int nibble = (lane & 16) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                        o[t][r] = __fmaf_rn(pk, static_cast<float>(nibble - 8) * scale[r], o[t][r]);
                    }
                }
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < kGroupSegment; ++t) {
                if (t < seg) {
                    const std::int64_t unit =
                        (static_cast<std::int64_t>(base + t) * kQsaKvHeads + kv_head) * splits +
                        split;
                    part_ml[(unit * kRows + warp) * 2]     = m_run[t];
                    part_ml[(unit * kRows + warp) * 2 + 1] = l_run[t];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kGroupSegment; ++t) {
            if (t < seg) {
                const std::int64_t unit =
                    (static_cast<std::int64_t>(base + t) * kQsaKvHeads + kv_head) * splits + split;
                float* dst = part_o + unit * kRows * kD + warp * kD;
#pragma unroll
                for (int r = 0; r < 8; ++r) dst[lane + kWarpSize * r] = o[t][r];
            }
        }
        // Close the pass before the next one rewrites s_meta / s_block / s_rank / sq.
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill attention (T > qsa_attention_splits limit): one workgroup per (token, KV head), 32 keys
// per chunk, 8 waves, FP32 everywhere.
//   Q.K: wave w dequantizes Q4_0 block w of every key (lane = key) and accumulates that 32-dim
//   slice of all 8 head scores, so each K value is dequantized exactly once and the q row of a
//   dim is one 16-byte LDS broadcast for all heads. The softmax wave sums the 8 block slices.
//   P.V: wave w owns output dims [32 w, 32 w + 32) (exactly one Q4_0 block), lane = dim, and
//   carries one FP32 accumulator per query head; P arrives as two float4 per key and V is
//   dequantized on the fly. No cross-lane reduction is needed anywhere.
// The online softmax stays per (token, head) with the same alpha/m/l bookkeeping as the split
// kernel; only the dot-product reduction tree and the 32-key chunk length change the rounding
// order (measured drift vs the FP64 oracle: ~8e-7 relative rms).
constexpr int kPrefillChunk = 32;

template <KvFormat Format>
struct PrefillLayout {
    static constexpr int row_bytes = Format == KvFormat::BF16 ? kBf16HeadBytes : kQ4_0HeadBytes;
    static constexpr int q         = 0;                                  // float [256][8]
    static constexpr int part      = q + kD * kRows * 4;                 // float [8][8][32]
    static constexpr int pt        = part + kRows * kRows * kPrefillChunk * 4;  // float [32][8]
    static constexpr int ml        = pt + kPrefillChunk * kRows * 4;     // float m[8], l[8], a[8]
    static constexpr int kraw      = ml + kRows * 3 * 4;
    static constexpr int vraw      = kraw + kPrefillChunk * row_bytes;   // u8 [32][row_bytes]
    static constexpr int outt      = q;                                  // float [8][256], q dead
    static constexpr int bytes     = vraw + kPrefillChunk * row_bytes;
};
static_assert(PrefillLayout<KvFormat::Q4_0>::bytes < 64 * 1024);
static_assert(PrefillLayout<KvFormat::BF16>::bytes < 64 * 1024);

template <KvFormat Format, bool StoreF32, bool Lookahead = false>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_prefill_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ gate,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    void* __restrict__ out) {
    using Layout            = PrefillLayout<Format>;
    constexpr int kRowBytes = Layout::row_bytes;
    __shared__ __align__(16) unsigned char smem[Layout::bytes];
    float* sq            = reinterpret_cast<float*>(smem + Layout::q);
    float* spart         = reinterpret_cast<float*>(smem + Layout::part);
    float* spt           = reinterpret_cast<float*>(smem + Layout::pt);
    float* sm            = reinterpret_cast<float*>(smem + Layout::ml);
    float* sl            = sm + kRows;
    float* sinv          = sl + kRows;
    unsigned char* skraw = smem + Layout::kraw;
    unsigned char* svraw = smem + Layout::vraw;
    float* sout          = reinterpret_cast<float*>(smem + Layout::outt);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int token   = static_cast<int>(blockIdx.y);

    const KeyList list      = make_key_list(positions[token], counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;
    const int chunks        = (list.keys + kPrefillChunk - 1) / kPrefillChunk;

    if (thread < kRows) {
        sm[thread] = -INFINITY;
        sl[thread] = 0.0f;
    }

    // Query row of this wave's head as FP32 (optionally rotated), stored transposed so a QK lane
    // fetches all 8 heads of one dim with two 16-byte broadcast loads.
    {
        const hip_bfloat16* src =
            q + (static_cast<std::int64_t>(token) * kQsaHeads + kv_head * kQsaGroup + warp) * kD;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) sq[(lane + kWarpSize * r) * kRows + warp] = values[r];
    }
    __syncthreads();

    float o[kRows] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Each Q4 chunk occupies 288 aligned vectors per plane. A thread carries
    // one or (first wave only) two pairs while computing QK and PV. Keep the
    // original LDS format, slice order, and FP32 softmax for identical output.
    constexpr int parts = kRowBytes / 16;
    constexpr int rounds = (kPrefillChunk * parts + kAttnThreads - 1) / kAttnThreads;
    int4 kbuf[rounds], vbuf[rounds];
    auto issue = [&](int base) {
#pragma unroll
        for (int i = 0; i < rounds; ++i) {
            const int u = thread + i * kAttnThreads;
            const int key = u / parts;
            if (key >= kPrefillChunk) continue;
            int p = base + key < list.keys ? list.position(sel, base + key) : -1;
            if (p < 0) p = 0;
            const int offset = (u % parts) * 16;
            kbuf[i] = __ldg(reinterpret_cast<const int4*>(kv_row(cache, kv_head, p, false) + offset));
            vbuf[i] = __ldg(reinterpret_cast<const int4*>(kv_row(cache, kv_head, p, true) + offset));
        }
    };
    if constexpr (Lookahead) issue(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int key_base = chunk * kPrefillChunk;
        const int valid    = min(kPrefillChunk, list.keys - key_base);
        __syncthreads();  // the previous chunk's P.V reads of svraw are done
        if constexpr (Lookahead) {
#pragma unroll
            for (int i = 0; i < rounds; ++i) {
                const int u = thread + i * kAttnThreads;
                if (u >= kPrefillChunk * parts) continue;
                __builtin_memcpy(skraw + u * 16, &kbuf[i], 16);
                __builtin_memcpy(svraw + u * 16, &vbuf[i], 16);
            }
        } else {
            constexpr int kParts = kRowBytes / 16;
            for (int u = thread; u < kPrefillChunk * kParts; u += kAttnThreads) {
                const int key  = u / kParts;
                const int part = u - key * kParts;
                if (key >= valid) continue;
                const int p = list.position(sel, key_base + key);
                if (p < 0) continue;
                const int4 krow = __ldg(reinterpret_cast<const int4*>(
                    kv_row(cache, kv_head, p, false) + part * 16));
                __builtin_memcpy(skraw + key * kRowBytes + part * 16, &krow, sizeof(krow));
                const int4 vrow = __ldg(reinterpret_cast<const int4*>(
                    kv_row(cache, kv_head, p, true) + part * 16));
                __builtin_memcpy(svraw + key * kRowBytes + part * 16, &vrow, sizeof(vrow));
            }
        }
        __syncthreads();

        if constexpr (Lookahead) {
            if (chunk + 1 < chunks) issue(key_base + kPrefillChunk);
        }
        // ---- S = Q K^T for the chunk: 8 heads x 32 keys, FP32. Wave w dequantizes block w of
        // every key (lane = key) and accumulates the 32-dim slice of all 8 head scores; the
        // softmax wave adds the 8 slices. No cross-lane reduction is needed anywhere.
        {
            const int my_key    = lane;
            float acc[kRows]    = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (my_key < valid) {
                const unsigned char* row = skraw + my_key * kRowBytes;
                float kv[32];
                if constexpr (Format == KvFormat::Q4_0) {
                    const unsigned char* block = row + warp * kQ4_0BlockBytes;
                    unsigned short sbits;
                    __builtin_memcpy(&sbits, block, sizeof(sbits));
                    const float d = half_bits_to_float(sbits);
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        unsigned word;
                        __builtin_memcpy(&word, block + 2 + 4 * w4, sizeof(word));
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int byte     = static_cast<int>((word >> (8 * m)) & 0xffu);
                            kv[4 * w4 + m]      = static_cast<float>((byte & 0x0f) - 8) * d;
                            kv[4 * w4 + m + 16] =
                                static_cast<float>(((byte >> 4) & 0x0f) - 8) * d;
                        }
                    }
                } else {
                    const unsigned char* block = row + warp * 32 * 2;
#pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        unsigned word;
                        __builtin_memcpy(&word, block + 4 * u, sizeof(word));
                        kv[2 * u]     = __uint_as_float((word & 0xffffu) << 16);
                        kv[2 * u + 1] = __uint_as_float(word & 0xffff0000u);
                    }
                }
                // q is read once per (dim, head) and broadcast to all 32 keys of the wave.
#pragma unroll 8
                for (int d = 0; d < 32; ++d) {
                    const int dim   = warp * 32 + d;
                    const float4 lo = *reinterpret_cast<const float4*>(sq + dim * kRows);
                    const float4 hi = *reinterpret_cast<const float4*>(sq + dim * kRows + 4);
                    const float v   = kv[d];
                    acc[0]          = __fmaf_rn(lo.x, v, acc[0]);
                    acc[1]          = __fmaf_rn(lo.y, v, acc[1]);
                    acc[2]          = __fmaf_rn(lo.z, v, acc[2]);
                    acc[3]          = __fmaf_rn(lo.w, v, acc[3]);
                    acc[4]          = __fmaf_rn(hi.x, v, acc[4]);
                    acc[5]          = __fmaf_rn(hi.y, v, acc[5]);
                    acc[6]          = __fmaf_rn(hi.z, v, acc[6]);
                    acc[7]          = __fmaf_rn(hi.w, v, acc[7]);
                }
            }
#pragma unroll
            for (int h = 0; h < kRows; ++h) {
                spart[(warp * kRows + h) * kPrefillChunk + my_key] = acc[h];
            }
        }
        __syncthreads();

        // ---- FP32 online softmax, one wave per query head, lane = key.
        {
            float score = -INFINITY;
            if (lane < valid) {
                score = 0.0f;
#pragma unroll
                for (int w = 0; w < kRows; ++w)
                    score += spart[(w * kRows + warp) * kPrefillChunk + lane];
                score *= kScaleLog2;
            }
            const float chunk_max = warp_max(score);
            const float m_old     = sm[warp];
            const float m_new     = fmaxf(m_old, chunk_max);
            const float alpha     = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
            const float lsum      = warp_sum(p);
            if (lane == 0) {
                sm[warp]   = m_new;
                sl[warp]   = sl[warp] * alpha + lsum;
                sinv[warp] = alpha;
            }
            spt[lane * kRows + warp] = p;
        }
        __syncthreads();

        // ---- O = alpha * O + P V, wave w owns output dims [32 w, 32 w + 32) for all heads.
        {
            const int dim     = warp * kWarpSize + lane;
            const float4 a_lo = *reinterpret_cast<const float4*>(sinv);
            const float4 a_hi = *reinterpret_cast<const float4*>(sinv + 4);
            o[0] *= a_lo.x;
            o[1] *= a_lo.y;
            o[2] *= a_lo.z;
            o[3] *= a_lo.w;
            o[4] *= a_hi.x;
            o[5] *= a_hi.y;
            o[6] *= a_hi.z;
            o[7] *= a_hi.w;
#pragma unroll 4
            for (int key = 0; key < valid; ++key) {
                float v;
                if constexpr (Format == KvFormat::Q4_0) {
                    const unsigned char* block =
                        svraw + key * kRowBytes + warp * kQ4_0BlockBytes;
                    unsigned short sbits;
                    __builtin_memcpy(&sbits, block, sizeof(sbits));
                    const float d    = half_bits_to_float(sbits);
                    const int packed = static_cast<int>(block[2 + (lane & 15)]);
                    const int nib    = (lane & 16) != 0 ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                    v                = static_cast<float>(nib - 8) * d;
                } else {
                    unsigned short bits;
                    __builtin_memcpy(&bits, svraw + key * kRowBytes + dim * 2, sizeof(bits));
                    v = __uint_as_float(static_cast<unsigned>(bits) << 16);
                }
                const float4 plo = *reinterpret_cast<const float4*>(spt + key * kRows);
                const float4 phi = *reinterpret_cast<const float4*>(spt + key * kRows + 4);
                o[0]             = __fmaf_rn(plo.x, v, o[0]);
                o[1]             = __fmaf_rn(plo.y, v, o[1]);
                o[2]             = __fmaf_rn(plo.z, v, o[2]);
                o[3]             = __fmaf_rn(plo.w, v, o[3]);
                o[4]             = __fmaf_rn(phi.x, v, o[4]);
                o[5]             = __fmaf_rn(phi.y, v, o[5]);
                o[6]             = __fmaf_rn(phi.z, v, o[6]);
                o[7]             = __fmaf_rn(phi.w, v, o[7]);
            }
        }
    }

    __syncthreads();
    if (thread < kRows) sinv[thread] = sl[thread] > 0.0f ? 1.0f / sl[thread] : 0.0f;
    __syncthreads();
    {
        const int dim = warp * kWarpSize + lane;
#pragma unroll
        for (int h = 0; h < kRows; ++h) sout[h * kD + dim] = o[h] * sinv[h];
    }
    __syncthreads();

    const int head = kv_head * kQsaGroup + warp;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = sout[warp * kD + lane + kWarpSize * r];
    if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
    store_output_row<StoreF32>(values, token, head, gate, gate_ld, out, lane);
}

// Split-K merge: one workgroup per (token, query head); thread d owns output dim d. Every split's
// partial is loaded up front, independently of the split weights warp 0 forms meanwhile.
constexpr int kMergeThreads = kD;

template <bool StoreF32>
__global__ __launch_bounds__(kMergeThreads) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, std::int32_t splits,
    const hip_bfloat16* __restrict__ qkv, std::int32_t gate_ld, bool hadamard,
    void* __restrict__ out) {
    static_assert(kMaxSplits <= 64, "warp 0 reads two split states per lane");
    __shared__ float weight[kMaxSplits];
    __shared__ float row_values[kD];
    __shared__ float inv_total;
    __shared__ int active_end;
    const int thread  = static_cast<int>(threadIdx.x);
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x) / kQsaHeads;
    const int head    = static_cast<int>(blockIdx.x) % kQsaHeads;
    const int kv_head = head / kQsaGroup;
    const int row     = head - kv_head * kQsaGroup;
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * splits;
    const float* src = part_o + (base * kQsaGroup + row) * kD + thread;

    if (thread < 32) {
        float2 ml[2];
        int last_active = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = lane + 32 * k;
            if (s < splits) {
                __builtin_memcpy(&ml[k], part_ml + ((base + s) * kQsaGroup + row) * 2, sizeof(float2));
            } else {
                ml[k] = make_float2(-INFINITY, 0.0f);
            }
            if (ml[k].y > 0.0f) last_active = s;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            last_active = max(last_active, __shfl_xor_sync(kFullWarpMask, last_active, offset));
        }
        float m_max = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (ml[k].y > 0.0f) m_max = fmaxf(m_max, ml[k].x);
        }
        m_max       = warp_max(m_max);
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s   = lane + 32 * k;
            const float w = ml[k].y > 0.0f ? exp2f(ml[k].x - m_max) : 0.0f;
            if (s < kMaxSplits) weight[s] = w;
            total += w * ml[k].y;
        }
        total = warp_sum(total);
        if (lane == 0) {
            inv_total  = total > 0.0f ? 1.0f / total : 0.0f;
            active_end = last_active + 1;
        }
    }
    __syncthreads();
    const int n_active = active_end;
    constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(kQsaGroup) * kD;
    float acc                           = 0.0f;
    int s                               = 0;
    for (; s + 4 <= n_active; s += 4) {
        acc += weight[s] * src[s * kSplitStride];
        acc += weight[s + 1] * src[(s + 1) * kSplitStride];
        acc += weight[s + 2] * src[(s + 2) * kSplitStride];
        acc += weight[s + 3] * src[(s + 3) * kSplitStride];
    }
    for (; s < n_active; ++s) acc += weight[s] * src[s * kSplitStride];
    row_values[thread] = acc * inv_total;
    __syncthreads();
    if (thread < 32) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = row_values[lane + kWarpSize * r];
        if (hadamard) normalized_hadamard_d256_inplace(values, lane);
        store_output_row<StoreF32>(values, token, head, qkv, gate_ld, out, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------
int32_t cached_compute_units() {
    static std::atomic<int32_t> cached{0};
    const int32_t value = cached.load(std::memory_order_relaxed);
    if (value > 0) return value;
    int device = 0;
    int units  = 60;  // gfx1101 (RX 7800 XT)
    if (hipGetDevice(&device) == hipSuccess) {
        int queried = 0;
        if (hipDeviceGetAttribute(&queried, hipDeviceAttributeMultiprocessorCount, device) ==
                hipSuccess &&
            queried > 0) {
            units = queried;
        }
    }
    cached.store(units, std::memory_order_relaxed);
    return units;
}

std::size_t split_workspace_bytes(int32_t tokens, int32_t splits) {
    if (splits <= 1) return 0;
    const std::size_t units =
        static_cast<std::size_t>(tokens) * kQsaKvHeads * static_cast<std::size_t>(splits) * kRows;
    return units * (static_cast<std::size_t>(kD) + 2) * sizeof(float);
}

std::size_t union_workspace_bytes() { return kUnionBytes; }

// The selected-block union is opt-in: QWR_QSA_UNION=1 enables it (same-process A/B hook). The
// 2048-block cap covers the TREE6 4x512 distinct-row union; QWR_W20_CTX=1 additionally enables the
// union for the T = 6 tree attention path when the cache has a cold tier. Read per launch like
// QWR_QSA_LEGACY.
bool union_enabled() {
    const char* value = std::getenv("QWR_QSA_UNION");
    return value != nullptr && std::atoi(value) != 0;
}

// Token-grouped verify attention is opt-in. QWR_W12_CITADEL_MTP=1 / QWR_W12_CM1_QSA_GDN_T4=1 keep
// the measured T = 2..4 window; QWR_W12_OV2_QSA_GDN=1 widens the same kernel to the whole T = 2..8
// tree window (the kernel runs T > 4 as two 4-token passes inside one workgroup per (KV head, split)).
bool group_enabled() {
    const char* citadel = std::getenv("QWR_W12_CITADEL_MTP");
    const char* squad   = std::getenv("QWR_W12_CM1_QSA_GDN_T4");
    return (citadel != nullptr && std::atoi(citadel) != 0) ||
           (squad != nullptr && std::atoi(squad) != 0);
}

bool ov2_enabled() {
    const char* ov2 = std::getenv("QWR_W12_OV2_QSA_GDN");
    return ov2 != nullptr && std::atoi(ov2) != 0;
}

// Widest batch of the grouped path: T = 2..4 under the older flags, T = 2..8 under OV2.
constexpr std::int32_t kGroupMaxLegacy = 4;

std::int32_t grouped_token_cap() { return ov2_enabled() ? kGroupTokens : kGroupMaxLegacy; }

// Split count of the grouped kernel: one workgroup per (KV head, partial), so the partials alone fill
// the compute units and each covers ~3 chunks of a 64K sparse row.
std::int32_t grouped_splits() {
    const std::int32_t want = (cached_compute_units() + kQsaKvHeads - 1) / kQsaKvHeads;
    return std::clamp(want, 1, kMaxSplits);
}

// QWR_C14_QSA_NOSPLIT=1 (default OFF): single-launch 8-warp-per-CTA Q4_0 QSA attention for
// T = 2..6 (both normal and Tree4/Tree6, all context lengths). Grid = (kQsaHeads=16, tokens)
// = 64 CTAs at T=4, 9.1 KB LDS (6 CTAs/CU), zero __syncthreads() in key loop, in-LDS 8-warp
// softmax merge + Hadamard + gate -> direct output store (eliminates part_o/part_ml 10.4 MB/rd
// DRAM round-trips and qsa_attention_merge_kernel launch).
template <bool StoreF32>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_nosplit_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ qkv,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    void* __restrict__ out, bool tree, bool exact_tree) {
    __shared__ float sq[kD];
    __shared__ float s_o[kAttnWarps][kD];
    __shared__ float s_m[kAttnWarps];
    __shared__ float s_l[kAttnWarps];

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int head    = static_cast<int>(blockIdx.x);
    const int kv_head = head >> 3;
    const int token   = static_cast<int>(blockIdx.y);

    if (warp == 0) {
        const hip_bfloat16* src =
            q + (static_cast<std::int64_t>(token) * kQsaHeads + head) * kD;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) sq[lane + kWarpSize * r] = values[r];
    }
    __syncthreads();

    const int branch_base       = (static_cast<int>(gridDim.y) == 6) ? 4 : 3;
    const bool tree_slot        = tree && token >= branch_base;
    const int staged_idx        = tree_slot ? (token - branch_base) : 0;
    const std::int32_t position = positions[token];
    KeyList list =
        make_key_list(tree_slot && !exact_tree ? position - 1 : position, counts[token]);
    if (tree_slot && !exact_tree) list.keys += 1;
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;

    const int per_warp = (list.keys + kAttnWarps - 1) / kAttnWarps;
    const int k_beg    = warp * per_warp;
    const int k_end    = min(list.keys, k_beg + per_warp);

    float o[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int kb = k_beg; kb < k_end; kb += kWarpSize) {
        const int valid = min(kWarpSize, k_end - kb);
        int p_key       = -1;
        float score     = -INFINITY;
        if (lane < valid) {
            const int idx = kb + lane;
            if (tree_slot &&
                (exact_tree ? list.position(sel, idx) == position : idx == list.keys - 1)) {
                p_key = kTreeKey;
            } else {
                p_key = list.position(sel, idx);
            }
            const unsigned char* krow = (p_key == kTreeKey)
                                            ? tree_row(cache, kv_head, false, staged_idx)
                                            : kv_row(cache, kv_head, p_key, false);
            score                     = dot_q4_0_row(krow, sq) * kScaleLog2;
        }

        const float chunk_max = warp_max(score);
        const float m_new     = fmaxf(m_run, chunk_max);
        const float alpha     = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - m_new);
        const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
        l_run                 = l_run * alpha + warp_sum(p);
        m_run                 = m_new;

#pragma unroll
        for (int r = 0; r < 8; ++r) o[r] *= alpha;
        for (int key = 0; key < valid; ++key) {
            const float pk = __shfl_sync(kFullWarpMask, p, key);
            if (pk == 0.0f) continue;
            const int pk_pos          = __shfl_sync(kFullWarpMask, p_key, key);
            const unsigned char* vrow = (pk_pos == kTreeKey)
                                            ? tree_row(cache, kv_head, true, staged_idx)
                                            : kv_row(cache, kv_head, pk_pos, true);
            const unsigned char* qs   = vrow + 2 + (lane & 15);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sc   = q4_0_scale(vrow, r);
                const int packed = static_cast<int>(qs[r * kQ4_0BlockBytes]);
                const int nibble = (lane & 16) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                o[r] = __fmaf_rn(pk, static_cast<float>(nibble - 8) * sc, o[r]);
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m_run;
        s_l[warp] = l_run;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) s_o[warp][lane + kWarpSize * r] = o[r];
    __syncthreads();

    if (warp == 0) {
        float m_tot = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) m_tot = fmaxf(m_tot, s_m[w]);
        float l_tot     = 0.0f;
        float values[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = exp2f(s_m[w] - m_tot);
                l_tot += s_l[w] * sc;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    values[r] = __fmaf_rn(sc, s_o[w][lane + kWarpSize * r], values[r]);
                }
            }
        }
        const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] *= inv;
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
        store_output_row<StoreF32>(values, token, head, qkv, gate_ld, out, lane);
    }
}

bool c14_qsa_nosplit_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_C14_QSA_NOSPLIT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool c14_qsa_tree4_grp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_C14_QSA_TREE4_GRP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

template <bool StoreF32, bool Tree = false>
void launch_grouped(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                    std::int32_t gate_ld, const std::int32_t* positions,
                    const std::int32_t* selected, const std::int32_t* counts, std::int32_t tokens,
                    std::int32_t splits, float* part_o, float* part_ml, void* out,
                    hipStream_t stream, bool exact_tree = false) {
    qsa_attention_verify_kernel<StoreF32, Tree>
        <<<dim3(static_cast<unsigned>(splits), kQsaKvHeads), dim3(kAttnThreads), 0, stream>>>(
            cache, q, qkv, gate_ld, positions, selected, counts, tokens, splits, part_o, part_ml,
            out, exact_tree);
    qsa_attention_merge_kernel<StoreF32>
        <<<dim3(static_cast<unsigned>(tokens * kQsaHeads)), dim3(kMergeThreads), 0, stream>>>(
            part_o, part_ml, splits, qkv, gate_ld, cache.hadamard, out);
}

template <KvFormat Format, bool StoreF32>
void launch(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
            std::int32_t gate_ld, const std::int32_t* positions,
            const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
            int32_t splits, float* part_o, float* part_ml, unsigned char* stage,
            std::int32_t* slot_of, void* out, hipStream_t stream, bool tree) {
    if (splits > 1) {
        if constexpr (Format == KvFormat::Q4_0) {
            const bool tree6_grp = tree && tokens == 6 && w20_qsa6_enabled();
            if (!tree6_grp && c14_qsa_nosplit_enabled() && tokens >= 2 && tokens <= 6) {
                qsa_attention_nosplit_kernel<StoreF32>
                    <<<dim3(kQsaHeads, static_cast<unsigned>(tokens)), dim3(kAttnThreads), 0,
                       stream>>>(cache, q, qkv, gate_ld, positions, selected, counts, out, tree,
                                 tree && tokens == 4 && indexer_tree4_enabled());
                return;
            }
            if ((tree && tokens == 4 && c14_qsa_tree4_grp_enabled()) || tree6_grp) {
                launch_grouped<StoreF32, true>(cache, q, qkv, gate_ld, positions, selected, counts,
                                               tokens, splits, part_o, part_ml, out, stream,
                                               tree && tokens == 4 && indexer_tree4_enabled());
                return;
            }
            if (!tree && tokens >= 2 && tokens <= grouped_token_cap() &&
                (ov2_enabled() || group_enabled())) {
                launch_grouped<StoreF32, false>(cache, q, qkv, gate_ld, positions, selected, counts,
                                                tokens, splits, part_o, part_ml, out, stream);
                return;
            }
        }
        const bool use_union = Format == KvFormat::Q4_0 && stage != nullptr && slot_of != nullptr &&
                               tokens >= 2 && tokens <= kUnionMaxTokens &&
                               (union_enabled() || (w20_ctx_enabled() && tree && tokens == 6));
        if (use_union) {
            std::int32_t* union_count = slot_of + kUnionMapBlocks;
            qsa_union_build_kernel<<<dim3(1), dim3(kUnionBuildThreads), 0, stream>>>(
                positions, selected, counts, tokens, slot_of, union_count);
            qsa_union_stage_kernel<<<dim3(kUnionStageBlocks), dim3(kUnionStageThreads), 0,
                                     stream>>>(cache, positions, slot_of, tokens, stage);
        }
        const dim3 grid(static_cast<unsigned>(splits), kQsaKvHeads, static_cast<unsigned>(tokens));
        qsa_attention_kernel<Format, true, StoreF32><<<grid, dim3(kAttnThreads), 0, stream>>>(
            cache, q, qkv, gate_ld, positions, selected, counts, splits, part_o, part_ml,
            use_union ? slot_of : nullptr, use_union ? stage : nullptr, out, tree,
            tree && tokens == 4 && indexer_tree4_enabled());
        qsa_attention_merge_kernel<StoreF32>
            <<<dim3(static_cast<unsigned>(tokens * kQsaHeads)), dim3(kMergeThreads), 0, stream>>>(
                part_o, part_ml, splits, qkv, gate_ld, cache.hadamard, out);
    } else {
        if (tree) {
            throw std::invalid_argument("qsa_attention: tree4 needs the split attention path");
        }
        // Profiling A/B hook: QWR_QSA_LEGACY=1 runs the previous SIMT chunk-24 kernel so both
        // variants can be timed in the same process under the same GPU load. Unset in production.
        const bool legacy = std::getenv("QWR_QSA_LEGACY") != nullptr;
        if (legacy) {
            const dim3 grid(static_cast<unsigned>(splits), kQsaKvHeads,
                            static_cast<unsigned>(tokens));
            qsa_attention_kernel<Format, false, StoreF32><<<grid, dim3(kAttnThreads), 0, stream>>>(
                cache, q, qkv, gate_ld, positions, selected, counts, 1, nullptr, nullptr, nullptr,
                nullptr, out, false, false);
        } else {
            const dim3 grid(kQsaKvHeads, static_cast<unsigned>(tokens));
            if constexpr (Format == KvFormat::Q4_0) {
                const char* opt = std::getenv("QWR_ASTRA_QSA_PIPE");
                if (opt && std::atoi(opt) == 1) {
                    qsa_attention_prefill_kernel<Format, StoreF32, true>
                        <<<grid, dim3(kAttnThreads), 0, stream>>>(cache, q, qkv, gate_ld, positions,
                                                                 selected, counts, out);
                    return;
                }
            }
            qsa_attention_prefill_kernel<Format, StoreF32>
                <<<grid, dim3(kAttnThreads), 0, stream>>>(cache, q, qkv, gate_ld, positions,
                                                         selected, counts, out);
        }
    }
}

template <bool StoreF32>
void dispatch_format(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                     std::int32_t gate_ld, const std::int32_t* positions,
                     const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
                     int32_t splits, float* part_o, float* part_ml, unsigned char* stage,
                     std::int32_t* slot_of, void* out, hipStream_t stream, bool tree) {
    if (cache.format == KvFormat::Q4_0) {
        launch<KvFormat::Q4_0, StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts,
                                         tokens, splits, part_o, part_ml, stage, slot_of, out,
                                         stream, tree);
    } else if (cache.format == KvFormat::BF16) {
        launch<KvFormat::BF16, StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts,
                                         tokens, splits, part_o, part_ml, stage, slot_of, out,
                                         stream, tree);
    } else {
        throw std::invalid_argument("qsa_attention: the ROCm QSA path supports Q4_0 and BF16 only");
    }
}

template <bool StoreF32>
void attention_impl(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                    std::int32_t gate_ld, const std::int32_t* positions,
                    const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
                    void* workspace, std::size_t workspace_bytes, void* out,
                    hipStream_t stream, bool tree4) {
    if (tokens <= 0) return;
    const bool tree = tree4 && (tokens == 4 || tokens == 6);
    if (tree4 && !tree) {
        throw std::invalid_argument("qsa_attention: tree4/tree6 needs tokens == 4 or 6");
    }
    if (tree && (cache.k_tree == nullptr || cache.v_tree == nullptr)) {
        throw std::invalid_argument("qsa_attention: tree4 staging row is not bound");
    }
    int32_t splits = qsa_attention_splits(tokens);
    const bool tree6_grp = tree && tokens == 6 && w20_qsa6_enabled();
    if (cache.format == KvFormat::Q4_0 &&
        ((!tree && tokens >= 2 && tokens <= grouped_token_cap() &&
          (ov2_enabled() || group_enabled())) ||
         (tree && tokens == 4 && c14_qsa_tree4_grp_enabled()) || tree6_grp)) {
        splits = grouped_splits();
    }
    float* part_o        = nullptr;
    float* part_ml       = nullptr;
    unsigned char* stage  = nullptr;
    std::int32_t* slot_of = nullptr;
    if (splits > 1) {
        const std::size_t split_bytes = split_workspace_bytes(tokens, splits);
        const bool ctx_tree6          = w20_ctx_enabled() && tree && tokens == 6 &&
                                        (cache.capacity_tokens + kIdxBlock - 1) / kIdxBlock <=
                                            kUnionMapBlocks;
        const bool union_capable      = cache.format == KvFormat::Q4_0 && cache.cold_pages > 0 &&
                                   tokens >= 2 && tokens <= kUnionMaxTokens && (!tree || ctx_tree6);
        const std::size_t needed =
            align16(split_bytes) + (union_capable ? union_workspace_bytes() : std::size_t(0));
        if (workspace_bytes < needed) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t units =
            static_cast<std::size_t>(tokens) * kQsaKvHeads * splits * kRows;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
        if (union_capable) {
            stage   = static_cast<unsigned char*>(workspace) + align16(split_bytes);
            slot_of = reinterpret_cast<std::int32_t*>(stage + kStageBytes);
        }
    }
    dispatch_format<StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, splits,
                              part_o, part_ml, stage, slot_of, out, stream, tree);
}

}  // namespace

std::int32_t qsa_attention_splits(std::int32_t tokens) {
    if (tokens <= 0) return 1;
    if (tokens > kSplitTokenLimit) return 1;
    // One workgroup per (token, KV head, split); spread the two KV heads of a decode step over the
    // compute units, capped so every split still gets at least one 24-key chunk.
    const int32_t units = tokens * kQsaKvHeads;
    const int32_t want  = (cached_compute_units() + units - 1) / units;
    return std::clamp(want, 1, kMaxSplits);
}

std::size_t qsa_attention_workspace_bytes(std::int32_t max_tokens) {
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        int32_t splits = qsa_attention_splits(t);
        // The grouped verify path needs one partial per (KV head, ~3 chunks); size for the larger of
        // the two independent of the runtime flag so the workspace never depends on it.
        if (t >= 2 && t <= kGroupTokens) splits = std::max(splits, grouped_splits());
        const std::size_t split = split_workspace_bytes(t, splits);
        const bool union_capable = t >= 2 && t <= kUnionMaxTokens;
        const std::size_t total =
            align16(split) + (union_capable ? union_workspace_bytes() : std::size_t(0));
        bytes = std::max(bytes, total);
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t tokens, void* workspace,
                   std::size_t workspace_bytes, hip_bfloat16* out, hipStream_t stream,
                   std::int32_t gate_ld, bool tree4) {
    attention_impl<false>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, workspace,
                          workspace_bytes, out, stream, tree4);
}

void qsa_attention_f32(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                       const std::int32_t* positions, const std::int32_t* selected,
                       const std::int32_t* counts, std::int32_t tokens, void* workspace,
                       std::size_t workspace_bytes, float* out, hipStream_t stream,
                       std::int32_t gate_ld) {
    attention_impl<true>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, workspace,
                         workspace_bytes, out, stream, false);
}

}  // namespace qwr::kernels
