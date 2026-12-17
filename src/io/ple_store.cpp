#include "io/ple_store.h"

#include "core/host_memory.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#endif

namespace qwr::io {
namespace {

void require_range(const PleParams& p, int head, std::int64_t offset, std::int64_t size) {
    if (size <= 0 || offset < 0 ||
        static_cast<std::uint64_t>(offset + size) > p.total_rows) {
        throw std::runtime_error("PleStore: head " + std::to_string(head) +
                                 " range exceeds the engram row count " +
                                 std::to_string(p.total_rows));
    }
}

} // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1    = history.prev1;
    std::int32_t prev2    = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 =
            (static_cast<std::int64_t>(x0) * m0) ^ (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleParams PleParams::from_gguf(const GgufFile& metadata, const TensorInfo& engram,
                               std::int32_t eos_override) {
    PleParams p;
    p.eos = eos_override >= 0
                ? eos_override
                : static_cast<std::int32_t>(metadata.get_i("qwen4exp.ple.eos_token_id",
                                                           dims::kEosToken));

    const std::vector<std::int64_t> multipliers =
        metadata.get_iarr("qwen4exp.ple.layer_multipliers");
    if (multipliers.size() != 3) {
        throw std::runtime_error("PleStore: qwen4exp.ple.layer_multipliers must have 3 entries");
    }
    std::copy(multipliers.begin(), multipliers.end(), p.multipliers);

    const std::vector<std::int64_t> sizes = metadata.get_iarr("qwen4exp.ple.head_vocab_sizes");
    const std::vector<std::int64_t> offsets = metadata.get_iarr("qwen4exp.ple.head_offsets");
    if (sizes.size() != kNgramHeads || offsets.size() != kNgramHeads) {
        throw std::runtime_error("PleStore: qwen4exp.ple.head_* arrays must have 16 entries");
    }
    std::copy(sizes.begin(), sizes.end(), p.head_sizes);
    std::copy(offsets.begin(), offsets.end(), p.head_offsets);

    // IQ4_NL carries its scales, so the scale is 1.0 unless a checkpoint explicitly stores one.
    p.weight_scale = static_cast<float>(metadata.get_f("qwen4exp.ple.weight_scale", 1.0));

    if (engram.ndim != 2) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight must be 2-D");
    }
    if (engram.ne[0] != static_cast<std::uint64_t>(dims::kPleHeadDim)) {
        throw std::runtime_error("PleStore: engram head dim is " + std::to_string(engram.ne[0]) +
                                 ", expected 128");
    }
    p.type       = engram.type;
    p.total_rows = engram.ne[1];
    const TypeTraits& traits = type_traits(engram.type);
    p.row_bytes = static_cast<std::int32_t>(engram.ne[0] / traits.block * traits.bytes);
    if (p.row_bytes != kNgramRowBytes) {
        throw std::runtime_error("PleStore: engram row bytes " + std::to_string(p.row_bytes) +
                                 ", expected 72 (IQ4_NL)");
    }
    // Every head must address a valid row.
    for (int h = 0; h < kNgramHeads; ++h) { require_range(p, h, p.head_offsets[h], p.head_sizes[h]); }
    return p;
}

PleParams PleParams::from_gguf(const GgufFile& file, std::int32_t eos_override) {
    const TensorInfo* tensor = file.find("per_layer_token_embd.weight");
    if (tensor == nullptr) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight is missing from " +
                                 file.path().string());
    }
    return from_gguf(file, *tensor, eos_override);
}

PleStore::PleStore(const GgufFile& engram, const GgufFile* metadata, std::int32_t eos) {
    bind(engram, metadata != nullptr ? *metadata : engram, eos);
}

PleStore::PleStore(const GgufSet& model, const GgufFile& engram, std::int32_t eos) {
    const GgufFile* metadata = &engram;
    for (const GgufFile& shard : model.shards()) {
        if (shard.has("qwen4exp.ple.head_offsets")) {
            metadata = &shard;
            break;
        }
    }
    bind(engram, *metadata, eos);
}

PleStore::PleStore(const std::filesystem::path& exl3_ngram_file, std::int32_t eos) {
    bind_exl3(exl3_ngram_file, eos);
}

void PleStore::bind_exl3(const std::filesystem::path& ngram_file, std::int32_t eos_override) {
    path_ = ngram_file;
    exl3_file_.open(ngram_file);
    if (!exl3_file_.complete()) {
        throw std::runtime_error("PleStore: '" + ngram_file.string() + "' is incomplete");
    }

    const auto& tensors = exl3_file_.tensors();
    const StTensorInfo* offsets_info = nullptr;
    constexpr std::string_view kHeadOffsets = "head_offsets";
    for (const StTensorInfo& t : tensors) {
        if (t.name.size() >= kHeadOffsets.size() &&
            t.name.compare(t.name.size() - kHeadOffsets.size(), kHeadOffsets.size(),
                           kHeadOffsets) == 0) {
            offsets_info = &t;
            break;
        }
    }
    if (offsets_info == nullptr) {
        throw std::runtime_error("PleStore: head_offsets tensor missing from " + path_.string());
    }
    const std::string prefix = offsets_info->name.substr(0, offsets_info->name.size() -
                                                         kHeadOffsets.size());
    const auto find_aux = [&](const char* suffix) -> const StTensorInfo* {
        const std::string want = prefix + suffix;
        for (const StTensorInfo& t : tensors) {
            if (t.name == want) return &t;
        }
        return nullptr;
    };
    const auto read_i64 = [&](const char* suffix) {
        const StTensorInfo* info = find_aux(suffix);
        if (info == nullptr) {
            throw std::runtime_error("PleStore: " + std::string(suffix) + " missing from " +
                                     path_.string());
        }
        if (info->dtype != StDtype::I64) {
            throw std::runtime_error("PleStore: " + std::string(suffix) + " is not I64");
        }
        std::vector<std::int64_t> out(static_cast<std::size_t>(info->elements()));
        exl3_file_.read_tensor(*info, out.data());
        return out;
    };

    // Shards: <prefix>shard_<i>.trellis, I16 [rows, words], sorted by numeric shard index.
    const std::string shard_prefix = prefix + "shard_";
    const std::string shard_suffix = ".trellis";
    std::vector<std::pair<int, const StTensorInfo*>> shards;
    for (const StTensorInfo& t : tensors) {
        if (t.name.size() <= shard_prefix.size() + shard_suffix.size()) continue;
        if (t.name.compare(0, shard_prefix.size(), shard_prefix) != 0) continue;
        if (t.name.compare(t.name.size() - shard_suffix.size(), shard_suffix.size(), shard_suffix) !=
            0) {
            continue;
        }
        const std::string digits = t.name.substr(
            shard_prefix.size(), t.name.size() - shard_prefix.size() - shard_suffix.size());
        if (digits.empty() ||
            !std::all_of(digits.begin(), digits.end(),
                         [](unsigned char c) { return std::isdigit(c) != 0; })) {
            continue;
        }
        shards.emplace_back(std::atoi(digits.c_str()), &t);
    }
    if (shards.empty()) {
        throw std::runtime_error("PleStore: no shard_<i>.trellis tensors in " + path_.string());
    }
    std::sort(shards.begin(), shards.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t i = 0; i < shards.size(); ++i) {
        if (shards[i].first != static_cast<int>(i)) {
            throw std::runtime_error("PleStore: n-gram shards are not numbered 0.." +
                                     std::to_string(shards.size() - 1));
        }
    }
    const StTensorInfo& first = *shards[0].second;
    if (first.dtype != StDtype::I16 || first.ndim != 2) {
        throw std::runtime_error("PleStore: n-gram shard must be 2-D I16");
    }
    if (first.shape[1] != 33) {
        throw std::runtime_error("PleStore: unsupported EXL3 n-gram ring words " +
                                 std::to_string(first.shape[1]) + " (expected 33, K=4, dim=128)");
    }
    exl3_shard_rows_ = first.shape[0];
    if (exl3_shard_rows_ == 0) {
        throw std::runtime_error("PleStore: n-gram shard has zero rows");
    }
    for (const auto& [index, info] : shards) {
        (void)index;
        if (info->dtype != StDtype::I16 || info->ndim != 2 ||
            info->shape[0] != exl3_shard_rows_ || info->shape[1] != first.shape[1]) {
            throw std::runtime_error("PleStore: n-gram shard shapes disagree");
        }
    }

    PleParams p;
    p.format      = PleFormat::EXL3_NGRAM;
    p.eos         = eos_override >= 0 ? eos_override : dims::kEosToken;
    p.row_bytes   = static_cast<std::int32_t>(first.shape[1] * 2);
    p.ring_words  = static_cast<std::int32_t>(first.shape[1]);
    p.ring_k      = 4;
    p.type        = GgmlType::IQ4_NL;  // unused for the EXL3 ring format
    p.total_rows  = static_cast<std::uint64_t>(shards.size()) * exl3_shard_rows_;
    p.weight_scale = 1.0f;

    const std::vector<std::int64_t> multipliers = read_i64("layer_multipliers");
    if (multipliers.size() != 3) {
        throw std::runtime_error("PleStore: layer_multipliers must have 3 entries");
    }
    std::copy(multipliers.begin(), multipliers.end(), p.multipliers);
    const std::vector<std::int64_t> sizes   = read_i64("head_vocab_sizes");
    const std::vector<std::int64_t> offsets = read_i64("head_offsets");
    if (sizes.size() != kNgramHeads || offsets.size() != kNgramHeads) {
        throw std::runtime_error("PleStore: head_* arrays must have 16 entries");
    }
    std::copy(sizes.begin(), sizes.end(), p.head_sizes);
    std::copy(offsets.begin(), offsets.end(), p.head_offsets);
    for (int h = 0; h < kNgramHeads; ++h) { require_range(p, h, p.head_offsets[h], p.head_sizes[h]); }

    const StTensorInfo* bias_info = find_aux("head_bias");
    if (bias_info == nullptr || bias_info->dtype != StDtype::F16 || bias_info->ndim != 2 ||
        bias_info->shape[0] != static_cast<std::uint64_t>(kNgramHeads) ||
        bias_info->shape[1] != static_cast<std::uint64_t>(dims::kPleHeadDim)) {
        throw std::runtime_error("PleStore: head_bias must be F16 [16][128]");
    }
    exl3_bias_.resize(static_cast<std::size_t>(kNgramHeads) * dims::kPleHeadDim);
    exl3_file_.read_tensor(*bias_info, exl3_bias_.data());

    const std::uint8_t* mapped = exl3_file_.mapped();
    if (mapped == nullptr) {
        throw std::runtime_error("PleStore: mmap failed for " + path_.string());
    }
    exl3_shards_.reserve(shards.size());
    exl3_shard_fileoff_.reserve(shards.size());
    for (const auto& [index, info] : shards) {
        (void)index;
        const std::uint64_t file_offset = exl3_file_.tensor_file_offset(*info);
        exl3_shards_.push_back(mapped + file_offset);
        exl3_shard_fileoff_.push_back(file_offset);
    }
    exl3_begin_offset_ = exl3_file_.data_offset();
    exl3_file_bytes_   = exl3_file_.file_size() - exl3_begin_offset_;
    base_              = mapped;
    params_            = p;
    spdlog::info("PLE EXL3 n-gram mapped: {} rows x {} B ({:.2f} GiB) in {} shards from {}",
                 params_.total_rows, params_.row_bytes,
                 double(table_bytes()) / double(1ull << 30), exl3_shards_.size(), path_.string());
}

void PleStore::bind(const GgufFile& engram, const GgufFile& metadata, std::int32_t eos_override) {
    shard_ = &engram;
    path_  = engram.path();

    const TensorInfo* tensor = engram.find("per_layer_token_embd.weight");
    if (tensor == nullptr) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight is missing from " +
                                 path_.string());
    }
    params_ = PleParams::from_gguf(metadata, *tensor, eos_override);

    const std::uint8_t* base = engram.mapped();
    if (base == nullptr) {
        throw std::runtime_error("PleStore: MapViewOfFile failed for " + path_.string() +
                                 " (the 11.5 GB engram must be mapped, never uploaded)");
    }
    base_ = base + engram.data_offset() + tensor->offset;
    spdlog::info("PLE engram mapped: {} rows x {} B ({:.2f} GiB) from {}", params_.total_rows,
                 params_.row_bytes, double(table_bytes()) / double(1ull << 30), path_.string());
}

PleStore::~PleStore() {
    stop_prewarm();
    stop_gather_pool();
    release_host_mappings();
}

void PleStore::read_table(void* dst) const {
    if (params_.format == PleFormat::EXL3_NGRAM) {
        auto* out = static_cast<std::uint8_t*>(dst);
        const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
        const std::size_t bytes = std::size_t(exl3_shard_rows_) * row_bytes;
        for (const std::uint8_t* shard : exl3_shards_) {
            std::memcpy(out, shard, bytes);
            out += bytes;
        }
        return;
    }
    if (shard_ == nullptr) { throw std::logic_error("PleStore is not bound"); }
    const TensorInfo* tensor = shard_->find("per_layer_token_embd.weight");
    shard_->read_tensor(*tensor, dst);
}

const std::uint8_t* PleStore::row_ptr(std::uint64_t id) const noexcept {
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(params_.row_bytes);
    if (params_.format == PleFormat::EXL3_NGRAM) {
        const std::uint64_t shard = id / exl3_shard_rows_;
        const std::uint64_t local = id - shard * exl3_shard_rows_;
        return exl3_shards_[static_cast<std::size_t>(shard)] + local * row_bytes;
    }
    return base_ + id * row_bytes;
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    base_ = nullptr;
}

void PleStore::start_background_prewarm() {
    if (prewarm_thread_.joinable()) return;
    int force = -1;
    const char* env = std::getenv("QWR_PLE_PREWARM");
    if (env == nullptr) { env = std::getenv("QWENGINE_PLE_PREWARM"); }
    if (env != nullptr) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;
    if (force != 1 && params_.format == PleFormat::EXL3_NGRAM) {
        // EXL3 bulk gathers pread only the pages they touch, so streaming the whole table into
        // the page cache upfront just contends with the model load and the first gather
        // (measured: first-chunk gather 11-18 ms with prewarm vs 3 ms without). The GGUF
        // engram still gathers from the mmap, where prewarm avoids fault storms. Force with
        // QWR_PLE_PREWARM=1.
        spdlog::info("PLE page-cache prewarm skipped for EXL3 (pread gather); QWR_PLE_PREWARM=1 forces it");
        return;
    }

    const std::uint64_t need_bytes = table_bytes() + (8ull << 30);
    const std::uint64_t avail      = mem_available_bytes();
    if (force != 1 && avail != 0 && avail < need_bytes) {
        spdlog::info("PLE page-cache prewarm skipped (available {:.1f} GiB < {:.1f} GiB)",
                     double(avail) / double(1ull << 30), double(need_bytes) / double(1ull << 30));
        return;
    }

    const std::filesystem::path path = path_;
    const bool exl3                  = params_.format == PleFormat::EXL3_NGRAM;
    const std::uint64_t begin_offset = exl3 ? exl3_begin_offset_ : shard_->data_offset();
    const std::uint64_t total_bytes  = exl3 ? exl3_file_bytes_ : table_bytes();
    prewarm_stop_.store(false, std::memory_order_relaxed);
    // The table is ~10.7 GiB; one sequential reader takes longer than the model load and the first
    // prefill chunk then faults 8192 random pages. Eight parallel readers over 4 MiB chunks get
    // the whole table into the page cache at NVMe bandwidth before the first chunk.
    prewarm_thread_ = std::thread([this, path, begin_offset, total_bytes] {
        try {
            RandomAccessFile file(path);
#if !defined(_WIN32)
            (void)::posix_fadvise(
                static_cast<int>(reinterpret_cast<std::intptr_t>(file.native_handle())),
                static_cast<off_t>(begin_offset), static_cast<off_t>(total_bytes),
                POSIX_FADV_SEQUENTIAL);
#endif
            constexpr std::size_t kChunk = 4ull << 20;
            const std::uint64_t chunks   = (total_bytes + kChunk - 1) / kChunk;
            std::atomic<std::uint64_t> next{0};
            const unsigned hw = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
            auto worker = [&] {
                std::vector<std::uint8_t> buffer(kChunk);
                for (;;) {
                    const std::uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= chunks || prewarm_stop_.load(std::memory_order_relaxed)) return;
                    const std::size_t want = static_cast<std::size_t>(
                        std::min<std::uint64_t>(kChunk, total_bytes - i * kChunk));
                    file.read_at(buffer.data(), want, begin_offset + i * kChunk);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(hw);
            for (unsigned t = 0; t < hw; ++t) workers.emplace_back(worker);
            for (auto& t : workers) t.join();
        } catch (const std::exception& error) {
            spdlog::warn("PLE page-cache prewarm stopped: {}", error.what());
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this, w, count] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t* ids = nullptr;
                std::uint8_t* staging    = nullptr;
                std::size_t total        = 0;
                bool use_pread           = false;
                std::size_t job_workers  = 0;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen        = job_gen_;
                    ids         = job_ids_;
                    staging     = job_staging_;
                    total       = job_total_;
                    use_pread   = job_pread_;
                    job_workers = job_workers_;
                }
                const std::size_t active = job_workers != 0 ? job_workers : count;
                std::string err;
                if (w < active) {
                    const std::size_t begin = (total * w) / active;
                    const std::size_t end   = (total * (w + 1)) / active;
                    try {
                        if (use_pread) {
                            gather_slice_pread(ids, staging, begin, end);
                        } else {
                            gather_slice(ids, staging, begin, end);
                        }
                    } catch (const std::exception& e) {
                        err = e.what();
                    }
                }
                {
                    std::lock_guard lock(pool_mu_);
                    if (!err.empty() && job_error_.empty()) job_error_ = std::move(err);
                    if (--workers_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard lock(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void PleStore::gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                            std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
    const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
    for (std::size_t i = begin; i < pre_end; ++i) {
        const std::uint8_t* p = row_ptr(ids[i]);
        __builtin_prefetch(p, 0, 0);
        __builtin_prefetch(p + 64, 0, 0);
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (i + kPrefetchAhead < end) {
            const std::uint8_t* p = row_ptr(ids[i + kPrefetchAhead]);
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        std::memcpy(staging + i * row_bytes, row_ptr(ids[i]), row_bytes);
    }
}

void PleStore::gather_slice_pread(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                                  std::size_t end) const {
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
    for (std::size_t i = begin; i < end; ++i) {
        exl3_file_.read_at(exl3_row_file_offset(ids[i]), staging + i * row_bytes, row_bytes);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    if (base_ == nullptr) { throw std::logic_error("PLE engram is not mapped"); }
    constexpr int kStackMaxT    = 16;
    constexpr int kParallelMinT = 64;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids  = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
    // EXL3 bulk gathers go through pread instead of the mmap: a 512-token chunk faults ~8k
    // random pages, and fault-around turns each fault into a readahead-window disk read when
    // the pages are not resident yet (measured 3.3 s cold vs ~6 ms warm for the memcpy path).
    // pread copies from the page cache directly and reads exactly the pages the rows touch.
    // Small gathers (decode steps) keep the memcpy path: their PTEs are warm and 16 pread
    // syscalls would cost more than the copies. QWR_PLE_PREAD=0 forces the mmap path.
    //
    // Pread jobs run on at most QWR_PLE_PREAD_THREADS workers (default 2): this box's model
    // dir is compressed btrfs (zstd), where many threads issuing random reads serialize on
    // extent locks and re-decompress convoys (cold 8192-row gather: ~0.5 s at 2 threads vs
    // 7-38 s at 12). Warm, 2 threads cost ~6 ms vs ~3 ms for the full pool -- noise next to
    // the seconds-long GPU drain. Raise the knob on uncompressed filesystems.
    static const bool ple_pread_disabled = [] {
        const char* v = std::getenv("QWR_PLE_PREAD");
        return v != nullptr && std::strcmp(v, "0") == 0;
    }();
    static const std::size_t ple_pread_threads = [] {
        const char* v = std::getenv("QWR_PLE_PREAD_THREADS");
        const long parsed = v != nullptr ? std::strtol(v, nullptr, 10) : 2;
        return static_cast<std::size_t>(std::clamp<long>(parsed, 1, 64));
    }();
    const bool use_pread = !ple_pread_disabled && params_.format == PleFormat::EXL3_NGRAM &&
                           !exl3_shard_fileoff_.empty() && T >= 16;
#if defined(_WIN32)
    // Batch the random page-ins before the worker pool copies: faulting 8k rows one at a time was
    // the single largest non-GPU cost of a 512-token prefill chunk (10.6 ms). The syscall itself
    // costs ~1-3 ms, so it is only worth it for bulk (prefill) gathers; a 1-token decode step
    // reads 16 rows and must stay on the plain memcpy path.
    if (!use_pread && n >= 256) {
        static thread_local std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            ranges[i].VirtualAddress = const_cast<std::uint8_t*>(row_ptr(ids[i]));
            ranges[i].NumberOfBytes = row_bytes;
        }
        (void)PrefetchVirtualMemory(GetCurrentProcess(), static_cast<SIZE_T>(n), ranges.data(), 0);
    }
#endif
    if (T >= kParallelMinT) {
        ensure_gather_pool();
        {
            std::lock_guard lock(pool_mu_);
            job_ids_         = ids;
            job_staging_     = staging;
            job_total_       = n;
            job_pread_       = use_pread;
            job_workers_     = use_pread ? std::min(ple_pread_threads, workers_.size())
                                         : workers_.size();
            job_error_.clear();
            workers_pending_ = workers_.size();
            ++job_gen_;
        }
        pool_cv_.notify_all();
        std::unique_lock lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return workers_pending_ == 0; });
        if (!job_error_.empty()) {
            throw std::runtime_error("PleStore: pooled gather failed: " + job_error_);
        }
    } else if (use_pread) {
        gather_slice_pread(ids, staging, 0, n);
    } else if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* src = row_ptr(ids[i]);
            stack_ptrs[i]           = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * row_bytes, stack_ptrs[i], row_bytes);
        }
    } else {
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

} // namespace qwr::io
