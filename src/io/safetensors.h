#pragma once

// Multi-shard Safetensors reader (Hugging Face `model.safetensors.index.json` layout).
//
// A safetensors file is `[u64 LE header length][JSON tensor table][data]`. The table maps a
// tensor name to `{dtype, shape, data_offsets:[begin,end)}` where the offsets are relative to the
// start of the data section (8 + header length). We parse the table with nlohmann/json and read
// payloads through the Win32 positional-I/O wrapper in `io/pread_win.h` (no mmap, no file-pointer
// state, safe from many threads).
//
// A `SafetensorsSet` opens every usable `*.safetensors` of a model directory: first the shards the
// index points at, then any extra sidecar file. Shards the index lists but that are absent or still
// downloading are skipped, which is what lets a 16 GB EXL3 checkpoint work with only shards 10..13
// plus the 32 KB `layer0_hc_norm.safetensors` sidecar: the PLE `ngram_embedding` shards 1..9 are
// never needed, and the one non-ngram tensor they carry is supplied by the sidecar.
//
// All sizes are bytes; `StTensorInfo::shape` keeps the safetensors/torch order (`shape[0]` is the
// outermost dimension, i.e. the output rows of an `nn.Linear` weight).

#include "io/pread_win.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwr::io {

enum class StDtype : std::uint8_t {
    F64 = 0,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    F8_E4M3,
    F8_E5M2,
    Unknown,
};

[[nodiscard]] const char* st_dtype_name(StDtype dtype) noexcept;
[[nodiscard]] StDtype st_dtype_from_name(std::string_view name) noexcept;
// Bytes per element. Throws std::runtime_error for Unknown.
[[nodiscard]] std::uint32_t st_dtype_size(StDtype dtype);

struct StTensorInfo {
    std::string name;
    StDtype dtype          = StDtype::Unknown;
    std::uint32_t ndim     = 0;
    std::uint64_t shape[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    std::uint64_t offset   = 0;  // from the start of this file's data section
    std::uint64_t bytes    = 0;
    int shard              = -1;  // index into SafetensorsSet

    [[nodiscard]] std::uint64_t elements() const noexcept;
    [[nodiscard]] bool has_shape(std::initializer_list<std::uint64_t> want) const noexcept;
    [[nodiscard]] std::string shape_string() const;
};

// One tensors file. Header parsing validates every entry against the actual file size; reads are
// positional and thread-safe.
class SafetensorsFile {
public:
    SafetensorsFile() noexcept;
    explicit SafetensorsFile(const std::filesystem::path& path);
    ~SafetensorsFile();

    SafetensorsFile(SafetensorsFile&&) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&&) noexcept;
    SafetensorsFile(const SafetensorsFile&)            = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    void open(const std::filesystem::path& path);
    void close() noexcept;
    [[nodiscard]] bool is_open() const noexcept { return file_.is_open(); }

    [[nodiscard]] const std::vector<StTensorInfo>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const StTensorInfo* find(std::string_view name) const noexcept;
    [[nodiscard]] std::uint64_t data_offset() const noexcept { return data_offset_; }
    [[nodiscard]] std::uint64_t file_size() const noexcept { return file_.size(); }
    // Bytes the data section must hold to cover every tensor in the header.
    [[nodiscard]] std::uint64_t data_bytes_needed() const noexcept { return data_bytes_needed_; }
    [[nodiscard]] bool complete() const noexcept {
        return is_open() && file_.size() >= data_offset_ + data_bytes_needed_;
    }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_.path(); }

    // Absolute file offset of info.offset inside this file.
    [[nodiscard]] std::uint64_t tensor_file_offset(const StTensorInfo& info) const;
    // Synchronous positional reads. Throw on range/OS errors.
    void read_at(std::uint64_t file_offset, void* dst, std::size_t bytes) const;
    void read_tensor(const StTensorInfo& info, void* dst) const;

    // Zero-copy read-only view of the whole file (lazily mapped). nullptr if mapping fails.
    [[nodiscard]] const std::uint8_t* mapped() const noexcept;
    [[nodiscard]] std::uint64_t mapped_bytes() const noexcept;

private:
    struct Mapping;

    RandomAccessFile file_;
    std::vector<StTensorInfo> tensors_;
    std::uint64_t data_offset_      = 0;
    std::uint64_t data_bytes_needed_ = 0;
    mutable std::unique_ptr<Mapping> mapping_;
};

// A model directory (index + main shards + sidecars) or an explicit list of shards.
class SafetensorsSet {
public:
    SafetensorsSet() = default;

    // Reads `index_name` when present and opens every shard it lists that exists, plus every other
    // `*.safetensors` file in `dir` (sidecars). Without an index, opens `model.safetensors`, or all
    // `*.safetensors` files sorted by name.
    static SafetensorsSet open_dir(const std::filesystem::path& dir,
                                   std::string_view index_name = "model.safetensors.index.json");
    static SafetensorsSet open_index(const std::filesystem::path& index_path);
    static SafetensorsSet open_files(const std::vector<std::filesystem::path>& paths);

    [[nodiscard]] bool empty() const noexcept { return shards_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return shards_.size(); }
    const SafetensorsFile& shard(int i) const;
    SafetensorsFile& shard(int i);
    [[nodiscard]] const std::vector<SafetensorsFile>& shards() const noexcept { return shards_; }

    [[nodiscard]] const StTensorInfo* find(std::string_view name) const noexcept;
    [[nodiscard]] const std::vector<StTensorInfo>& all() const noexcept { return all_; }
    [[nodiscard]] std::size_t tensor_count() const noexcept { return all_.size(); }

    void read_tensor(const StTensorInfo& info, void* dst) const;
    void read_at(int shard_index, std::uint64_t file_offset, void* dst, std::size_t bytes) const;

    // Files the index lists but that do not exist / are still downloading.
    [[nodiscard]] const std::vector<std::string>& missing_shards() const noexcept {
        return missing_;
    }
    [[nodiscard]] const std::vector<std::string>& incomplete_shards() const noexcept {
        return incomplete_;
    }
    // Tensors whose names are listed in the index but that no opened shard provides, skipping names
    // containing any of `skip_substrings` (e.g. "ngram_embedding"). Empty when the set is usable.
    [[nodiscard]] std::vector<std::string> missing_tensors(
        const std::vector<std::string>& skip_substrings = {}) const;
    // Throws std::runtime_error listing up to 16 missing tensors and the shard diagnostics.
    void require_complete(const std::vector<std::string>& skip_substrings = {}) const;

    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return dir_; }

    void add(std::filesystem::path path);
    void add_index_entries(std::vector<std::pair<std::string, std::string>> entries);
    void rebuild_index();

private:
    std::vector<SafetensorsFile> shards_;
    std::vector<StTensorInfo> all_;
    // name -> index into all_ (all_ entries carry the set shard index; shard file entries do not).
    std::unordered_map<std::string, std::size_t> lookup_;
    std::vector<std::pair<std::string, std::string>> index_entries_;  // name -> shard filename
    std::vector<std::string> missing_;
    std::vector<std::string> incomplete_;
    std::filesystem::path dir_;
    bool index_ready_ = false;
};

}  // namespace qwr::io
