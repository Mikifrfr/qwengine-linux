#pragma once

// GGUF v3 reader (Q4 blueprint §2.3.1, frozen interface). Reads the header and tensor table of a
// llama.cpp GGUF, exposes typed metadata, positional tensor reads (overlapped Win32 pread), and a
// zero-copy whole-file view (CreateFileMappingW / MapViewOfFile) used for the 11.5 GB PLE engram.
//
// There is no quantized-tensor decoding here: the GGUF blocks ARE the compute format.

#include "io/pread_win.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qwr::io {

// ggml tensor types present in our models (and the rest of the ggml enum for completeness).
enum class GgmlType : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, BF16 = 30,
};

struct TypeTraits {
    const char* name;
    std::uint32_t block;   // values per block (ggml blck_size)
    std::uint32_t bytes;   // bytes per block  (ggml type_size)
};

// Throws std::runtime_error for a type this build does not know.
const TypeTraits& type_traits(GgmlType type);
[[nodiscard]] bool is_known_type(std::uint32_t type) noexcept;
[[nodiscard]] const char* type_name(GgmlType type) noexcept;

// ggml's exact rule: (ne0 / block) * ne1 * ne2 * ne3 * bytes. Throws when ne0 % block != 0.
std::uint64_t tensor_bytes(GgmlType type, const std::uint64_t ne[4]);
[[nodiscard]] std::uint64_t tensor_elements(const std::uint64_t ne[4]);

struct TensorInfo {
    std::string name;
    GgmlType type        = GgmlType::F32;
    std::uint32_t ndim   = 0;
    std::uint64_t ne[4]  = {1, 1, 1, 1};   // ne[0] = innermost (ggml convention)
    std::uint64_t offset = 0;              // from the start of this file's data section
    std::uint64_t bytes  = 0;
    int shard            = 0;              // split.no, or the index within a GgufSet
};

// One GGUF metadata value. Arrays keep their element kind and a compact typed vector.
struct MetaValue {
    enum class Kind : std::uint8_t {
        U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7,
        String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
    };

    Kind kind = Kind::U32;
    std::uint64_t u = 0;
    std::int64_t i  = 0;
    double f        = 0.0;
    bool b          = false;
    std::string s;

    // Array payload (exactly one vector is populated).
    Kind elem = Kind::U32;
    std::vector<std::int64_t> ints;
    std::vector<double> floats;
    std::vector<std::string> strings;

    [[nodiscard]] bool is_array() const noexcept { return kind == Kind::Array; }
    [[nodiscard]] std::uint64_t count() const noexcept;
};

class GgufFile {
public:
    static GgufFile open(const std::filesystem::path& path);   // throws std::runtime_error
    ~GgufFile();
    GgufFile(GgufFile&&) noexcept;
    GgufFile& operator=(GgufFile&&) noexcept;
    GgufFile(const GgufFile&)            = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // ---- tensor table ----------------------------------------------------------------
    [[nodiscard]] const std::vector<TensorInfo>& tensors() const noexcept;
    [[nodiscard]] const TensorInfo* find(std::string_view name) const noexcept;
    [[nodiscard]] std::uint64_t data_offset() const noexcept;  // absolute offset of tensor 0
    [[nodiscard]] std::uint64_t data_bytes() const noexcept;   // sum of all tensor bytes
    [[nodiscard]] std::uint64_t file_size() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;

    // ---- metadata --------------------------------------------------------------------
    [[nodiscard]] std::uint32_t version() const noexcept;
    [[nodiscard]] std::uint32_t alignment() const noexcept;
    [[nodiscard]] std::uint64_t raw_header_end() const noexcept;  // unaligned end of tensor infos
    [[nodiscard]] bool has(std::string_view key) const noexcept;
    [[nodiscard]] const MetaValue* meta(std::string_view key) const noexcept;
    [[nodiscard]] const std::vector<std::pair<std::string, MetaValue>>& metadata() const noexcept;

    std::int64_t get_i(std::string_view key, std::int64_t def) const;
    double       get_f(std::string_view key, double def) const;
    std::string  get_str(std::string_view key, std::string_view def = {}) const;
    bool         get_bool(std::string_view key, bool def) const;
    std::vector<std::int64_t> get_iarr(std::string_view key) const;   // throws when missing
    std::vector<double>       get_farr(std::string_view key) const;
    std::vector<std::string>  get_strarr(std::string_view key) const;

    // ---- reads -----------------------------------------------------------------------
    // Synchronous positional read of raw bytes at an absolute file offset.
    void read_at(std::uint64_t file_offset, void* dst, std::size_t bytes) const;
    // Reads a tensor's bytes (data_offset + tensor.offset) into `dst`.
    void read_tensor(const TensorInfo& tensor, void* dst) const;

    // Zero-copy host view of the whole file (Win32 CreateFileMappingW / MapViewOfFile).
    // Lazily created on first call; returns nullptr if mapping fails.
    const std::uint8_t* mapped() const noexcept;
    std::uint64_t mapped_bytes() const noexcept;

    // Shard identity from metadata (split.no / split.count); (0, 1) for an unsplit file.
    [[nodiscard]] int split_no() const noexcept;
    [[nodiscard]] int split_count() const noexcept;

private:
    struct Impl;
    explicit GgufFile(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// A split GGUF (this model: shard 1 of 2 plus the separate engram shard). Resolves a name across
// shards and hands out zero-copy pointers into the mapped files.
class GgufSet {
public:
    GgufSet() = default;

    // Opens every `stem*.gguf` in `dir` sorted by filename (llama.cpp split naming).
    static GgufSet open_dir(const std::filesystem::path& dir, std::string_view stem);
    static GgufSet open_files(const std::vector<std::filesystem::path>& paths);
    static GgufSet open(const std::filesystem::path& path);

    [[nodiscard]] bool empty() const noexcept { return shards_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return shards_.size(); }
    const GgufFile& shard(int i) const;
    GgufFile& shard(int i);

    // Walks the shards in order; returns the first match.
    [[nodiscard]] const TensorInfo* find(std::string_view name) const;
    [[nodiscard]] const TensorInfo* find_with_shard(std::string_view name, int* shard) const;

    // mapped base + shard data_offset + tensor.offset, or nullptr when the shard cannot be mapped.
    // `tensor.shard` must be a GgufSet index, i.e. the TensorInfo must come from find()/all()
    // (GgufFile::tensors() entries carry split.no, which is only equal for in-order dirs).
    const std::uint8_t* data(const TensorInfo& tensor) const;

    // Every tensor across every shard, with TensorInfo::shard rewritten to the set index.
    [[nodiscard]] const std::vector<TensorInfo>& all() const;
    [[nodiscard]] std::uint64_t total_data_bytes() const;

    void add(std::filesystem::path path);
    [[nodiscard]] const std::vector<GgufFile>& shards() const noexcept { return shards_; }

private:
    std::vector<GgufFile> shards_;
    mutable std::vector<TensorInfo> all_;
    mutable bool all_ready_ = false;
};

} // namespace qwr::io
