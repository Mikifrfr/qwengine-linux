// Multi-shard Safetensors reader. See io/safetensors.h for the layout contract.
#include "io/safetensors.h"

#include <nlohmann/json.hpp>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace qwr::io {
namespace {

constexpr std::uint64_t kMaxHeaderBytes = 512ull << 20;  // sanity bound (real headers: <= 13 MB)

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("safetensors: " + what);
}

std::string path_name(const std::filesystem::path& p) {
    return p.filename().string();
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        fail(std::string("size overflow in ") + what);
    }
    return a * b;
}

// The safetensors table uses torch dtypes; keep the spelling list explicit so an unknown dtype
// fails at open time instead of silently producing a bogus element size.
StDtype dtype_from_json(const std::string& text) {
    const StDtype t = st_dtype_from_name(text);
    if (t == StDtype::Unknown) fail("unsupported dtype '" + text + "'");
    return t;
}

bool contains_any(const std::string& name, const std::vector<std::string>& needles) {
    for (const auto& n : needles) {
        if (!n.empty() && name.find(n) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

const char* st_dtype_name(StDtype dtype) noexcept {
    switch (dtype) {
    case StDtype::F64: return "F64";
    case StDtype::F32: return "F32";
    case StDtype::F16: return "F16";
    case StDtype::BF16: return "BF16";
    case StDtype::I64: return "I64";
    case StDtype::I32: return "I32";
    case StDtype::I16: return "I16";
    case StDtype::I8: return "I8";
    case StDtype::U64: return "U64";
    case StDtype::U32: return "U32";
    case StDtype::U16: return "U16";
    case StDtype::U8: return "U8";
    case StDtype::Bool: return "BOOL";
    case StDtype::F8_E4M3: return "F8_E4M3";
    case StDtype::F8_E5M2: return "F8_E5M2";
    case StDtype::Unknown: break;
    }
    return "UNKNOWN";
}

StDtype st_dtype_from_name(std::string_view name) noexcept {
    if (name == "F64") return StDtype::F64;
    if (name == "F32") return StDtype::F32;
    if (name == "F16") return StDtype::F16;
    if (name == "BF16") return StDtype::BF16;
    if (name == "I64") return StDtype::I64;
    if (name == "I32") return StDtype::I32;
    if (name == "I16") return StDtype::I16;
    if (name == "I8") return StDtype::I8;
    if (name == "U64") return StDtype::U64;
    if (name == "U32") return StDtype::U32;
    if (name == "U16") return StDtype::U16;
    if (name == "U8") return StDtype::U8;
    if (name == "BOOL") return StDtype::Bool;
    if (name == "F8_E4M3") return StDtype::F8_E4M3;
    if (name == "F8_E5M2") return StDtype::F8_E5M2;
    return StDtype::Unknown;
}

std::uint32_t st_dtype_size(StDtype dtype) {
    switch (dtype) {
    case StDtype::F64:
    case StDtype::I64:
    case StDtype::U64: return 8;
    case StDtype::F32:
    case StDtype::I32:
    case StDtype::U32: return 4;
    case StDtype::F16:
    case StDtype::BF16:
    case StDtype::I16:
    case StDtype::U16: return 2;
    case StDtype::I8:
    case StDtype::U8:
    case StDtype::Bool:
    case StDtype::F8_E4M3:
    case StDtype::F8_E5M2: return 1;
    case StDtype::Unknown: break;
    }
    fail(std::string("unknown dtype ") + st_dtype_name(dtype));
}

std::uint64_t StTensorInfo::elements() const noexcept {
    std::uint64_t n = 1;
    for (std::uint32_t i = 0; i < ndim; ++i) n *= shape[i];
    return n;
}

bool StTensorInfo::has_shape(std::initializer_list<std::uint64_t> want) const noexcept {
    if (want.size() != ndim) return false;
    std::uint32_t i = 0;
    for (std::uint64_t v : want) {
        if (shape[i++] != v) return false;
    }
    return true;
}

std::string StTensorInfo::shape_string() const {
    std::ostringstream out;
    out << '[';
    for (std::uint32_t i = 0; i < ndim; ++i) {
        if (i != 0) out << ", ";
        out << shape[i];
    }
    out << ']';
    return out.str();
}

// ------------------------------------------------------------------------------------------
// SafetensorsFile
// ------------------------------------------------------------------------------------------

struct SafetensorsFile::Mapping {
    const std::uint8_t* view = nullptr;
    std::uint64_t bytes      = 0;
#if defined(_WIN32)
    void* handle = nullptr;
    ~Mapping() {
        if (view != nullptr) { ::UnmapViewOfFile(view); }
        if (handle != nullptr) { ::CloseHandle(handle); }
    }
#else
    ~Mapping() {
        if (view != nullptr) {
            ::munmap(const_cast<std::uint8_t*>(view), static_cast<std::size_t>(bytes));
        }
    }
#endif
};

SafetensorsFile::SafetensorsFile() noexcept = default;
SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) { open(path); }
SafetensorsFile::~SafetensorsFile() = default;
SafetensorsFile::SafetensorsFile(SafetensorsFile&&) noexcept = default;
SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&&) noexcept = default;

void SafetensorsFile::close() noexcept {
    mapping_.reset();
    tensors_.clear();
    data_offset_        = 0;
    data_bytes_needed_  = 0;
    file_.close();
}

void SafetensorsFile::open(const std::filesystem::path& path) {
    close();
    file_.open(path);
    if (file_.size() < 8) fail("'" + path_name(path) + "' is smaller than the 8-byte header length");

    std::uint64_t header_bytes = 0;
    file_.read_at(&header_bytes, sizeof(header_bytes), 0);
    if (header_bytes == 0 || header_bytes > kMaxHeaderBytes) {
        fail("'" + path_name(path) + "' has an implausible header length " +
             std::to_string(header_bytes));
    }
    if (header_bytes + 8 > file_.size()) {
        fail("'" + path_name(path) + "' header length " + std::to_string(header_bytes) +
             " exceeds the file size " + std::to_string(file_.size()));
    }

    std::string json(static_cast<std::size_t>(header_bytes), '\0');
    file_.read_at(json.data(), json.size(), 8);

    nlohmann::json table;
    try {
        table = nlohmann::json::parse(json.begin(), json.end());
    } catch (const std::exception& e) {
        fail("'" + path_name(path) + "' header is not valid JSON: " + e.what());
    }
    if (!table.is_object()) fail("'" + path_name(path) + "' header is not a JSON object");

    data_offset_       = 8 + header_bytes;
    data_bytes_needed_ = 0;
    tensors_.reserve(table.size());

    for (auto it = table.begin(); it != table.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const nlohmann::json& v = it.value();
        if (!v.is_object()) fail("tensor '" + it.key() + "' is not an object");

        StTensorInfo info;
        info.name = it.key();
        info.dtype = dtype_from_json(v.value("dtype", std::string{}));

        const nlohmann::json& shape = v.at("shape");
        if (!shape.is_array() || shape.size() > 8) {
            fail("tensor '" + info.name + "' has an unsupported rank");
        }
        info.ndim = static_cast<std::uint32_t>(shape.size());
        for (std::uint32_t i = 0; i < info.ndim; ++i) {
            info.shape[i] = shape[i].get<std::uint64_t>();
        }

        const nlohmann::json& offs = v.at("data_offsets");
        if (!offs.is_array() || offs.size() != 2) {
            fail("tensor '" + info.name + "' has malformed data_offsets");
        }
        const std::uint64_t begin = offs[0].get<std::uint64_t>();
        const std::uint64_t end   = offs[1].get<std::uint64_t>();
        if (end < begin) fail("tensor '" + info.name + "' has data_offsets end < begin");

        const std::uint64_t expect =
            checked_mul(info.elements(), st_dtype_size(info.dtype), info.name.c_str());
        if (expect != end - begin) {
            fail("tensor '" + info.name + "' is " + std::to_string(end - begin) + " bytes but " +
                 info.shape_string() + " " + st_dtype_name(info.dtype) + " needs " +
                 std::to_string(expect));
        }
        info.offset = begin;
        info.bytes  = end - begin;
        data_bytes_needed_ = std::max(data_bytes_needed_, end);
        tensors_.push_back(std::move(info));
    }
}

const StTensorInfo* SafetensorsFile::find(std::string_view name) const noexcept {
    for (const auto& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

std::uint64_t SafetensorsFile::tensor_file_offset(const StTensorInfo& info) const {
    if (info.offset > data_bytes_needed_ || info.bytes > data_bytes_needed_ - info.offset) {
        fail("tensor '" + info.name + "' lies outside this file's data section");
    }
    return data_offset_ + info.offset;
}

void SafetensorsFile::read_at(std::uint64_t file_offset, void* dst, std::size_t bytes) const {
    if (bytes == 0) return;
    if (file_offset > file_.size() || bytes > file_.size() - file_offset) {
        fail("read of " + std::to_string(bytes) + " bytes at " + std::to_string(file_offset) +
             " exceeds '" + path_name(file_.path()) + "' (" + std::to_string(file_.size()) +
             " bytes; shard incomplete?)");
    }
    file_.read_at(dst, bytes, file_offset);
}

void SafetensorsFile::read_tensor(const StTensorInfo& info, void* dst) const {
    read_at(tensor_file_offset(info), dst, static_cast<std::size_t>(info.bytes));
}

const std::uint8_t* SafetensorsFile::mapped() const noexcept {
    if (mapping_ != nullptr) { return mapping_->view; }
    if (!file_.is_open() || file_.size() == 0) { return nullptr; }
    auto mapping = std::make_unique<Mapping>();
#if defined(_WIN32)
    HANDLE handle = ::CreateFileMappingW(static_cast<HANDLE>(file_.native_handle()), nullptr,
                                         PAGE_READONLY, 0, 0, nullptr);
    if (handle == nullptr) { return nullptr; }
    void* view = ::MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        ::CloseHandle(handle);
        return nullptr;
    }
    mapping->handle = handle;
    mapping->view   = static_cast<const std::uint8_t*>(view);
#else
    const int fd =
        static_cast<int>(reinterpret_cast<std::intptr_t>(file_.native_handle()));
    if (fd < 0) { return nullptr; }
    void* view = ::mmap(nullptr, static_cast<std::size_t>(file_.size()), PROT_READ, MAP_PRIVATE,
                        fd, 0);
    if (view == MAP_FAILED) { return nullptr; }
    mapping->view = static_cast<const std::uint8_t*>(view);
#endif
    mapping->bytes = file_.size();
    mapping_       = std::move(mapping);
    return mapping_->view;
}

std::uint64_t SafetensorsFile::mapped_bytes() const noexcept {
    return mapping_ == nullptr ? 0 : mapping_->bytes;
}

// ------------------------------------------------------------------------------------------
// SafetensorsSet
// ------------------------------------------------------------------------------------------

const SafetensorsFile& SafetensorsSet::shard(int i) const {
    if (i < 0 || static_cast<std::size_t>(i) >= shards_.size()) {
        fail("shard index " + std::to_string(i) + " out of range");
    }
    return shards_[static_cast<std::size_t>(i)];
}

SafetensorsFile& SafetensorsSet::shard(int i) {
    return const_cast<SafetensorsFile&>(static_cast<const SafetensorsSet&>(*this).shard(i));
}

const StTensorInfo* SafetensorsSet::find(std::string_view name) const noexcept {
    const auto it = lookup_.find(std::string(name));
    if (it == lookup_.end()) return nullptr;
    return &all_[it->second];
}

void SafetensorsSet::add_index_entries(
    std::vector<std::pair<std::string, std::string>> entries) {
    index_entries_ = std::move(entries);
}

void SafetensorsSet::add(std::filesystem::path path) {
    SafetensorsFile file;
    try {
        file.open(path);
    } catch (const std::exception& e) {
        incomplete_.push_back(path_name(path) + " (" + e.what() + ")");
        return;
    }
    if (!file.complete()) {
        incomplete_.push_back(
            path_name(path) + " (header needs " +
            std::to_string(file.data_offset() + file.data_bytes_needed()) + " bytes, have " +
            std::to_string(file.file_size()) + ")");
        return;
    }

    const int index = static_cast<int>(shards_.size());
    const auto& tensors = file.tensors();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        StTensorInfo info = tensors[i];
        info.shard        = index;
        // Index-listed shards are opened first, so their tensors win over sidecar duplicates.
        if (lookup_.find(info.name) == lookup_.end()) {
            lookup_.emplace(info.name, all_.size());
            all_.push_back(std::move(info));
        }
    }
    shards_.push_back(std::move(file));
}

void SafetensorsSet::rebuild_index() { index_ready_ = true; }

SafetensorsSet SafetensorsSet::open_files(const std::vector<std::filesystem::path>& paths) {
    SafetensorsSet set;
    for (const auto& p : paths) set.add(p);
    set.rebuild_index();
    return set;
}

SafetensorsSet SafetensorsSet::open_index(const std::filesystem::path& index_path) {
    std::ifstream in(index_path, std::ios::binary);
    if (!in) fail("cannot open index '" + index_path.string() + "'");
    nlohmann::json index;
    try {
        in >> index;
    } catch (const std::exception& e) {
        fail("index '" + index_path.filename().string() + "' is not valid JSON: " + e.what());
    }
    if (!index.is_object() || !index.contains("weight_map") || !index["weight_map"].is_object()) {
        fail("index '" + index_path.filename().string() + "' has no weight_map object");
    }

    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(index["weight_map"].size());
    for (auto it = index["weight_map"].begin(); it != index["weight_map"].end(); ++it) {
        if (!it.value().is_string()) fail("index weight_map entry '" + it.key() + "' is not a string");
        entries.emplace_back(it.key(), it.value().get<std::string>());
    }

    SafetensorsSet set;
    set.dir_ = index_path.parent_path();
    set.add_index_entries(std::move(entries));

    std::unordered_set<std::string> listed;
    for (const auto& [name, file] : set.index_entries_) {
        static_cast<void>(name);
        listed.insert(file);
    }
    std::vector<std::string> files(listed.begin(), listed.end());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        const std::filesystem::path p = set.dir_ / f;
        if (std::filesystem::exists(p)) {
            set.add(p);
        } else {
            set.missing_.push_back(f);
        }
    }

    // Sidecars (e.g. layer0_hc_norm.safetensors) are not in the index; open every remaining file.
    std::vector<std::filesystem::path> extras;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(set.dir_, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".safetensors") continue;
        const std::string name = entry.path().filename().string();
        if (listed.count(name) != 0) continue;
        extras.push_back(entry.path());
    }
    std::sort(extras.begin(), extras.end());
    for (const auto& p : extras) set.add(p);

    set.rebuild_index();
    return set;
}

SafetensorsSet SafetensorsSet::open_dir(const std::filesystem::path& dir,
                                        std::string_view index_name) {
    const std::filesystem::path index = dir / std::filesystem::path(std::string(index_name));
    if (std::filesystem::exists(index)) return open_index(index);

    SafetensorsSet set;
    set.dir_ = dir;
    const std::filesystem::path single = dir / "model.safetensors";
    if (std::filesystem::exists(single)) {
        set.add(single);
        set.rebuild_index();
        return set;
    }

    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto& p : files) set.add(p);
    set.rebuild_index();
    return set;
}

void SafetensorsSet::read_tensor(const StTensorInfo& info, void* dst) const {
    if (info.shard < 0) fail("tensor '" + info.name + "' is not bound to a shard");
    shard(info.shard).read_tensor(info, dst);
}

void SafetensorsSet::read_at(int shard_index, std::uint64_t file_offset, void* dst,
                             std::size_t bytes) const {
    shard(shard_index).read_at(file_offset, dst, bytes);
}

std::vector<std::string> SafetensorsSet::missing_tensors(
    const std::vector<std::string>& skip_substrings) const {
    std::vector<std::string> missing;
    for (const auto& [name, file] : index_entries_) {
        static_cast<void>(file);
        if (contains_any(name, skip_substrings)) continue;
        if (lookup_.find(name) == lookup_.end()) missing.push_back(name);
    }
    return missing;
}

void SafetensorsSet::require_complete(const std::vector<std::string>& skip_substrings) const {
    const auto absent = missing_tensors(skip_substrings);
    if (absent.empty()) return;

    std::string what = "checkpoint is incomplete: " + std::to_string(absent.size()) +
                       " required tensor(s) are not in any opened shard";
    if (!missing_.empty()) {
        what += "; missing shard file(s):";
        for (std::size_t i = 0; i < missing_.size() && i < 8; ++i) what += " " + missing_[i];
    }
    if (!incomplete_.empty()) {
        what += "; incomplete shard(s):";
        for (std::size_t i = 0; i < incomplete_.size() && i < 8; ++i) {
            what += " " + incomplete_[i];
        }
    }
    what += ". First missing tensors:";
    for (std::size_t i = 0; i < absent.size() && i < 16; ++i) what += "\n  " + absent[i];
    if (absent.size() > 16) what += "\n  ...";
    fail(what);
}

}  // namespace qwr::io
