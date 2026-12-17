#include "io/gguf.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace qwr::io {
namespace {

constexpr char kMagic[4] = {'G', 'G', 'U', 'F'};
constexpr std::uint32_t kSupportedVersion = 3;

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0) { alignment = 32; }
    const std::uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

#if defined(_WIN32)
std::string win32_error(DWORD code) {
    char buffer[256] = {};
    const DWORD n = ::FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, code, 0, buffer, sizeof(buffer), nullptr);
    if (n == 0) { return "error " + std::to_string(code); }
    std::string text(buffer, n);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) { text.pop_back(); }
    return text;
}
#endif

// Buffered forward reader over a RandomAccessFile. The shard-1 header is ~11 MB, so reading it a
// byte at a time through ReadFile would be needlessly slow.
class ByteReader {
public:
    explicit ByteReader(const RandomAccessFile& file) : file_(file) { buffer_.resize(4u << 20); }

    [[nodiscard]] std::uint64_t tell() const noexcept { return buffer_start_ + pos_; }

    void read(void* dst, std::size_t bytes) {
        auto* out = static_cast<std::uint8_t*>(dst);
        while (bytes > 0) {
            if (pos_ < length_) {
                const std::size_t take = std::min(bytes, length_ - pos_);
                std::memcpy(out, buffer_.data() + pos_, take);
                pos_ += take;
                out += take;
                bytes -= take;
            } else if (bytes >= buffer_.size()) {
                file_.read_at(out, bytes, buffer_start_ + length_);
                buffer_start_ += length_ + bytes;
                pos_ = 0;
                length_ = 0;
                return;
            } else {
                refill();
            }
        }
    }

    template <class T>
    T pod() {
        T value{};
        read(&value, sizeof(T));
        return value;
    }

    std::string string(std::size_t max_bytes = 64u << 20) {
        const std::uint64_t n = pod<std::uint64_t>();
        if (n > max_bytes) {
            throw std::runtime_error("GGUF string length " + std::to_string(n) +
                                     " exceeds the sanity limit");
        }
        std::string out(static_cast<std::size_t>(n), '\0');
        if (n != 0) { read(out.data(), static_cast<std::size_t>(n)); }
        return out;
    }

private:
    void refill() {
        // Fold the unread tail to the front, then top the buffer up from the file.
        const std::size_t remaining = length_ - pos_;
        if (remaining != 0 && pos_ != 0) {
            std::memmove(buffer_.data(), buffer_.data() + pos_, remaining);
        }
        buffer_start_ += pos_;
        pos_    = 0;
        length_ = remaining;
        const std::uint64_t available = file_.size() - buffer_start_;
        const std::size_t want = static_cast<std::size_t>(
            std::min<std::uint64_t>(buffer_.size() - length_, available - length_));
        if (want == 0) { throw std::runtime_error("unexpected EOF in GGUF header"); }
        file_.read_at(buffer_.data() + length_, want, buffer_start_ + length_);
        length_ += want;
    }

    const RandomAccessFile& file_;
    std::vector<std::uint8_t> buffer_;
    std::uint64_t buffer_start_ = 0;
    std::size_t pos_            = 0;
    std::size_t length_         = 0;
};

MetaValue::Kind kind_from_u32(std::uint32_t value) {
    if (value > 12) { throw std::runtime_error("GGUF metadata value kind " + std::to_string(value)); }
    return static_cast<MetaValue::Kind>(value);
}

bool is_integer_kind(MetaValue::Kind kind) {
    switch (kind) {
    case MetaValue::Kind::U8:
    case MetaValue::Kind::I8:
    case MetaValue::Kind::U16:
    case MetaValue::Kind::I16:
    case MetaValue::Kind::U32:
    case MetaValue::Kind::I32:
    case MetaValue::Kind::U64:
    case MetaValue::Kind::I64:
    case MetaValue::Kind::Bool:
        return true;
    default:
        return false;
    }
}

bool is_float_kind(MetaValue::Kind kind) {
    return kind == MetaValue::Kind::F32 || kind == MetaValue::Kind::F64;
}

MetaValue read_value(ByteReader& reader, MetaValue::Kind kind, int depth);

MetaValue read_array(ByteReader& reader, int depth) {
    MetaValue value;
    value.kind = MetaValue::Kind::Array;
    value.elem = kind_from_u32(reader.pod<std::uint32_t>());
    const std::uint64_t count = reader.pod<std::uint64_t>();
    // 256M entries is far beyond any real GGUF (tokens = 248,320) and catches corrupt files.
    if (count > (1ull << 28)) {
        throw std::runtime_error("GGUF array length " + std::to_string(count) + " is implausible");
    }
    if (value.elem == MetaValue::Kind::Array) {
        throw std::runtime_error("nested GGUF metadata arrays are not supported");
    }
    if (is_integer_kind(value.elem)) {
        value.ints.reserve(static_cast<std::size_t>(count));
    } else if (is_float_kind(value.elem)) {
        value.floats.reserve(static_cast<std::size_t>(count));
    } else if (value.elem == MetaValue::Kind::String) {
        value.strings.reserve(static_cast<std::size_t>(count));
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        MetaValue item = read_value(reader, value.elem, depth + 1);
        if (value.elem == MetaValue::Kind::String) {
            value.strings.push_back(std::move(item.s));
        } else if (is_float_kind(value.elem)) {
            value.floats.push_back(item.f);
        } else {
            value.ints.push_back(item.i);
        }
    }
    return value;
}

MetaValue read_value(ByteReader& reader, MetaValue::Kind kind, int depth) {
    if (depth > 8) { throw std::runtime_error("GGUF metadata nesting is too deep"); }
    if (kind == MetaValue::Kind::Array) { return read_array(reader, depth); }

    MetaValue value;
    value.kind = kind;
    switch (kind) {
    case MetaValue::Kind::U8:
        value.u = reader.pod<std::uint8_t>();
        value.i = static_cast<std::int64_t>(value.u);
        break;
    case MetaValue::Kind::I8:
        value.i = reader.pod<std::int8_t>();
        value.u = static_cast<std::uint64_t>(value.i);
        break;
    case MetaValue::Kind::U16:
        value.u = reader.pod<std::uint16_t>();
        value.i = static_cast<std::int64_t>(value.u);
        break;
    case MetaValue::Kind::I16:
        value.i = reader.pod<std::int16_t>();
        value.u = static_cast<std::uint64_t>(value.i);
        break;
    case MetaValue::Kind::U32:
        value.u = reader.pod<std::uint32_t>();
        value.i = static_cast<std::int64_t>(value.u);
        break;
    case MetaValue::Kind::I32:
        value.i = reader.pod<std::int32_t>();
        value.u = static_cast<std::uint64_t>(value.i);
        break;
    case MetaValue::Kind::F32:
        value.f = reader.pod<float>();
        break;
    case MetaValue::Kind::Bool:
        value.b = reader.pod<std::uint8_t>() != 0;
        value.i = value.b ? 1 : 0;
        value.u = static_cast<std::uint64_t>(value.i);
        break;
    case MetaValue::Kind::String:
        value.s = reader.string();
        break;
    case MetaValue::Kind::U64:
        value.u = reader.pod<std::uint64_t>();
        value.i = static_cast<std::int64_t>(value.u);
        break;
    case MetaValue::Kind::I64:
        value.i = reader.pod<std::int64_t>();
        value.u = static_cast<std::uint64_t>(value.i);
        break;
    case MetaValue::Kind::F64:
        value.f = reader.pod<double>();
        break;
    case MetaValue::Kind::Array:
        break;  // handled above
    }
    return value;
}

// ---------------------------------------------------------------------------------------------
// ggml block-size table
// ---------------------------------------------------------------------------------------------
struct TraitsEntry {
    GgmlType type;
    TypeTraits traits;
};

constexpr TraitsEntry kTraits[] = {
    {GgmlType::F32, {"F32", 1, 4}},
    {GgmlType::F16, {"F16", 1, 2}},
    {GgmlType::Q4_0, {"Q4_0", 32, 18}},
    {GgmlType::Q4_1, {"Q4_1", 32, 20}},
    {GgmlType::Q5_0, {"Q5_0", 32, 22}},
    {GgmlType::Q5_1, {"Q5_1", 32, 24}},
    {GgmlType::Q8_0, {"Q8_0", 32, 34}},
    {GgmlType::Q8_1, {"Q8_1", 32, 36}},
    {GgmlType::Q2_K, {"Q2_K", 256, 84}},
    {GgmlType::Q3_K, {"Q3_K", 256, 110}},
    {GgmlType::Q4_K, {"Q4_K", 256, 144}},
    {GgmlType::Q5_K, {"Q5_K", 256, 176}},
    {GgmlType::Q6_K, {"Q6_K", 256, 210}},
    {GgmlType::Q8_K, {"Q8_K", 256, 292}},
    {GgmlType::IQ2_XXS, {"IQ2_XXS", 256, 66}},
    {GgmlType::IQ2_XS, {"IQ2_XS", 256, 74}},
    {GgmlType::IQ3_XXS, {"IQ3_XXS", 256, 98}},
    {GgmlType::IQ1_S, {"IQ1_S", 256, 50}},
    {GgmlType::IQ4_NL, {"IQ4_NL", 32, 18}},
    {GgmlType::IQ3_S, {"IQ3_S", 256, 110}},
    {GgmlType::IQ2_S, {"IQ2_S", 256, 82}},
    {GgmlType::IQ4_XS, {"IQ4_XS", 256, 136}},
    {GgmlType::BF16, {"BF16", 1, 2}},
};

const TraitsEntry* find_traits(std::uint32_t type) noexcept {
    for (const TraitsEntry& entry : kTraits) {
        if (static_cast<std::uint32_t>(entry.type) == type) { return &entry; }
    }
    return nullptr;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Type helpers
// ---------------------------------------------------------------------------------------------

const TypeTraits& type_traits(GgmlType type) {
    if (const TraitsEntry* entry = find_traits(static_cast<std::uint32_t>(type)); entry != nullptr) {
        return entry->traits;
    }
    throw std::runtime_error("unknown ggml type " +
                             std::to_string(static_cast<std::uint32_t>(type)));
}

bool is_known_type(std::uint32_t type) noexcept { return find_traits(type) != nullptr; }

const char* type_name(GgmlType type) noexcept {
    if (const TraitsEntry* entry = find_traits(static_cast<std::uint32_t>(type)); entry != nullptr) {
        return entry->traits.name;
    }
    return "UNKNOWN";
}

std::uint64_t tensor_elements(const std::uint64_t ne[4]) {
    std::uint64_t total = 1;
    for (int i = 0; i < 4; ++i) {
        if (ne[i] == 0) { return 0; }
        if (total > std::numeric_limits<std::uint64_t>::max() / ne[i]) {
            throw std::overflow_error("tensor element count overflows uint64");
        }
        total *= ne[i];
    }
    return total;
}

std::uint64_t tensor_bytes(GgmlType type, const std::uint64_t ne[4]) {
    const TypeTraits& traits = type_traits(type);
    if (ne[0] % traits.block != 0) {
        throw std::runtime_error(std::string("tensor ne0 ") + std::to_string(ne[0]) +
                                 " is not a multiple of the " + traits.name + " block size " +
                                 std::to_string(traits.block));
    }
    const std::uint64_t row_blocks = ne[0] / traits.block;
    std::uint64_t total = row_blocks;
    for (int i = 1; i < 4; ++i) {
        if (ne[i] == 0) { return 0; }
        if (total > std::numeric_limits<std::uint64_t>::max() / ne[i]) {
            throw std::overflow_error("tensor byte size overflows uint64");
        }
        total *= ne[i];
    }
    if (total > std::numeric_limits<std::uint64_t>::max() / traits.bytes) {
        throw std::overflow_error("tensor byte size overflows uint64");
    }
    return total * traits.bytes;
}

std::uint64_t MetaValue::count() const noexcept {
    if (kind != Kind::Array) { return 1; }
    return static_cast<std::uint64_t>(std::max({ints.size(), floats.size(), strings.size()}));
}

// ---------------------------------------------------------------------------------------------
// GgufFile
// ---------------------------------------------------------------------------------------------

struct GgufFile::Impl {
    RandomAccessFile file;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, std::size_t> tensor_index;
    std::vector<std::pair<std::string, MetaValue>> metadata;
    std::unordered_map<std::string, std::size_t> metadata_index;

    std::uint32_t version         = 0;
    std::uint32_t alignment       = 32;
    std::uint64_t raw_header_end  = 0;
    std::uint64_t data_offset     = 0;
    std::uint64_t data_bytes      = 0;
    int split_no                  = 0;
    int split_count               = 1;

#if defined(_WIN32)
    mutable HANDLE mapping        = nullptr;
#endif
    mutable const std::uint8_t* view = nullptr;
    mutable std::uint64_t view_bytes = 0;

    ~Impl() {
#if defined(_WIN32)
        if (view != nullptr) { ::UnmapViewOfFile(view); }
        if (mapping != nullptr) { ::CloseHandle(mapping); }
#else
        if (view != nullptr) {
            ::munmap(const_cast<std::uint8_t*>(view), static_cast<std::size_t>(view_bytes));
        }
#endif
    }

    const MetaValue* meta(std::string_view key) const noexcept {
        const auto it = metadata_index.find(std::string(key));
        return it == metadata_index.end() ? nullptr : &metadata[it->second].second;
    }

    std::string file_label() const { return file.path().string(); }
};

GgufFile::GgufFile(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GgufFile::~GgufFile() = default;
GgufFile::GgufFile(GgufFile&&) noexcept = default;
GgufFile& GgufFile::operator=(GgufFile&&) noexcept = default;

GgufFile GgufFile::open(const std::filesystem::path& path) {
    auto impl      = std::make_unique<Impl>();
    impl->file     = RandomAccessFile(path);
    ByteReader in(impl->file);

    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, kMagic, 4) != 0) {
        throw std::runtime_error(path.string() + ": not a GGUF file (bad magic)");
    }
    impl->version = in.pod<std::uint32_t>();
    if (impl->version != kSupportedVersion) {
        throw std::runtime_error(path.string() + ": unsupported GGUF version " +
                                 std::to_string(impl->version));
    }
    const std::uint64_t n_tensors = in.pod<std::uint64_t>();
    const std::uint64_t n_kv      = in.pod<std::uint64_t>();
    if (n_tensors > (1ull << 20) || n_kv > (1ull << 20)) {
        throw std::runtime_error(path.string() + ": implausible GGUF header counts");
    }

    impl->metadata.reserve(static_cast<std::size_t>(n_kv));
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key = in.string();
        const auto kind = kind_from_u32(in.pod<std::uint32_t>());
        MetaValue value = read_value(in, kind, 0);
        const std::size_t index = impl->metadata.size();
        impl->metadata_index.emplace(key, index);
        impl->metadata.emplace_back(std::move(key), std::move(value));
    }

    if (const MetaValue* value = impl->meta("general.alignment"); value != nullptr) {
        if (value->kind != MetaValue::Kind::U32 && value->kind != MetaValue::Kind::U64 &&
            value->kind != MetaValue::Kind::I32 && value->kind != MetaValue::Kind::I64) {
            throw std::runtime_error(path.string() + ": general.alignment is not an integer");
        }
        impl->alignment = static_cast<std::uint32_t>(value->u);
        if (impl->alignment == 0 || (impl->alignment & (impl->alignment - 1)) != 0) {
            throw std::runtime_error(path.string() + ": general.alignment is not a power of two");
        }
    }

    impl->tensors.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo info;
        info.name = in.string();
        info.ndim = in.pod<std::uint32_t>();
        if (info.ndim == 0 || info.ndim > 4) {
            throw std::runtime_error(path.string() + ": tensor " + info.name + " has ndim " +
                                     std::to_string(info.ndim));
        }
        for (std::uint32_t d = 0; d < info.ndim; ++d) { info.ne[d] = in.pod<std::uint64_t>(); }
        const std::uint32_t raw_type = in.pod<std::uint32_t>();
        if (!is_known_type(raw_type)) {
            throw std::runtime_error(path.string() + ": tensor " + info.name +
                                     " has unknown ggml type " + std::to_string(raw_type));
        }
        info.type   = static_cast<GgmlType>(raw_type);
        info.offset = in.pod<std::uint64_t>();
        info.bytes  = tensor_bytes(info.type, info.ne);
        impl->tensors.push_back(std::move(info));
    }

    impl->raw_header_end = in.tell();
    impl->data_offset    = align_up(impl->raw_header_end, impl->alignment);

    if (const MetaValue* value = impl->meta("split.no"); value != nullptr) {
        impl->split_no = static_cast<int>(value->i);
    }
    if (const MetaValue* value = impl->meta("split.count"); value != nullptr) {
        impl->split_count = static_cast<int>(value->i);
    }

    std::uint64_t total = 0;
    for (TensorInfo& info : impl->tensors) {
        info.shard = impl->split_no;
        total += info.bytes;
    }
    impl->data_bytes = total;

    impl->tensor_index.reserve(impl->tensors.size());
    for (std::size_t i = 0; i < impl->tensors.size(); ++i) {
        impl->tensor_index.emplace(impl->tensors[i].name, i);
    }

    const std::uint64_t file_size = impl->file.size();
    if (impl->data_offset > file_size) {
        throw std::runtime_error(path.string() + ": data offset " +
                                 std::to_string(impl->data_offset) + " exceeds file size " +
                                 std::to_string(file_size));
    }
    // The tensor table must fit inside the file. (The last split shard of a multi-part GGUF may
    // legally end exactly at EOF; all our shards do.)
    for (const TensorInfo& info : impl->tensors) {
        if (info.offset > file_size - impl->data_offset ||
            info.bytes > file_size - impl->data_offset - info.offset) {
            throw std::runtime_error(path.string() + ": tensor " + info.name +
                                     " extends past EOF");
        }
    }

    return GgufFile(std::move(impl));
}

const std::vector<TensorInfo>& GgufFile::tensors() const noexcept { return impl_->tensors; }

const TensorInfo* GgufFile::find(std::string_view name) const noexcept {
    const auto it = impl_->tensor_index.find(std::string(name));
    return it == impl_->tensor_index.end() ? nullptr : &impl_->tensors[it->second];
}

std::uint64_t GgufFile::data_offset() const noexcept { return impl_->data_offset; }
std::uint64_t GgufFile::data_bytes() const noexcept { return impl_->data_bytes; }
std::uint64_t GgufFile::file_size() const noexcept { return impl_->file.size(); }
const std::filesystem::path& GgufFile::path() const noexcept { return impl_->file.path(); }
std::uint32_t GgufFile::version() const noexcept { return impl_->version; }
std::uint32_t GgufFile::alignment() const noexcept { return impl_->alignment; }
std::uint64_t GgufFile::raw_header_end() const noexcept { return impl_->raw_header_end; }
int GgufFile::split_no() const noexcept { return impl_->split_no; }
int GgufFile::split_count() const noexcept { return impl_->split_count; }

bool GgufFile::has(std::string_view key) const noexcept { return impl_->meta(key) != nullptr; }

const MetaValue* GgufFile::meta(std::string_view key) const noexcept { return impl_->meta(key); }

const std::vector<std::pair<std::string, MetaValue>>& GgufFile::metadata() const noexcept {
    return impl_->metadata;
}

std::int64_t GgufFile::get_i(std::string_view key, std::int64_t def) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) { return def; }
    if (is_integer_kind(value->kind)) { return value->i; }
    if (is_float_kind(value->kind)) { return static_cast<std::int64_t>(value->f); }
    throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                             " is not an integer");
}

double GgufFile::get_f(std::string_view key, double def) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) { return def; }
    if (is_float_kind(value->kind)) { return value->f; }
    if (is_integer_kind(value->kind)) { return static_cast<double>(value->i); }
    throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                             " is not a number");
}

std::string GgufFile::get_str(std::string_view key, std::string_view def) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) { return std::string(def); }
    if (value->kind != MetaValue::Kind::String) {
        throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                                 " is not a string");
    }
    return value->s;
}

bool GgufFile::get_bool(std::string_view key, bool def) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) { return def; }
    if (value->kind == MetaValue::Kind::Bool) { return value->b; }
    if (is_integer_kind(value->kind)) { return value->i != 0; }
    throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                             " is not a boolean");
}

std::vector<std::int64_t> GgufFile::get_iarr(std::string_view key) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) {
        throw std::runtime_error(impl_->file_label() + ": missing metadata array " +
                                 std::string(key));
    }
    if (value->kind != MetaValue::Kind::Array) {
        throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                                 " is not an array");
    }
    if (!value->ints.empty()) { return value->ints; }
    if (!value->floats.empty()) {
        std::vector<std::int64_t> out;
        out.reserve(value->floats.size());
        for (double v : value->floats) { out.push_back(static_cast<std::int64_t>(v)); }
        return out;
    }
    return {};
}

std::vector<double> GgufFile::get_farr(std::string_view key) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) {
        throw std::runtime_error(impl_->file_label() + ": missing metadata array " +
                                 std::string(key));
    }
    if (value->kind != MetaValue::Kind::Array) {
        throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                                 " is not an array");
    }
    if (!value->floats.empty()) { return value->floats; }
    std::vector<double> out;
    out.reserve(value->ints.size());
    for (std::int64_t v : value->ints) { out.push_back(static_cast<double>(v)); }
    return out;
}

std::vector<std::string> GgufFile::get_strarr(std::string_view key) const {
    const MetaValue* value = impl_->meta(key);
    if (value == nullptr) {
        throw std::runtime_error(impl_->file_label() + ": missing metadata array " +
                                 std::string(key));
    }
    if (value->kind != MetaValue::Kind::Array) {
        throw std::runtime_error(impl_->file_label() + ": metadata " + std::string(key) +
                                 " is not an array");
    }
    return value->strings;
}

void GgufFile::read_at(std::uint64_t file_offset, void* dst, std::size_t bytes) const {
    impl_->file.read_at(dst, bytes, file_offset);
}

void GgufFile::read_tensor(const TensorInfo& tensor, void* dst) const {
    read_at(impl_->data_offset + tensor.offset, dst, static_cast<std::size_t>(tensor.bytes));
}

const std::uint8_t* GgufFile::mapped() const noexcept {
    if (impl_->view != nullptr) { return impl_->view; }
#if defined(_WIN32)
    HANDLE mapping = ::CreateFileMappingW(static_cast<HANDLE>(impl_->file.native_handle()), nullptr,
                                          PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) { return nullptr; }
    void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        ::CloseHandle(mapping);
        return nullptr;
    }
    impl_->mapping    = mapping;
    impl_->view       = static_cast<const std::uint8_t*>(view);
    impl_->view_bytes = impl_->file.size();
    return impl_->view;
#else
    const int fd = static_cast<int>(
        reinterpret_cast<std::intptr_t>(impl_->file.native_handle()));
    if (fd < 0) { return nullptr; }
    const std::uint64_t bytes = impl_->file.size();
    if (bytes == 0) { return nullptr; }
    void* view = ::mmap(nullptr, static_cast<std::size_t>(bytes), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) { return nullptr; }
    impl_->view       = static_cast<const std::uint8_t*>(view);
    impl_->view_bytes = bytes;
    return impl_->view;
#endif
}

std::uint64_t GgufFile::mapped_bytes() const noexcept {
    return impl_->view == nullptr ? 0 : impl_->view_bytes;
}

// ---------------------------------------------------------------------------------------------
// GgufSet
// ---------------------------------------------------------------------------------------------

GgufSet GgufSet::open(const std::filesystem::path& path) {
    GgufSet set;
    set.add(path);
    return set;
}

GgufSet GgufSet::open_files(const std::vector<std::filesystem::path>& paths) {
    GgufSet set;
    for (const auto& path : paths) { set.add(path); }
    return set;
}

GgufSet GgufSet::open_dir(const std::filesystem::path& dir, std::string_view stem) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(dir)) {
        throw std::runtime_error("GGUF directory does not exist: " + dir.string());
    }
    std::vector<fs::path> candidates;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) { continue; }
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".gguf") { continue; }
        if (!stem.empty() && name.rfind(std::string(stem), 0) != 0) { continue; }
        candidates.push_back(entry.path());
    }
    std::sort(candidates.begin(), candidates.end());
    if (candidates.empty()) {
        throw std::runtime_error("no GGUF files matching '" + std::string(stem) + "*' in " +
                                 dir.string());
    }
    return open_files(candidates);
}

const GgufFile& GgufSet::shard(int i) const {
    if (i < 0 || static_cast<std::size_t>(i) >= shards_.size()) {
        throw std::out_of_range("GgufSet::shard index out of range");
    }
    return shards_[static_cast<std::size_t>(i)];
}

GgufFile& GgufSet::shard(int i) {
    if (i < 0 || static_cast<std::size_t>(i) >= shards_.size()) {
        throw std::out_of_range("GgufSet::shard index out of range");
    }
    return shards_[static_cast<std::size_t>(i)];
}

void GgufSet::add(std::filesystem::path path) { shards_.push_back(GgufFile::open(path)); }

const TensorInfo* GgufSet::find(std::string_view name) const {
    for (const TensorInfo& tensor : all()) {
        if (tensor.name == name) { return &tensor; }
    }
    return nullptr;
}

const TensorInfo* GgufSet::find_with_shard(std::string_view name, int* shard_index) const {
    const TensorInfo* tensor = find(name);
    if (tensor != nullptr && shard_index != nullptr) { *shard_index = tensor->shard; }
    return tensor;
}

const std::uint8_t* GgufSet::data(const TensorInfo& tensor) const {
    if (tensor.shard < 0 || static_cast<std::size_t>(tensor.shard) >= shards_.size()) {
        return nullptr;
    }
    const GgufFile& file = shards_[static_cast<std::size_t>(tensor.shard)];
    const std::uint8_t* base = file.mapped();
    if (base == nullptr) { return nullptr; }
    return base + file.data_offset() + tensor.offset;
}

const std::vector<TensorInfo>& GgufSet::all() const {
    if (all_ready_) { return all_; }
    all_.clear();
    std::size_t total = 0;
    for (const GgufFile& file : shards_) { total += file.tensors().size(); }
    all_.reserve(total);
    for (std::size_t i = 0; i < shards_.size(); ++i) {
        for (TensorInfo info : shards_[i].tensors()) {
            info.shard = static_cast<int>(i);
            all_.push_back(std::move(info));
        }
    }
    all_ready_ = true;
    return all_;
}

std::uint64_t GgufSet::total_data_bytes() const {
    std::uint64_t total = 0;
    for (const GgufFile& file : shards_) { total += file.data_bytes(); }
    return total;
}

} // namespace qwr::io
