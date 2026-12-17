#pragma once

// Portable profiling facade: the upstream NVTX ranges compile to no-ops here. When
// QWR_PROFILE=1 and roctx.h is available, ScopedRange pushes a rocTX range instead.
//
// The Name/Category enumerators are kept identical to the source project so ported call sites
// compile unchanged; only the profiling backend is replaced.
#include <cstddef>
#include <cstdint>

namespace qwr::prof {

enum class Category : std::uint32_t {
    Runtime = 1,
    Prefill,
    Decode,
    Mtp,
    DFlash,
    Attention,
    Gdn,
    PostMixer,
    Moe,
    Control,
    Graph,
    Vision,
    Scoring,
};

// Keep this list in the same order as ext/qwengine/src/core/nvtx.h.
#define QWR_PROF_NAME_LIST(X)                                                                    \
    X(Generate) X(Prefill) X(Decode) X(EngineBoundary) X(ProgramSubmit) X(DeviceWait)            \
    X(ProgramPost) X(EngineCommitOutput) X(EngineMaintenance) X(AdmissionPolicy)                 \
    X(ContextProgress) X(StatsPublication) X(DecodeMtpRound) X(DecodeOrdinaryRound)              \
    X(DecodeMtpSubmit) X(DecodeMtpWait) X(DecodeDFlashRound) X(DecodeDFlashSubmit)               \
    X(DecodeDFlashWait) X(DecodeOrdinarySubmit) X(DecodeOrdinaryWait) X(PrefillMtpChunk)         \
    X(PrefillLayerFull) X(VerifyLayerFull) X(PrefillAttention) X(VerifyAttention)                \
    X(PrefillPostMixer) X(VerifyPostMixer) X(PrefillLayerGdn) X(VerifyLayerGdn) X(PrefillGdn)    \
    X(VerifyGdn) X(PrefillChunk) X(SparseMoePrefill) X(SparseMoeSmallT) X(SparseMoeDecode)       \
    X(EngineLoad) X(FrontendPrepare) X(Score) X(ControlBatch) X(HipGraphPrepare)                 \
    X(HipGraphCapture) X(HipGraphInstantiate) X(HipGraphUpdate) X(HipGraphUpload)                \
    X(HipGraphLaunch) X(DecodeEager) X(VisionEncode) X(VisionPatchEmbedding) X(VisionLayer)      \
    X(VisionAttention) X(VisionMlp) X(VisionMerge) X(MtpForward) X(MtpProposal)                  \
    X(DecodeMtpTarget) X(DecodeMtpDraft) X(DFlashContextAppend) X(DFlashProposal)                \
    X(DFlashLayer) X(DFlashAttention) X(DFlashMlp) X(DecodeDFlashTarget) X(Count)

enum class Name : std::size_t {
#define QWR_ENUM_ENTRY(n) n,
    QWR_PROF_NAME_LIST(QWR_ENUM_ENTRY)
#undef QWR_ENUM_ENTRY
};

[[nodiscard]] inline const char* name_string(Name name) noexcept {
    static constexpr const char* kNames[] = {
#define QWR_NAME_ENTRY(n) #n,
        QWR_PROF_NAME_LIST(QWR_NAME_ENTRY)
#undef QWR_NAME_ENTRY
    };
    const auto index = static_cast<std::size_t>(name);
    return index < (sizeof(kNames) / sizeof(kNames[0])) ? kNames[index] : "?";
}

#if defined(QWR_PROFILE) && QWR_PROFILE
#    if __has_include(<roctx.h>)
#        include <roctx.h>
#        define QWR_PROF_HAVE_ROCTX 1
#    endif
#endif

class ScopedRange {
public:
    explicit ScopedRange(Name name, Category category, std::uint64_t payload = 0) noexcept {
        (void)name;
        (void)category;
        (void)payload;
#ifdef QWR_PROF_HAVE_ROCTX
        roctxRangePushA(name_string(name));
#endif
    }
    ScopedRange(const ScopedRange&)            = delete;
    ScopedRange& operator=(const ScopedRange&) = delete;
    ~ScopedRange() noexcept {
#ifdef QWR_PROF_HAVE_ROCTX
        roctxRangePop();
#endif
    }
};

// Process ranges may begin and end on different threads.
class ScopedAsyncRange {
public:
    explicit ScopedAsyncRange(Name name, Category category, std::uint64_t payload = 0) noexcept {
        (void)name;
        (void)category;
        (void)payload;
    }
    ScopedAsyncRange(const ScopedAsyncRange&)            = delete;
    ScopedAsyncRange& operator=(const ScopedAsyncRange&) = delete;
    ~ScopedAsyncRange() noexcept = default;
};

} // namespace qwr::prof

namespace qwr::nvtx {
using Category        = prof::Category;
using Name            = prof::Name;
using ScopedRange     = prof::ScopedRange;
using ScopedAsyncRange = prof::ScopedAsyncRange;
} // namespace qwr::nvtx
