// MTP row-select staging test.
//
// step_select_mtp_qsa() copies row A of the MTP layer's QSA staging to row 0 so the single-token
// finish (indexer top-k, attention, o_proj) runs at T=1. The attention gate is the q-projection
// output: the EXL3 path writes only ws.q_stage (row stride 8192), while the GGUF path has the
// same 8192 columns inside the packed ws.qkv (row stride 9216). The kernel used to read the
// gate from qkv with the 9216 stride on every path, so EXL3 selected a garbage row. This test
// pins both staging layouts byte-for-byte and rejects any other row stride.
#include "model/step_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using Bf      = hip_bfloat16;
using StepOut = qwr::model::StepOutDev;

static_assert(sizeof(Bf) == 2, "bf16 storage must be 16 bits");
static_assert(qwr::dims::kQsaQProjRows == 8192, "q_stage gate row stride moved");
static_assert(qwr::dims::kQsaQkvRows == 9216, "packed qkv gate row stride moved");
static_assert(2 * qwr::dims::kQsaAttnOut == qwr::dims::kQsaQProjRows,
              "q projection is query|gate at the 8192 row stride");
static_assert(qwr::dims::kQsaQProjRows + 2 * qwr::dims::kQsaKvHeads * qwr::dims::kQsaHeadDim ==
                  qwr::dims::kQsaQkvRows,
              "packed qkv is q|k|v at the 8192 q-projection stride");

int g_failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_bf16_row(const std::vector<std::uint16_t>& got, const std::uint16_t* want,
                    std::size_t count, const char* what) {
    for (std::size_t i = 0; i < count; ++i) {
        if (got[i] == want[i]) continue;
        std::printf("FAIL: %s: first mismatch at %zu: got 0x%04x want 0x%04x\n", what, i, got[i],
                    want[i]);
        ++g_failures;
        return;
    }
}

void check_hip(hipError_t err, const char* what) {
    if (err == hipSuccess) return;
    std::printf("FAIL: %s: %s\n", what, hipGetErrorString(err));
    std::exit(1);
}

template <class T>
class DevBuffer {
public:
    explicit DevBuffer(std::size_t count) {
        check_hip(hipMalloc(reinterpret_cast<void**>(&p_), count * sizeof(T)), "hipMalloc");
    }
    ~DevBuffer() {
        if (p_ != nullptr) (void)hipFree(p_);
    }
    DevBuffer(const DevBuffer&)            = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;

    T* get() const { return p_; }
    void upload(const std::vector<T>& v) const {
        check_hip(hipMemcpy(p_, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
    void download(std::vector<T>& v) const {
        check_hip(hipMemcpy(v.data(), p_, v.size() * sizeof(T), hipMemcpyDeviceToHost), "D2H");
    }

private:
    T* p_ = nullptr;
};

// Finite bf16 bit patterns (~1.0..2.0) that differ per row, column and salt, so a copy from the
// wrong row or a read with the wrong stride cannot compare equal by accident.
std::uint16_t bf_pattern(int row, int col, std::uint32_t salt) {
    const std::uint32_t mix = std::uint32_t(row) * 977u + std::uint32_t(col) * 13u + salt * 31u;
    return std::uint16_t(0x3c00u + (mix & 0x3ffu));
}

float f_pattern(int row, int col) { return float(row + 1) * 1000.0f + float(col) * 0.25f; }

}  // namespace

int main() {
    // Host-side pin: a layout that is neither q_stage nor packed qkv must be rejected before the
    // launch (this works with or without a device).
    bool rejected = false;
    try {
        qwr::model::step_select_mtp_qsa(nullptr, nullptr, 8704, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "unknown gate row stride is rejected before launch");

    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("[mtp-select] no HIP device; GPU row-select checks skipped\n");
        return g_failures == 0 ? 0 : 1;
    }

    constexpr int kT    = 4;
    constexpr int kA    = 2;
    constexpr int kX    = qwr::dims::kStreamHidden;
    constexpr int kQ    = qwr::dims::kQsaAttnOut;
    constexpr int kGate = qwr::dims::kQsaQProjRows;
    constexpr int kQkv  = qwr::dims::kQsaQkvRows;
    constexpr int kIdx  = qwr::dims::kIndexerHeads * qwr::dims::kIndexerHeadDim;

    std::vector<float> x_mtp(std::size_t(kT) * kX);
    std::vector<float> x_ar(kX, -1.0f);
    std::vector<float> inj(std::size_t(kT) * 4);
    for (int r = 0; r < kT; ++r) {
        for (int c = 0; c < kX; ++c) x_mtp[std::size_t(r) * kX + c] = f_pattern(r, c);
        for (int c = 0; c < 4; ++c) inj[std::size_t(r) * 4 + c] = f_pattern(r, c) + 7.0f;
    }
    const std::vector<float> inj_orig = inj;

    std::vector<std::uint16_t> q(std::size_t(kT) * kQ);
    std::vector<std::uint16_t> gate_qstage(std::size_t(kT) * kGate);
    std::vector<std::uint16_t> gate_qkv(std::size_t(kT) * kQkv);
    std::vector<std::uint16_t> q_idx(std::size_t(kT) * kIdx);
    for (int r = 0; r < kT; ++r) {
        for (int c = 0; c < kQ; ++c) q[std::size_t(r) * kQ + c] = bf_pattern(r, c, 1);
        for (int c = 0; c < kGate; ++c) gate_qstage[std::size_t(r) * kGate + c] = bf_pattern(r, c, 3);
        for (int c = 0; c < kQkv; ++c) gate_qkv[std::size_t(r) * kQkv + c] = bf_pattern(r, c, 9);
        for (int c = 0; c < kIdx; ++c) q_idx[std::size_t(r) * kIdx + c] = bf_pattern(r, c, 5);
    }
    const std::vector<std::uint16_t> q_orig = q;

    DevBuffer<float> x_mtp_d(x_mtp.size());
    DevBuffer<float> x_ar_d(x_ar.size());
    DevBuffer<float> inj_d(inj.size());
    DevBuffer<std::uint16_t> q_d(q.size());
    DevBuffer<std::uint16_t> gate_d(gate_qstage.size());
    DevBuffer<std::uint16_t> qkv_d(gate_qkv.size());
    DevBuffer<std::uint16_t> q_idx_d(q_idx.size());
    DevBuffer<StepOut> out_d(1);
    x_mtp_d.upload(x_mtp);
    x_ar_d.upload(x_ar);
    inj_d.upload(inj);
    q_d.upload(q);
    gate_d.upload(gate_qstage);
    qkv_d.upload(gate_qkv);
    q_idx_d.upload(q_idx);

    StepOut out_host{};
    out_host.accepted = kA;
    check_hip(hipMemcpy(out_d.get(), &out_host, sizeof(out_host), hipMemcpyHostToDevice), "out H2D");

    std::vector<std::uint16_t> q_out(q.size());
    std::vector<std::uint16_t> gate_out(gate_qstage.size());
    std::vector<std::uint16_t> qkv_out(gate_qkv.size());
    std::vector<std::uint16_t> q_idx_out(q_idx.size());

    // ---- EXL3 layout: gate is ws.q_stage, row stride 8192.
    qwr::model::step_select_mtp_qsa(reinterpret_cast<Bf*>(q_d.get()),
                                    reinterpret_cast<Bf*>(gate_d.get()), kGate,
                                    reinterpret_cast<Bf*>(q_idx_d.get()), inj_d.get(),
                                    x_mtp_d.get(), out_d.get(), x_ar_d.get(), nullptr);
    check_hip(hipDeviceSynchronize(), "sync EXL3 select");

    x_ar_d.download(x_ar);
    check(std::memcmp(x_ar.data(), x_mtp.data() + std::size_t(kA) * kX, sizeof(float) * kX) == 0,
          "EXL3: x_ar receives hidden row A");

    q_d.download(q_out);
    check(std::memcmp(q_out.data(), q_orig.data() + std::size_t(kA) * kQ, sizeof(Bf) * kQ) == 0,
          "EXL3: q row A selected");

    gate_d.download(gate_out);
    check_bf16_row(gate_out, gate_qstage.data() + std::size_t(kA) * kGate, kGate,
                   "EXL3: gate copied from q_stage row A at stride 8192");
    check(std::memcmp(gate_out.data(), gate_qkv.data() + std::size_t(kA) * kQkv,
                      sizeof(Bf) * kGate) != 0,
          "EXL3: gate did not come from the packed qkv stride");

    q_idx_d.download(q_idx_out);
    check(std::memcmp(q_idx_out.data(), q_idx.data() + std::size_t(kA) * kIdx,
                      sizeof(Bf) * kIdx) == 0,
          "EXL3: indexer q row A selected");

    inj_d.download(inj);
    check(std::memcmp(inj.data(), inj_orig.data() + std::size_t(kA) * 4, sizeof(float) * 4) == 0,
          "EXL3: GR inject row A selected");

    // ---- GGUF layout: gate is the packed ws.qkv, row stride 9216 (first 8192 columns). The
    // select writes row 0 of the same buffer, exactly as it does for q/q_idx.
    q = q_orig;
    q_d.upload(q);
    qwr::model::step_select_mtp_qsa(reinterpret_cast<Bf*>(q_d.get()),
                                    reinterpret_cast<Bf*>(qkv_d.get()), kQkv,
                                    reinterpret_cast<Bf*>(q_idx_d.get()), inj_d.get(),
                                    x_mtp_d.get(), out_d.get(), x_ar_d.get(), nullptr);
    check_hip(hipDeviceSynchronize(), "sync GGUF select");

    qkv_d.download(qkv_out);
    check_bf16_row(qkv_out, gate_qkv.data() + std::size_t(kA) * kQkv, kGate,
                   "GGUF: gate copied from packed qkv row A at stride 9216");

    if (g_failures == 0) std::printf("[mtp-select] PASS\n");
    return g_failures == 0 ? 0 : 1;
}
