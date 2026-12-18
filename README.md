# qwengine-linux

Native Linux C++20/HIP inference engine for **Qwen4-35B-A3B** on AMD RDNA3 (`gfx1101`).

It loads native **EXL3 v2** checkpoints (including the 16 GB 2.5 bpw release) and legacy GGUF
weights, keeps the ~9.8 GiB PLE n-gram Engram table host-mapped, runs a Q4_0 paged KV cache, and
serves an OpenAI-compatible Chat Completions API. Native **MTP speculative decoding** supports
exact lossless temperature-1.0 tree verification with PLE; DFlash2 and prompt-lookup drafting are
also available. Every GEMM and attention kernel is written directly in HIP: there is no CUDA,
rocBLAS, hipBLASLt or MIOpen in this tree.

## Verified Linux results

Reference machine: CachyOS Linux (`6.18.67-1-cachyos-lts`), AMD Radeon RX 7800 XT 16 GB
(`gfx1101`, 60 CUs), ROCm 7.17 / AMD clang 24, Ninja Release build.

Model: `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB` (EXL3 v2: `mul1` CB=2 dense weights, 2.5 bpw
half-rate experts, f16 GR/PLE, 6-bit `lm_head`). Chat numbers use the optimized exact stack in
`tools/linux_env.sh`; the plain bench and prefill rows use the v2 baseline path (`QWR_EXL3_V2=1`).

| path | measured |
|---|---|
| **Temperature-1.0 multilingual chat, exact MTP tree4 (32K ctx, 5 English/Polish chats, 5 runs)** | **145.75 tok/s median** (σ 0.66, range 144.47–146.25), **144.40 tok/s strict decode**, **44.1%** acceptance (303/687, 541 tokens over 233 rounds) |
| Fresh exact control, same host/config | 139.21 tok/s median (σ 0.27), 137.92 strict decode (**+4.70%** for optimized stack) |
| Plain decode benchmark (`-p 512 -n 32 --ctx 32768`, no speculation) | **73.33 tok/s** median (σ 0.22, 585 rounds, 1.009 tok/round) |
| Prefill, 512-token chunks | **2,135.5 tok/s** (512) / **1,092.7** (8K) / **1,667.5** (64K) / **1,195.2** (256K) |

The final five-chat benchmark is byte-exact against the control: **25/25 responses, token counts
(541), seeds/finish reasons and speculative counters (303/687 accepted/offered)** are identical
across all five runs. `ctest` passes **23/23**.

Benchmarks were serialized on one GPU. Throughput depends on context length, sampling, prompt
predictability, checkpoint format and thermals; the visible benchmark output is the authority for
a given run. Long-context prefill still has headroom in the QSA indexer/attention path.

## Optimized stack

`tools/linux_env.sh` enables the verified exact RDNA3 stack (unset `QWR_*` variables to return to
the legacy bit-exact path; `QWR_EXL3_V2=1` is still required for the v2 checkpoint):

- **Dense EXL3 CB=2 fast reader** with fallback (`QWR_EXL3_DENSE_FAST=0`).
- **D18 kernels:** tree-parallel GDN verify + 1-warp norm + capped contiguous fold
  (`QWR_D18_GDN=1`), split T=4 routed-MoE up-verify gate/up warps (`QWR_D18_MOE=1`), paired GR
  dense-f16 down rows + lane-parallel epilogues (`QWR_D18_GR=1`), and dense/alias QSA path
  (`QWR_D18_QSA`, enabled by default in `src/core/d18_stack.h`; `QWR_D18_QSA=0`/`QWR_D18_STACK=0`
  restores the legacy path).
- **Exact T=4 routing and residency:** parallel top-8 routing (`QWR_VA_TOPK_FAST=1`) and in-place
  MTP proposal publish + mapped output copy + PLE overlap (`QWR_VA_RESIDENT=1`).
- **Prefill:** GR F16 WMMA weight-stationary prefetch and widened CTAs.
- **Retained fusions:** shared-expert gate/up/SwiGLU/down, QSA `k||v` and GDN `qkv||z` pair
  projections, shared+routed verify fusion, strip/rotation embed-dedup and exact MTP drafting
  flags documented in `tools/linux_env.sh`.

Every optimization preserves model weights, sampling/tree/temperature/vocabulary semantics, and
exact output/counter parity, and retains an opt-out fallback. The T=4 verifier uses fp32 WMMA
accumulation (same precision class as the scalar v2f path, rel-RMS tolerance `1e-3`;
`QWR_MOE_V2F_VERIFY=0` selects the scalar A/B path).

## Requirements

- Linux x86-64 with an AMD RDNA3 GPU; the build currently accepts only `gfx1101`
  (RX 7800 XT / RX 7700 XT class).
- ROCm 7.x with HIP, `amdclang++` and the HIP CMake config. The reference system uses
  `/opt/rocm` (ROCm 7.17); set `ROCM_PATH` if installed elsewhere.
- CMake 3.28+, Ninja, and Python 3.10+ only for helper scripts (all stdlib).
- Approximately 12.4 GiB VRAM for weights plus KV/state, ~10 GiB host RAM for the mmap'd PLE
  Engram table, and ~24 GiB disk for the EXL3 v2 16 GB checkpoint.

## Build

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake --preset dev
cmake --build --preset dev -j 6
QWR_EXL3_V2=1 ctest --preset dev
```

`dev` builds Release binaries with tests and the benchmark tool into `build-dev/`:

- `build-dev/apps/qwengine-linux-serve` — OpenAI-compatible HTTP server
- `build-dev/apps/qwengine-linux-bench` — prefill/decode/speculative benchmark
- `build-dev/apps/qwengine-linux` — `--version` / GGUF self-test helper

A `release` preset (no tests or benchmark) builds the same binaries into `build/`. To use a
non-standard ROCm location, export `ROCM_PATH=/path/to/rocm` before configuring. The presets pass
`amdclang`/`amdclang++` from `$ROCM_PATH/bin`; the tree vendors its own headers (cpp-httplib,
llama-jinja, nlohmann/json, spdlog, utf8proc) under `third_party/`.

## Models

Model weights are not part of this repository. The verified EXL3 v2 checkpoint is:

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB \
  --local-dir models/Qwen4-35B-A3B-EXL3-v2-16GB
```

The checkpoint contains `ngram_embedding.safetensors` (the 9.83 GiB quantized PLE table); the
engine discovers it automatically next to `--exl3` and memory-maps it on the host. It may also be
passed explicitly with `--ple path/to/ngram_embedding.safetensors`. The base Qwen4 weights and the
EXL3 quantization carry their own licenses and notices.

The engine also accepts older GGUF weight paths (`--gguf`), the IQ4_NL PLE shard
(`--ple ...00002-of-...gguf`), and an optional DFlash2 drafter (`--dflash ...gguf`).

## Run

```bash
source tools/linux_env.sh
./build-dev/apps/qwengine-linux-serve \
  --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
  --host 127.0.0.1 --port 8092 --ctx 32768 --prefill-chunk 512 --spec mtp --log-level warning
```

The server exposes `/health`, `/v1/models`, and `/v1/chat/completions` (streaming and
non-streaming, OpenAI tool calling). It binds loopback by default; pass `--host` and `--port`
explicitly to expose it elsewhere.

`QWR_EXL3_V2=1` is required to load the EXL3 v2 (`mul1`) checkpoint. `tools/linux_env.sh` is the
optimized exact stack used for the results above. For exact tree4 verification, `QWR_MTP_TREE4=1`
requires `QWR_MTP=1` and `QWR_W12_MB_ATTN_GDN_T8=1`; the server's `--spec mtp` selects the MTP
source. Planned sampling policy controls are handled by the engine; `QWR_SPEC_SAMPLED` is kept in
the stack for compatibility with DFlash sampling paths.

## Benchmark

```bash
source tools/linux_env.sh

# Plain decode + prefill throughput
./build-dev/apps/qwengine-linux-bench \
  --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
  -p 512 -n 32 --ctx 32768 --print

# Fixed multilingual temp-1.0 chat suite (5 chats, warmup + repeated runs)
python3 tools/chat_bench.py \
  --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
  --serve ./build-dev/apps/qwengine-linux-serve \
  --runs 5 --warmup 1 --include-text --out /tmp/qwengine-chat.json -- \
  --ctx 32768 --prefill-chunk 512 --spec mtp --log-level warning
```

Useful `QWR_*` controls for A/B testing include `QWR_MOE_V2F_VERIFY=0` (scalar v2f verify),
`QWR_PROFILE_EV=1` / `QWR_PROFILE_EV_DEC=1` (per-phase GPU event timing), and
`QWR_W12_MOON_TREE16=1` (fast draft top-20 selection; speed only).

## Tests

```bash
QWR_EXL3_V2=1 ctest --preset dev --output-on-failure
```

`ctest` runs the unit, numerical and bit-exactness suites (including `test_exl3`,
`test_exl3_ws`, `test_gdn`, `test_mtp_verifier`, `test_spec_sampling_device`,
`test_spec_sampled_policy`). The EXL3 tests synthesize their trellis data and do not need a
checkpoint; GGUF model-asset tests need the real shards under `QWR_MODELS_DIR` (default
`models/qwen4_true`) and skip/explain when assets are absent. Individual test binaries are under
`build-dev/tests/`.

## Layout

```
CMakeLists.txt  CMakePresets.json  cmake/{hip,Dependencies}.cmake
include/qwr/     frozen C++ ABI and version
src/core/        HIP device/arena/graphs, Linux host memory, dtype/tensor/log
src/io/          GGUF, safetensors, PLE store (mmap/pread)
src/text/        tokenizer, chat templates, tool-call parsing
src/serve/       OpenAI protocol and HTTP transport
src/engine/      session, speculative scheduling and draft policy
src/kernels/     exl3, linear, head, moe, gdn, gr, ple, qsa, mtp, dflash, loop
src/model/       weights, runtime, KV cache, step graph, forward
apps/            CLI, server, benchmark
tests/           unit / numerical / bit-exactness suites
tools/           linux_env.sh, chat_bench.py, GGUF/PLE reference helpers
third_party/     vendored dependencies with their licenses
```

## Safety

The server binds to loopback by default. It does not launch or manage other services. LLM output
can be wrong; validate it before using it for decisions.

## License and provenance

Apache-2.0. See `LICENSE` and `NOTICE`. The tree is a native Linux/RDNA3 port of `qwengine` (with
provenance from `qwengine`, `fngine`, `ingine`, `Cinference`, and `NInfer`); copied files keep
their original headers, and the shared namespace is `qwr`. Vendored third-party components retain
their own licenses.
