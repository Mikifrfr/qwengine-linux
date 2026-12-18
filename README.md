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
half-rate experts, f16 GR/PLE, 6-bit `lm_head`). The MTP chat row uses the optimized exact stack
in `tools/linux_env.sh`; the plain bench and prefill rows use the default `QWR_EXL3_V2=1` path. The 138.77 t/s chat row uses the retained exact decode stack (v2f direct trellis loads, C26 shared-verify fusion, folded down rotation, fused GDN/QSA dense GEMV+out_had, tree16 draft selector, SUP_FORK, overlapped GR inject + inject-free fused final mixer, and T=4 router/shared-gate fusion into the GR kernel), verified with byte-identical outputs, 303/687 acceptance and 23/23 ctest.

| path | measured |
|---|---:|
| Temperature-1.0 multilingual chat, exact MTP tree4 (32K ctx, 5 English/Polish chats, 5 runs) | **138.77 t/s median** (σ 0.43, range 138.10–139.33), **44.1%** acceptance (303/687) |
| Plain greedy decode benchmark (`-p 512 -n 16 --ctx 8192`) | **74.2 t/s**, 14.38 ms/round; exact tokens `62 16 16 16 16 16 16 16 16 16 16 16 16 16 16 16` |
| Prefill, 512-token chunk | **2,135.5 t/s** |
| Prefill, 64K context (`-p 65536 --ctx 69632`) | **1,667.5 t/s** |
| Prefill, 256K context (`-p 262144 --ctx 266240`) | **1,195.2 t/s** |

The existing five-chat median throughput counts all generated tokens, whereas the new `median_decode_tok_s` excludes each response's first token to match the server's post-first-token throughput.

Benchmarks were serialized on one GPU. Throughput depends on context length, sampling, prompt
predictability and driver state; the visible benchmark output is the authority for a given run.
Long-context prefill still has headroom in the QSA indexer/attention path. Greedy reference output
for the plain benchmark is `62` followed by fifteen `16` tokens. The T=4 verifier uses fp32 WMMA
accumulation (same precision class as the scalar v2f path, rel-RMS tolerance `1e-3`; set
`QWR_MOE_V2F_VERIFY=0` for the scalar A/B path).

## Requirements

- Linux x86-64 with an AMD RDNA3 GPU; the build currently accepts only `gfx1101`
  (RX 7800 XT / RX 7700 XT class).
- ROCm 7.x with HIP, `amdclang++` and the HIP CMake config. The reference system uses
  `/opt/rocm` (ROCm 7.17); set `ROCM_PATH` if installed elsewhere.
- CMake 3.28+, Ninja, and Python 3.10+ only for helper scripts (all stdlib except the optional
  Hugging Face downloader).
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
  --host 127.0.0.1 --port 8092 --ctx 32768 --prefill-chunk 512 --spec mtp
```

The server exposes `/health`, `/v1/models`, and `/v1/chat/completions` (streaming and
non-streaming, OpenAI tool calling). It binds loopback by default; pass `--host` and `--port`
explicitly to expose it elsewhere.

`QWR_EXL3_V2=1` is required to load the EXL3 v2 (`mul1`) checkpoint. `tools/linux_env.sh` is the
optimized exact stack used for the results above: fused shared-expert and router kernels, fused
GDN norm+rotation, and MTP tree4 with exact sampled verification and proposal-only temperature
sharpening (`QWR_MTP_DRAFT_TEMP=0.70`, which changes only the draft distribution `q`, never the
temperature-1.0 target distribution `p`). Unset the variables (keeping `QWR_EXL3_V2=1`) to return
to the default bit-exact path.

For exact tree4 verification, `QWR_MTP_TREE4=1` requires `QWR_MTP=1` and
`QWR_W12_MB_ATTN_GDN_T8=1`; the server's `--spec mtp` selects the MTP source. Planned sampling
policy controls are handled by the engine; `QWR_SPEC_SAMPLED` is kept in the stack for
compatibility with DFlash sampling paths.

## Benchmark

```bash
source tools/linux_env.sh

# Plain greedy decode + prefill throughput
./build-dev/apps/qwengine-linux-bench \
  --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
  -p 512 -n 16 --ctx 8192 --print

# Fixed multilingual temp-1.0 chat suite (5 chats, warmup + repeated runs)
python3 tools/chat_bench.py \
  --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
  --runs 5 --warmup 1 --out /tmp/qwengine-chat.json -- \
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
