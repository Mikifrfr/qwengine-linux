# third_party

Vendored, audited third-party payload (about 5.2 MB). Each subtree keeps its upstream license:

| lib | files | used by | license |
|---|---|---|---|
| `cpp-httplib` | 2 | `src/serve` | MIT |
| `llama-jinja` | 19 | `src/text/jinja.cpp` (chat templates) | MIT |
| `nlohmann/json` | 2 | serve/meta/flags | MIT |
| `spdlog` | 115 | logging | MIT |
| `utf8proc` | 4 | tokenizer/unicode | MIT |

`cmake/Dependencies.cmake` resolves `QWR_THIRD_PARTY` to, in order:

1. a tree named by the `QWR_THIRD_PARTY` environment variable or `-DQWR_THIRD_PARTY=...`,
2. this vendored `third_party/`,
3. `../ext/qwengine/third_party/` in a development checkout.

Nothing here is modified; the only adaptation is include-path wiring in
`cmake/Dependencies.cmake` and `src/text/CMakeLists.txt`.
