#!/usr/bin/env python3
"""Real multilingual chat benchmark for qwengine-linux-serve (Linux / ROCm).

Starts the server once, runs a fixed 5-chat English + Polish multi-turn suite at
temperature 1.0 / top_k 20, and records the server's own timing and speculative
acceptance counters.  The suite is intentionally deterministic across runs:
identical prompts, seeds and sampling parameters.  Warmup requests are discarded.

Usage:
  tools/chat_bench.py --exl3 models/Qwen4-35B-A3B-EXL3-v2-16GB \
      --runs 5 --warmup 1 --out benchmarks/baseline_chat.json -- \
      --ctx 32768 --prefill-chunk 512 --spec none

Environment variables (such as QWR_EXL3_V2=1) are inherited by the server.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import tempfile
import sys
import time
import urllib.error
import urllib.request
from statistics import median, mean, pstdev
from typing import Any

CHATS: list[dict[str, Any]] = [
    {
        "name": "en_explain_rocm",
        "messages": [
            {"role": "system", "content": "You are a concise, accurate technical assistant."},
            {"role": "user", "content": "What is the difference between prefill and decode in an LLM inference engine?"},
            {"role": "assistant", "content": "Prefill processes the prompt in parallel and builds the KV cache; decode generates output tokens one at a time from that cache."},
            {"role": "user", "content": "Explain briefly how speculative decoding can speed up decode without changing the output distribution."},
        ],
        "max_tokens": 128,
        "seed": 11,
    },
    {
        "name": "pl_explain_rocm",
        "messages": [
            {"role": "system", "content": "Jesteś zwięzłym i dokładnym asystentem technicznym. Odpowiadaj po polsku."},
            {"role": "user", "content": "Czym różni się etap prefill od dekodowania w silniku wnioskowania LLM?"},
            {"role": "assistant", "content": "Prefill przetwarza prompt równolegle i buduje pamięć KV, a dekodowanie generuje kolejne tokeny sekwencyjnie na podstawie tej pamięci."},
            {"role": "user", "content": "Wyjaśnij krótko, dlaczego spekulatywne dekodowanie może przyspieszyć generowanie bez zmiany rozkładu prawdopodobieństwa."},
        ],
        "max_tokens": 128,
        "seed": 23,
    },
    {
        "name": "en_code_review",
        "messages": [
            {"role": "system", "content": "You are a careful code reviewer."},
            {"role": "user", "content": "Review this C++ snippet for a thread-safety bug:\n\nint counter = 0;\nvoid increment() { counter++; }"},
            {"role": "assistant", "content": "The increment is a non-atomic read-modify-write, so concurrent calls race. Use std::atomic<int> or a mutex."},
            {"role": "user", "content": "Give me the minimal fixed version and one sentence about memory ordering."},
        ],
        "max_tokens": 128,
        "seed": 37,
    },
    {
        "name": "pl_math_reasoning",
        "messages": [
            {"role": "system", "content": "Odpowiadaj po polsku, krótko i rzeczowo."},
            {"role": "user", "content": "Mam 3 pudełka po 12 kredek i 2 pudełka po 8 kredek. Ile mam kredek łącznie?"},
            {"role": "assistant", "content": "3·12 + 2·8 = 36 + 16 = 52 kredki."},
            {"role": "user", "content": "Jeśli oddam 7 kredek, ile mi zostanie? Podaj obliczenie."},
        ],
        "max_tokens": 128,
        "seed": 41,
    },
    {
        "name": "mixed_translation",
        "messages": [
            {"role": "system", "content": "You are a helpful bilingual assistant."},
            {"role": "user", "content": "Przetłumacz na angielski: „Pamięć podręczna KV rośnie wraz z długością kontekstu.”"},
            {"role": "assistant", "content": "The KV cache grows with the length of the context."},
            {"role": "user", "content": "Now explain in Polish why quantization reduces memory bandwidth pressure during decoding."},
        ],
        "max_tokens": 128,
        "seed": 53,
    },
]


def post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base: str, proc: subprocess.Popen, log_path: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                with open(log_path, "r", errors="replace") as f:
                    tail = f.read()[-4000:]
            except OSError:
                pass
            raise RuntimeError(f"server exited early ({proc.returncode})\n{tail}")
        try:
            get_json(base + "/health", timeout=1.0)
            return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("server health timeout")


def run_suite(base: str, max_tokens_override: int | None, include_text: bool) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for chat in CHATS:
        payload = {
            "model": "qwen4-35b-a3b",
            "messages": chat["messages"],
            "max_tokens": max_tokens_override or chat["max_tokens"],
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 1.0,
            "seed": chat["seed"],
            "stream": False,
        }
        t0 = time.perf_counter()
        resp = post_json(base + "/v1/chat/completions", payload)
        wall = time.perf_counter() - t0
        timings = resp.get("timings") or {}
        choice = (resp.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        row: dict[str, Any] = {
            "name": chat["name"],
            "wall_s": wall,
            "prompt_n": timings.get("prompt_n"),
            "prompt_ms": timings.get("prompt_ms"),
            "prompt_per_second": timings.get("prompt_per_second"),
            "predicted_n": timings.get("predicted_n"),
            "predicted_ms": timings.get("predicted_ms"),
            "predicted_per_second": timings.get("predicted_per_second"),
            "draft_n": timings.get("draft_n", 0),
            "draft_n_accepted": timings.get("draft_n_accepted", 0),
            "finish_reason": choice.get("finish_reason"),
        }
        if include_text:
            row["text"] = message.get("content", "")
        results.append(row)
    return results


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    speeds = [float(r["predicted_per_second"]) for r in rows if r.get("predicted_per_second")]
    toks = sum(int(r.get("predicted_n") or 0) for r in rows)
    ms = sum(float(r.get("predicted_ms") or 0.0) for r in rows)
    # Match the server's per-request (predicted_n - 1) / predicted_ms decode
    # convention by counting post-first-token decode intervals across chats.
    decode_intervals = sum(max(int(r.get("predicted_n") or 0) - 1, 0) for r in rows)
    drafts = sum(int(r.get("draft_n") or 0) for r in rows)
    accepted = sum(int(r.get("draft_n_accepted") or 0) for r in rows)
    return {
        "n_requests": len(rows),
        "tokens": toks,
        "predicted_ms": ms,
        "weighted_tok_s": (toks * 1000.0 / ms) if ms > 0 else 0.0,
        "decode_intervals": decode_intervals,
        "weighted_decode_tok_s": (decode_intervals * 1000.0 / ms) if ms > 0 else 0.0,
        "median_tok_s": median(speeds) if speeds else 0.0,
        "mean_tok_s": mean(speeds) if speeds else 0.0,
        "stdev_tok_s": pstdev(speeds) if len(speeds) > 1 else 0.0,
        "min_tok_s": min(speeds) if speeds else 0.0,
        "max_tok_s": max(speeds) if speeds else 0.0,
        "draft_n": drafts,
        "draft_accepted": accepted,
        "acceptance": (accepted / drafts) if drafts else 0.0,
        "chats": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--serve", default=os.path.join(os.getcwd(), "build-dev/apps/qwengine-linux-serve"))
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default=os.path.join(tempfile.gettempdir(), "qwengine-chat-bench.log"))
    ap.add_argument("--label", default="")
    ap.add_argument("--include-text", action="store_true")
    argv = sys.argv[1:]
    server_extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        server_extra = argv[split + 1:]
        argv = argv[:split]
    args = ap.parse_args(argv)

    # Everything after `--` is forwarded to the server.
    serve_args = list(server_extra)
    if not any(a == "--port" for a in serve_args):
        serve_args += ["--port", str(args.port)]
    if not any(a == "--exl3" for a in serve_args):
        serve_args = ["--exl3", args.exl3] + serve_args
    cmd = [args.serve] + serve_args
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log = open(args.log, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.getcwd())
    base = f"http://127.0.0.1:{args.port}"
    try:
        wait_health(base, proc, args.log)
        for _ in range(args.warmup):
            # Use identical seeds; discard all warmup timings.
            run_suite(base, args.max_tokens or None, False)
        runs = []
        for r in range(args.runs):
            started = time.time()
            rows = run_suite(base, args.max_tokens or None, args.include_text)
            runs.append(summarize(rows))
            run = runs[-1]
            run.update(started_epoch=started, finished_epoch=time.time())
            print(f"[moonshot] run {r+1}/{args.runs} {run['weighted_tok_s']:.2f} tok/s, "
                  f"{run['weighted_decode_tok_s']:.2f} decode, "
                  f"{run['draft_accepted']}/{run['draft_n']} accepted", file=sys.stderr, flush=True)
        out = {
            "label": args.label,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cmd": cmd,
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("QWR_")},
            "params": {"runs": args.runs, "warmup": args.warmup,
                       "max_tokens": args.max_tokens, "temperature": 1.0,
                       "top_k": 20, "top_p": 1.0},
            "runs": runs,
            "aggregate": {
                "median_tok_s": median([r["weighted_tok_s"] for r in runs]) if runs else 0.0,
                "median_decode_tok_s": median([r["weighted_decode_tok_s"] for r in runs]) if runs else 0.0,
                "mean_tok_s": mean([r["weighted_tok_s"] for r in runs]) if runs else 0.0,
                "stdev_tok_s": pstdev([r["weighted_tok_s"] for r in runs]) if len(runs) > 1 else 0.0,
                "stdev_decode_tok_s": pstdev([r["weighted_decode_tok_s"] for r in runs]) if len(runs) > 1 else 0.0,
                "min_tok_s": min([r["weighted_tok_s"] for r in runs]) if runs else 0.0,
                "max_tok_s": max([r["weighted_tok_s"] for r in runs]) if runs else 0.0,
            },
        }
        text = json.dumps(out, indent=2, ensure_ascii=False)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text + "\n")
        print(json.dumps({
            "label": out["label"],
            "aggregate": out["aggregate"],
            "per_run_chat_median": [r["median_tok_s"] for r in runs],
            "acceptance_by_run": [r["acceptance"] for r in runs],
            "draft_totals": [r["draft_n"] for r in runs],
            "accepted_totals": [r["draft_accepted"] for r in runs],
        }, indent=2))
        return 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
