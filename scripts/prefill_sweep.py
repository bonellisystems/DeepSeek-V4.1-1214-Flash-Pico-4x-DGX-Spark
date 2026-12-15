#!/usr/bin/env python3
"""Cold prefill & warm prefix-cached TTFT sweep (16K -> 524K tokens) for OpenAI-compatible endpoints."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import Any


def build_unique_text(target_tokens: int, seed: int) -> str:
    """Build deterministic high-entropy text (prevents prefix hits across depths and defeats copy-collapse)."""
    rng = random.Random(seed)
    words = [
        "kernel", "matrix", "tensor", "router", "expert", "prefill", "decode", "memory",
        "fabric", "socket", "stream", "buffer", "cache", "vector", "scalar", "stride",
        "layout", "offset", "packet", "signal", "metric", "sample", "window", "cursor",
        "branch", "shader", "thread", "blocks", "shared", "global", "atomic", "reduce",
        "normed", "scaled", "packed", "sparse", "routed", "merged", "prefix", "suffix",
        "beacon", "cipher", "delta", "epoch", "frame", "graph", "index", "layer",
    ]
    # ~1.35 tokens per word+space; overshoot slightly or tune cleanly
    n_words = max(100, int(target_tokens * 0.76))
    parts = [f"SESSION_NONCE_{seed}_{target_tokens}: "]
    for i in range(n_words):
        parts.append(words[rng.randrange(len(words))])
        if (i + 1) % 24 == 0:
            parts.append(f" #{seed}-{i}.\n")
        else:
            parts.append(" ")
    parts.append("\nReply with the single word OK.")
    return "".join(parts)


def run_one(url: str, api_key: str, model: str, text: str, max_tokens: int = 16, timeout: float = 600.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            val = line[5:].strip()
            if not val or val == "[DONE]":
                continue
            evt = json.loads(val)
            if evt.get("usage"):
                usage = evt["usage"]
            ch = evt.get("choices") or []
            if ch and t_first is None:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    t_first = time.perf_counter()
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    pt = int(usage.get("prompt_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    tps = pt / ttft_s if ttft_s > 0 else 0.0
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft_s, 4),
        "prefill_tok_s": round(tps, 1),
        "wall_s": round(t_end - t0, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--depths", default="16384,32768,65536,131072,262144,524288")
    ap.add_argument("--warm-depth", type=int, default=131072)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    base_seed = int(time.time()) % 100000
    rows = []
    warm_text = None
    for idx, d in enumerate(depths):
        txt = build_unique_text(d, base_seed + idx * 17)
        r = run_one(args.url, args.api_key, args.model, txt)
        r["target_depth"] = d
        rows.append(r)
        print(
            f"cold {d:7d} -> actual={r['prompt_tokens']:7d} tok (cached={r['cached_tokens']:6d}) | "
            f"TTFT={r['ttft_s']:6.2f}s | {r['prefill_tok_s']:8.1f} tok/s",
            flush=True,
        )
        if d == args.warm_depth:
            warm_text = txt

    warm = None
    if warm_text is not None:
        # Append 128 new tokens on top of the exact same prefix to measure warm cached TTFT
        warm_probe = warm_text[:-30] + "\nExtra suffix check: confirm receipt with OK."
        warm = run_one(args.url, args.api_key, args.model, warm_probe)
        warm["target_depth"] = args.warm_depth
        print(
            f"WARM {args.warm_depth:7d} -> actual={warm['prompt_tokens']:7d} tok (cached={warm['cached_tokens']:6d}) | "
            f"TTFT={warm['ttft_s']*1000:.1f} ms",
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "cold": rows, "warm": warm}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
