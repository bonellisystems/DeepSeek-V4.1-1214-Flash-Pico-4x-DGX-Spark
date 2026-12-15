#!/usr/bin/env python3
"""Exact Greedy Token & Top-K Logprob KL-Divergence Gate for Project Obsidian (DeepSeek-V4.1-Flash-1214).

Usage:
  1. Record gold reference on Pure Lossless Wave 1A baseline:
       python kl_parity_gate.py record --url http://127.0.0.1:8888/v1 --model DeepSeek-V4.1-Flash-1214 --out gold.json
  2. Compare any candidate optimization against gold reference:
       python kl_parity_gate.py compare --url http://127.0.0.1:8888/v1 --model DeepSeek-V4.1-Flash-1214 --gold gold.json --out diff.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

PROMPTS = [
    ("math_modular", "Compute 7^123 mod 101 step by step and end with the integer answer."),
    ("code_dijkstra", "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq."),
    ("code_rust", "Write a small Rust function implementing binary search on a sorted slice `&[i32]`."),
    ("json_struct", "Return a compact JSON object with keys `name`, `primes` (first 8 primes), and `sum`."),
    ("reasoning_logic", "Three boxes are labeled Apples, Oranges, and Mixed; all labels are wrong. You pick one fruit from Mixed and get an apple. Deduce every box's true contents concisely."),
    ("systems_cuda", "Explain in 4 sentences why warp-level reductions use `__shfl_down_sync` instead of shared memory on modern NVIDIA GPUs."),
    ("sql_query", "Write a SQL query finding the top 3 customers by total spend in 2026 from tables `customers(id, name)` and `orders(id, customer_id, amount, order_date)`."),
    ("prose_physics", "Explain the physical difference between group velocity and phase velocity in a dispersive wave medium in one concise paragraph."),
]


def query_one(url: str, api_key: str, model: str, prompt: str, max_tokens: int = 64) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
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
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = data["choices"][0]
    lp_content = (ch.get("logprobs") or {}).get("content") or []
    tokens = []
    for item in lp_content:
        top = {t["token"]: float(t["logprob"]) for t in (item.get("top_logprobs") or [])}
        tokens.append({"token": item["token"], "logprob": float(item["logprob"]), "top": top})
    return {
        "content": ch["message"].get("content") or "",
        "tokens": tokens,
        "completion_tokens": int((data.get("usage") or {}).get("completion_tokens", len(tokens))),
        "wall_s": round(dt, 4),
    }


def approx_kl(gold_top: dict[str, float], cand_top: dict[str, float]) -> float:
    """KL(P_gold || P_cand) over gold top-k support, using true top-k tail bound for missing keys."""
    keys = list(gold_top.keys())
    if not keys:
        return 0.0
    g_raw = [math.exp(gold_top[k]) for k in keys]
    g_sum = sum(g_raw) or 1.0
    g_p = [v / g_sum for v in g_raw]
    # Any token absent from cand top-k has logprob <= min(cand_top) (true tail upper bound, not -20!)
    tail_lp = (min(cand_top.values()) - 0.25) if cand_top else -10.0
    c_raw = [math.exp(cand_top.get(k, tail_lp)) for k in keys]
    c_sum = sum(c_raw) or 1e-12
    c_p = [max(v / c_sum, 1e-12) for v in c_raw]
    return max(0.0, sum(gp * math.log(max(gp, 1e-12) / cp) for gp, cp in zip(g_p, c_p)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "compare"])
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gold", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = {}
    for name, prompt in PROMPTS:
        results[name] = query_one(args.url, args.api_key, args.model, prompt, max_tokens=args.max_tokens)
        print(f"[{name:16s}] {results[name]['completion_tokens']:3d} tok in {results[name]['wall_s']:.2f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "record":
        out.write_text(json.dumps({"model": args.model, "prompts": results}, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded gold reference -> {out}")
        return 0

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))["prompts"]
    total_toks = 0
    exact_toks = 0
    exact_texts = 0
    first_tok_exact = 0
    kls = []
    lp_diffs = []
    per_prompt = {}
    for name, g in gold.items():
        c = results[name]
        gt = g["tokens"]
        ct = c["tokens"]
        n = min(len(gt), len(ct))
        matches = sum(1 for i in range(n) if gt[i]["token"] == ct[i]["token"])
        first_div = next((i for i in range(n) if gt[i]["token"] != ct[i]["token"]), n)
        if n > 0 and gt[0]["token"] == ct[0]["token"]:
            first_tok_exact += 1
        # Compare KL & logprob diffs on identical prefix positions (before any divergence shifts context)
        p_kls = []
        p_lpd = []
        for i in range(min(first_div + 1, n)):
            p_kls.append(approx_kl(gt[i]["top"], ct[i]["top"]))
            p_lpd.append(abs(gt[i]["logprob"] - ct[i]["logprob"]))
        kls.extend(p_kls)
        lp_diffs.extend(p_lpd)
        total_toks += n
        exact_toks += matches
        text_match = g["content"] == c["content"]
        exact_texts += int(text_match)
        per_prompt[name] = {
            "exact_text": text_match,
            "first_div_pos": first_div,
            "prefix_match": f"{first_div}/{n}",
            "mean_kl": round(sum(p_kls) / max(len(p_kls), 1), 6),
            "max_lp_diff": round(max(p_lpd) if p_lpd else 0.0, 5),
        }
        print(f"  {name:16s}: exact={text_match} first_div={first_div}/{n} mean_KL={per_prompt[name]['mean_kl']:.6f} max_dLP={per_prompt[name]['max_lp_diff']:.5f}")

    summary = {
        "exact_texts": f"{exact_texts}/{len(gold)}",
        "first_token_exact": f"{first_tok_exact}/{len(gold)}",
        "token_match_rate": round(exact_toks / max(total_toks, 1), 4),
        "mean_prefix_kl": round(sum(kls) / max(len(kls), 1), 6),
        "max_prefix_kl": round(max(kls) if kls else 0.0, 6),
        "mean_abs_lp_diff": round(sum(lp_diffs) / max(len(lp_diffs), 1), 5),
    }
    print("SUMMARY:", json.dumps(summary))
    out.write_text(json.dumps({"summary": summary, "per_prompt": per_prompt}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
