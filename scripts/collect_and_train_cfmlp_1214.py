#!/usr/bin/env python3
"""Collect native 1214 DSGB10_STEP_LOG traces and train a 100% native cfmlp_1214.bin (pure NumPy AdamW) + calibrate GCOUPLE_CF & CF_TAIL."""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
import urllib.request
from pathlib import Path
import numpy as np


def _load_api_key() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"].strip()
    for cand in (
        os.environ.get("DSGB10_KEY_FILE"),
        str(Path.home() / ".ds1214_token"),
        str(Path.home() / "api-key"),
    ):
        if cand and Path(cand).is_file():
            return Path(cand).read_text(encoding="utf-8").strip()
    return ""


API_KEY = _load_api_key()
URL = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "DeepSeek-V4.1-Flash-1214"
STEP_LOG = Path("/tmp/ds1214_steps.jsonl")

PROMPTS = [
    ("code", False, 0.0, "Write a complete, production-ready Python implementation of a lock-free ring buffer and an async rate limiter with token bucket and sliding window algorithms. Include type annotations and docstrings."),
    ("code", False, 0.0, "Write a complete Rust module implementing a persistent red-black tree with insert, delete, range query, and iterator support. No external crates."),
    ("code", False, 0.0, "Write a CUDA C++ kernel and host wrapper for block-scaled FP8 matrix multiplication with double-buffered shared memory staging and warp-level epilogue reduction."),
    ("code", False, 0.0, "Implement a full SQL query planner and recursive CTE executor in TypeScript for an in-memory relational table engine with hash joins and B-tree indexes."),
    ("code", False, 0.0, "Write a Go HTTP/2 reverse proxy with circuit breaking, exponential backoff retries, Prometheus metrics, and graceful connection draining."),
    ("code", True, 0.0, "Design and implement an optimal dynamic programming solution in Python for weighted interval scheduling with cooldown windows and K parallel machines. Explain complexity."),
    ("code", True, 1.0, "Write a clean Python parser and evaluator for a small typed lambda calculus with Hindley-Milner type inference and let-polymorphism."),
    ("code", True, 1.0, "Write a C++20 coroutine-based epoll TCP server with zero-copy scatter-gather I/O and backpressure handling."),
    ("prose", False, 0.0, "Write a detailed, lucid technical essay explaining how RoCEv2 RDMA over lossless Ethernet works, covering PFC, ECN, DCQCN, queue pairs, memory regions, and tail-latency pitfalls."),
    ("prose", False, 0.0, "Write a comprehensive history and architectural breakdown of Mixture-of-Experts transformers from Shazeer 2017 through Switch, DeepSeek-V3 MLA, and Multi-Token Prediction."),
    ("prose", True, 1.0, "Write an engaging, vividly written short story set aboard a deep-space orbital telescope maintenance vessel encountering an unexpected gravitational lensing anomaly."),
    ("prose", False, 1.0, "Explain the physics of unified LPDDR5X memory bandwidth, L2 cache residency, arithmetic intensity, and roofline ceilings on modern Blackwell SoCs for an engineering audience."),
    ("math", True, 0.0, "Prove that there are infinitely many primes congruent to 3 modulo 4, and then solve: find all positive integers n such that n^3 + 3n + 1 is divisible by 7."),
    ("math", True, 1.0, "A fair 6-sided die is rolled repeatedly until the sum of the last two rolls is 7 or 11. Compute the exact expected number of rolls using a Markov chain system."),
    ("math", True, 1.0, "Find the number of ways to tile a 3x12 grid with 1x2 dominoes, deriving the exact linear recurrence and evaluating it step by step."),
    ("math", False, 0.0, "Derive the Euler-Lagrange equations for a double pendulum in generalized coordinates, linearize around the downward equilibrium, and compute the normal mode frequencies."),
    ("json", False, 0.0, "Generate a detailed JSON array of 12 realistic distributed-systems incident postmortems with keys: id, date, severity, service, root_cause, detection_delay_s, mitigation_steps (array), and action_items (array). Output raw JSON only."),
    ("json", False, 0.0, "Output a valid JSON OpenAPI 3.1 specification for a multi-tenant inference gateway supporting /v1/chat/completions, /v1/messages, /v1/models, and /health with full schemas."),
    ("json", True, 1.0, "Produce a structured JSON architecture plan comparing 4-node switchless RoCEv2 ring vs fat-tree switch topologies across latency, bisection bandwidth, cost, and failure modes."),
    ("chat", False, 0.0, "Compare Raft, Multi-Paxos, and Viewstamped Replication across leader election, log compaction, membership changes, and network partition recovery in a structured table and deep dive."),
    ("chat", True, 1.0, "I'm debugging a subtle C++ race condition where a CUDA graph executes fine at batch size 1..16 but sporadically returns NaN at batch size 64. Walk me through a systematic 8-step hardware/software debugging protocol."),
    ("chat", False, 1.0, "Create a comprehensive 14-day study and implementation roadmap for mastering GPU kernel engineering from PTX/SASS basics to TMA, WGMMA/TCGMM, and persistent schedules."),
    ("code", False, 1.0, "Write a Python library for streaming SSE JSON parsing with malformed UTF-8 recovery, chunk boundary splitting invariance, and comprehensive pytest unit tests."),
    ("code", True, 0.0, "Implement a fast suffix automaton (SAM) in C++17 supporting incremental character appends, longest repeated suffix lookup, and bounded memory rolling eviction."),
]

def run_req(cat: str, think: bool, temp: float, prompt: str, idx: int) -> int:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"[cal2-{idx}] {prompt}"}],
        "max_tokens": 768,
        "temperature": temp,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if think:
        payload["reasoning_effort"] = "low"
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read())
    dt = time.perf_counter() - t0
    comp = resp.get("usage", {}).get("completion_tokens", 0)
    print(f"  [{idx+1:02d}/{len(PROMPTS)}] {cat:5s} think={int(think)} T={temp:.1f} -> {comp:4d} tok in {dt:5.2f}s ({comp/max(dt,1e-3):5.1f} tok/s)", flush=True)
    return comp

def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))

def bce_loss(logits, y, m):
    # Numerically stable BCE with logits
    lae = np.maximum(logits, 0.0) + np.log1p(np.exp(-np.abs(logits)))
    return float(np.sum((lae - y * logits) * m) / np.maximum(np.sum(m), 1.0))

def fit_affine_1d(logits: np.ndarray, y: np.ndarray, m: np.ndarray):
    """Fit A * logits + B minimizing masked BCE via Newton-Raphson."""
    A, B = 1.0, 0.0
    for _ in range(30):
        z = A * logits + B
        p = sigmoid(z)
        w = np.maximum(p * (1.0 - p), 1e-6) * m
        gA = float(np.sum((p - y) * m * logits))
        gB = float(np.sum((p - y) * m))
        hAA = float(np.sum(w * logits * logits)) + 1e-4
        hAB = float(np.sum(w * logits))
        hBB = float(np.sum(w)) + 1e-4
        det = hAA * hBB - hAB * hAB
        if abs(det) < 1e-12:
            break
        dA = (hBB * gA - hAB * gB) / det
        dB = (-hAB * gA + hAA * gB) / det
        A -= dA
        B -= dB
        if abs(dA) + abs(dB) < 1e-6:
            break
    return A, B

def parse_steps(path: Path):
    reqs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "req" in r:
                reqs.append([])
            elif reqs:
                reqs[-1].append(r)
    X_g, Y_g, M_g = [], [], []
    X_s, Y_s, M_s = [], [], []
    tail_l, tail_y = [], []
    used = reqs[-len(PROMPTS):] if len(reqs) >= len(PROMPTS) else reqs
    for qi, st in enumerate(used):
        is_sampled = (qi < len(PROMPTS)) and (PROMPTS[qi][2] > 0.0)
        for a, b in zip(st[:-1], st[1:]):
            if "cf" not in a or len(a["cf"]) < 15:
                continue
            k_ver = b["R"] - 1
            if k_ver <= 0 or b["in"][1 : 1 + k_ver] != a["d"][:k_ver]:
                continue
            acc = b["n"] - 1
            y = [0.0] * 5
            m = [0.0] * 5
            for j in range(min(k_ver, 5)):
                if j < acc:
                    y[j] = 1.0
                    m[j] = 1.0
                elif j == acc:
                    m[j] = 1.0
            cf = [float(v) for v in a["cf"][:15]]
            if is_sampled:
                X_s.append(cf); Y_s.append(y); M_s.append(m)
            else:
                X_g.append(cf); Y_g.append(y); M_g.append(m)
            if "s" in a and len(a["s"]) >= 7 and acc >= 5 and k_ver >= 6:
                for d_idx in (5, 6):
                    if d_idx < k_ver and (d_idx == 5 or acc >= 6):
                        s_prev = max(float(a["s"][d_idx - 1]), 1e-6)
                        p_cond = min(max(float(a["s"][d_idx]) / s_prev, 1e-4), 1.0 - 1e-4)
                        tail_l.append(math.log(p_cond / (1.0 - p_cond)))
                        tail_y.append(1.0 if d_idx < acc else 0.0)
    return (X_g, Y_g, M_g), (X_s, Y_s, M_s), (tail_l, tail_y)

def main():
    global API_KEY, URL, STEP_LOG
    ap = argparse.ArgumentParser(description="Collect native 1214 DSGB10_STEP_LOG traces and train a cfmlp_1214_w1g.bin confidence gate.")
    ap.add_argument("--url", default=URL, help="Chat completions endpoint URL")
    ap.add_argument("--api-key", default=API_KEY, help="Bearer token (defaults to OPENAI_API_KEY / DSGB10_KEY_FILE / ~/.ds1214_token / ~/api-key)")
    ap.add_argument("--step-log", default=str(STEP_LOG), help="Path to DSGB10_STEP_LOG JSONL file")
    ap.add_argument("--out", default=str(Path.home() / "ds1214" / "cfmlp_1214_w1g.bin"), help="Output .bin path (5,536 bytes = 1,384 float32)")
    args = ap.parse_args()
    URL = args.url
    API_KEY = args.api_key
    STEP_LOG = Path(args.step_log)

    print(f"=== Collecting native 1214 traces ({len(PROMPTS)} diverse c=1 prompts) ===", flush=True)
    tot = 0
    for i, (cat, think, temp, pr) in enumerate(PROMPTS):
        tot += run_req(cat, think, temp, pr, i)
    time.sleep(0.5)
    print(f"Collected {tot} tokens -> parsing {STEP_LOG} ({STEP_LOG.stat().st_size/1e6:.2f} MB)", flush=True)

    (Xg, Yg, Mg), (Xs, Ys, Ms), (tail_l, tail_y) = parse_steps(STEP_LOG)
    print(f"Parsed anchors: greedy={len(Xg)}, sampled={len(Xs)}, tail_rows={len(tail_l)}", flush=True)

    use_X = np.array(Xg, dtype=np.float64) if len(Xg) >= 1200 else np.array(Xg + Xs, dtype=np.float64)
    use_Y = np.array(Yg, dtype=np.float64) if len(Xg) >= 1200 else np.array(Yg + Ys, dtype=np.float64)
    use_M = np.array(Mg, dtype=np.float64) if len(Xg) >= 1200 else np.array(Mg + Ms, dtype=np.float64)

    rng = np.random.default_rng(20261215)
    perm = rng.permutation(len(use_X))
    nv = max(300, len(use_X) // 6)
    tr_i, va_i = perm[:-nv], perm[-nv:]
    Xt, Yt, Mt = use_X[tr_i], use_Y[tr_i], use_M[tr_i]
    Xv, Yv, Mv = use_X[va_i], use_Y[va_i], use_M[va_i]

    mu = Xt.mean(axis=0)
    sd = Xt.std(axis=0) + 1e-6
    Xtn = (Xt - mu) / sd
    Xvn = (Xv - mu) / sd
    Ct, Cv = Xt[:, :5], Xv[:, :5]

    # Vectorized AdamW on 15->64->5 residual MLP: q = a * c + relu(xn @ w1.T + b1) @ w2.T + b2
    w1 = rng.normal(0.0, math.sqrt(2.0 / 15.0) * 0.5, size=(64, 15))
    b1 = np.zeros(64)
    w2 = np.zeros((5, 64))
    b2 = np.zeros(5)
    a_v = np.ones(5)

    params = [w1, b1, w2, b2, a_v]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]

    base_val = bce_loss(Cv, Yv, Mv)
    best_val = base_val
    best_p = None
    step_t = 0
    epochs = 80
    bs = 256
    lr0 = 3e-3
    wd = 2e-2

    for ep in range(epochs):
        idx = rng.permutation(len(Xt))
        lr = lr0 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
        for s0 in range(0, len(Xt), bs):
            b = idx[s0 : s0 + bs]
            xb, cb, yb, mb = Xtn[b], Ct[b], Yt[b], Mt[b]
            denom = max(float(np.sum(mb)), 1.0)
            pre = xb @ w1.T + b1
            h = np.maximum(pre, 0.0)
            q = cb * a_v + h @ w2.T + b2
            dq = (sigmoid(q) - yb) * mb / denom
            ga = np.sum(dq * cb, axis=0)
            gb2 = np.sum(dq, axis=0)
            gw2 = dq.T @ h
            dh = (dq @ w2) * (pre > 0.0)
            gb1 = np.sum(dh, axis=0)
            gw1 = dh.T @ xb
            grads = [gw1, gb1, gw2, gb2, ga]
            wds = [wd, 0.0, wd, 0.0, 0.0]
            step_t += 1
            for k in range(5):
                m_st[k] = 0.9 * m_st[k] + 0.1 * grads[k]
                v_st[k] = 0.999 * v_st[k] + 0.001 * (grads[k] ** 2)
                mh = m_st[k] / (1.0 - 0.9 ** step_t)
                vh = v_st[k] / (1.0 - 0.999 ** step_t)
                params[k] -= lr * (mh / (np.sqrt(vh) + 1e-8) + wds[k] * params[k])
        hv = np.maximum(Xvn @ w1.T + b1, 0.0)
        qv = Cv * a_v + hv @ w2.T + b2
        vl = bce_loss(qv, Yv, Mv)
        if vl < best_val:
            best_val = vl
            best_p = [p.copy() for p in params]

    print(f"CF-MLP Val BCE: shipped={base_val:.5f} -> trained={best_val:.5f} (delta={best_val - base_val:+.5f})", flush=True)
    assert best_p is not None and best_val < base_val, "Trained CF-MLP did not improve!"
    w1, b1, w2, b2, a_v = best_p

    words = []
    words.extend(mu.astype(np.float32).tolist())
    words.extend(sd.astype(np.float32).tolist())
    for row in w1.astype(np.float32):
        words.extend(row.tolist())
    words.extend(b1.astype(np.float32).tolist())
    for row in w2.astype(np.float32):
        words.extend(row.tolist())
    words.extend(b2.astype(np.float32).tolist())
    words.extend(a_v.astype(np.float32).tolist())
    assert len(words) == 1384
    out_bin = Path(args.out)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(struct.pack("<1384f", *words))
    print(f"Saved {out_bin} ({out_bin.stat().st_size} bytes)", flush=True)

    if len(Xs) >= 200:
        Xs_a = np.array(Xs, dtype=np.float64)
        Ys_a = np.array(Ys, dtype=np.float64)
        Ms_a = np.array(Ms, dtype=np.float64)
        hs = np.maximum(((Xs_a - mu) / sd) @ w1.T + b1, 0.0)
        lgs = Xs_a[:, :5] * a_v + hs @ w2.T + b2
        raw_s = bce_loss(lgs, Ys_a, Ms_a)
        A, B = fit_affine_1d(lgs, Ys_a, Ms_a)
        cal_s = bce_loss(A * lgs + B, Ys_a, Ms_a)
        print(f"DSGB10_GCOUPLE_CF (n={len(Xs)} sampled): {A:.4f},{B:.4f} | BCE {raw_s:.5f} -> {cal_s:.5f}", flush=True)
        # Also fit shipped head GCOUPLE_CFB on sampled!
        raw_sb = bce_loss(Xs_a[:, :5], Ys_a, Ms_a)
        Ab, Bb = fit_affine_1d(Xs_a[:, :5], Ys_a, Ms_a)
        cal_sb = bce_loss(Ab * Xs_a[:, :5] + Bb, Ys_a, Ms_a)
        print(f"DSGB10_GCOUPLE_CFB (n={len(Xs)} sampled): {Ab:.4f},{Bb:.4f} | BCE {raw_sb:.5f} -> {cal_sb:.5f}", flush=True)

    if len(tail_l) >= 30:
        tl = np.array(tail_l, dtype=np.float64)
        ty = np.array(tail_y, dtype=np.float64)
        tm = np.ones_like(ty)
        raw_t = bce_loss(tl, ty, tm)
        ta, tb = fit_affine_1d(tl, ty, tm)
        cal_t = bce_loss(ta * tl + tb, ty, tm)
        print(f"DSGB10_CF_TAIL (n={len(tail_l)} tail): {ta:.4f},{tb:.4f} | BCE {raw_t:.5f} -> {cal_t:.5f}", flush=True)

if __name__ == "__main__":
    main()
