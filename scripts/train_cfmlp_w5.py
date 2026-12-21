#!/usr/bin/env python3
"""Wave 5 Batch-Calibrated (C=1..176) CF-MLP Collector, Trainer & Binary Verifier (`cfmlp_1214_w5.bin`).

Writes the EXACT byte-for-byte binary format loaded by `engine/model/spec.cu` (`DSGB10_CF_MLP`)
and executed by `engine/dspark/dspark.cu` (`cf_mlp_kernel` + hardened `cf_mlp_batch_kernel`
under `DSGB10_CF_MLP_BATCH=1`):
  - Exact size: `1,384` IEEE-754 little-endian `float32` words (`5,536` bytes, NO extra header)
  - Exact layout:
      mu[15]       -> [   0 :   15]   (feature means; all finite)
      sd[15]       -> [  15 :   30]   (feature stddevs; strictly finite and > 1e-6)
      w1[64][15]   -> [  30 :  990]   (hidden layer weights, row-major)
      b1[64]       -> [ 990 : 1054]   (hidden layer bias)
      w2[5][64]    -> [1054 : 1374]   (output layer weights, row-major)
      b2[5]        -> [1374 : 1379]   (output layer bias)
      a[5]         -> [1379 : 1384]   (residual skip scale on shipped confidence logits c[0..4])
  - Exact forward pass:
      x_norm[i] = (raw[i] - mu[i]) / sd[i]
      h[k]      = max(0, b1[k] + sum_i w1[k][i] * x_norm[i])
      lg[j]     = a[j] * raw[j] + b2[j] + sum_k w2[j][k] * h[k]

Subcommands:
  1. `collect`: Run a diverse balanced C=1 (prose/code/reasoning/agentic) + concurrent batch
                (C=4, 16, 64, 128) workload against live `:8888/v1` while `DSGB10_STEP_LOG` /
                `DSGB10_FEAT_DUMP` log traces, AND/OR ingest existing `DSGB10_FEAT_DUMP`
                (`0x44465432`) binary dumps and `DSGB10_STEP_LOG` JSONL logs into a unified
                `CFW5` trace binary dataset!
  2. `train`:   Train a regularized 15->64->5 residual MLP calibrated across solo (`C=1`) and
                batch (`C=4..176`) survival regimes, strictly gated on held-out Val BCE against
                `cfmlp_1214_w1g.bin` (auto-rejects if Val BCE does not strictly improve!),
                validate every `dspark.cu` binary invariant, and export `cfmlp_1214_w5.bin`.
  3. `verify`:  Audit any CF-MLP `.bin` file against `dspark.cu` / `spec.cu` binary invariants
                and compute the exact `spec.cu` FNV-1a 32-bit hash.

Python 3.10+ stdlib-first with automatic NumPy vectorization when installed (zero required deps).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Sequence
import urllib.request

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

# Exact constants from `engine/dspark/dspark.h`
CF_D = 5  # kCfD = kDraftModel
CF_IN = 3 * CF_D  # 15: [c0..c4, margin0..4, logp0..4]
CF_HID = 64  # kCfHid
CF_WORDS = 2 * CF_IN + CF_HID * CF_IN + CF_HID + CF_D * CF_HID + CF_D + CF_D  # 1384
CF_BYTES = CF_WORDS * 4  # 5536
CF_SD_MIN = 1e-6

# `engine/model/prefill.cu` DSGB10_FEAT_DUMP magic & row width (kMainK + kDim = 20480 BF16)
FEAT_DUMP_MAGIC = 0x44465432  # "2TFD" little-endian
FEAT_DUMP_ROW_ELEMS = 4 * 5120  # 20480 BF16 values per token row

# Compact Wave 5 CF-MLP training dataset binary container
CFW5_DATASET_MAGIC = b"CFW5\x00\x00\x00\x01"
CFW5_RECORD_STRUCT = struct.Struct("<15f5f5fIB3x")  # 108 bytes per anchor record
CFW5_HEADER_STRUCT = struct.Struct("<8sII")  # 16 bytes header

MAX_CONCURRENCY = 176
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"
DEFAULT_URL = "http://127.0.0.1:8888/v1"


# ============================================================================
# 1. Diverse Balanced C=1..176 Workload Prompts (Prose / Code / Reasoning / Agentic)
# ============================================================================

WORKLOAD_PROMPTS: tuple[tuple[str, bool, float, str], ...] = (
    # Code (greedy + sampled, thinking + non-thinking)
    ("code", False, 0.0, "Write a clean Python implementation of a bounded lock-free style ring buffer and token-bucket rate limiter with type annotations."),
    ("code", False, 0.0, "Write a Rust module implementing a generic binary heap priority queue with decrease-key support using only std."),
    ("code", True, 0.0, "Design and implement a dynamic programming algorithm in Python for weighted interval scheduling with cooldown windows. Explain complexity."),
    ("code", True, 0.7, "Write a C++17 suffix automaton supporting incremental token appends, longest repeated suffix lookup, and bounded memory usage."),
    ("code", False, 0.6, "Implement an incremental streaming SSE JSON line parser in Python with chunk-boundary invariance and malformed UTF-8 recovery."),
    ("code", False, 0.0, "Write a SQL query planner helper in TypeScript supporting hash joins, predicate pushdown, and projection pruning."),
    # Prose / Technical Systems
    ("prose", False, 0.0, "Write a clear technical explanation of how lossless RoCEv2 RDMA ring collectives operate, covering queue pairs, ECN, PFC, and tail latency."),
    ("prose", False, 0.0, "Explain unified LPDDR5X memory bandwidth, L2 cache residency, arithmetic intensity, and roofline ceilings on modern SoC accelerators."),
    ("prose", True, 0.8, "Write a vivid short story set aboard an orbital observatory crew repairing a cryogenic spectrometer during a solar flare."),
    ("prose", False, 0.7, "Trace the architectural evolution of Mixture-of-Experts transformers from sparse gating through multi-head latent attention and multi-token prediction."),
    # Math / Reasoning
    ("reasoning", True, 0.0, "Prove there are infinitely many primes congruent to 3 modulo 4, and find all positive integers n such that n^3 + 3n + 1 is divisible by 7."),
    ("reasoning", True, 0.7, "A fair 6-sided die is rolled repeatedly until the sum of the last two rolls is 7 or 11. Compute the exact expected number of rolls via a Markov chain."),
    ("reasoning", True, 0.0, "Find the number of ways to tile a 3x12 rectangle with 1x2 dominoes by deriving the exact linear recurrence and evaluating it step by step."),
    ("reasoning", False, 0.0, "Derive the Euler-Lagrange equations for a double pendulum, linearize around downward equilibrium, and find the normal mode frequencies."),
    # Agentic / Structured JSON & Tool Planning
    ("agentic", False, 0.0, "Output a valid JSON array of 8 distributed-systems incident postmortems with keys: id, severity, service, root_cause, mitigation_steps, action_items. Raw JSON only."),
    ("agentic", False, 0.0, "Produce a structured OpenAPI 3.1 JSON schema for an inference gateway exposing /v1/chat/completions, /v1/models, and /health."),
    ("agentic", True, 0.6, "You are debugging a race condition where a fused GPU kernel passes at batch size 1..16 but produces NaN at batch size 64. Output an 8-step diagnostic checklist in JSON."),
    ("agentic", False, 0.0, "Given tool definitions read_file(path), search_code(pattern), and run_tests(target), output a concise multi-step JSON plan to diagnose a failing memory leak."),
)


def load_api_key(api_key: str = "", api_key_file: str = "") -> str:
    """Resolve bearer token from CLI arg, env, or standard key-file fallbacks."""
    if api_key and api_key.strip():
        return api_key.strip()
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return os.environ["OPENAI_API_KEY"].strip()
    cands = [
        api_key_file.strip() if api_key_file else "",
        os.environ.get("DSGB10_KEY_FILE", "").strip(),
        str(Path.home() / ".ds1214_token"),
        str(Path.home() / "api-key"),
    ]
    for c in cands:
        if not c:
            continue
        p = Path(os.path.expanduser(c))
        if p.is_file():
            try:
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                continue
    return ""


# ============================================================================
# 2. Exact `dspark.cu` / `spec.cu` CF-MLP Binary Codec, Verifier & Evaluator
# ============================================================================


@dataclass
class TraceRecord:
    cf: list[float]  # 15 features: c[0..4], margin[0..4], logp[0..4]
    y: list[float]  # 5 acceptance labels
    m: list[float]  # 5 survival masks
    batch_c: int = 1
    is_sampled: bool = False


def fnv1a_32(data: bytes) -> int:
    """Exact FNV-1a 32-bit hash matching `engine/model/spec.cu` (`DSGB10_CF_MLP` startup log)."""
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def pack_cfmlp_weights(W: dict[str, Any]) -> bytes:
    """Pack CF-MLP weight dict into exact 5,536-byte (`<1384f`) binary consumed by `dspark.cu`."""
    mu = [float(v) for v in W["mu"]]
    sd = [float(v) for v in W["sd"]]
    w1 = [[float(v) for v in row] for row in W["w1"]]
    b1 = [float(v) for v in W["b1"]]
    w2 = [[float(v) for v in row] for row in W["w2"]]
    b2 = [float(v) for v in W["b2"]]
    a_v = [float(v) for v in W["a"]]

    if len(mu) != CF_IN or len(sd) != CF_IN:
        raise ValueError(f"mu/sd must have length {CF_IN}, got {len(mu)}/{len(sd)}")
    if len(w1) != CF_HID or any(len(r) != CF_IN for r in w1):
        raise ValueError(f"w1 must have shape ({CF_HID}, {CF_IN})")
    if len(b1) != CF_HID:
        raise ValueError(f"b1 must have length {CF_HID}")
    if len(w2) != CF_D or any(len(r) != CF_HID for r in w2):
        raise ValueError(f"w2 must have shape ({CF_D}, {CF_HID})")
    if len(b2) != CF_D or len(a_v) != CF_D:
        raise ValueError(f"b2/a must have length {CF_D}")

    words: list[float] = []
    words.extend(mu)
    words.extend(sd)
    for row in w1:
        words.extend(row)
    words.extend(b1)
    for row in w2:
        words.extend(row)
    words.extend(b2)
    words.extend(a_v)
    if len(words) != CF_WORDS:
        raise ValueError(f"Expected {CF_WORDS} float32 words, got {len(words)}")
    return struct.pack(f"<{CF_WORDS}f", *words)


def unpack_cfmlp_weights(raw: bytes) -> dict[str, Any]:
    """Unpack exact 5,536-byte `dspark.cu` CF-MLP binary into structured dict."""
    if len(raw) != CF_BYTES:
        raise ValueError(f"CF-MLP binary must be exactly {CF_BYTES} bytes ({CF_WORDS} float32), got {len(raw)}")
    w = list(struct.unpack(f"<{CF_WORDS}f", raw))
    o = 0

    def take(n: int) -> list[float]:
        nonlocal o
        v = w[o : o + n]
        o += n
        return v

    return {
        "mu": take(CF_IN),
        "sd": take(CF_IN),
        "w1": [take(CF_IN) for _ in range(CF_HID)],
        "b1": take(CF_HID),
        "w2": [take(CF_HID) for _ in range(CF_D)],
        "b2": take(CF_D),
        "a": take(CF_D),
    }


def validate_cfmlp_bytes(raw: bytes) -> dict[str, Any]:
    """Strictly verify CF-MLP binary bytes against `spec.cu` + `dspark.cu` invariants."""
    errors: list[str] = []
    if len(raw) != CF_BYTES:
        return {
            "ok": False,
            "bytes": len(raw),
            "expected_bytes": CF_BYTES,
            "words": len(raw) // 4,
            "expected_words": CF_WORDS,
            "errors": [f"invalid byte size: {len(raw)} != {CF_BYTES}"],
        }

    words = struct.unpack(f"<{CF_WORDS}f", raw)
    non_finite = [i for i, v in enumerate(words) if not math.isfinite(v)]
    if non_finite:
        errors.append(f"{len(non_finite)} non-finite float32 weight(s) (first idx={non_finite[0]})")

    sd = words[CF_IN : 2 * CF_IN]
    bad_sd = [(i, v) for i, v in enumerate(sd) if (not math.isfinite(v)) or v <= CF_SD_MIN]
    if bad_sd:
        errors.append(f"sd <= {CF_SD_MIN} at indices {[i for i, _ in bad_sd]}")

    a_v = words[CF_WORDS - CF_D : CF_WORDS]
    max_abs = max((abs(v) for v in words if math.isfinite(v)), default=0.0)
    if max_abs > 1e4:
        errors.append(f"extreme weight magnitude detected: max_abs={max_abs:.2f}")

    # Smoke forward pass on zero vector and bounded random vector to guarantee finite logits
    W = unpack_cfmlp_weights(raw)
    if not errors:
        for sample in ([0.0] * CF_IN, [1.5] * CF_IN, [-2.0] * CF_IN):
            lg = forward_cfmlp_single(W, sample)
            if any(not math.isfinite(x) for x in lg):
                errors.append("forward pass emitted non-finite logit")
                break

    h32 = fnv1a_32(raw)
    return {
        "ok": len(errors) == 0,
        "bytes": len(raw),
        "expected_bytes": CF_BYTES,
        "words": CF_WORDS,
        "fnv1a_hex": f"{h32:08x}",
        "min_sd": round(min(sd), 6) if all(math.isfinite(v) for v in sd) else None,
        "max_sd": round(max(sd), 6) if all(math.isfinite(v) for v in sd) else None,
        "max_abs_weight": round(max_abs, 6),
        "residual_a": [round(v, 5) for v in a_v],
        "errors": errors,
    }


def load_cfmlp_bin(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    rep = validate_cfmlp_bytes(raw)
    if not rep["ok"]:
        raise ValueError(f"Invalid CF-MLP binary {path}: {'; '.join(rep['errors'])}")
    return unpack_cfmlp_weights(raw)


def save_cfmlp_bin(path: str | Path, W: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically write a 5,536-byte `dspark.cu` CF-MLP binary."""
    raw = pack_cfmlp_weights(W)
    rep = validate_cfmlp_bytes(raw)
    if not rep["ok"]:
        raise ValueError(f"Refusing to write invalid CF-MLP binary: {'; '.join(rep['errors'])}")
    out_p = Path(os.path.expanduser(str(path)))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_p.write_bytes(raw)
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    # Round-trip readback verification
    readback = validate_cfmlp_bytes(out_p.read_bytes())
    if not readback["ok"] or readback["fnv1a_hex"] != rep["fnv1a_hex"]:
        raise RuntimeError(f"Round-trip readback mismatch on {out_p}")
    return readback


def forward_cfmlp_single(W: dict[str, Any], x: Sequence[float]) -> list[float]:
    """Exact scalar reference forward pass matching `cf_mlp_kernel` & `cf_mlp_batch_kernel`."""
    mu, sd, w1, b1, w2, b2, a_v = W["mu"], W["sd"], W["w1"], W["b1"], W["w2"], W["b2"], W["a"]
    xn = [(x[i] - mu[i]) / sd[i] for i in range(CF_IN)]
    h = [0.0] * CF_HID
    for k in range(CF_HID):
        s = b1[k]
        wk = w1[k]
        for i in range(CF_IN):
            s += wk[i] * xn[i]
        h[k] = s if s > 0.0 else 0.0
    out = [0.0] * CF_D
    for j in range(CF_D):
        q = a_v[j] * x[j] + b2[j]
        wj = w2[j]
        for k in range(CF_HID):
            hk = h[k]
            if hk > 0.0:
                q += wj[k] * hk
        out[j] = q
    return out


def _bce_logit_scalar(q: float, y: float) -> float:
    if q > 0.0:
        return q + math.log1p(math.exp(-q)) - y * q
    return math.log1p(math.exp(q)) - y * q


def eval_shipped_bce(records: Sequence[TraceRecord], weights: Sequence[float] | None = None) -> float:
    """Evaluate masked BCE of raw shipped confidence head logits (`cf[0..4]`)."""
    loss = 0.0
    tot = 0.0
    for idx, rec in enumerate(records):
        sw = float(weights[idx]) if weights is not None else 1.0
        for j in range(CF_D):
            mj = rec.m[j]
            if mj <= 0.0:
                continue
            w = sw * mj
            loss += w * _bce_logit_scalar(rec.cf[j], rec.y[j])
            tot += w
    return loss / max(tot, 1e-12)


def eval_cfmlp_bce(
    W: dict[str, Any],
    records: Sequence[TraceRecord],
    weights: Sequence[float] | None = None,
) -> float:
    """Evaluate masked BCE of a CF-MLP weight dict on `records`."""
    if not records:
        return 0.0
    if np is not None:
        X = np.array([r.cf for r in records], dtype=np.float64)
        Y = np.array([r.y for r in records], dtype=np.float64)
        M = np.array([r.m for r in records], dtype=np.float64)
        if weights is not None:
            M = M * np.array(weights, dtype=np.float64)[:, None]
        mu = np.array(W["mu"], dtype=np.float64)
        sd = np.array(W["sd"], dtype=np.float64)
        w1 = np.array(W["w1"], dtype=np.float64)
        b1 = np.array(W["b1"], dtype=np.float64)
        w2 = np.array(W["w2"], dtype=np.float64)
        b2 = np.array(W["b2"], dtype=np.float64)
        a_v = np.array(W["a"], dtype=np.float64)
        h = np.maximum(((X - mu) / sd) @ w1.T + b1, 0.0)
        q = X[:, :CF_D] * a_v + h @ w2.T + b2
        lae = np.maximum(q, 0.0) + np.log1p(np.exp(-np.abs(q)))
        return float(np.sum((lae - Y * q) * M) / max(float(np.sum(M)), 1e-12))

    loss = 0.0
    tot = 0.0
    for idx, rec in enumerate(records):
        sw = float(weights[idx]) if weights is not None else 1.0
        q = forward_cfmlp_single(W, rec.cf)
        for j in range(CF_D):
            mj = rec.m[j]
            if mj <= 0.0:
                continue
            w = sw * mj
            loss += w * _bce_logit_scalar(q[j], rec.y[j])
            tot += w
    return loss / max(tot, 1e-12)


def fit_affine_1d(logits: Sequence[float], y: Sequence[float], m: Sequence[float] | None = None) -> tuple[float, float]:
    """Fit scalar affine calibration `A * z + B` minimizing masked BCE via Newton-Raphson."""
    if not logits:
        return 1.0, 0.0
    A, B = 1.0, 0.0
    for _ in range(30):
        gA = gB = hAA = hAB = hBB = 0.0
        for idx, z0 in enumerate(logits):
            mj = 1.0 if m is None else float(m[idx])
            if mj <= 0.0:
                continue
            z = max(-30.0, min(30.0, A * z0 + B))
            p = 1.0 / (1.0 + math.exp(-z))
            w = max(p * (1.0 - p), 1e-6) * mj
            diff = (p - float(y[idx])) * mj
            gA += diff * z0
            gB += diff
            hAA += w * z0 * z0
            hAB += w * z0
            hBB += w
        hAA += 1e-4
        hBB += 1e-4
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


# ============================================================================
# 3. `CFW5` Dataset Codec, `DSGB10_STEP_LOG` & `DSGB10_FEAT_DUMP` Ingestion
# ============================================================================


def save_cfw5_dataset(path: str | Path, records: Sequence[TraceRecord]) -> dict[str, Any]:
    """Write a compact `CFW5` binary trace dataset with explicit magic header."""
    out_p = Path(os.path.expanduser(str(path)))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    chunks = [CFW5_HEADER_STRUCT.pack(CFW5_DATASET_MAGIC, len(records), 0)]
    for r in records:
        if len(r.cf) != CF_IN or len(r.y) != CF_D or len(r.m) != CF_D:
            raise ValueError("Malformed TraceRecord dimensions")
        chunks.append(
            CFW5_RECORD_STRUCT.pack(
                *r.cf,
                *r.y,
                *r.m,
                max(1, min(MAX_CONCURRENCY, int(r.batch_c))),
                1 if r.is_sampled else 0,
            )
        )
    blob = b"".join(chunks)
    tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_p.write_bytes(blob)
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return {"path": str(out_p), "records": len(records), "bytes": len(blob), "magic": CFW5_DATASET_MAGIC.hex()}


def load_cfw5_dataset(path: str | Path) -> list[TraceRecord]:
    """Read and validate a `CFW5` binary trace dataset."""
    raw = Path(os.path.expanduser(str(path))).read_bytes()
    if len(raw) < CFW5_HEADER_STRUCT.size:
        raise ValueError(f"Truncated CFW5 dataset header: {len(raw)} bytes")
    magic, count, _ = CFW5_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != CFW5_DATASET_MAGIC:
        raise ValueError(f"Invalid CFW5 magic: {magic!r} != {CFW5_DATASET_MAGIC!r}")
    expected = CFW5_HEADER_STRUCT.size + count * CFW5_RECORD_STRUCT.size
    if len(raw) != expected:
        raise ValueError(f"CFW5 size mismatch: {len(raw)} != {expected} for {count} records")
    records: list[TraceRecord] = []
    off = CFW5_HEADER_STRUCT.size
    for _ in range(count):
        vals = CFW5_RECORD_STRUCT.unpack_from(raw, off)
        off += CFW5_RECORD_STRUCT.size
        records.append(
            TraceRecord(
                cf=list(vals[0:15]),
                y=list(vals[15:20]),
                m=list(vals[20:25]),
                batch_c=int(vals[25]),
                is_sampled=bool(vals[26]),
            )
        )
    return records


def inspect_feat_dump_file(path: str | Path) -> dict[str, Any]:
    """Parse and validate a `DSGB10_FEAT_DUMP` (`0x44465432`) binary file from `engine/model/prefill.cu`."""
    p = Path(os.path.expanduser(str(path)))
    fsize = p.stat().st_size
    if fsize < 32:
        raise ValueError(f"{p}: too small for DSGB10_FEAT_DUMP header ({fsize} bytes)")
    with p.open("rb") as f:
        hdr = struct.unpack("<8i", f.read(32))
        magic, a_pos, m_toks, rq = hdr[0], hdr[1], hdr[2], hdr[3]
        if magic != FEAT_DUMP_MAGIC:
            raise ValueError(f"{p}: bad DSGB10_FEAT_DUMP magic 0x{magic & 0xFFFFFFFF:08x} != 0x{FEAT_DUMP_MAGIC:08x}")
        if m_toks < 0 or (32 + m_toks * 4) > fsize:
            raise ValueError(f"{p}: truncated token header (M={m_toks}, size={fsize})")
        toks = list(struct.unpack(f"<{m_toks}i", f.read(m_toks * 4))) if m_toks > 0 else []
    payload_bytes = fsize - (32 + m_toks * 4)
    bf16_elems_per_row = (payload_bytes // (2 * m_toks)) if m_toks > 0 else 0
    return {
        "path": str(p),
        "magic_hex": f"{magic & 0xFFFFFFFF:08x}",
        "pos_a": a_pos,
        "num_tokens": m_toks,
        "rq": rq,
        "bf16_row_elems": bf16_elems_per_row,
        "matches_kFeatRow": (bf16_elems_per_row == FEAT_DUMP_ROW_ELEMS) if m_toks > 0 else True,
        "sample_tokens": toks[:8],
        "bytes": fsize,
    }


def ingest_feat_dump_dir(path: str | Path) -> dict[str, Any]:
    """Validate all `DSGB10_FEAT_DUMP` (`0x44465432`) binary chunks in a directory or single file."""
    p = Path(os.path.expanduser(str(path)))
    files = sorted(p.glob("*.bin")) if p.is_dir() else ([p] if p.is_file() else [])
    parsed: list[dict[str, Any]] = []
    total_tokens = 0
    for fp in files:
        # Skip CFW5 datasets if mixed into same directory
        head = fp.read_bytes()[:8]
        if head == CFW5_DATASET_MAGIC:
            continue
        info = inspect_feat_dump_file(fp)
        parsed.append(info)
        total_tokens += int(info["num_tokens"])
    return {
        "source": str(p),
        "chunks_validated": len(parsed),
        "total_tokens": total_tokens,
        "chunks": parsed,
    }


def parse_step_log_records(
    step_log_path: str | Path,
    *,
    default_batch_c: int = 1,
    default_sampled: bool = False,
) -> tuple[list[TraceRecord], list[tuple[float, float]]]:
    """Parse `DSGB10_STEP_LOG` JSONL into `TraceRecord`s + `(tail_logit, tail_y)` pairs."""
    p = Path(os.path.expanduser(str(step_log_path)))
    if not p.is_file():
        return [], []
    reqs: list[tuple[int, bool, list[dict[str, Any]]]] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "req" in obj:
                req_c = int(obj.get("batch_c") or obj.get("concurrency") or default_batch_c)
                req_s = bool(obj.get("is_sampled", obj.get("temperature", 0.0) > 0.0)) if ("is_sampled" in obj or "temperature" in obj) else default_sampled
                reqs.append((max(1, min(MAX_CONCURRENCY, req_c)), req_s, []))
            elif reqs:
                reqs[-1][2].append(obj)

    records: list[TraceRecord] = []
    tail_pairs: list[tuple[float, float]] = []
    for req_c, req_s, steps in reqs:
        for a, b in zip(steps[:-1], steps[1:]):
            cf_raw = a.get("cf")
            if not isinstance(cf_raw, list) or len(cf_raw) < CF_IN:
                continue
            k_ver = int(b.get("R", 0)) - 1
            b_in = b.get("in") or []
            a_d = a.get("d") or []
            if k_ver <= 0 or b_in[1 : 1 + k_ver] != a_d[:k_ver]:
                continue
            acc = int(b.get("n", 1)) - 1
            y = [0.0] * CF_D
            m = [0.0] * CF_D
            for j in range(min(k_ver, CF_D)):
                if j < acc:
                    y[j] = 1.0
                    m[j] = 1.0
                elif j == acc:
                    m[j] = 1.0
            cf = [float(v) for v in cf_raw[:CF_IN]]
            if not all(math.isfinite(v) for v in cf):
                continue
            step_c = int(a.get("batch_c") or a.get("concurrency") or req_c)
            records.append(
                TraceRecord(
                    cf=cf,
                    y=y,
                    m=m,
                    batch_c=max(1, min(MAX_CONCURRENCY, step_c)),
                    is_sampled=bool(a.get("is_sampled", req_s)),
                )
            )
            surv = a.get("s")
            if isinstance(surv, list) and len(surv) >= 7 and acc >= CF_D and k_ver >= 6:
                for d_idx in (5, 6):
                    if d_idx < k_ver and (d_idx == 5 or acc >= 6):
                        s_prev = max(float(surv[d_idx - 1]), 1e-6)
                        p_cond = min(max(float(surv[d_idx]) / s_prev, 1e-4), 1.0 - 1e-4)
                        tail_pairs.append((math.log(p_cond / (1.0 - p_cond)), 1.0 if d_idx < acc else 0.0))
    return records, tail_pairs


def load_any_dataset_sources(sources: Sequence[str]) -> tuple[list[TraceRecord], list[tuple[float, float]]]:
    """Load records from mixed `CFW5` `.bin` and `DSGB10_STEP_LOG` `.jsonl` paths (supports `C=64:path`)."""
    all_recs: list[TraceRecord] = []
    all_tails: list[tuple[float, float]] = []
    for raw_spec in sources:
        batch_override: int | None = None
        spec = raw_spec
        if spec.startswith("C=") and ":" in spec:
            prefix, rest = spec.split(":", 1)
            batch_override = max(1, min(MAX_CONCURRENCY, int(prefix[2:])))
            spec = rest
        p = Path(os.path.expanduser(spec))
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        head = p.read_bytes()[:8]
        if head == CFW5_DATASET_MAGIC:
            recs = load_cfw5_dataset(p)
            if batch_override is not None:
                for r in recs:
                    r.batch_c = batch_override
            all_recs.extend(recs)
        else:
            recs, tails = parse_step_log_records(p, default_batch_c=batch_override or 1)
            all_recs.extend(recs)
            all_tails.extend(tails)
    return all_recs, all_tails


# ============================================================================
# 4. Balanced Multi-Regime Training (NumPy Vectorized + Pure-Stdlib Fallback)
# ============================================================================


def _regime_bucket(batch_c: int) -> str:
    if batch_c <= 1:
        return "solo_c1"
    if batch_c <= 16:
        return "mid_c4_16"
    return "wide_c32_176"


def compute_regime_weights(records: Sequence[TraceRecord], *, power: float = 0.5) -> list[float]:
    """Inverse-frequency regime balancing so solo C=1 and wide C=32..176 both calibrate cleanly."""
    if not records or power <= 0.0:
        return [1.0] * len(records)
    counts: dict[str, int] = {}
    buckets = [_regime_bucket(r.batch_c) for r in records]
    for b in buckets:
        counts[b] = counts.get(b, 0) + 1
    avg = len(records) / max(len(counts), 1)
    raw_w = [(avg / counts[b]) ** power for b in buckets]
    mean_w = sum(raw_w) / max(len(raw_w), 1)
    return [w / max(mean_w, 1e-12) for w in raw_w]


def stratified_split(
    records: Sequence[TraceRecord],
    *,
    val_ratio: float = 0.2,
    seed: int = 20261220,
) -> tuple[list[TraceRecord], list[TraceRecord]]:
    """Stratified train/validation split across concurrency regimes (C=1, C=4..16, C=32..176)."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[TraceRecord]] = {}
    for r in records:
        by_bucket.setdefault(_regime_bucket(r.batch_c), []).append(r)
    tr: list[TraceRecord] = []
    va: list[TraceRecord] = []
    for b in sorted(by_bucket):
        items = list(by_bucket[b])
        rng.shuffle(items)
        nv = max(1, int(round(len(items) * val_ratio))) if len(items) >= 4 else max(1, len(items) // 2)
        va.extend(items[:nv])
        tr.extend(items[nv:])
    if not tr:
        tr, va = list(records[:-1]), list(records[-1:])
    return tr, va


def _train_numpy(
    tr: Sequence[TraceRecord],
    va: Sequence[TraceRecord],
    tr_w: Sequence[float],
    va_w: Sequence[float],
    *,
    epochs: int,
    lr0: float,
    wd: float,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, Any], float]:
    assert np is not None
    Xt = np.array([r.cf for r in tr], dtype=np.float64)
    Yt = np.array([r.y for r in tr], dtype=np.float64)
    Mt = np.array([r.m for r in tr], dtype=np.float64) * np.array(tr_w, dtype=np.float64)[:, None]
    Xv = np.array([r.cf for r in va], dtype=np.float64)
    Yv = np.array([r.y for r in va], dtype=np.float64)
    Mv = np.array([r.m for r in va], dtype=np.float64) * np.array(va_w, dtype=np.float64)[:, None]

    mu = Xt.mean(axis=0)
    sd = np.maximum(Xt.std(axis=0), 1e-4)
    Xtn = (Xt - mu) / sd
    Xvn = (Xv - mu) / sd
    Ct, Cv = Xt[:, :CF_D], Xv[:, :CF_D]

    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, math.sqrt(2.0 / CF_IN) * 0.5, size=(CF_HID, CF_IN))
    b1 = np.zeros(CF_HID, dtype=np.float64)
    w2 = np.zeros((CF_D, CF_HID), dtype=np.float64)
    b2 = np.zeros(CF_D, dtype=np.float64)
    a_v = np.ones(CF_D, dtype=np.float64)

    params = [w1, b1, w2, b2, a_v]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]

    def _bce(q_arr: Any, y_arr: Any, m_arr: Any) -> float:
        lae = np.maximum(q_arr, 0.0) + np.log1p(np.exp(-np.abs(q_arr)))
        return float(np.sum((lae - y_arr * q_arr) * m_arr) / max(float(np.sum(m_arr)), 1e-12))

    best_val = _bce(Cv, Yv, Mv)
    best_p = [p.copy() for p in params]
    step_t = 0
    bs = max(16, min(batch_size, len(Xt)))

    for ep in range(epochs):
        perm = rng.permutation(len(Xt))
        lr = lr0 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
        for s0 in range(0, len(Xt), bs):
            b = perm[s0 : s0 + bs]
            xb, cb, yb, mb = Xtn[b], Ct[b], Yt[b], Mt[b]
            denom = max(float(np.sum(mb)), 1e-12)
            pre = xb @ w1.T + b1
            h = np.maximum(pre, 0.0)
            q = cb * a_v + h @ w2.T + b2
            sig = 1.0 / (1.0 + np.exp(-np.clip(q, -30.0, 30.0)))
            dq = (sig - yb) * mb / denom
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
                mh = m_st[k] / (1.0 - 0.9**step_t)
                vh = v_st[k] / (1.0 - 0.999**step_t)
                params[k] -= lr * (mh / (np.sqrt(vh) + 1e-8) + wds[k] * params[k])
        hv = np.maximum(Xvn @ w1.T + b1, 0.0)
        qv = Cv * a_v + hv @ w2.T + b2
        vl = _bce(qv, Yv, Mv)
        if vl < best_val:
            best_val = vl
            best_p = [p.copy() for p in params]

    w1, b1, w2, b2, a_v = best_p
    W = {
        "mu": [float(v) for v in mu],
        "sd": [max(float(v), 1e-4) for v in sd],
        "w1": [[float(v) for v in row] for row in w1],
        "b1": [float(v) for v in b1],
        "w2": [[float(v) for v in row] for row in w2],
        "b2": [float(v) for v in b2],
        "a": [float(v) for v in a_v],
    }
    return W, best_val


def _train_stdlib(
    tr: Sequence[TraceRecord],
    va: Sequence[TraceRecord],
    tr_w: Sequence[float],
    va_w: Sequence[float],
    *,
    epochs: int,
    lr0: float,
    wd: float,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, Any], float]:
    """Pure Python 3.10+ stdlib AdamW trainer (zero external deps)."""
    n = len(tr)
    mu = [sum(r.cf[i] for r in tr) / n for i in range(CF_IN)]
    sd = [max(math.sqrt(sum((r.cf[i] - mu[i]) ** 2 for r in tr) / n), 1e-4) for i in range(CF_IN)]
    Xtn = [[(r.cf[i] - mu[i]) / sd[i] for i in range(CF_IN)] for r in tr]

    rng = random.Random(seed)
    scale1 = math.sqrt(2.0 / CF_IN) * 0.5
    w1 = [[rng.gauss(0.0, scale1) for _ in range(CF_IN)] for _ in range(CF_HID)]
    b1 = [0.0] * CF_HID
    w2 = [[0.0] * CF_HID for _ in range(CF_D)]
    b2 = [0.0] * CF_D
    a_v = [1.0] * CF_D

    # AdamW moments
    mw1 = [[0.0] * CF_IN for _ in range(CF_HID)]
    vw1 = [[0.0] * CF_IN for _ in range(CF_HID)]
    mb1 = [0.0] * CF_HID
    vb1 = [0.0] * CF_HID
    mw2 = [[0.0] * CF_HID for _ in range(CF_D)]
    vw2 = [[0.0] * CF_HID for _ in range(CF_D)]
    mb2 = [0.0] * CF_D
    vb2 = [0.0] * CF_D
    ma = [0.0] * CF_D
    va_m = [0.0] * CF_D

    def _snapshot() -> dict[str, Any]:
        return {
            "mu": list(mu),
            "sd": list(sd),
            "w1": [list(r) for r in w1],
            "b1": list(b1),
            "w2": [list(r) for r in w2],
            "b2": list(b2),
            "a": list(a_v),
        }

    best_W = _snapshot()
    best_val = eval_cfmlp_bce(best_W, va, va_w)
    idxs = list(range(n))
    bs = max(16, min(batch_size, n))
    step_t = 0

    for ep in range(epochs):
        rng.shuffle(idxs)
        lr = lr0 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
        for s0 in range(0, n, bs):
            batch_ids = idxs[s0 : s0 + bs]
            gw1 = [[0.0] * CF_IN for _ in range(CF_HID)]
            gb1 = [0.0] * CF_HID
            gw2 = [[0.0] * CF_HID for _ in range(CF_D)]
            gb2 = [0.0] * CF_D
            ga = [0.0] * CF_D
            denom = 0.0

            for bi in batch_ids:
                rec = tr[bi]
                xn = Xtn[bi]
                sw = tr_w[bi]
                h = [0.0] * CF_HID
                for k in range(CF_HID):
                    s = b1[k]
                    wk = w1[k]
                    for i in range(CF_IN):
                        s += wk[i] * xn[i]
                    if s > 0.0:
                        h[k] = s
                dq = [0.0] * CF_D
                for j in range(CF_D):
                    mj = rec.m[j]
                    if mj <= 0.0:
                        continue
                    w_eff = sw * mj
                    denom += w_eff
                    q = a_v[j] * rec.cf[j] + b2[j]
                    wj = w2[j]
                    for k in range(CF_HID):
                        if h[k] > 0.0:
                            q += wj[k] * h[k]
                    zc = max(-30.0, min(30.0, q))
                    p = 1.0 / (1.0 + math.exp(-zc))
                    d = (p - rec.y[j]) * w_eff
                    dq[j] = d
                    ga[j] += d * rec.cf[j]
                    gb2[j] += d
                    gw2j = gw2[j]
                    for k in range(CF_HID):
                        if h[k] > 0.0:
                            gw2j[k] += d * h[k]
                for k in range(CF_HID):
                    if h[k] <= 0.0:
                        continue
                    dh = 0.0
                    for j in range(CF_D):
                        if dq[j] != 0.0:
                            dh += dq[j] * w2[j][k]
                    if dh == 0.0:
                        continue
                    gb1[k] += dh
                    gw1k = gw1[k]
                    for i in range(CF_IN):
                        gw1k[i] += dh * xn[i]

            if denom <= 0.0:
                continue
            inv = 1.0 / denom
            step_t += 1
            bc1 = 1.0 - 0.9**step_t
            bc2 = 1.0 - 0.999**step_t

            for j in range(CF_D):
                g = ga[j] * inv
                ma[j] = 0.9 * ma[j] + 0.1 * g
                va_m[j] = 0.999 * va_m[j] + 0.001 * g * g
                a_v[j] -= lr * ((ma[j] / bc1) / (math.sqrt(va_m[j] / bc2) + 1e-8))

                g = gb2[j] * inv
                mb2[j] = 0.9 * mb2[j] + 0.1 * g
                vb2[j] = 0.999 * vb2[j] + 0.001 * g * g
                b2[j] -= lr * ((mb2[j] / bc1) / (math.sqrt(vb2[j] / bc2) + 1e-8))

                w2j, mw2j, vw2j, gw2j = w2[j], mw2[j], vw2[j], gw2[j]
                for k in range(CF_HID):
                    g = gw2j[k] * inv
                    mw2j[k] = 0.9 * mw2j[k] + 0.1 * g
                    vw2j[k] = 0.999 * vw2j[k] + 0.001 * g * g
                    w2j[k] -= lr * ((mw2j[k] / bc1) / (math.sqrt(vw2j[k] / bc2) + 1e-8) + wd * w2j[k])

            for k in range(CF_HID):
                g = gb1[k] * inv
                mb1[k] = 0.9 * mb1[k] + 0.1 * g
                vb1[k] = 0.999 * vb1[k] + 0.001 * g * g
                b1[k] -= lr * ((mb1[k] / bc1) / (math.sqrt(vb1[k] / bc2) + 1e-8))

                w1k, mw1k, vw1k, gw1k = w1[k], mw1[k], vw1[k], gw1[k]
                for i in range(CF_IN):
                    g = gw1k[i] * inv
                    mw1k[i] = 0.9 * mw1k[i] + 0.1 * g
                    vw1k[i] = 0.999 * vw1k[i] + 0.001 * g * g
                    w1k[i] -= lr * ((mw1k[i] / bc1) / (math.sqrt(vw1k[i] / bc2) + 1e-8) + wd * w1k[i])

        cand = _snapshot()
        vl = eval_cfmlp_bce(cand, va, va_w)
        if vl < best_val:
            best_val = vl
            best_W = cand

    return best_W, best_val


def train_and_gate_cfmlp(
    records: Sequence[TraceRecord],
    *,
    baseline_path: str | Path | None = None,
    out_path: str | Path | None = None,
    epochs: int = 40,
    lr0: float = 3e-3,
    weight_decay: float = 2e-2,
    batch_size: int = 128,
    batch_weight_power: float = 0.5,
    min_improvement: float = 1e-4,
    backend: str = "auto",
    seed: int = 20261220,
    force: bool = False,
    tail_pairs: Sequence[tuple[float, float]] = (),
) -> dict[str, Any]:
    """Train batch-calibrated CF-MLP, gate strictly on Val BCE, validate & optionally export `.bin`."""
    if len(records) < 20:
        raise ValueError(f"Need at least 20 trace records to train CF-MLP, got {len(records)}")

    tr, va = stratified_split(records, val_ratio=0.2, seed=seed)
    tr_w = compute_regime_weights(tr, power=batch_weight_power)
    va_w = compute_regime_weights(va, power=batch_weight_power)

    shipped_val_bce = eval_shipped_bce(va, va_w)
    baseline_val_bce: float | None = None
    baseline_info: dict[str, Any] | None = None
    if baseline_path:
        bp = Path(os.path.expanduser(str(baseline_path)))
        if bp.is_file():
            b_raw = bp.read_bytes()
            baseline_info = validate_cfmlp_bytes(b_raw)
            if baseline_info["ok"]:
                baseline_val_bce = eval_cfmlp_bce(unpack_cfmlp_weights(b_raw), va, va_w)

    use_numpy = (backend == "numpy") or (backend == "auto" and np is not None)
    if backend == "numpy" and np is None:
        raise RuntimeError("--backend numpy requested, but numpy is not installed")

    t0 = time.perf_counter()
    if use_numpy:
        W_cand, _ = _train_numpy(
            tr, va, tr_w, va_w, epochs=epochs, lr0=lr0, wd=weight_decay, batch_size=batch_size, seed=seed
        )
        used_backend = "numpy"
    else:
        W_cand, _ = _train_stdlib(
            tr, va, tr_w, va_w, epochs=epochs, lr0=lr0, wd=weight_decay, batch_size=batch_size, seed=seed
        )
        used_backend = "stdlib"
    train_s = round(time.perf_counter() - t0, 3)

    # Exact float32 quantization round-trip BEFORE Val BCE gating so gate measures true engine weights!
    cand_raw = pack_cfmlp_weights(W_cand)
    bin_check = validate_cfmlp_bytes(cand_raw)
    W_f32 = unpack_cfmlp_weights(cand_raw) if bin_check["ok"] else W_cand
    cand_val_bce = eval_cfmlp_bce(W_f32, va, va_w)

    # Per-regime validation breakdown (solo C=1 vs concurrent batch C>1)
    va_solo = [r for r in va if r.batch_c <= 1]
    va_batch = [r for r in va if r.batch_c > 1]
    solo_bce = eval_cfmlp_bce(W_f32, va_solo) if va_solo else None
    batch_bce = eval_cfmlp_bce(W_f32, va_batch) if va_batch else None

    gate_ref_bce = min(shipped_val_bce, baseline_val_bce) if baseline_val_bce is not None else shipped_val_bce
    improvement = gate_ref_bce - cand_val_bce
    strictly_improved = bool(bin_check["ok"]) and (improvement > float(min_improvement))
    accepted = strictly_improved or (bool(force) and bool(bin_check["ok"]))

    exported_info: dict[str, Any] | None = None
    if accepted and out_path:
        exported_info = save_cfmlp_bin(out_path, W_f32)

    # Calibrate sampled GCOUPLE_CF & deep tail CF_TAIL if available
    sampled_va = [r for r in va if r.is_sampled]
    gcouple_cf: tuple[float, float] | None = None
    if len(sampled_va) >= 20:
        sl, sy, sm = [], [], []
        for r in sampled_va:
            ql = forward_cfmlp_single(W_f32, r.cf)
            for j in range(CF_D):
                if r.m[j] > 0.0:
                    sl.append(ql[j])
                    sy.append(r.y[j])
                    sm.append(r.m[j])
        if sl:
            A, B = fit_affine_1d(sl, sy, sm)
            gcouple_cf = (round(A, 4), round(B, 4))

    cf_tail: tuple[float, float] | None = None
    if len(tail_pairs) >= 16:
        ta, tb = fit_affine_1d([p[0] for p in tail_pairs], [p[1] for p in tail_pairs])
        cf_tail = (round(ta, 4), round(tb, 4))

    regime_counts: dict[str, int] = {}
    for r in records:
        k = _regime_bucket(r.batch_c)
        regime_counts[k] = regime_counts.get(k, 0) + 1

    return {
        "accepted": accepted,
        "strictly_improved": strictly_improved,
        "forced": bool(force and not strictly_improved and accepted),
        "backend": used_backend,
        "train_wall_s": train_s,
        "total_records": len(records),
        "train_records": len(tr),
        "val_records": len(va),
        "regime_counts": regime_counts,
        "shipped_val_bce": round(shipped_val_bce, 6),
        "baseline_val_bce": round(baseline_val_bce, 6) if baseline_val_bce is not None else None,
        "gate_ref_bce": round(gate_ref_bce, 6),
        "cand_val_bce": round(cand_val_bce, 6),
        "val_bce_improvement": round(improvement, 6),
        "solo_val_bce": round(solo_bce, 6) if solo_bce is not None else None,
        "batch_val_bce": round(batch_bce, 6) if batch_bce is not None else None,
        "binary_validation": exported_info or bin_check,
        "out_path": str(out_path) if (accepted and out_path) else None,
        "gcouple_cf": gcouple_cf,
        "cf_tail": cf_tail,
    }


# ============================================================================
# 5. Live Multi-Concurrency Workload Collector (`C=1, 4, 16, 64, 128`)
# ============================================================================


def _fire_chat_request(
    url: str,
    api_key: str,
    model: str,
    cat: str,
    think: bool,
    temp: float,
    prompt: str,
    *,
    tag: str,
    max_tokens: int = 384,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": f"[{tag}] {prompt}"}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if think:
        payload["reasoning_effort"] = "low"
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
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = data.get("usage") or {}
    return {
        "category": cat,
        "think": think,
        "temperature": temp,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "wall_s": round(dt, 4),
    }


def run_live_collection(
    *,
    url: str,
    api_key: str,
    model: str,
    concurrencies: Sequence[int],
    max_tokens: int = 384,
    timeout_s: float = 180.0,
) -> list[dict[str, Any]]:
    """Run solo C=1 + concurrent C=4..176 batches against live `:8888/v1`."""
    tier_reports: list[dict[str, Any]] = []
    for c_raw in concurrencies:
        c = max(1, min(MAX_CONCURRENCY, int(c_raw)))
        n_reqs = len(WORKLOAD_PROMPTS) if c == 1 else c
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        errors = 0
        with ThreadPoolExecutor(max_workers=min(c, 176)) as pool:
            futs = []
            for idx in range(n_reqs):
                cat, think, temp, pr = WORKLOAD_PROMPTS[idx % len(WORKLOAD_PROMPTS)]
                tag = f"w5-c{c}-{idx}"
                futs.append(
                    pool.submit(
                        _fire_chat_request,
                        url,
                        api_key,
                        model,
                        cat,
                        think,
                        temp,
                        pr,
                        tag=tag,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                    )
                )
            for fut in as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception:
                    errors += 1
        wall_s = max(time.perf_counter() - t0, 1e-6)
        tot_tok = sum(r["completion_tokens"] for r in results)
        rep = {
            "concurrency": c,
            "requests_ok": len(results),
            "requests_err": errors,
            "completion_tokens": tot_tok,
            "wall_s": round(wall_s, 3),
            "agg_tok_s": round(tot_tok / wall_s, 2),
        }
        tier_reports.append(rep)
        print(
            f"  [C={c:3d}] ok={rep['requests_ok']}/{n_reqs} err={errors} "
            f"tok={tot_tok} wall={rep['wall_s']:.2f}s agg={rep['agg_tok_s']:.1f} tok/s",
            flush=True,
        )
    return tier_reports


DEFAULT_W5_SPEC_ROW_MS = [21.10, 25.38, 29.26, 32.76, 35.61, 38.70, 41.70, 44.70]
DEFAULT_W5_GCOUPLE = [0.90, 0.85, 0.80, 0.72, 0.65, 0.60, 0.55]


def generate_synthetic_traces(n_per_regime: int = 120, *, seed: int = 20261220) -> tuple[list[TraceRecord], list[tuple[float, float]]]:
    """Generate realistic C=1..176 synthetic CFW5 traces for `--dry-run` / `--self-test`."""
    rng = random.Random(seed)
    recs: list[TraceRecord] = []
    tails: list[tuple[float, float]] = []
    for c in (1, 4, 16, 64, 128, 176):
        is_batch = c >= 4
        # Slight batch-regime acceptance shift mimics real C=1 vs C=64..176 survival curves.
        base_bias = 0.25 if c == 1 else (0.10 if c <= 16 else -0.15)
        for _ in range(n_per_regime):
            c_logits = [rng.uniform(0.3, 2.2) - 0.35 * j + base_bias for j in range(CF_D)]
            margins = [rng.uniform(0.1, 3.0) for _ in range(CF_D)]
            logps = [-rng.uniform(0.02, 1.5) for _ in range(CF_D)]
            cf = c_logits + margins + logps
            y = [0.0] * CF_D
            m = [0.0] * CF_D
            alive = True
            for j in range(CF_D):
                if not alive:
                    break
                # True survival slightly better calibrated than raw c_logits so training strictly beats raw baseline.
                z = 1.15 * c_logits[j] + 0.30 * margins[j] + 0.45 * logps[j] - 0.15 * j - 0.10
                p_acc = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                m[j] = 1.0
                if rng.random() < p_acc:
                    y[j] = 1.0
                else:
                    alive = False
            recs.append(TraceRecord(cf=cf, y=y, m=m, batch_c=c, is_sampled=(rng.random() < 0.35)))
            if alive:
                for d_idx in (5, 6):
                    p_tail = max(0.05, min(0.95, 0.55 - 0.10 * (d_idx - 5) + 0.05 * base_bias))
                    tails.append((math.log(p_tail / (1.0 - p_tail)), 1.0 if rng.random() < p_tail else 0.0))
    return recs, tails


def extract_step_row_ms_from_logs(sources: Sequence[str]) -> dict[int, list[float]]:
    """Extract optional per-row step latencies (`ms` / `gpu_ms` / `step_ms`) from JSONL logs."""
    obs: dict[int, list[float]] = {k: [] for k in range(8)}
    for raw in sources:
        path_s = raw.split(":", 1)[1] if (raw.startswith("C=") and ":" in raw) else raw
        p = Path(os.path.expanduser(path_s))
        if not p.is_file() or p.suffix.lower() not in (".jsonl", ".json", ".log"):
            continue
        try:
            with p.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if "req" in obj:
                        continue
                    r = obj.get("R")
                    ms = obj.get("gpu_ms", obj.get("ms", obj.get("step_ms")))
                    if isinstance(r, int) and 1 <= r <= 8 and isinstance(ms, (int, float)) and 0.5 <= float(ms) <= 500.0:
                        obs[r - 1].append(float(ms))
        except OSError:
            continue
    return obs


def recommend_spec_tuning(
    records: Sequence[TraceRecord],
    *,
    step_ms_obs: dict[int, list[float]] | None = None,
    tail_pairs: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Recommend depth-decaying `DSGB10_GCOUPLE` and updated `--spec-row-ms` from collected traces."""
    cond_rates: list[float] = []
    cond_counts: list[int] = []
    for d in range(CF_D):
        num = 0.0
        den = 0.0
        for rec in records:
            if rec.m[d] > 0.0:
                num += rec.y[d]
                den += rec.m[d]
        cond_counts.append(int(den))
        if den >= 8:
            cond_rates.append(num / den)
        else:
            prev = cond_rates[-1] if cond_rates else 0.72
            cond_rates.append(max(0.25, prev * 0.90))

    # Tail depths d=5, 6 from tail_pairs when present
    if tail_pairs:
        tail_mean = sum(y for _, y in tail_pairs) / len(tail_pairs)
        cond_rates.append(max(0.20, min(0.95, tail_mean)))
        cond_rates.append(max(0.18, min(0.92, tail_mean * 0.90)))
        cond_counts.extend([len(tail_pairs), len(tail_pairs)])
    else:
        cond_rates.append(max(0.20, cond_rates[-1] * 0.88))
        cond_rates.append(max(0.18, cond_rates[-1] * 0.88))
        cond_counts.extend([0, 0])

    # Depth-decaying DSGB10_GCOUPLE in [0.35, 1.00], monotonically non-increasing across depths 0..6.
    # Higher conditional acceptance at depth d permits softer coupling (closer to 1.0); decaying acceptance
    # sharpens deeper drafts to curb speculative drift while preserving depth-0 Gumbel coupling.
    gcouple: list[float] = []
    for d in range(7):
        raw_td = 0.40 + 0.58 * cond_rates[d] - 0.035 * d
        td = max(0.35, min(1.00, raw_td))
        if gcouple:
            td = min(td, gcouple[-1])
        gcouple.append(round(td, 3))
    gcouple_source = "trace_calibrated" if sum(cond_counts[:CF_D]) >= 40 else "default_w5_prior"
    if gcouple_source == "default_w5_prior":
        gcouple = list(DEFAULT_W5_GCOUPLE)

    # --spec-row-ms (8 floats for 0..7 verified drafts / 1..8 rows), enforcing monotonicity
    spec_row_ms = list(DEFAULT_W5_SPEC_ROW_MS)
    ms_source = "default_w5_4x_spark_serve_h"
    if step_ms_obs and any(len(v) >= 3 for v in step_ms_obs.values()):
        ms_source = "log_observed_plus_interp"
        for k in range(8):
            vals = step_ms_obs.get(k, [])
            if len(vals) >= 3:
                s = sorted(vals)
                spec_row_ms[k] = round(s[len(s) // 2], 2)
        for k in range(1, 8):
            if spec_row_ms[k] < spec_row_ms[k - 1] + 0.5:
                spec_row_ms[k] = round(spec_row_ms[k - 1] + 2.8, 2)

    return {
        "empirical_cond_accept": [round(r, 4) for r in cond_rates],
        "empirical_cond_counts": cond_counts,
        "gcouple_source": gcouple_source,
        "recommended_gcouple": ",".join(f"{v:.2f}" for v in gcouple),
        "recommended_gcouple_list": gcouple,
        "spec_row_ms_source": ms_source,
        "recommended_spec_row_ms": spec_row_ms,
        "recommended_spec_row_ms_flag": "--spec-row-ms " + ",".join(f"{v:.2f}" for v in spec_row_ms),
    }


# ============================================================================
# 6. CLI
# ============================================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="train-cfmlp-w5",
        description="Wave 5 Batch-Calibrated (C=1..176) CF-MLP Collector, Trainer & Binary Verifier",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. collect
    p_col = sub.add_parser("collect", help="Run balanced C=1..176 workload and/or ingest step_log / feat_dump traces")
    p_col.add_argument("--url", default=DEFAULT_URL, help="Upstream OpenAI base URL (default: http://127.0.0.1:8888/v1)")
    p_col.add_argument("--model", default=DEFAULT_MODEL)
    p_col.add_argument("--api-key", default="")
    p_col.add_argument("--api-key-file", default="")
    p_col.add_argument("--concurrencies", default="1,4,16,64,128", help="Comma-separated batch levels in [1..176]")
    p_col.add_argument("--max-tokens", type=int, default=384)
    p_col.add_argument("--offline-only", action="store_true", help="Skip live HTTP workload; only ingest existing logs/dumps")
    p_col.add_argument("--step-log", default="", help="Path to DSGB10_STEP_LOG JSONL file to ingest")
    p_col.add_argument("--batch-step-log", action="append", default=[], help="Repeatable C=<n>:/path/to/step_log.jsonl")
    p_col.add_argument("--ingest-feat-dump", default="", help="Optional DSGB10_FEAT_DUMP file or dir (0x44465432) to validate/ingest")
    p_col.add_argument("--out", default=str(Path.home() / "ds1214" / "cfw5_traces.bin"), help="Output CFW5 binary trace dataset")

    # 2. train
    p_tr = sub.add_parser("train", help="Train regularized 15->64->5 CF-MLP gated strictly on Val BCE vs baseline")
    p_tr.add_argument("--dataset", nargs="+", required=True, help="One or more CFW5 .bin or DSGB10_STEP_LOG .jsonl files (supports C=64:path)")
    p_tr.add_argument("--baseline", default="", help="Baseline cfmlp_1214_w1g.bin to strictly beat on Val BCE")
    p_tr.add_argument("--out", default=str(Path.home() / "ds1214" / "cfmlp_1214_w5.bin"), help="Output 5,536-byte CF-MLP binary")
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--weight-decay", type=float, default=2e-2)
    p_tr.add_argument("--batch-size", type=int, default=128)
    p_tr.add_argument("--batch-weight-power", type=float, default=0.5)
    p_tr.add_argument("--min-improvement", type=float, default=1e-4)
    p_tr.add_argument("--backend", choices=("auto", "numpy", "stdlib"), default="auto")
    p_tr.add_argument("--seed", type=int, default=20261220)
    p_tr.add_argument("--force", action="store_true", help="Export even if Val BCE does not beat baseline")
    p_tr.add_argument("--report-json", default="", help="Optional JSON report path")

    # 3. verify
    p_ver = sub.add_parser("verify", help="Verify a CF-MLP .bin file against exact dspark.cu / spec.cu invariants")
    p_ver.add_argument("bin_path", help="Path to 5,536-byte CF-MLP .bin file")

    # 4. collect-and-train (single-command pipeline; also triggered via top-level `--collect-and-train`)
    p_cat = sub.add_parser(
        "collect-and-train",
        help="Single-command C=1..176 trace collect + CF-MLP train + verify + GCOUPLE / spec-row-ms tuning",
    )
    p_cat.add_argument("--url", default=DEFAULT_URL, help="Upstream OpenAI base URL (default: http://127.0.0.1:8888/v1)")
    p_cat.add_argument("--model", default=DEFAULT_MODEL)
    p_cat.add_argument("--api-key", default="")
    p_cat.add_argument("--api-key-file", default="")
    p_cat.add_argument("--concurrencies", default="1,4,16,64,128,176", help="Comma-separated batch levels in [1..176]")
    p_cat.add_argument("--max-tokens", type=int, default=384)
    p_cat.add_argument("--offline-only", action="store_true", help="Skip live HTTP workload; only ingest logs/datasets")
    p_cat.add_argument("--step-log", default="", help="Path to DSGB10_STEP_LOG JSONL file to ingest")
    p_cat.add_argument("--batch-step-log", action="append", default=[], help="Repeatable C=<n>:/path/to/step_log.jsonl")
    p_cat.add_argument("--ingest-feat-dump", default="", help="Optional DSGB10_FEAT_DUMP file or dir (0x44465432)")
    p_cat.add_argument("--dataset", nargs="*", default=[], help="Existing CFW5 .bin or JSONL trace files (supports C=64:path)")
    p_cat.add_argument("--trace-out", default=str(Path.home() / "ds1214" / "cfw5_traces.bin"), help="Output CFW5 trace dataset")
    p_cat.add_argument("--baseline", default="", help="Baseline cfmlp_1214_w1g.bin to strictly beat on Val BCE")
    p_cat.add_argument("--out", default=str(Path.home() / "ds1214" / "cfmlp_1214_w5.bin"), help="Output 5,536-byte CF-MLP binary")
    p_cat.add_argument("--epochs", type=int, default=50)
    p_cat.add_argument("--lr", type=float, default=3e-3)
    p_cat.add_argument("--weight-decay", type=float, default=2e-2)
    p_cat.add_argument("--batch-size", type=int, default=128)
    p_cat.add_argument("--batch-weight-power", type=float, default=0.5)
    p_cat.add_argument("--min-improvement", type=float, default=1e-4)
    p_cat.add_argument("--backend", choices=("auto", "numpy", "stdlib"), default="auto")
    p_cat.add_argument("--seed", type=int, default=20261220)
    p_cat.add_argument("--force", action="store_true", help="Export even if Val BCE does not beat baseline")
    p_cat.add_argument("--dry-run", action="store_true", help="Run full pipeline on synthetic C=1..176 traces (no :8888 HTTP)")
    p_cat.add_argument("--report-json", default="", help="Optional JSON report path")

    eff_argv = list(sys.argv[1:] if argv is None else argv)
    if eff_argv and "--collect-and-train" in eff_argv:
        eff_argv = ["collect-and-train"] + [x for x in eff_argv if x != "--collect-and-train"]
    args = ap.parse_args(eff_argv)

    if args.cmd == "verify":
        p = Path(os.path.expanduser(args.bin_path))
        rep = validate_cfmlp_bytes(p.read_bytes())
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    if args.cmd == "collect":
        summary: dict[str, Any] = {"mode": "offline" if args.offline_only else "live_and_ingest"}
        if not args.offline_only:
            concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
            api_key = load_api_key(args.api_key, args.api_key_file)
            print(f"=== Wave 5 CF-MLP Multi-Regime Collection ({concs}) -> {args.url} ===", flush=True)
            summary["live_tiers"] = run_live_collection(
                url=args.url,
                api_key=api_key,
                model=args.model,
                concurrencies=concs,
                max_tokens=args.max_tokens,
            )

        if args.ingest_feat_dump:
            fd_info = ingest_feat_dump_dir(args.ingest_feat_dump)
            summary["feat_dump"] = {
                "source": fd_info["source"],
                "chunks_validated": fd_info["chunks_validated"],
                "total_tokens": fd_info["total_tokens"],
            }

        sources: list[str] = []
        if args.step_log:
            sources.append(args.step_log)
        sources.extend(args.batch_step_log)

        records: list[TraceRecord] = []
        if sources:
            records, _ = load_any_dataset_sources(sources)
        if records:
            ds_meta = save_cfw5_dataset(args.out, records)
            summary["dataset"] = ds_meta
        else:
            summary["dataset"] = {"path": args.out, "records": 0}

        meta_path = Path(os.path.expanduser(args.out)).with_suffix(".meta.json")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "collect-and-train":
        summary: dict[str, Any] = {"mode": "dry_run" if args.dry_run else ("offline" if args.offline_only else "live_and_train")}
        tier_reports: list[dict[str, Any]] = []
        if not args.dry_run and not args.offline_only:
            concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
            api_key = load_api_key(args.api_key, args.api_key_file)
            print(f"=== Wave 5 CF-MLP Collect-and-Train ({concs}) -> {args.url} ===", flush=True)
            tier_reports = run_live_collection(
                url=args.url,
                api_key=api_key,
                model=args.model,
                concurrencies=concs,
                max_tokens=args.max_tokens,
            )
            summary["live_tiers"] = tier_reports

        if args.ingest_feat_dump and not args.dry_run:
            fd_info = ingest_feat_dump_dir(args.ingest_feat_dump)
            summary["feat_dump"] = {
                "source": fd_info["source"],
                "chunks_validated": fd_info["chunks_validated"],
                "total_tokens": fd_info["total_tokens"],
            }

        sources: list[str] = list(args.dataset)
        if args.step_log:
            sources.append(args.step_log)
        sources.extend(args.batch_step_log)

        if sources:
            records, tails = load_any_dataset_sources(sources)
            step_ms_obs = extract_step_row_ms_from_logs(sources)
        elif args.dry_run:
            records, tails = generate_synthetic_traces(n_per_regime=96, seed=args.seed)
            step_ms_obs = {}
        else:
            records, tails = [], []
            step_ms_obs = {}

        if not records:
            summary["error"] = "no trace records collected; pass --step-log, --batch-step-log, --dataset, or --dry-run"
            print(json.dumps(summary, indent=2))
            return 1

        if args.trace_out and not args.dry_run:
            summary["dataset"] = save_cfw5_dataset(args.trace_out, records)
        else:
            summary["dataset"] = {"path": args.trace_out if not args.dry_run else "<dry-run>", "records": len(records)}

        res = train_and_gate_cfmlp(
            records,
            baseline_path=(args.baseline or None) if not args.dry_run else (args.baseline or None),
            out_path=args.out,
            epochs=args.epochs,
            lr0=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            batch_weight_power=args.batch_weight_power,
            min_improvement=args.min_improvement,
            backend=args.backend,
            seed=args.seed,
            force=args.force,
            tail_pairs=tails,
        )
        summary["train"] = res
        if res.get("accepted"):
            out_p = Path(os.path.expanduser(args.out))
            summary["verify"] = validate_cfmlp_bytes(out_p.read_bytes()) if out_p.is_file() else {"ok": False}
        summary["tuning"] = recommend_spec_tuning(records, step_ms_obs=step_ms_obs, tail_pairs=tails)
        if args.report_json:
            rp = Path(os.path.expanduser(args.report_json))
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if res.get("accepted") else 2

    # cmd == "train"
    records, tails = load_any_dataset_sources(args.dataset)
    res = train_and_gate_cfmlp(
        records,
        baseline_path=args.baseline or None,
        out_path=args.out,
        epochs=args.epochs,
        lr0=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        batch_weight_power=args.batch_weight_power,
        min_improvement=args.min_improvement,
        backend=args.backend,
        seed=args.seed,
        force=args.force,
        tail_pairs=tails,
    )
    if args.report_json:
        rp = Path(os.path.expanduser(args.report_json))
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if res["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
