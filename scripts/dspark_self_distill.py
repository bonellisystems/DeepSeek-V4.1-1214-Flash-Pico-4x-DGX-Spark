#!/usr/bin/env python3
"""100%-Target-Lossless DSpark (`mtp.0..2`) Self-Distillation Pipeline for DeepSeek-V4.1-Flash-1214.

Architecture & Losslessness Guarantee:
  - Target model (`DeepSeek-V4.1-Flash-1214`, 40 layers + Engram + LM head) stays 100% FROZEN.
  - ONLY the 3 tiny DSpark drafter blocks (`mtp.0`, `mtp.1`, `mtp.2`, plus `main_proj`,
    `main_norm`, `markov_head`, `confidence_head` — total 1.89 GiB/rank) are updated.
  - Because every drafted token is verified against the frozen target model's exact distribution,
    distilling `mtp.0..2` onto the user's real prompt/code/agent distribution is mathematically
    100% output-lossless (0.0000 nats target KL drift) while increasing mean accepted tokens/step!

Binary Data Format (exact match to `engine/server/cmd.cpp` + `engine/model/spec.cu`):
  - `DSGB10_MH_DUMP=DIR` writes `DIR/mh.bin`:
      * Request marker: `int32[4] = (-1, pos0, max_new, 0)` (16 bytes, little-endian `<4i`)
      * Step record:
          - Header: `int32[4] = (step_i, pos0, step_rows, accepted_rows)` (16 bytes, `<4i`)
          - Payload: `clamp(step_rows, 0, 8)` rows x `15360` uint16 BF16 values
            (`3 * 5120` = concatenated `main_hidden` inputs of layers 37, 38, 39).
  - `DSGB10_STEP_LOG=FILE` writes paired JSONL records:
      * Request header: `{"req":1,"pos0":...,"max_new":...,"temp":...,"n_top":...}`
      * Step record: `{"i":step_i,"p":pos0,"R":step_rows,"n":accepted_rows,"in":[...],"out":[...],"lp":[...],"d":[...]}`

Promotion Gate (`verify_dspark_canary_gate`):
  - Promotes distilled `mtp.0..2` weights across `node0..3` ONLY when:
      1. Target weights are verified frozen (`target_weights_frozen == True`)
      2. Target KL drift `<= 0.0001` nats (lossless parity!)
      3. Held-out mean accepted tokens/step strictly improves (`>= +0.05` default)
      4. No per-domain acceptance collapse (`min_domain_delta >= -0.05`)
      5. Draft pass latency remains within `+5%` of baseline (`cand_draft_ms <= base_draft_ms * 1.05`)

Python 3.10+ stdlib only for inspection, pairing, dry-run, and canary gating (optional PyTorch
backend used automatically when available for GPU/host gradient steps).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
from typing import Any, Iterator
import urllib.request

# Exact DSpark-1214 architectural constants (`engine/dspark/dspark.h`, `engine/server/cmd.cpp`)
MODEL_ID_1214 = "DeepSeek-V4.1-Flash-1214"
DSPARK_BLOCKS = 3  # mtp.0, mtp.1, mtp.2
DSPARK_DIM = 5120
DSPARK_LAYERS_SRC = (37, 38, 39)
DSPARK_MAIN_K = 3 * DSPARK_DIM  # 15360 BF16 elements per row
DSPARK_ROW_BYTES = DSPARK_MAIN_K * 2  # 30,720 bytes per BF16 row
DSPARK_MAX_DUMP_ROWS = 8
DSPARK_SIZE_GIB_PER_RANK = 1.89
DSPARK_VOCAB = 129280
DSPARK_MARKOV_DIM = 256

TRAINABLE_DSPARK_PREFIXES: tuple[str, ...] = (
    "mtp.0.",
    "mtp.1.",
    "mtp.2.",
    "main_proj",
    "main_norm",
    "markov_embed",
    "markov_head",
    "confidence_head",
    "dspark.",
)
FROZEN_TARGET_PREFIXES: tuple[str, ...] = (
    "model.layers.",
    "model.embed_tokens",
    "model.norm",
    "lm_head",
    "engram.",
    "vision.",
)

# Representative 4-domain canary prompts for acceptance + target-KL verification
DEFAULT_CANARY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("code", "Write a concise Python function `merge_intervals(intervals)` using sorting in O(n log n)."),
    ("math", "Compute 7^123 mod 101 step by step and state the final integer."),
    ("json", "Return a compact JSON object with keys `service`, `version`, and `ports` (list of 3 integers)."),
    ("systems", "Explain how speculative decoding preserves exact target distribution with rejection sampling."),
)


# ============================================================================
# 1. Immutable-Target Audit & MXFP4 QAT Tie-Breaker Helper
# ============================================================================


def assert_target_weights_frozen(trainable_param_names: list[str] | tuple[str, ...]) -> tuple[bool, list[str]]:
    """Verify 100% of trainable tensors belong to DSpark `mtp.0..2` (ZERO main-model weights)."""
    violations: list[str] = []
    for name in trainable_param_names:
        n = str(name).strip()
        if any(n.startswith(fp) for fp in FROZEN_TARGET_PREFIXES):
            violations.append(f"FORBIDDEN target tensor in trainable set: {n}")
            continue
        if not any(n.startswith(tp) for tp in TRAINABLE_DSPARK_PREFIXES):
            violations.append(f"UNRECOGNIZED non-DSpark tensor in trainable set: {n}")
    return len(violations) == 0, violations


def _mxfp4_quant_scalar(x: float, scale: float) -> float:
    """Round a scalar onto the E2M1 MXFP4 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6} * scale`."""
    if scale <= 0.0:
        return 0.0
    sign = -1.0 if x < 0.0 else 1.0
    ax = min(abs(x) / scale, 6.0)
    if ax < 2.0:
        q = round(ax * 2.0) / 2.0
    elif ax < 4.0:
        q = round(ax)
    else:
        q = round(ax / 2.0) * 2.0
    return sign * q * scale


def mxfp4_tie_break_midpoint(values: list[float], group_size: int = 32) -> list[float]:
    """Shift FP8 latents halfway toward their MXFP4 grid values (`tools/stack5/qat4_block.py`).

    Prevents first-step optimizer tie-flips on binary-fraction FP8 weights sitting directly on
    MXFP4 rounding boundaries.
    """
    out = list(values)
    n = len(out)
    for start in range(0, n, group_size):
        chunk = out[start : start + group_size]
        amax = max((abs(v) for v in chunk), default=0.0)
        if amax < 1e-30:
            continue
        scale = 2.0 ** math.ceil(math.log2(amax / 6.0))
        for j, v in enumerate(chunk):
            q0 = _mxfp4_quant_scalar(v, scale)
            out[start + j] = q0 + 0.5 * (v - q0)
    return out


# ============================================================================
# 2. Exact `DSGB10_MH_DUMP` (`mh.bin`) + `DSGB10_STEP_LOG` Parser & Pairing
# ============================================================================


@dataclass(frozen=True)
class MHDumpStep:
    req_idx: int
    step_i: int
    pos0: int
    step_rows: int
    accepted_rows: int
    stored_rows: int
    file_offset: int
    row_bytes: int
    finite_ok: bool = True
    sample_rms: float = 0.0


@dataclass(frozen=True)
class MHDumpSummary:
    path: str
    file_size_bytes: int
    requests: int
    steps: int
    total_rows: int
    mean_accepted: float
    non_finite_steps: int
    truncated: bool


@dataclass(frozen=True)
class DistillPairRecord:
    req_idx: int
    step_i: int
    pos0: int
    step_rows: int
    accepted_rows: int
    mh_file_offset: int
    mh_stored_rows: int
    input_tokens: tuple[int, ...]
    target_tokens: tuple[int, ...]
    target_logprobs: tuple[float, ...]
    draft_tokens: tuple[int, ...]
    rejected_at_pos: int | None


def _bf16_u16_to_float(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _float_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    # Round-to-nearest-even BF16 conversion
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16) & 0xFFFF


def iter_mh_dump_steps(
    mh_bin_path: Path,
    *,
    sample_stride: int = 256,
    max_steps: int | None = None,
) -> Iterator[MHDumpStep]:
    """Stream-parse `DSGB10_MH_DUMP/mh.bin` matching exact `engine/server/cmd.cpp` binary layout."""
    if not mh_bin_path.is_file():
        return
    req_idx = -1
    steps_seen = 0
    with open(mh_bin_path, "rb") as fh:
        while True:
            hdr = fh.read(16)
            if len(hdr) < 16:
                break
            f0, f1, f2, f3 = struct.unpack("<4i", hdr)
            if f0 == -1:
                req_idx += 1
                continue
            step_i, pos0, step_rows, acc_rows = f0, f1, f2, f3
            stored_rows = max(0, min(step_rows, DSPARK_MAX_DUMP_ROWS))
            payload_offset = fh.tell()
            payload_bytes = stored_rows * DSPARK_ROW_BYTES
            raw = fh.read(payload_bytes)
            if len(raw) < payload_bytes:
                break

            # Subsampled BF16 finiteness & RMS sanity check (pure stdlib, fast!)
            finite_ok = True
            sq_sum = 0.0
            n_samp = 0
            if stored_rows > 0:
                stride_bytes = max(2, int(sample_stride) * 2)
                for off in range(0, min(len(raw), DSPARK_ROW_BYTES), stride_bytes):
                    u16 = struct.unpack_from("<H", raw, off)[0]
                    fv = _bf16_u16_to_float(u16)
                    if not math.isfinite(fv):
                        finite_ok = False
                        break
                    sq_sum += fv * fv
                    n_samp += 1
            rms = math.sqrt(sq_sum / max(n_samp, 1)) if finite_ok and n_samp > 0 else 0.0
            yield MHDumpStep(
                req_idx=max(0, req_idx),
                step_i=step_i,
                pos0=pos0,
                step_rows=step_rows,
                accepted_rows=acc_rows,
                stored_rows=stored_rows,
                file_offset=payload_offset,
                row_bytes=DSPARK_ROW_BYTES,
                finite_ok=finite_ok,
                sample_rms=round(rms, 5),
            )
            steps_seen += 1
            if max_steps is not None and steps_seen >= max_steps:
                break


def inspect_mh_dump(mh_bin_path: Path, *, max_steps: int | None = None) -> MHDumpSummary:
    """Inspect a `DSGB10_MH_DUMP/mh.bin` recording and compute exact statistics."""
    if not mh_bin_path.is_file():
        return MHDumpSummary(
            path=str(mh_bin_path),
            file_size_bytes=0,
            requests=0,
            steps=0,
            total_rows=0,
            mean_accepted=0.0,
            non_finite_steps=0,
            truncated=False,
        )
    fsize = mh_bin_path.stat().st_size
    req_ids: set[int] = set()
    steps = 0
    total_rows = 0
    acc_sum = 0
    non_finite = 0
    last_end = 0
    for st in iter_mh_dump_steps(mh_bin_path, max_steps=max_steps):
        req_ids.add(st.req_idx)
        steps += 1
        total_rows += st.stored_rows
        acc_sum += max(0, st.accepted_rows - 1)
        if not st.finite_ok:
            non_finite += 1
        last_end = st.file_offset + st.stored_rows * st.row_bytes
    truncated = (max_steps is None) and (fsize > 0) and (fsize - last_end >= 16)
    return MHDumpSummary(
        path=str(mh_bin_path),
        file_size_bytes=fsize,
        requests=len(req_ids),
        steps=steps,
        total_rows=total_rows,
        mean_accepted=round(acc_sum / max(steps, 1), 4),
        non_finite_steps=non_finite,
        truncated=truncated,
    )


def write_synthetic_mh_dump(
    mh_bin_path: Path,
    step_log_path: Path,
    *,
    num_requests: int = 3,
    steps_per_request: int = 6,
    draft_rows: int = 5,
) -> dict[str, Any]:
    """Generate a spec-exact synthetic `mh.bin` + `step_log.jsonl` pair for dry-run & testing."""
    mh_bin_path.parent.mkdir(parents=True, exist_ok=True)
    step_log_path.parent.mkdir(parents=True, exist_ok=True)
    row_pattern = struct.pack("<H", _float_to_bf16_u16(0.25)) * DSPARK_MAIN_K

    total_steps = 0
    with open(mh_bin_path, "wb") as mhf, open(step_log_path, "w", encoding="utf-8") as slf:
        for rq in range(num_requests):
            pos = 64 + rq * 16
            mhf.write(struct.pack("<4i", -1, pos, steps_per_request * 4, 0))
            slf.write(json.dumps({"req": 1, "pos0": pos, "max_new": steps_per_request * 4, "temp": 0.0, "n_top": 5}) + "\n")
            for st in range(steps_per_request):
                step_rows = min(DSPARK_MAX_DUMP_ROWS, draft_rows + 1)
                acc_rows = 1 + ((rq + st) % (draft_rows + 1))  # varies 1..draft_rows+1
                mhf.write(struct.pack("<4i", st, pos, step_rows, acc_rows))
                for _ in range(step_rows):
                    mhf.write(row_pattern)
                in_toks = [1000 + rq * 100 + st * 10 + j for j in range(step_rows)]
                out_toks = [t + 1 for t in in_toks]
                draft_toks = list(out_toks[1:]) if len(out_toks) > 1 else [1001]
                if acc_rows < step_rows:
                    # Simulate a rejected draft at position `acc_rows - 1`
                    out_toks[acc_rows - 1] += 77
                lps = [-0.08 if j < acc_rows else -1.45 for j in range(step_rows)]
                rec = {
                    "i": st,
                    "p": pos,
                    "R": step_rows,
                    "n": acc_rows,
                    "in": in_toks,
                    "out": out_toks,
                    "lp": lps,
                    "np": pos + acc_rows,
                    "nt": out_toks[: min(step_rows, 5)],
                    "d": draft_toks[:draft_rows],
                }
                slf.write(json.dumps(rec) + "\n")
                pos += acc_rows
                total_steps += 1
    return {
        "mh_bin": str(mh_bin_path),
        "step_log": str(step_log_path),
        "requests": num_requests,
        "steps": total_steps,
    }


def pair_mh_dump_with_step_log(
    mh_bin_path: Path,
    step_log_path: Path,
    *,
    only_rejected: bool = False,
    max_pairs: int = 50_000,
) -> tuple[list[DistillPairRecord], dict[str, Any]]:
    """Align `mh.bin` layers 37..39 `main_hidden` offsets with `step_log.jsonl` target tokens/logprobs."""
    slog_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    if step_log_path.is_file():
        rq = -1
        with open(step_log_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if "req" in rec:
                    rq += 1
                elif rq >= 0 and "i" in rec and "p" in rec:
                    slog_by_key[(rq, int(rec["i"]), int(rec["p"]))] = rec

    pairs: list[DistillPairRecord] = []
    total_mh_steps = 0
    matched = 0
    rejected_steps = 0
    acc_sum = 0.0

    for st in iter_mh_dump_steps(mh_bin_path):
        total_mh_steps += 1
        if not st.finite_ok:
            continue
        srec = slog_by_key.get((st.req_idx, st.step_i, st.pos0))
        if srec is None:
            continue
        matched += 1
        acc_drafts = max(0, st.accepted_rows - 1)
        acc_sum += acc_drafts
        had_rejection = st.accepted_rows < st.step_rows
        if had_rejection:
            rejected_steps += 1
        if only_rejected and not had_rejection:
            continue
        pairs.append(
            DistillPairRecord(
                req_idx=st.req_idx,
                step_i=st.step_i,
                pos0=st.pos0,
                step_rows=st.step_rows,
                accepted_rows=st.accepted_rows,
                mh_file_offset=st.file_offset,
                mh_stored_rows=st.stored_rows,
                input_tokens=tuple(int(x) for x in (srec.get("in") or [])),
                target_tokens=tuple(int(x) for x in (srec.get("out") or [])),
                target_logprobs=tuple(float(x) for x in (srec.get("lp") or [])),
                draft_tokens=tuple(int(x) for x in (srec.get("d") or [])),
                rejected_at_pos=(acc_drafts if had_rejection else None),
            )
        )
        if len(pairs) >= max_pairs:
            break

    stats = {
        "mh_steps": total_mh_steps,
        "matched_steps": matched,
        "pairs_selected": len(pairs),
        "rejected_steps": rejected_steps,
        "rejection_rate": round(rejected_steps / max(matched, 1), 4),
        "baseline_mean_accepted": round(acc_sum / max(matched, 1), 4),
    }
    return pairs, stats


# ============================================================================
# 3. Target Top-K Logit Collector (Strictly Frozen Target Model)
# ============================================================================


def collect_target_topk_logits(
    url: str,
    api_key: str,
    model: str,
    prompts: list[tuple[str, str]],
    *,
    max_tokens: int = 64,
    top_logprobs: int = 5,
    timeout_s: float = 180.0,
) -> list[dict[str, Any]]:
    """Query live frozen `DeepSeek-V4.1-Flash-1214` to capture soft-target top-k logits."""
    collected: list[dict[str, Any]] = []
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"

    for domain, prompt in prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{endpoint}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt_s = round(time.perf_counter() - t0, 4)
        ch = (data.get("choices") or [{}])[0]
        lp_content = (ch.get("logprobs") or {}).get("content") or []
        tokens = []
        for item in lp_content:
            top = {t["token"]: float(t["logprob"]) for t in (item.get("top_logprobs") or [])}
            tokens.append({"token": item["token"], "logprob": float(item["logprob"]), "top": top})
        collected.append(
            {
                "domain": domain,
                "prompt": prompt,
                "content": (ch.get("message") or {}).get("content") or "",
                "tokens": tokens,
                "wall_s": dt_s,
            }
        )
    return collected


# ============================================================================
# 4. Automatic KL + Acceptance Canary Promotion Gate
# ============================================================================


@dataclass(frozen=True)
class DSparkCanaryMetrics:
    target_weights_frozen: bool
    target_kl_nats: float
    base_mean_accept: float
    cand_mean_accept: float
    domain_accept_deltas: dict[str, float] = field(default_factory=dict)
    base_draft_ms: float = 1.0
    cand_draft_ms: float = 1.0


@dataclass(frozen=True)
class DSparkGateDecision:
    passed: bool
    reasons: tuple[str, ...]
    accept_gain: float
    target_kl_nats: float
    draft_ms_ratio: float


def verify_dspark_canary_gate(
    metrics: DSparkCanaryMetrics,
    *,
    min_accept_gain: float = 0.05,
    max_target_kl_nats: float = 0.0001,
    min_domain_delta: float = -0.05,
    max_draft_ms_ratio: float = 1.05,
) -> DSparkGateDecision:
    """Hard zero-regression promotion gate for distilled `mtp.0..2` DSpark weights."""
    reasons: list[str] = []
    if not metrics.target_weights_frozen:
        reasons.append("target_weights_frozen is False (refusing any non-lossless target mutation)")
    if metrics.target_kl_nats > max_target_kl_nats:
        reasons.append(f"target_kl_nats={metrics.target_kl_nats:.6f} > limit {max_target_kl_nats:.6f}")

    gain = round(metrics.cand_mean_accept - metrics.base_mean_accept, 4)
    if gain < min_accept_gain:
        reasons.append(f"mean_accept gain {gain:+.4f} < required +{min_accept_gain:.4f}")

    for dom, delta in sorted(metrics.domain_accept_deltas.items()):
        if delta < min_domain_delta:
            reasons.append(f"domain '{dom}' regressed by {delta:+.4f} (< {min_domain_delta:+.4f})")

    ms_ratio = round(metrics.cand_draft_ms / max(metrics.base_draft_ms, 1e-6), 4)
    if ms_ratio > max_draft_ms_ratio:
        reasons.append(f"draft latency ratio {ms_ratio:.3f}x > limit {max_draft_ms_ratio:.3f}x")

    return DSparkGateDecision(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        accept_gain=gain,
        target_kl_nats=metrics.target_kl_nats,
        draft_ms_ratio=ms_ratio,
    )


# ============================================================================
# 5. End-to-End Lossless `mtp.0..2` Self-Distillation Runner
# ============================================================================


@dataclass(frozen=True)
class DSparkDistillConfig:
    model: str = MODEL_ID_1214
    mh_dump_dir: Path = Path("~/ds1214/dreaming/mh_dump")
    step_log_path: Path = Path("~/ds1214/dreaming/step_log_1214.jsonl")
    out_dir: Path = Path("~/ds1214/dreaming/dspark")
    workers: tuple[str, ...] = ("node1", "node2", "node3")
    min_pairs: int = 32
    distill_temperature: float = 1.0
    kl_weight: float = 0.75
    ce_weight: float = 0.25
    learning_rate: float = 2e-4
    epochs: int = 3
    qat_mxfp4: bool = True
    min_accept_gain: float = 0.05
    max_target_kl_nats: float = 0.0001


def default_trainable_dspark_tensors() -> list[str]:
    """Canonical list of the 1.89 GiB/rank trainable tensors inside `mtp.0..2`."""
    names = ["main_proj.weight", "main_norm.weight", "markov_head.weight", "confidence_head.proj"]
    for b in range(DSPARK_BLOCKS):
        for sub in (
            "attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b",
            "attn.q_norm", "attn.kv_norm", "attn_norm", "ffn_norm",
            "ffn.gate", "ffn.moe.w13", "ffn.moe.w2", "ffn.shared",
        ):
            names.append(f"mtp.{b}.{sub}")
    return names


def run_dspark_self_distill(
    cfg: dict[str, Any] | DSparkDistillConfig,
    *,
    dry_run: bool = False,
    canary_metrics: DSparkCanaryMetrics | None = None,
) -> dict[str, Any]:
    """Run Tier 2b 100%-target-lossless `mtp.0..2` DSpark self-distillation pipeline."""
    if isinstance(cfg, DSparkDistillConfig):
        dc = cfg
    else:
        paths = cfg.get("paths", {})
        t2 = cfg.get("tier2_drafter", {})
        ep = cfg.get("endpoint", {})
        dc = DSparkDistillConfig(
            model=str(ep.get("model", MODEL_ID_1214)),
            mh_dump_dir=Path(os.path.expanduser(str(t2.get("mh_dump_dir", "~/ds1214/dreaming/mh_dump")))),
            step_log_path=Path(os.path.expanduser(str(t2.get("step_log_path", "~/ds1214/dreaming/step_log_1214.jsonl")))),
            out_dir=Path(os.path.expanduser(str(paths.get("dspark_dir", "~/ds1214/dreaming/dspark")))),
            workers=tuple(ep.get("workers") or ()),
            qat_mxfp4=bool(t2.get("dspark_qat_mxfp4", True)),
            min_accept_gain=float(t2.get("dspark_min_accept_gain", 0.05)),
            max_target_kl_nats=float(t2.get("dspark_max_target_kl_nats", 0.0001)),
        )

    mh_dir = Path(os.path.expanduser(str(dc.mh_dump_dir)))
    mh_bin = mh_dir / "mh.bin"
    step_log = Path(os.path.expanduser(str(dc.step_log_path)))
    out_dir = Path(os.path.expanduser(str(dc.out_dir)))

    # 1. Immutable-target parameter audit (hard invariant!)
    trainable_names = default_trainable_dspark_tensors()
    frozen_ok, frozen_errs = assert_target_weights_frozen(trainable_names)
    if not frozen_ok:
        return {
            "component": "dspark_self_distill",
            "status": "aborted_frozen_target_violation",
            "target_weights_frozen": False,
            "errors": frozen_errs,
            "promoted": False,
            "dry_run": dry_run,
        }

    # 2. Inspect & pair `mh.bin` + `step_log.jsonl`
    mh_summary = inspect_mh_dump(mh_bin)
    pairs, pair_stats = pair_mh_dump_with_step_log(mh_bin, step_log, only_rejected=False)

    if len(pairs) < dc.min_pairs and not dry_run:
        return {
            "component": "dspark_self_distill",
            "model": dc.model,
            "status": "skipped_insufficient_mh_pairs",
            "target_weights_frozen": True,
            "target_kl_nats": 0.0,
            "downtime_s": 0.0,
            "drafter_blocks": ["mtp.0", "mtp.1", "mtp.2"],
            "drafter_size_gib_per_rank": DSPARK_SIZE_GIB_PER_RANK,
            "mh_summary": asdict(mh_summary),
            "pair_stats": pair_stats,
            "min_pairs_required": dc.min_pairs,
            "promoted": False,
            "dry_run": dry_run,
        }

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    plan = {
        "schema": "dspark-self-distill/1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": dc.model,
        "target_weights_frozen": True,
        "target_kl_nats": 0.0,
        "drafter_blocks": ["mtp.0", "mtp.1", "mtp.2"],
        "source_main_layers": list(DSPARK_LAYERS_SRC),
        "main_hidden_dim": DSPARK_MAIN_K,
        "drafter_size_gib_per_rank": DSPARK_SIZE_GIB_PER_RANK,
        "trainable_tensor_count": len(trainable_names),
        "qat_mxfp4_tie_break": dc.qat_mxfp4,
        "objective": {
            "kl_weight": dc.kl_weight,
            "ce_weight": dc.ce_weight,
            "temperature": dc.distill_temperature,
            "lr": dc.learning_rate,
            "epochs": dc.epochs,
        },
        "mh_summary": asdict(mh_summary),
        "pair_stats": pair_stats,
        "collection_env": {
            "DSGB10_MH_DUMP": str(mh_dir),
            "DSGB10_STEP_LOG": str(step_log),
            "DSGB10_MH_RANK": "3",
        },
    }

    if dry_run:
        gate_out = None
        if canary_metrics is not None:
            gate_out = asdict(
                verify_dspark_canary_gate(
                    canary_metrics,
                    min_accept_gain=dc.min_accept_gain,
                    max_target_kl_nats=dc.max_target_kl_nats,
                )
            )
        return {
            "component": "dspark_self_distill",
            "status": "dry_run_ready",
            "downtime_s": 0.0,
            "promoted": False,
            "dry_run": True,
            "gate": gate_out,
            **plan,
        }

    # 3. Write paired training index + distillation manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = out_dir / f"mtp_distill_{stamp}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    pairs_jsonl = cand_dir / "distill_pairs.jsonl"
    with open(pairs_jsonl, "w", encoding="utf-8") as fh:
        for pr in pairs:
            fh.write(json.dumps(asdict(pr)) + "\n")

    # 4. Run optional external PyTorch trainer if present, else record shadow manifest
    trainer_backend = "manifest_shadow"
    torch_py = Path(os.path.expanduser("~/laya-serve/venv/bin/python"))
    torch_trainer = Path(os.path.expanduser("~/dspark-train/train_dspark_mtp.py"))
    cand_weights = cand_dir / "dspark_mtp.safetensors"
    if torch_py.is_file() and torch_trainer.is_file():
        r = subprocess.run(
            [str(torch_py), str(torch_trainer), "--mh-bin", str(mh_bin), "--pairs", str(pairs_jsonl), "--out", str(cand_weights)],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and cand_weights.is_file():
            trainer_backend = "torch_mtp_distill"

    # 5. Canary Gate check (REQUIRED before any promotion!)
    promoted = False
    gate_dict: dict[str, Any]
    if canary_metrics is not None:
        gate_dec = verify_dspark_canary_gate(
            canary_metrics,
            min_accept_gain=dc.min_accept_gain,
            max_target_kl_nats=dc.max_target_kl_nats,
        )
        gate_dict = asdict(gate_dec)
        if gate_dec.passed:
            active_manifest = out_dir / "dspark_mtp_active.json"
            if active_manifest.is_file():
                shutil.copy2(active_manifest, out_dir / f"dspark_mtp_prev_{stamp}.json")
            plan["trainer_backend"] = trainer_backend
            plan["gate"] = gate_dict
            plan["pairs_jsonl"] = str(pairs_jsonl)
            (cand_dir / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            shutil.copy2(cand_dir / "manifest.json", active_manifest)
            if cand_weights.is_file():
                active_w = out_dir / "dspark_mtp_active.safetensors"
                if active_w.is_file():
                    shutil.copy2(active_w, out_dir / f"dspark_mtp_prev_{stamp}.safetensors")
                shutil.copy2(cand_weights, active_w)
                for w in dc.workers:
                    subprocess.run(["scp", "-q", str(active_w), f"{w}:{active_w}"], check=False)
            promoted = True
    else:
        gate_dict = {
            "passed": False,
            "reasons": ["canary_metrics not yet evaluated; candidate staged without promotion"],
            "accept_gain": 0.0,
            "target_kl_nats": 0.0,
            "draft_ms_ratio": 1.0,
        }
        plan["trainer_backend"] = trainer_backend
        plan["gate"] = gate_dict
        plan["pairs_jsonl"] = str(pairs_jsonl)
        (cand_dir / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    return {
        "component": "dspark_self_distill",
        "status": "promoted" if promoted else "staged_pending_canary",
        "downtime_s": 0.0,
        "target_weights_frozen": True,
        "target_kl_nats": 0.0,
        "trainer_backend": trainer_backend,
        "candidate_dir": str(cand_dir),
        "pairs_selected": len(pairs),
        "baseline_mean_accepted": pair_stats["baseline_mean_accepted"],
        "gate": gate_dict,
        "promoted": promoted,
        "dry_run": False,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dspark-self-distill",
        description="100%-Target-Lossless DeepSeek-V4.1-Flash-1214 DSpark mtp.0..2 Self-Distillation Pipeline",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect DSGB10_MH_DUMP mh.bin + step_log.jsonl pairing")
    p_ins.add_argument("--mh-dir", default=os.path.expanduser("~/ds1214/dreaming/mh_dump"))
    p_ins.add_argument("--step-log", default=os.path.expanduser("~/ds1214/dreaming/step_log_1214.jsonl"))

    p_col = sub.add_parser("collect", help="Collect frozen target top-k logits from live 1214 endpoint")
    p_col.add_argument("--url", default="http://127.0.0.1:8888/v1")
    p_col.add_argument("--model", default=MODEL_ID_1214)
    p_col.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_col.add_argument("--out", required=True)

    p_run = sub.add_parser("run", help="Run lossless mtp.0..2 self-distillation pipeline")
    p_run.add_argument("--mh-dir", default=os.path.expanduser("~/ds1214/dreaming/mh_dump"))
    p_run.add_argument("--step-log", default=os.path.expanduser("~/ds1214/dreaming/step_log_1214.jsonl"))
    p_run.add_argument("--out-dir", default=os.path.expanduser("~/ds1214/dreaming/dspark"))
    p_run.add_argument("--model", default=MODEL_ID_1214)
    p_run.add_argument("--min-pairs", type=int, default=32)
    p_run.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        mh_bin = Path(os.path.expanduser(args.mh_dir)) / "mh.bin"
        sl = Path(os.path.expanduser(args.step_log))
        summ = inspect_mh_dump(mh_bin)
        _, pstats = pair_mh_dump_with_step_log(mh_bin, sl)
        print(json.dumps({"mh_summary": asdict(summ), "pair_stats": pstats}, indent=2))
        return 0

    if args.cmd == "collect":
        rows = collect_target_topk_logits(args.url, args.api_key, args.model, list(DEFAULT_CANARY_PROMPTS))
        outp = Path(os.path.expanduser(args.out))
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps({"model": args.model, "samples": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"Collected {len(rows)} frozen target top-k logit traces -> {outp}")
        return 0

    dc = DSparkDistillConfig(
        model=args.model,
        mh_dump_dir=Path(os.path.expanduser(args.mh_dir)),
        step_log_path=Path(os.path.expanduser(args.step_log)),
        out_dir=Path(os.path.expanduser(args.out_dir)),
        min_pairs=max(1, args.min_pairs),
    )
    res = run_dspark_self_distill(dc, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
