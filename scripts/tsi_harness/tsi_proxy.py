#!/usr/bin/env python3
"""Strictly opt-in Test-Time Superintelligence (TSI) OpenAI-compatible proxy/router.

Sits cleanly in front of `dsfront` (e.g. `http://127.0.0.1:8888/v1`) with 100% unmodified
stock weights, zero contamination, and ZERO mutation to default model requests:

  - Default model IDs (e.g. `DeepSeek-V4.1-Flash-1214`) are proxied transparently with
    byte-exact SSE streaming and tool-call pass-through.
  - Opt-in virtual model aliases (`<model>-r5`, `<model>-best3`, `<model>-best4`, `<model>-auto`,
    `<model>-tsi`, plus compatible `-tsi-k3`, `-tsi-code`, `-tsi-compact`) or explicit per-request
    opt-in (`"tsi": {...}`, `"compact_context": true`, `X-TSI-*` headers) enable modular compute:
      1. `-r5` Execution-Verified Bounded Repair (Code): extracts candidate Python code, executes
         ONLY problem-provided examples (`>>>` doctests, `assert`s, `Input`/`Output` stdin-stdout
         pairs) + safe input-only boundary probes in an isolated zero-network subprocess sandbox,
         and performs bounded self-repair (up to 4 repair turns) keeping the best candidate.
      2. `-best3` / `-best4` 1x-Latency Parallel Consensus: fires 3 or 4 diverse independent chains
         in parallel, normalizes mathematical / choice / structured final answers, short-circuits
         immediately on strict majority, or runs a deterministic tie-break synthesis judge.
      3. `-auto` General Verifiers + Sticky Epoch-Watermark SIM Compaction: deterministic prompt
         constraint verification & repair, JSON Schema Draft-07 tool-call validation & repair,
         and 1M-horizon SIM compaction (`emergency_tokens=750_000`, `recompact_min_new_turns=20`).
      4. `-tsi` Unified Smart Router: automatically dispatches code prompts -> `-r5`, hard math /
         choice / deductive reasoning -> `-best3`, strict constraints / tool calls / long context
         -> `-auto`, and ordinary chat -> pure single-pass fast passthrough.

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.parse

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from compaction import (  # noqa: E402
    CompactionConfig,
    CompactionTracker,
    estimate_messages_tokens,
    is_compaction_requested,
    sanitize_looping_reasoning,
)
from cpu_sidecar import (  # noqa: E402
    GraceCPUSidecarPool,
    MathVerificationReport,
    RepoSuffixAutomaton,
    StreamingSyntaxChecker,
    compute_spare_cpu_workers,
    format_math_correction_hint,
    verify_thinking_arithmetic,
)
from searchevo import (  # noqa: E402
    DifficultyProfile,
    SearchEvoHarness,
    SearchEvoPrepared,
    anchor_long_context,
    classify_prompt_difficulty,
    detect_redundant_tool_loop,
)
from verifiers import (  # noqa: E402
    CodeArtifact,
    ConstraintCheckResult,
    ProblemTests,
    R5VerificationResult,
    ToolSchemaValidationResult,
    audit_python_ast_safety_ex,
    check_prompt_constraints,
    extract_code_artifact,
    extract_problem_tests,
    extract_prompt_constraints,
    run_code_verification,
    run_r5_verification,
    validate_json_schema_draft07,
    validate_tool_calls_against_schemas,
    verify_candidates_parallel,
)

# ============================================================================
# Opt-In Alias & Configuration Resolution (Zero Default Regression)
# ============================================================================

_TSI_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("-tsi-compact", "compact"),
    ("-tsi-code", "code"),
    ("-tsi-k3", "k3"),
    ("-searchevo", "searchevo"),
    ("-code-fast", "code_fast"),
    ("-deepconf", "deepconf"),
    ("-best4", "best4"),
    ("-best3", "best3"),
    ("-auto", "auto"),
    ("-tsi", "adaptive"),
    ("-r5", "r5"),
)

# Virtual model suffixes advertised by `/v1/models` that pass straight through to upstream
# verbatim (preserving exact `model` string & zero-buffering SSE / tool calls).
_PASSTHROUGH_VIRTUAL_SUFFIXES: tuple[str, ...] = ("-adaptive",)

# All known upstream or companion virtual suffixes (never double-suffixed when expanding `/v1/models`).
_ALL_VIRTUAL_SUFFIXES: tuple[str, ...] = (
    tuple(s for s, _ in _TSI_SUFFIXES)
    + _PASSTHROUGH_VIRTUAL_SUFFIXES
    + ("-loop", "-smart", "-strict")
)

_TRUE_STRINGS = frozenset(("1", "true", "yes", "on"))
_FALSE_STRINGS = frozenset(("0", "false", "no", "off"))


def load_upstream_api_key(
    *,
    api_key: str = "",
    api_key_file: str = "",
    allow_default_files: bool = True,
) -> str:
    """Resolve upstream bearer API key from explicit arg, file, or standard env/key-file fallbacks."""
    if api_key and api_key.strip():
        return api_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates: list[str] = []
    if api_key_file and api_key_file.strip():
        candidates.append(api_key_file.strip())
    if allow_default_files:
        if os.environ.get("DSGB10_KEY_FILE"):
            candidates.append(os.environ["DSGB10_KEY_FILE"])
        candidates.append(str(Path.home() / ".ds1214_token"))
        candidates.append(str(Path.home() / "api-key"))
    for cand in candidates:
        p = Path(os.path.expanduser(cand))
        try:
            if p.is_file():
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except OSError:
            continue
    return ""


def strip_passthrough_virtual_alias(model: str) -> tuple[str, str | None]:
    """Return `(base_model, suffix)` if `model` ends with a pass-through virtual suffix like `-adaptive`."""
    if not isinstance(model, str):
        return "", None
    for suffix in _PASSTHROUGH_VIRTUAL_SUFFIXES:
        if model.endswith(suffix) and len(model) > len(suffix):
            return model[: -len(suffix)], suffix
    return model, None


def normalize_upstream(upstream: str) -> str:
    u = upstream.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def _parse_opt_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return None


@dataclass(frozen=True)
class TSIServerConfig:
    """Server-wide defaults for opt-in TSI aliases."""

    upstream: str = "http://127.0.0.1:8888"
    low_effort: str = "low"
    high_effort: str = "high"
    complexity_threshold: float = 0.42
    verify_code: bool = True
    code_timeout_s: float = 2.5
    default_k: int = 1
    vote_temperature: float = 0.6
    compact_context_on_tsi: bool = False
    compaction_cfg: CompactionConfig = field(
        default_factory=lambda: CompactionConfig(
            max_emergency_tokens=750_000,
            recompact_min_new_turns=20,
        )
    )
    upstream_timeout_s: float = 300.0
    repair_timeout_s: float = 90.0
    max_repair_turns: int = 1
    loop_guard: bool = False
    parallel_code_k: int = 3
    long_context_anchor_tokens: int = 16_000
    deepconf_abort_threshold: float = 0.18
    deepconf_warmup_tokens: int = 24
    deepconf_window_size: int = 16
    verify_think_math: bool = False
    cpu_workers: int | None = None
    upstream_api_key: str = ""


@dataclass(frozen=True)
class ResolvedTSIRequest:
    """Resolved per-request TSI routing decision."""

    upstream_model: str
    requested_model: str
    active: bool
    alias_mode: str  # "passthrough" | "adaptive" | "r5" | "code_fast" | "best3" | "best4" | "deepconf" | "searchevo" | "auto" | "k3" | "code" | "compact" | "explicit"
    adaptive_effort: bool
    verify_code: bool
    k_samples: int
    force_voting: bool
    compact_context: bool
    compaction_cfg: CompactionConfig
    loop_guard: bool
    max_repair_turns: int = 1
    short_circuit_vote: bool = False
    verify_constraints: bool = False
    verify_tool_schemas: bool = False
    smart_route: bool = False
    parallel_code_k: int = 1
    searchevo: bool = False
    deepconf: bool = False
    verify_think_math: bool = False


def strip_tsi_alias(model: str) -> tuple[str, str | None]:
    """Return `(base_model, alias_mode)` if `model` ends with a `-tsi*` suffix, else `(model, None)`."""
    if not isinstance(model, str):
        return "", None
    for suffix, mode in _TSI_SUFFIXES:
        if model.endswith(suffix) and len(model) > len(suffix):
            return model[: -len(suffix)], mode
    return model, None


def resolve_tsi_request(
    payload: dict[str, Any],
    headers: Any,
    cfg: TSIServerConfig,
) -> ResolvedTSIRequest:
    """Resolve strictly opt-in TSI features. Untouched default model -> `active=False`."""
    raw_model = str(payload.get("model") or "")
    base_model, alias_mode = strip_tsi_alias(raw_model)

    tsi_body = payload.get("tsi")
    tsi_dict = tsi_body if isinstance(tsi_body, dict) else {}
    tsi_flag = _parse_opt_bool(tsi_body) if not isinstance(tsi_body, dict) else _parse_opt_bool(tsi_dict.get("enabled", True))

    hdr_mode = None
    hdr_k = None
    hdr_verify = None
    hdr_code_k = None
    if headers is not None:
        h_enable = headers.get("X-TSI-Enable") or headers.get("x-tsi-enable")
        if h_enable is not None and tsi_flag is None:
            tsi_flag = _parse_opt_bool(h_enable)
        h_mode = headers.get("X-TSI-Mode") or headers.get("x-tsi-mode")
        if h_mode:
            hdr_mode = str(h_mode).strip().lower()
        h_k = headers.get("X-TSI-K") or headers.get("x-tsi-k")
        if h_k is not None:
            try:
                hdr_k = max(1, min(9, int(str(h_k).strip())))
            except ValueError:
                hdr_k = None
        h_vc = headers.get("X-TSI-Verify-Code") or headers.get("x-tsi-verify-code")
        if h_vc is not None:
            hdr_verify = _parse_opt_bool(h_vc)
        h_ck = headers.get("X-TSI-Code-K") or headers.get("x-tsi-code-k")
        if h_ck is not None:
            try:
                hdr_code_k = max(1, min(6, int(str(h_ck).strip())))
            except ValueError:
                hdr_code_k = None

    compact_default = (
        alias_mode in ("compact", "auto", "searchevo")
        or (alias_mode is not None and cfg.compact_context_on_tsi)
    )
    compact_enabled, compact_cfg = is_compaction_requested(
        payload,
        headers,
        default_enabled=compact_default,
        default_cfg=cfg.compaction_cfg,
    )

    has_explicit_tsi = (tsi_flag is True) or (hdr_mode is not None) or (hdr_k is not None) or (hdr_verify is not None)
    if alias_mode is None and not has_explicit_tsi and not compact_enabled:
        _, pt_suffix = strip_passthrough_virtual_alias(raw_model)
        pt_mode = "adaptive_passthrough" if pt_suffix == "-adaptive" else "passthrough"
        return ResolvedTSIRequest(
            upstream_model=raw_model,
            requested_model=raw_model,
            active=False,
            alias_mode=pt_mode,
            adaptive_effort=False,
            verify_code=False,
            k_samples=1,
            force_voting=False,
            compact_context=False,
            compaction_cfg=compact_cfg,
            loop_guard=False,
        )

    effective_mode = alias_mode or hdr_mode or ("compact" if compact_enabled and not has_explicit_tsi else "explicit")
    if tsi_flag is False and alias_mode is None:
        # Caller explicitly disabled TSI except possibly compaction.
        return ResolvedTSIRequest(
            upstream_model=base_model,
            requested_model=raw_model,
            active=compact_enabled,
            alias_mode="compact" if compact_enabled else "passthrough",
            adaptive_effort=False,
            verify_code=False,
            k_samples=1,
            force_voting=False,
            compact_context=compact_enabled,
            compaction_cfg=compact_cfg,
            loop_guard=False,
        )

    adaptive_effort = effective_mode in (
        "adaptive",
        "r5",
        "code_fast",
        "best3",
        "best4",
        "deepconf",
        "searchevo",
        "auto",
        "k3",
        "code",
        "compact",
        "explicit",
    )
    if "adaptive_effort" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["adaptive_effort"])
        if b is not None:
            adaptive_effort = b

    if effective_mode in ("code", "r5", "code_fast"):
        verify_code = True
    elif effective_mode in ("compact", "best3", "best4", "deepconf", "auto"):
        verify_code = False
    else:
        verify_code = cfg.verify_code
    if hdr_verify is not None:
        verify_code = hdr_verify
    if "verify_code" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["verify_code"])
        if b is not None:
            verify_code = b

    if effective_mode == "deepconf":
        k_samples = 4
        force_voting = True
        short_circuit_vote = True
    elif effective_mode == "best4":
        k_samples = 4
        force_voting = True
        short_circuit_vote = True
    elif effective_mode == "best3":
        k_samples = 3
        force_voting = True
        short_circuit_vote = True
    elif effective_mode == "k3":
        k_samples = 3
        force_voting = True
        short_circuit_vote = False
    else:
        k_samples = max(1, int(cfg.default_k))
        force_voting = False
        short_circuit_vote = False

    if hdr_k is not None:
        k_samples = hdr_k
        force_voting = hdr_k > 1
    if "k" in tsi_dict and tsi_dict["k"] is not None:
        try:
            k_samples = max(1, min(9, int(tsi_dict["k"])))
            if k_samples > 1:
                force_voting = True
        except (TypeError, ValueError):
            pass
    if "short_circuit" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["short_circuit"])
        if b is not None:
            short_circuit_vote = b

    if effective_mode == "r5":
        max_repair_turns = 4
    elif effective_mode == "code_fast":
        max_repair_turns = 1
    else:
        max_repair_turns = max(0, int(cfg.max_repair_turns))
    if "max_repair_turns" in tsi_dict and tsi_dict["max_repair_turns"] is not None:
        try:
            max_repair_turns = max(0, min(6, int(tsi_dict["max_repair_turns"])))
        except (TypeError, ValueError):
            pass

    parallel_code_k = max(1, int(cfg.parallel_code_k)) if effective_mode in ("r5", "code_fast") else 1
    if hdr_code_k is not None:
        parallel_code_k = hdr_code_k
    if "parallel_code_k" in tsi_dict and tsi_dict["parallel_code_k"] is not None:
        try:
            parallel_code_k = max(1, min(6, int(tsi_dict["parallel_code_k"])))
        except (TypeError, ValueError):
            pass

    searchevo = effective_mode == "searchevo"
    if "searchevo" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["searchevo"])
        if b is not None:
            searchevo = b

    deepconf = effective_mode in ("deepconf", "best3", "best4")
    if "deepconf" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["deepconf"])
        if b is not None:
            deepconf = b

    verify_constraints = effective_mode in ("auto", "searchevo")
    verify_tool_schemas = effective_mode in ("auto", "searchevo")
    if "verify_constraints" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["verify_constraints"])
        if b is not None:
            verify_constraints = b
    if "verify_tool_schemas" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["verify_tool_schemas"])
        if b is not None:
            verify_tool_schemas = b

    verify_think_math = (effective_mode == "searchevo") or cfg.verify_think_math
    if "verify_think_math" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["verify_think_math"])
        if b is not None:
            verify_think_math = b

    smart_route = effective_mode == "adaptive"
    if "smart_route" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["smart_route"])
        if b is not None:
            smart_route = b

    loop_guard = cfg.loop_guard or searchevo
    if "loop_guard" in tsi_dict:
        b = _parse_opt_bool(tsi_dict["loop_guard"])
        if b is not None:
            loop_guard = b

    return ResolvedTSIRequest(
        upstream_model=base_model,
        requested_model=raw_model,
        active=True,
        alias_mode=effective_mode,
        adaptive_effort=adaptive_effort,
        verify_code=verify_code,
        k_samples=k_samples,
        force_voting=force_voting,
        compact_context=compact_enabled,
        compaction_cfg=compact_cfg,
        loop_guard=loop_guard,
        max_repair_turns=max_repair_turns,
        short_circuit_vote=short_circuit_vote,
        verify_constraints=verify_constraints,
        verify_tool_schemas=verify_tool_schemas,
        smart_route=smart_route,
        parallel_code_k=parallel_code_k,
        searchevo=searchevo,
        deepconf=deepconf,
        verify_think_math=verify_think_math,
    )


# ============================================================================
# Module 1: Generic Complexity & Entropy-Adaptive Effort Router (Zero Leakage)
# ============================================================================

_MATH_SYMBOL_RE = re.compile(
    r"(\\[a-zA-Z]{2,}|\^(?:\{[^}]+\}|[0-9a-zA-Z\-]+)|"
    r"(?:<=|>=|!=|==|∑|∫|∏|√|∀|∃|∈|∉|⊆|≡|≠|≤|≥|→|⇒|⇔)|"
    r"\$[^$\n]{2,80}\$|\\\[[\s\S]{2,160}\\\]|"
    r"\b(?:mod|gcd|lcm|det|lim|inf|sup|sin|cos|tan|log|ln|exp)\b|"
    r"[a-zA-Z]\s*[\+\-\*/]\s*[a-zA-Z0-9]\s*=\s*[a-zA-Z0-9\-\(])"
)
_CODE_STRUCT_RE = re.compile(
    r"(```[a-zA-Z0-9_+-]*\n|"
    r"^\s*(?:def |async def |class |fn |pub fn |func |struct |impl |interface |template\s*<|#include\b|import |from \w+ import )|;\s*$|"
    r"Traceback \(most recent call last\)|AssertionError|Segfault)",
    re.MULTILINE,
)
_REASONING_STRUCTURE_RE = re.compile(
    r"\b(?:prove|proof|derive|derivation|show that|determine|deduce|infer|contradiction|"
    r"constraint|constraints|invariant|complexity|optimize|algorithm|recurrence|probability|"
    r"expected value|combinator|permutation|modular|polynomial|matrix|eigen|integral|"
    r"differential|theorem|lemma|counterexample|paradox|logical|valid|entails|"
    r"step[- ]by[- ]step|verify|edge case|boundary condition|implement|refactor|debug)\b",
    re.IGNORECASE,
)
_CONSTRAINT_LIST_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)]|[A-H][.)])\s+\S")
_TABLE_OR_DATA_RE = re.compile(r"(?m)(?:^\|.+\|.+\|$|^[^,\n]+,[^,\n]+,[^,\n]+,[^,\n]+$)")


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def shannon_entropy_normalized(text: str) -> float:
    """Normalized word-level Shannon entropy in [0.0, 1.0] (pure information-theoretic feature)."""
    words = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.lower())
    n = len(words)
    if n < 4:
        return 0.0
    counts = Counter(words)
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values())
    max_ent = math.log2(min(n, 256))
    return min(1.0, ent / max_ent) if max_ent > 0 else 0.0


@dataclass(frozen=True)
class ComplexityAssessment:
    score: float
    effort: str
    features: dict[str, float]


def classify_prompt_complexity(
    messages: list[dict[str, Any]],
    *,
    low_effort: str = "low",
    high_effort: str = "high",
    threshold: float = 0.42,
) -> ComplexityAssessment:
    """Purely generic structural & entropy complexity classifier (zero benchmark leakage).

    Inspects prompt structure, formal/symbolic density, code/data density, deductive constraint
    density, lexical entropy, and conversation depth to choose `low` vs `high` reasoning budget.
    """
    user_texts: list[str] = []
    sys_texts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        txt = _message_text(m.get("content"))
        if role == "user" and txt:
            user_texts.append(txt)
        elif role in ("system", "developer") and txt:
            sys_texts.append(txt)

    focus = user_texts[-1] if user_texts else ("\n".join(sys_texts) if sys_texts else "")
    n_chars = len(focus)
    n_lines = focus.count("\n") + 1
    words = focus.split()
    n_words = len(words)

    # 1. Length & multi-paragraph depth
    len_feat = min(1.0, math.log1p(n_chars) / math.log1p(3200.0)) * (1.0 if n_words >= 18 else n_words / 18.0)

    # 2. Formal math / symbolic notation density
    math_hits = len(_MATH_SYMBOL_RE.findall(focus))
    num_tokens = len(re.findall(r"\b\d+(?:\.\d+)?\b", focus))
    math_feat = min(1.0, (math_hits * 0.22) + (0.18 if num_tokens >= 6 and math_hits >= 1 else 0.0))

    # 3. Code / algorithmic / structured-data density
    code_hits = len(_CODE_STRUCT_RE.findall(focus))
    table_hits = len(_TABLE_OR_DATA_RE.findall(focus))
    code_feat = min(1.0, (code_hits * 0.30) + min(0.45, table_hits * 0.08))

    # 4. Multi-step / deductive / constraint structure
    reas_hits = len(_REASONING_STRUCTURE_RE.findall(focus))
    list_hits = len(_CONSTRAINT_LIST_RE.findall(focus))
    q_marks = focus.count("?")
    struct_feat = min(
        1.0,
        (reas_hits * 0.16)
        + (0.28 if list_hits >= 3 else list_hits * 0.07)
        + (0.15 if q_marks >= 2 else 0.0)
        + (0.15 if n_lines >= 12 else 0.0),
    )

    # 5. Information-theoretic lexical entropy (weighted only for non-trivial prompts)
    raw_ent = shannon_entropy_normalized(focus)
    ent_feat = raw_ent if n_words >= 20 else raw_ent * (n_words / 20.0)

    # 6. Multi-turn conversation depth
    turns_feat = min(1.0, max(0, len(messages) - 2) / 16.0)

    # Weighted blend + strong-signal floor (a concise hard math/code prompt still scores high!)
    blended = (
        0.18 * len_feat
        + 0.26 * math_feat
        + 0.22 * code_feat
        + 0.22 * struct_feat
        + 0.07 * ent_feat
        + 0.05 * turns_feat
    )
    strong_signal = max(
        0.72 * math_feat,
        0.65 * code_feat,
        0.58 * struct_feat,
    )
    score = round(min(1.0, max(blended, strong_signal)), 4)

    # Very short trivial queries (< 8 words with no math/code) always stay fast `low`.
    if n_words < 8 and math_hits == 0 and code_hits == 0 and list_hits == 0:
        score = min(score, 0.15)

    effort = high_effort if score >= threshold else low_effort
    return ComplexityAssessment(
        score=score,
        effort=effort,
        features={
            "len": round(len_feat, 3),
            "math": round(math_feat, 3),
            "code": round(code_feat, 3),
            "struct": round(struct_feat, 3),
            "entropy": round(ent_feat, 3),
            "turns": round(turns_feat, 3),
        },
    )


def has_explicit_effort_or_thinking_override(payload: dict[str, Any]) -> bool:
    """Return True if the caller explicitly specified reasoning effort or disabled thinking."""
    if payload.get("reasoning_effort") is not None:
        return True
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("reasoning_effort") is not None:
            return True
        if ctk.get("thinking") is False or ctk.get("enable_thinking") is False:
            return True
    th = payload.get("thinking")
    if isinstance(th, dict) and str(th.get("type", "")).lower() == "disabled":
        return True
    if th is False:
        return True
    return False


_MCQ_OPTION_RE = re.compile(r"(?m)^\s*(?:\([A-J]\)|[A-J][.)])\s+\S")
_HARD_LATEX_MATH_RE = re.compile(
    r"(?:\\(?:sum|int|prod|frac|dfrac|sqrt|binom|bmod|pmod|equiv|lim|forall|exists|infty|cdot|times|le|ge|neq)|"
    r"\$[^$\n]{4,160}\$|\\\[[\s\S]{4,240}\\\])"
)
_CODE_PROMPT_TASK_RE = re.compile(
    r"(?:\b(?:write|implement|complete|fix|debug|refactor|code|solve|build|create)\b.{0,40}\b(?:python|javascript|html|webgl|voxel|shader|canvas|function|script|program|class|method|algorithm|def\s+\w+)\b|"
    r"\b(?:def\s+[a-zA-Z_]\w*\s*\(|class\s+[a-zA-Z_]\w*\s*[:\(]|>>>\s*[a-zA-Z_]\w*\(|assert\s+[a-zA-Z_]\w*\()|"
    r"(?:sample\s+)?input\s*:?\s*\n[\s\S]{1,400}\n(?:sample\s+)?output\s*:?)",
    re.IGNORECASE,
)


def _extract_focus_user_text(messages: list[dict[str, Any]]) -> str:
    user_texts: list[str] = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            txt = _message_text(m.get("content"))
            if txt:
                user_texts.append(txt)
    if user_texts:
        return user_texts[-1]
    return "\n".join(_message_text(m.get("content")) for m in messages if isinstance(m, dict))


def classify_smart_route(
    messages: list[dict[str, Any]],
    payload: dict[str, Any],
    assessment: ComplexityAssessment | None = None,
    *,
    compaction_cfg: CompactionConfig | None = None,
) -> str:
    """Zero-contamination structural smart router for `-tsi`.

    Dispatches:
      - `r5`: Python code writing/debugging/algorithmic tasks (no external tools bound)
      - `best3`: hard math / STEM / multiple-choice / multi-step deduction
      - `auto`: explicit formatting constraints, bound tool schemas, or long agent histories
      - `d1`: ordinary chat / simple queries (fast single-pass)
    """
    has_tools = bool(payload.get("tools") or payload.get("functions"))
    if has_tools:
        return "auto"

    focus = _extract_focus_user_text(messages)
    if extract_prompt_constraints(focus):
        return "auto"

    if _CODE_PROMPT_TASK_RE.search(focus):
        return "r5"

    if assessment is None:
        assessment = classify_prompt_complexity(messages)

    mcq_opts = len(_MCQ_OPTION_RE.findall(focus))
    latex_hits = len(_HARD_LATEX_MATH_RE.findall(focus))
    word_count = len(focus.split())
    if (
        (mcq_opts >= 3 and word_count >= 12)
        or assessment.features.get("math", 0.0) >= 0.40
        or (latex_hits >= 1 and (latex_hits >= 2 or assessment.features.get("struct", 0.0) >= 0.15))
        or (assessment.score >= 0.55 and assessment.features.get("struct", 0.0) >= 0.35)
    ):
        return "best3"

    cfg_c = compaction_cfg or CompactionConfig()
    tool_msgs = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "tool")
    if tool_msgs >= max(12, cfg_c.trigger_tool_msgs // 2):
        return "auto"
    if len(messages) >= 24 and estimate_messages_tokens(messages, payload.get("tools")) >= cfg_c.trigger_tokens // 2:
        return "auto"

    return "d1"


# ============================================================================
# Module 2: Sanity-Gated Isolated Python Code Execution Verifier
# ============================================================================

_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n([\s\S]*?)```", re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n([\s\S]*?)```")

_FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "posix",
        "nt",
        "sys",
        "subprocess",
        "socket",
        "ssl",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "xmlrpc",
        "shutil",
        "pathlib",
        "glob",
        "tempfile",
        "ctypes",
        "cffi",
        "multiprocessing",
        "concurrent",
        "threading",
        "asyncio",
        "signal",
        "pty",
        "fcntl",
        "termios",
        "resource",
        "mmap",
        "importlib",
        "runpy",
        "builtins",
        "__builtin__",
        "pickle",
        "marshal",
        "shelve",
        "sqlite3",
        "webbrowser",
        "code",
        "codeop",
        "pdb",
        "bdb",
        "venv",
        "ensurepip",
        "pip",
        "sysconfig",
        "site",
        "inspect",
        "gc",
        "tracemalloc",
        "faulthandler",
        "syslog",
        "pwd",
        "grp",
        "spwd",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__class__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__closure__",
        "__import__",
        "__loader__",
        "__spec__",
        "__dict__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "_getframe",
        "_current_frames",
        "modules",
        "system",
        "popen",
        "execv",
        "execve",
        "fork",
        "spawn",
        "kill",
        "unlink",
        "remove",
        "rmdir",
        "chmod",
        "chown",
    }
)


def extract_python_code(text: str) -> str | None:
    """Extract standalone Python code from a completion if present, else None."""
    if not text or not text.strip():
        return None
    py_blocks = _PY_FENCE_RE.findall(text)
    if py_blocks:
        # Join multiple python blocks or return the largest self-contained block.
        cleaned = [b.strip() for b in py_blocks if b.strip()]
        if cleaned:
            return "\n\n".join(cleaned)
    # Check unlabeled code fences only if they look unambiguously like Python.
    for lang, body in _ANY_FENCE_RE.findall(text):
        if lang.strip():
            return None  # Explicitly non-Python language fence (e.g. rust/js/sql/json)
        b = body.strip()
        if b and re.search(r"(?m)^\s*(?:def |async def |class |import |from \w+ import )", b):
            return b
    # Check raw un-fenced Python code responses (e.g. pure function completions).
    stripped = text.strip()
    if stripped.startswith(("def ", "async def ", "class ", "from ", "import ")):
        return stripped
    return None


def audit_python_ast_safety(code: str) -> tuple[bool, str | None, str | None]:
    """Parse Python AST and audit sandbox safety BEFORE any execution.

    Returns `(syntax_ok, syntax_error_msg, safety_block_reason)`:
      - If syntax fails -> `(False, "SyntaxError: ...", None)`
      - If unsafe construct found -> `(True, None, "blocked ...")`
      - If safe to run in isolated sandbox -> `(True, None, None)`
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_info = f" line {exc.lineno}" if exc.lineno else ""
        return False, f"{type(exc).__name__}{line_info}: {exc.msg}", None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    return True, None, f"blocked import '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _FORBIDDEN_IMPORTS:
                return True, None, f"blocked from-import '{node.module}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return True, None, f"blocked builtin call '{node.func.id}'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTRS:
                return True, None, f"blocked attribute call '.{node.func.attr}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return True, None, f"blocked attribute access '.{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__loader__", "__spec__", "__import__"):
                return True, None, f"blocked dunder name '{node.id}'"

    return True, None, None


@dataclass(frozen=True)
class CodeVerificationResult:
    checked: bool
    passed: bool
    sandbox_skipped_reason: str | None = None
    error: str | None = None
    timed_out: bool = False
    code: str = ""


def _sandbox_preexec(cpu_limit_s: int) -> Callable[[], None]:
    def _apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            # Allow enough virtual address space for Python 3.12 interpreter + standard libraries
            # while still bounding runaway memory allocations (1 GiB).
            mem_bytes = 1024 * 1024 * 1024
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                if hard == resource.RLIM_INFINITY or hard >= mem_bytes:
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes if hard == resource.RLIM_INFINITY else hard))
            except (ValueError, OSError):
                pass
        except Exception:
            pass

    return _apply


def run_python_sandboxed(code: str, *, timeout_s: float = 2.5) -> CodeVerificationResult:
    """Syntax-check, AST-safety-audit, and execute standalone Python code in a zero-network sandbox."""
    syntax_ok, syntax_err, unsafe_reason = audit_python_ast_safety(code)
    if not syntax_ok:
        return CodeVerificationResult(
            checked=True,
            passed=False,
            error=syntax_err,
            code=code,
        )
    if unsafe_reason is not None:
        # Syntax passed, but we REFUSE to execute untrusted OS/network/filesystem/escape code.
        return CodeVerificationResult(
            checked=True,
            passed=True,
            sandbox_skipped_reason=unsafe_reason,
            code=code,
        )

    # Pass code safely via stdin JSON payload (avoids any file writes or shell interpolation)
    # and strip `open`/`input` inside the child interpreter as defense-in-depth.
    runner = (
        "import builtins as _b, json as _j, sys as _s\n"
        "_src = _j.loads(_s.stdin.read())['code']\n"
        "def _blocked(*a, **kw):\n"
        "    raise PermissionError('sandbox blocked operation')\n"
        "_b.open = _blocked\n"
        "_b.input = _blocked\n"
        "del _b, _blocked, _j, _s\n"
        "exec(compile(_src, '<candidate>', 'exec'), {'__name__': '__main__'})\n"
    )

    clean_env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "LC_ALL": "C.UTF-8",
    }
    if os.name == "nt":
        sys_root = os.environ.get("SYSTEMROOT") or os.environ.get("SystemRoot")
        if sys_root:
            clean_env["SYSTEMROOT"] = sys_root
    cpu_lim = max(1, int(math.ceil(timeout_s)) + 1)
    with tempfile.TemporaryDirectory(prefix="tsi_sandbox_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", runner],
                input=json.dumps({"code": code}).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                env=clean_env,
                timeout=max(0.2, float(timeout_s)),
                preexec_fn=_sandbox_preexec(cpu_lim) if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return CodeVerificationResult(
                checked=True,
                passed=False,
                error=f"TimeoutError: execution exceeded {timeout_s:.1f}s limit",
                timed_out=True,
                code=code,
            )
        except Exception as exc:
            # Sandbox invocation error itself should never break user requests.
            return CodeVerificationResult(
                checked=False,
                passed=True,
                sandbox_skipped_reason=f"runner_unavailable: {exc}",
                code=code,
            )

    if proc.returncode == 0:
        return CodeVerificationResult(checked=True, passed=True, code=code)

    err_text = proc.stderr.decode("utf-8", "replace").strip()
    if not err_text:
        err_text = proc.stdout.decode("utf-8", "replace").strip()
    if len(err_text) > 1500:
        err_text = err_text[-1500:]
    return CodeVerificationResult(
        checked=True,
        passed=False,
        error=err_text or f"RuntimeError: exited with code {proc.returncode}",
        code=code,
    )


def build_code_repair_messages(
    original_messages: list[dict[str, Any]],
    assistant_content: str,
    error_text: str,
    *,
    attempt: int = 1,
    max_attempts: int = 1,
) -> list[dict[str, Any]]:
    """Construct a targeted self-repair turn preserving original prompt & output format."""
    repaired = [dict(m) for m in original_messages]
    repaired.append({"role": "assistant", "content": assistant_content})
    hdr = (
        f"Automated execution verification (repair {attempt}/{max_attempts}) failed with:\n"
        if max_attempts > 1
        else "An automated syntax/runtime sanity check on your code reported the following error:\n"
    )
    repaired.append(
        {
            "role": "user",
            "content": (
                f"{hdr}"
                f"```\n{error_text}\n```\n"
                "Diagnose the root cause, fix the defect, and provide the complete corrected solution "
                "while strictly preserving the exact output format requested originally."
            ),
        }
    )
    return repaired


def build_constraint_repair_messages(
    original_messages: list[dict[str, Any]],
    assistant_content: str,
    violations: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Construct a targeted self-repair turn for explicit prompt formatting constraints."""
    repaired = [dict(m) for m in original_messages]
    repaired.append({"role": "assistant", "content": assistant_content})
    bullet_errs = "\n".join(f"- {v}" for v in violations)
    repaired.append(
        {
            "role": "user",
            "content": (
                "Your response violated the following explicit formatting constraints from the prompt:\n"
                f"{bullet_errs}\n\n"
                "Rewrite your complete response so EVERY constraint is satisfied exactly, without "
                "adding meta-commentary about the corrections."
            ),
        }
    )
    return repaired


def build_tool_schema_repair_messages(
    original_messages: list[dict[str, Any]],
    assistant_msg: dict[str, Any],
    schema_errors: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Construct a targeted self-repair turn for invalid tool calls against JSON Schema Draft-07."""
    repaired = [dict(m) for m in original_messages]
    prev_summary = json.dumps(assistant_msg.get("tool_calls") or [], ensure_ascii=False)
    repaired.append({"role": "assistant", "content": f"Attempted tool calls: {prev_summary}"})
    bullet_errs = "\n".join(f"- {e}" for e in schema_errors)
    repaired.append(
        {
            "role": "user",
            "content": (
                "Your tool call(s) failed strict JSON Schema validation:\n"
                f"{bullet_errs}\n\n"
                "Re-invoke the appropriate declared tool(s) with valid JSON arguments strictly "
                "conforming to the tool parameter schemas."
            ),
        }
    )
    return repaired


# ============================================================================
# Module 3: Canonical Answer Extraction & Parallel Self-Consistency Voting
# ============================================================================

_FINAL_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*|__)?(?:final answer|answer|the final answer is|the answer is|therefore,?\s+the answer is)"
    r"(?:\*\*|__)?\s*[:\-]?\s*(.+?)\s*$",
    re.IGNORECASE,
)
_CHOICE_LETTER_RE = re.compile(r"^\s*(?:option\s+)?\(?([A-J])\)?[\.\):]?\s*$", re.IGNORECASE)
_CHOICE_PREFIX_RE = re.compile(r"^\s*\(([A-J])\)\s+\S", re.IGNORECASE)
_NUM_NORM_RE = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?$")
_LATEX_FRAC_RE = re.compile(r"^\\(?:d|t)?frac\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}$")
_SIMPLE_FRAC_RE = re.compile(r"^\s*(-?\d+)\s*/\s*(-?\d+)\s*$")
_LATEX_WRAP_RE = re.compile(r"^\\(?:text|mathrm|mathbf|operatorname|boxed)\{([\s\S]+)\}$")


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced `\\boxed{...}` expression."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _normalize_canonical(ans: str) -> str:
    s = ans.strip()
    # Strip trailing period/punctuation and surrounding markdown emphasis/backticks
    s = s.strip("`").strip()
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    s = s.rstrip(".").strip()
    m_choice = _CHOICE_LETTER_RE.match(s)
    if m_choice:
        return m_choice.group(1).upper()
    if _NUM_NORM_RE.match(s):
        no_comma = s.replace(",", "")
        try:
            f = float(no_comma)
            if f.is_integer():
                return str(int(f))
            return f"{f:g}"
        except ValueError:
            return no_comma
    return re.sub(r"\s+", " ", s).lower()


def extract_canonical_answer(text: str) -> str:
    """Generically extract a normalized answer key for majority voting (zero benchmark hacks)."""
    if not text or not text.strip():
        return ""
    s = text.strip()

    # 1. Exact JSON payload
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            obj = json.loads(s)
            return json.dumps(obj, sort_keys=True, ensure_ascii=False)
        except Exception:
            pass

    # 2. Balanced \boxed{...}
    boxed = _extract_last_boxed(s)
    if boxed:
        return _normalize_canonical(boxed)

    # 3. Explicit Final Answer / Answer marker
    matches = list(_FINAL_MARKER_RE.finditer(s))
    if matches:
        cand = matches[-1].group(1).strip()
        if cand:
            return _normalize_canonical(cand)

    # 4. Last non-empty line
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        return _normalize_canonical(lines[-1])
    return _normalize_canonical(s)


def merge_usage_dicts(usages: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum token usage counters across parallel/repair upstream completions."""
    prompt_t = 0
    comp_t = 0
    cached_t = 0
    reas_t = 0
    for u in usages:
        if not isinstance(u, dict):
            continue
        prompt_t += int(u.get("prompt_tokens") or 0)
        comp_t += int(u.get("completion_tokens") or 0)
        pd = u.get("prompt_tokens_details")
        if isinstance(pd, dict):
            cached_t += int(pd.get("cached_tokens") or 0)
        cd = u.get("completion_tokens_details")
        if isinstance(cd, dict):
            reas_t += int(cd.get("reasoning_tokens") or 0)
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": prompt_t + comp_t,
        "prompt_tokens_details": {"cached_tokens": cached_t},
        "completion_tokens_details": {"reasoning_tokens": reas_t},
    }


def canonicalize_for_vote(raw_key: str) -> str:
    """Equivalence-normalize a canonical answer key for math/fraction/choice consensus voting."""
    s = raw_key.strip()
    if not s:
        return ""
    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}
    for _ in range(3):
        m_wrap = _LATEX_WRAP_RE.match(s)
        if not m_wrap:
            break
        s = m_wrap.group(1).strip()
    s = s.replace("\\left", "").replace("\\right", "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    if s.startswith("\\$") and len(s) > 2:
        s = s[2:].strip()
    elif s.startswith("$") and len(s) > 1 and s[1:2].isdigit():
        s = s[1:].strip()
    m_ch = _CHOICE_LETTER_RE.match(s)
    if m_ch:
        return m_ch.group(1).upper()
    m_pref = _CHOICE_PREFIX_RE.match(s)
    if m_pref:
        return m_pref.group(1).upper()
    m_lf = _LATEX_FRAC_RE.match(s)
    if m_lf:
        num, den = int(m_lf.group(1)), int(m_lf.group(2))
        if den != 0:
            fr = Fraction(num, den)
            return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
    m_sf = _SIMPLE_FRAC_RE.match(s)
    if m_sf:
        num, den = int(m_sf.group(1)), int(m_sf.group(2))
        if den != 0:
            fr = Fraction(num, den)
            return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
    if _NUM_NORM_RE.match(s):
        try:
            fr = Fraction(s.replace(",", ""))
            return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
        except (ValueError, ZeroDivisionError):
            pass
    return s


def select_majority_candidate(
    candidates: list[dict[str, Any]],
    *,
    total_expected: int | None = None,
) -> tuple[dict[str, Any] | None, str, dict[str, int]]:
    """Return `(winning_response, winning_key, vote_counts)` on strict majority, else `(None, '', counts)`."""
    valid: list[tuple[str, int, dict[str, Any]]] = []
    counts: Counter[str] = Counter()
    for idx, resp in enumerate(candidates):
        content = _extract_response_content(resp)
        key = canonicalize_for_vote(extract_canonical_answer(content))
        if not key:
            continue
        counts[key] += 1
        valid.append((key, idx, resp))

    if not counts:
        return (candidates[0] if candidates else None), "", {}

    top_key, top_cnt = counts.most_common(1)[0]
    denom = max(len(candidates), total_expected or 0)
    needed = (denom // 2) + 1
    if top_cnt >= needed or (total_expected is None and len(candidates) == 1):
        matching = [resp for k, _, resp in valid if k == top_key]
        # Prefer the cleanest/most concise agreeing response to preserve answer quality.
        winner = min(matching, key=lambda r: len(_extract_response_content(r)))
        return winner, top_key, dict(counts)
    return None, "", dict(counts)


# ============================================================================
# Module 3B: Consilience DeepConf (Temporal Asymmetry + Stream Early-Abort)
# ============================================================================


@dataclass(frozen=True)
class ConsilienceScore:
    """Consilience DeepConf confidence metrics with early-explore -> late-lock temporal slope."""

    has_logprobs: bool
    n_tokens: int
    mean_conf: float
    min_window_conf: float
    bottom10_conf: float
    early_conf: float
    late_conf: float
    temporal_slope: float
    score: float


def _step_certainty(logprob: float, top_logprobs: list[dict[str, Any]] | None = None) -> float:
    """Convert a token logprob (+ optional top_logprobs) into normalized certainty in (0, 1]."""
    clamped = max(-20.0, min(0.0, float(logprob)))
    prob = math.exp(clamped)
    if isinstance(top_logprobs, list) and len(top_logprobs) >= 2:
        lps = []
        for entry in top_logprobs:
            if isinstance(entry, dict) and isinstance(entry.get("logprob"), (int, float)):
                lps.append(float(entry["logprob"]))
        if len(lps) >= 2:
            lps.sort(reverse=True)
            margin = max(0.0, min(1.0, (lps[0] - lps[1]) / 5.0))
            return 0.65 * prob + 0.35 * margin
    return prob


def _extract_token_certainties(resp_or_items: Any) -> list[float]:
    """Extract per-token certainty sequence from an OpenAI completion dict or logprob list."""
    items: list[Any] = []
    if isinstance(resp_or_items, dict):
        choices = resp_or_items.get("choices")
        if isinstance(choices, list) and choices:
            ch0 = choices[0]
            if isinstance(ch0, dict):
                lp = ch0.get("logprobs")
                if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                    items = lp["content"]
    elif isinstance(resp_or_items, list):
        items = resp_or_items

    out: list[float] = []
    for it in items:
        if isinstance(it, (int, float)) and not isinstance(it, bool):
            out.append(_step_certainty(float(it)))
        elif isinstance(it, dict) and isinstance(it.get("logprob"), (int, float)):
            top = it.get("top_logprobs")
            out.append(_step_certainty(float(it["logprob"]), top if isinstance(top, list) else None))
    return out


def compute_consilience_score(
    resp_or_logprobs: Any,
    *,
    window_size: int = 16,
) -> ConsilienceScore:
    """Compute Consilience DeepConf score from token logprobs.

    Combines:
      1. Mean per-token certainty (`mean_conf`)
      2. Sliding-window minimum confidence (`min_window_conf`) catching local collapse
      3. Lowest-10% step floor (`bottom10_conf`, DeepConf-low10)
      4. Temporal asymmetry convergence slope (`early_conf` -> `late_conf` + OLS slope),
         rewarding early-explore -> late-lock trajectories and penalizing late collapse.
    """
    certs = _extract_token_certainties(resp_or_logprobs)
    n = len(certs)
    if n == 0:
        return ConsilienceScore(
            has_logprobs=False,
            n_tokens=0,
            mean_conf=1.0,
            min_window_conf=1.0,
            bottom10_conf=1.0,
            early_conf=1.0,
            late_conf=1.0,
            temporal_slope=0.0,
            score=1.0,
        )

    mean_c = sum(certs) / n

    # Sliding-window confidence trajectory
    w = max(1, min(int(window_size), max(1, n // 3) if n >= 6 else n))
    win_means: list[float] = []
    running = 0.0
    for i, c in enumerate(certs):
        running += c
        if i >= w:
            running -= certs[i - w]
        if i >= w - 1:
            win_means.append(running / w)
    if not win_means:
        win_means = [mean_c]
    min_win = min(win_means)

    # Lowest-10% step floor (DeepConf-low10)
    k_bot = max(1, int(math.ceil(0.10 * n)))
    sorted_c = sorted(certs)
    bot10 = sum(sorted_c[:k_bot]) / k_bot

    # Temporal asymmetry: early-explore (first 35%) vs late-lock (last 35%) + OLS slope
    span = max(1, int(math.ceil(0.35 * n)))
    early_c = sum(certs[:span]) / span
    late_c = sum(certs[-span:]) / span

    m = len(win_means)
    if m >= 2:
        # Linear OLS slope over normalized progress x in [0, 1]
        xs = [i / (m - 1) for i in range(m)]
        x_bar = 0.5
        y_bar = sum(win_means) / m
        num = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, win_means))
        den = sum((x - x_bar) ** 2 for x in xs)
        ols_slope = (num / den) if den > 1e-12 else 0.0
    else:
        ols_slope = late_c - early_c

    # Positive slope / late-lock asymmetry rewarded; late collapse penalized
    asym = 0.60 * (late_c - early_c) + 0.40 * ols_slope
    temporal_term = 0.5 + 0.5 * math.tanh(2.5 * asym)

    composite = (
        0.30 * mean_c
        + 0.25 * bot10
        + 0.20 * min_win
        + 0.15 * late_c
        + 0.10 * temporal_term
    )
    composite = max(0.0, min(1.0, composite))
    return ConsilienceScore(
        has_logprobs=True,
        n_tokens=n,
        mean_conf=round(mean_c, 4),
        min_window_conf=round(min_win, 4),
        bottom10_conf=round(bot10, 4),
        early_conf=round(early_c, 4),
        late_conf=round(late_c, 4),
        temporal_slope=round(ols_slope, 4),
        score=round(composite, 4),
    )


class StreamConfidenceMonitor:
    """Real-time O(1) sliding-window monitor for early-aborting dying low-confidence streams."""

    def __init__(
        self,
        *,
        window_size: int = 16,
        warmup_tokens: int = 24,
        abort_threshold: float = 0.18,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.warmup_tokens = max(self.window_size, int(warmup_tokens))
        self.abort_threshold = max(0.01, min(0.95, float(abort_threshold)))
        self._buf: deque[float] = deque(maxlen=self.window_size)
        self._sum = 0.0
        self.n_tokens = 0
        self.min_window_conf = 1.0
        self.aborted = False
        self.abort_reason = ""

    def push(self, logprob: float, top_logprobs: list[dict[str, Any]] | None = None) -> bool:
        """Record next streamed token; returns True when stream should be aborted immediately."""
        c = _step_certainty(logprob, top_logprobs)
        if len(self._buf) == self.window_size:
            self._sum -= self._buf[0]
        self._buf.append(c)
        self._sum += c
        self.n_tokens += 1
        if len(self._buf) == self.window_size:
            w_mean = self._sum / self.window_size
            if w_mean < self.min_window_conf:
                self.min_window_conf = w_mean
            if self.n_tokens >= self.warmup_tokens and w_mean < self.abort_threshold:
                self.aborted = True
                self.abort_reason = f"window_conf={w_mean:.3f}<{self.abort_threshold:.3f}@tok={self.n_tokens}"
                return True
        return False


def select_consilience_candidate(
    candidates: list[dict[str, Any]],
    *,
    total_expected: int | None = None,
    window_size: int = 16,
    allow_confidence_tiebreak: bool = False,
) -> tuple[dict[str, Any] | None, str, dict[str, int], ConsilienceScore | None]:
    """Consilience DeepConf consensus selector with backward-compatible count majority.

    When candidates include `logprobs`:
      - Ranks candidates inside each answer cluster by Consilience score (preferring
        high bottom-10% floor + early-explore -> late-lock convergence!).
      - Supports confidence-weighted resolution when `allow_confidence_tiebreak=True`
        and one cluster holds overwhelming Consilience mass (`>= 1.65x` runner-up, score `>= 0.72`).
    When no candidate carries `logprobs`, matches `select_majority_candidate` identically.
    """
    scored: list[tuple[str, int, dict[str, Any], ConsilienceScore]] = []
    counts: Counter[str] = Counter()
    weights: dict[str, float] = {}
    any_lp = False

    for idx, resp in enumerate(candidates):
        cs = compute_consilience_score(resp, window_size=window_size)
        if cs.has_logprobs:
            any_lp = True
        content = _extract_response_content(resp)
        key = canonicalize_for_vote(extract_canonical_answer(content))
        if not key:
            continue
        counts[key] += 1
        weights[key] = weights.get(key, 0.0) + cs.score
        scored.append((key, idx, resp, cs))

    if not counts:
        if candidates:
            cs0 = compute_consilience_score(candidates[0], window_size=window_size)
            return candidates[0], "", {}, cs0 if cs0.has_logprobs else None
        return None, "", {}, None

    top_key, top_cnt = counts.most_common(1)[0]
    denom = max(len(candidates), total_expected or 0)
    needed = (denom // 2) + 1

    def _pick_best_in_cluster(cluster_key: str) -> tuple[dict[str, Any], ConsilienceScore | None]:
        matching = [(resp, cs) for k, _, resp, cs in scored if k == cluster_key]
        if any_lp:
            best_r, best_cs = max(
                matching,
                key=lambda item: (item[1].score, item[1].temporal_slope, -len(_extract_response_content(item[0]))),
            )
            return best_r, best_cs
        best_r, _ = min(matching, key=lambda item: len(_extract_response_content(item[0])))
        return best_r, None

    if top_cnt >= needed or (total_expected is None and len(candidates) == 1):
        winner, w_cs = _pick_best_in_cluster(top_key)
        return winner, top_key, dict(counts), w_cs

    # Consilience confidence-weighted resolution when logprobs prove one branch is overwhelmingly stronger
    if allow_confidence_tiebreak and any_lp and total_expected is None and len(weights) >= 2:
        ranked_w = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
        lead_key, lead_w = ranked_w[0]
        second_w = ranked_w[1][1]
        best_r, best_cs = _pick_best_in_cluster(lead_key)
        if best_cs is not None and best_cs.score >= 0.72 and lead_w >= 1.65 * max(second_w, 1e-6):
            return best_r, lead_key, dict(counts), best_cs

    return None, "", dict(counts), None


def build_crosscheck_synthesis_messages(
    original_messages: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a tie-breaker cross-check prompt when parallel samples disagree."""
    summary_parts: list[str] = []
    for i, resp in enumerate(candidates, 1):
        content = _extract_response_content(resp).strip()
        if len(content) > 4000:
            content = content[:2000] + "\n...\n" + content[-1800:]
        summary_parts.append(f"--- Candidate {i} ---\n{content}")
    joined = "\n\n".join(summary_parts)

    msgs = [dict(m) for m in original_messages]
    msgs.append(
        {
            "role": "user",
            "content": (
                "Multiple independent candidate solutions were produced for the problem above and disagreed:\n\n"
                f"{joined}\n\n"
                "Carefully check each candidate's reasoning step by step, identify any errors, and output "
                "the single rigorously verified final answer strictly in the exact format requested originally."
            ),
        }
    )
    return msgs


def _extract_response_content(resp: dict[str, Any]) -> str:
    choices = resp.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
    return ""


def _extract_response_reasoning(resp: dict[str, Any]) -> str:
    choices = resp.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            rc = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(rc, str):
                return rc
    return ""


def _response_has_tool_calls(resp: dict[str, Any]) -> bool:
    choices = resp.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict) and msg.get("tool_calls"):
            return True
    return False


# ============================================================================
# Upstream HTTP Transport & SSE Formatting
# ============================================================================


def _open_upstream_connection(upstream_base: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(upstream_base)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout_s)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    prefix = parsed.path.rstrip("/")
    return conn, prefix


def upstream_json_post(
    upstream_base: str,
    path: str,
    payload: dict[str, Any],
    *,
    auth_header: str | None = None,
    timeout_s: float = 300.0,
) -> tuple[int, dict[str, Any]]:
    """Synchronous JSON POST to upstream; returns `(status_code, decoded_json)`."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Connection": "close",
    }
    if auth_header:
        headers["Authorization"] = auth_header
    conn, prefix = _open_upstream_connection(upstream_base, timeout_s)
    try:
        conn.request("POST", f"{prefix}{path}", body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except Exception:
            data = {"error": {"message": raw.decode("utf-8", "replace"), "type": "upstream_error"}}
        return status, data
    finally:
        conn.close()


def upstream_stream_chat_with_monitor(
    upstream_base: str,
    payload: dict[str, Any],
    *,
    monitor: StreamConfidenceMonitor | None = None,
    can_abort: Callable[[], bool] | None = None,
    auth_header: str | None = None,
    timeout_s: float = 300.0,
) -> tuple[int, dict[str, Any], bool]:
    """Stream an OpenAI SSE chat completion, aborting early if `monitor` detects dying confidence.

    Returns `(status_code, reconstructed_completion, was_aborted_low_conf)`.
    """
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload.setdefault("stream_options", {"include_usage": True})
    body = json.dumps(stream_payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if auth_header:
        headers["Authorization"] = auth_header

    conn, prefix = _open_upstream_connection(upstream_base, timeout_s)
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    lp_items: list[dict[str, Any]] = []
    usage: dict[str, Any] | None = None
    cid = f"chatcmpl-dc-{int(time.time() * 1000)}"
    created = int(time.time())
    model_id = str(payload.get("model") or "")
    finish_reason = "stop"
    aborted = False

    try:
        conn.request("POST", f"{prefix}/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()
        if status != 200 or "text/event-stream" not in ctype:
            raw = resp.read()
            try:
                data = json.loads(raw.decode("utf-8", "replace"))
            except Exception:
                data = {"error": {"message": raw.decode("utf-8", "replace"), "type": "upstream_error"}}
            return status, data, False

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            try:
                chunk = json.loads(data_s)
            except Exception:
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("id"):
                cid = str(chunk["id"])
            if chunk.get("created"):
                created = int(chunk["created"])
            if chunk.get("model"):
                model_id = str(chunk["model"])
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            ch0 = choices[0]
            if not isinstance(ch0, dict):
                continue
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta")
            if isinstance(delta, dict):
                if isinstance(delta.get("content"), str):
                    content_parts.append(delta["content"])
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(rc, str):
                    reasoning_parts.append(rc)
            lp = ch0.get("logprobs")
            if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                for item in lp["content"]:
                    if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
                        lp_items.append(item)
                        if monitor is not None:
                            top = item.get("top_logprobs")
                            should_stop = monitor.push(float(item["logprob"]), top if isinstance(top, list) else None)
                            if should_stop and (can_abort is None or can_abort()):
                                aborted = True
                                break
            if aborted:
                break
    finally:
        conn.close()

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    out_obj: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "logprobs": {"content": lp_items} if lp_items else None,
                "finish_reason": "aborted_low_confidence" if aborted else finish_reason,
            }
        ],
    }
    if usage is not None:
        out_obj["usage"] = usage
    return 200, out_obj, aborted


def format_completion_as_sse(
    resp: dict[str, Any],
    *,
    requested_model: str,
    include_usage: bool = False,
) -> list[bytes]:
    """Convert a completed OpenAI chat completion dict into spec-compliant SSE `data:` chunks."""
    cid = str(resp.get("id") or f"chatcmpl-tsi-{int(time.time() * 1000)}")
    created = int(resp.get("created") or time.time())
    model = requested_model or str(resp.get("model") or "")
    choices = resp.get("choices") or []
    ch0 = choices[0] if choices else {}
    msg = ch0.get("message") if isinstance(ch0, dict) else {}
    if not isinstance(msg, dict):
        msg = {}
    finish_reason = ch0.get("finish_reason") if isinstance(ch0, dict) else "stop"

    def _ev(delta: dict[str, Any], finish: str | None = None) -> bytes:
        obj = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
        }
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

    frames: list[bytes] = [_ev({"role": "assistant", "content": ""})]
    rc = msg.get("reasoning_content")
    if isinstance(rc, str) and rc:
        frames.append(_ev({"reasoning_content": rc}))
    content = msg.get("content")
    if isinstance(content, str) and content:
        frames.append(_ev({"content": content}))
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        indexed = []
        for idx, tc in enumerate(tcs):
            tc_copy = dict(tc)
            tc_copy.setdefault("index", idx)
            indexed.append(tc_copy)
        frames.append(_ev({"tool_calls": indexed}))
    frames.append(_ev({}, finish=finish_reason or "stop"))
    if include_usage and isinstance(resp.get("usage"), dict):
        u_obj = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": resp["usage"],
        }
        frames.append(f"data: {json.dumps(u_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
    frames.append(b"data: [DONE]\n\n")
    return frames


# ============================================================================
# Core TSI Orchestrator Engine (Testable Independently of HTTP)
# ============================================================================


class TSIEngine:
    """Thread-safe Test-Time Superintelligence orchestrator."""

    def __init__(
        self,
        cfg: TSIServerConfig,
        *,
        upstream_call: Callable[[dict[str, Any], str | None, float], tuple[int, dict[str, Any]]] | None = None,
        stream_call: Callable[[dict[str, Any], StreamConfidenceMonitor, Callable[[], bool], str | None, float], tuple[int, dict[str, Any], bool]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.upstream_base = normalize_upstream(cfg.upstream)
        self.compactor = CompactionTracker()
        self.searchevo = SearchEvoHarness(
            long_context_tokens=cfg.long_context_anchor_tokens,
            low_effort=cfg.low_effort,
            high_effort=cfg.high_effort,
        )
        self.sidecar_pool = GraceCPUSidecarPool(max_workers=cfg.cpu_workers)
        self._started_monotonic = time.monotonic()
        self._custom_upstream = upstream_call is not None
        self._upstream_call = upstream_call or self._default_upstream_call
        self._stream_call = stream_call
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {
            "requests_total": 0,
            "passthrough_requests": 0,
            "adaptive_passthrough_requests": 0,
            "tsi_requests": 0,
            "effort_low": 0,
            "effort_high": 0,
            "code_checks": 0,
            "code_parallel_runs": 0,
            "code_parallel_first_pass_hits": 0,
            "code_repairs_triggered": 0,
            "code_repairs_accepted": 0,
            "code_sandbox_blocked": 0,
            "vote_runs": 0,
            "vote_majority_hits": 0,
            "vote_short_circuits": 0,
            "vote_synthesis_runs": 0,
            "deepconf_scored_runs": 0,
            "deepconf_streams_aborted": 0,
            "constraint_checks": 0,
            "constraint_repairs_triggered": 0,
            "constraint_repairs_accepted": 0,
            "tool_schema_checks": 0,
            "tool_schema_repairs_triggered": 0,
            "tool_schema_repairs_accepted": 0,
            "searchevo_runs": 0,
            "think_math_checks": 0,
            "think_math_repairs": 0,
            "smart_route_r5": 0,
            "smart_route_best3": 0,
            "smart_route_auto": 0,
            "smart_route_d1": 0,
            "fallbacks": 0,
        }

    def _default_upstream_call(
        self, payload: dict[str, Any], auth_header: str | None, timeout_s: float
    ) -> tuple[int, dict[str, Any]]:
        return upstream_json_post(
            self.upstream_base,
            "/v1/chat/completions",
            payload,
            auth_header=auth_header,
            timeout_s=timeout_s,
        )

    def _default_stream_call(
        self,
        payload: dict[str, Any],
        monitor: StreamConfidenceMonitor,
        can_abort: Callable[[], bool],
        auth_header: str | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, Any], bool]:
        if self._stream_call is not None:
            return self._stream_call(payload, monitor, can_abort, auth_header, timeout_s)
        if self._custom_upstream:
            st, data = self._upstream_call(payload, auth_header, timeout_s)
            # Run monitor offline over returned logprobs when custom mock doesn't stream
            if st == 200 and isinstance(data, dict):
                choices = data.get("choices")
                if isinstance(choices, list) and choices:
                    lp = choices[0].get("logprobs")
                    if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                        for item in lp["content"]:
                            if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
                                top = item.get("top_logprobs")
                                if monitor.push(float(item["logprob"]), top if isinstance(top, list) else None):
                                    if can_abort():
                                        return st, data, True
            return st, data, False
        return upstream_stream_chat_with_monitor(
            self.upstream_base,
            payload,
            monitor=monitor,
            can_abort=can_abort,
            auth_header=auth_header,
            timeout_s=timeout_s,
        )

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + delta

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self.stats)
        st["compaction"] = dict(self.compactor.stats)
        st["searchevo"] = self.searchevo.snapshot_stats()
        st["sidecar"] = self.sidecar_pool.snapshot_stats()
        return st

    def prepare_upstream_payload(
        self,
        raw_payload: dict[str, Any],
        resolved: ResolvedTSIRequest,
        *,
        _searchevo_out: list[SearchEvoPrepared] | None = None,
    ) -> tuple[dict[str, Any], ComplexityAssessment | None, dict[str, str]]:
        """Prepare upstream OpenAI payload (effort routing, SearchEvo L1-L4, SIM compaction)."""
        out = dict(raw_payload)
        out["model"] = resolved.upstream_model
        # Strip proxy-only opt-in keys so strict upstream OpenAI schemas stay 100% happy.
        out.pop("tsi", None)
        out.pop("compact_context", None)

        tsi_headers: dict[str, str] = {"X-TSI-Mode": resolved.alias_mode}
        messages = out.get("messages")
        if not isinstance(messages, list):
            return out, None, tsi_headers

        tools = out.get("tools") or out.get("functions")

        # 1. Optional Sticky Epoch-Watermark SIM Context Compaction
        if resolved.compact_context:
            cres = self.compactor.compact(
                messages,
                resolved.compaction_cfg,
                tools=tools,
            )
            out["messages"] = cres.messages
            messages = cres.messages
            tsi_headers["X-TSI-Compacted"] = "1" if cres.compacted else "0"
            tsi_headers["X-TSI-Watermark"] = str(cres.watermark_idx)

        # 2. SearchEvo 4-Layer Harness (full on `-searchevo`, selective L2/L3/L1-state on `-tsi`)
        se_prep: SearchEvoPrepared | None = None
        if resolved.searchevo:
            self._inc("searchevo_runs")
            se_prep = self.searchevo.prepare(
                messages,
                tools=tools,
                enable_l1=True,
                enable_l2=True,
                enable_l3=True,
                enable_l4=True,
            )
            out["messages"] = se_prep.messages
            messages = se_prep.messages
        elif resolved.smart_route:
            # Lightweight zero-overhead L2/L3/L4 activation on `-tsi` for long-context (>16K),
            # state-tracking narratives, or active tool loops without bloating simple chat.
            est_toks = estimate_messages_tokens(messages, tools)
            diff_preview = classify_prompt_difficulty(
                messages,
                tools=tools,
                low_effort=self.cfg.low_effort,
                high_effort=self.cfg.high_effort,
            )
            need_state_l1 = diff_preview.signals.get("state", 0) >= 4
            need_anchor_l3 = est_toks > self.cfg.long_context_anchor_tokens
            need_loop_l2 = bool(tools) or any(isinstance(m, dict) and m.get("role") == "tool" for m in messages[-12:])
            tsi_headers["X-TSI-Difficulty"] = diff_preview.tier
            tsi_headers["X-TSI-Thinking-Budget"] = str(diff_preview.thinking_budget_tokens)
            if need_state_l1 or need_anchor_l3 or need_loop_l2:
                se_prep = self.searchevo.prepare(
                    messages,
                    tools=tools,
                    enable_l1=need_state_l1,
                    enable_l2=need_loop_l2,
                    enable_l3=need_anchor_l3,
                    enable_l4=need_loop_l2,
                )
                out["messages"] = se_prep.messages
                messages = se_prep.messages

        if se_prep is not None:
            if _searchevo_out is not None:
                _searchevo_out.append(se_prep)
            tsi_headers["X-TSI-Difficulty"] = se_prep.difficulty.tier
            tsi_headers["X-TSI-Thinking-Budget"] = str(se_prep.difficulty.thinking_budget_tokens)
            if se_prep.layers_applied:
                tsi_headers["X-TSI-SearchEvo"] = ",".join(se_prep.layers_applied)
            if se_prep.anchor.anchored:
                tsi_headers["X-TSI-Context-Anchored"] = f"1(dedup={se_prep.anchor.deduped_blocks})"
            if se_prep.loop.in_loop:
                tsi_headers["X-TSI-Loop-Guard"] = f"{se_prep.loop.loop_type}(wasted={se_prep.loop.wasted_calls})"

        # 3. Generic Complexity / Swift-Style Adaptive Effort Routing
        assessment: ComplexityAssessment | None = None
        if resolved.adaptive_effort:
            assessment = classify_prompt_complexity(
                messages,
                low_effort=self.cfg.low_effort,
                high_effort=self.cfg.high_effort,
                threshold=self.cfg.complexity_threshold,
            )
            tsi_headers["X-TSI-Complexity"] = f"{assessment.score:.3f}"
            if not has_explicit_effort_or_thinking_override(out):
                chosen_effort = assessment.effort
                if se_prep is not None and resolved.searchevo:
                    # Swift-style tighter budget on trivial queries, deep on multi-step/reasoning
                    chosen_effort = se_prep.difficulty.effort
                out["reasoning_effort"] = chosen_effort
                ctk = dict(out.get("chat_template_kwargs") or {}) if isinstance(out.get("chat_template_kwargs"), dict) else {}
                if se_prep is not None and resolved.searchevo and se_prep.difficulty.tier == "trivial":
                    ctk.setdefault("enable_thinking", False)
                    ctk.setdefault("thinking", False)
                else:
                    ctk.setdefault("thinking", True)
                out["chat_template_kwargs"] = ctk
                tsi_headers["X-TSI-Effort"] = chosen_effort
                self._inc("effort_high" if chosen_effort == self.cfg.high_effort else "effort_low")
            else:
                tsi_headers["X-TSI-Effort"] = "client-override"

        return out, assessment, tsi_headers

    def execute_tsi_completion(
        self,
        raw_payload: dict[str, Any],
        resolved: ResolvedTSIRequest,
        *,
        auth_header: str | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Execute full TSI pipeline (SearchEvo L1-L4, Parallel K=3 Verified Code, Consilience DeepConf, Verifiers)."""
        self._inc("requests_total")
        self._inc("tsi_requests")

        eff_k = resolved.k_samples
        eff_force_vote = resolved.force_voting
        eff_short_circuit = resolved.short_circuit_vote
        eff_verify_code = resolved.verify_code
        eff_max_repairs = resolved.max_repair_turns
        eff_parallel_code_k = resolved.parallel_code_k
        eff_verify_constraints = resolved.verify_constraints
        eff_verify_tools = resolved.verify_tool_schemas
        eff_deepconf = resolved.deepconf
        eff_request_logprobs = resolved.alias_mode == "deepconf"
        eff_verify_think_math = resolved.verify_think_math
        eff_resolved = resolved
        smart_route_label: str | None = None

        raw_msgs = raw_payload.get("messages") if isinstance(raw_payload.get("messages"), list) else []
        if resolved.smart_route and raw_msgs:
            pre_assess = classify_prompt_complexity(
                raw_msgs,
                low_effort=self.cfg.low_effort,
                high_effort=self.cfg.high_effort,
                threshold=self.cfg.complexity_threshold,
            )
            smart_route_label = classify_smart_route(
                raw_msgs,
                raw_payload,
                pre_assess,
                compaction_cfg=resolved.compaction_cfg,
            )
            self._inc(f"smart_route_{smart_route_label}")
            if smart_route_label == "r5":
                eff_verify_code = resolved.verify_code
                eff_max_repairs = max(eff_max_repairs, 4)
                eff_parallel_code_k = max(eff_parallel_code_k, self.cfg.parallel_code_k)
            elif smart_route_label == "best3":
                if eff_k < 3:
                    eff_k = 3
                eff_force_vote = True
                eff_short_circuit = True
                eff_deepconf = True
            elif smart_route_label == "auto":
                eff_verify_constraints = True
                eff_verify_tools = True
                if not resolved.compact_context:
                    eff_resolved = ResolvedTSIRequest(
                        upstream_model=resolved.upstream_model,
                        requested_model=resolved.requested_model,
                        active=resolved.active,
                        alias_mode=resolved.alias_mode,
                        adaptive_effort=resolved.adaptive_effort,
                        verify_code=resolved.verify_code,
                        k_samples=resolved.k_samples,
                        force_voting=resolved.force_voting,
                        compact_context=True,
                        compaction_cfg=resolved.compaction_cfg,
                        loop_guard=resolved.loop_guard,
                        max_repair_turns=resolved.max_repair_turns,
                        short_circuit_vote=resolved.short_circuit_vote,
                        verify_constraints=True,
                        verify_tool_schemas=True,
                        smart_route=True,
                        parallel_code_k=resolved.parallel_code_k,
                        searchevo=resolved.searchevo,
                        deepconf=resolved.deepconf,
                        verify_think_math=resolved.verify_think_math,
                    )

        se_box: list[SearchEvoPrepared] = []
        up_payload, assessment, tsi_headers = self.prepare_upstream_payload(
            raw_payload,
            eff_resolved,
            _searchevo_out=se_box,
        )
        se_prep = se_box[0] if se_box else None
        if smart_route_label is not None:
            tsi_headers["X-TSI-Route"] = smart_route_label
        up_payload["stream"] = False
        up_payload.pop("stream_options", None)

        has_tools = bool(up_payload.get("tools") or up_payload.get("functions"))
        is_json_mode = isinstance(up_payload.get("response_format"), dict) and up_payload["response_format"].get("type") in (
            "json_object",
            "json_schema",
        )

        # 1. Parallel Self-Consistency / Consilience DeepConf (`-best3`, `-best4`, `-deepconf`, `-tsi-k3`, smart `best3`).
        should_vote = (
            eff_k > 1
            and not has_tools
            and (
                eff_force_vote
                or (assessment is not None and assessment.score >= self.cfg.complexity_threshold)
            )
        )

        # 1B. Parallel First-Pass Execution-Verified Code (`K=3` simultaneous on `-r5`, `-code-fast`, smart `r5`).
        use_parallel_code = (
            not should_vote
            and eff_verify_code
            and eff_parallel_code_k > 1
            and not has_tools
            and not is_json_mode
        )

        all_usages: list[dict[str, Any]] = []
        code_already_verified = False

        if should_vote:
            status, resp, vote_hdrs, usages = self._run_self_consistency_vote(
                up_payload,
                k=eff_k,
                short_circuit=eff_short_circuit,
                deepconf=eff_deepconf,
                request_logprobs=eff_request_logprobs,
                auth_header=auth_header,
            )
            tsi_headers.update(vote_hdrs)
            all_usages.extend(usages)
        elif use_parallel_code:
            status, resp, code_hdrs, usages = self._execute_parallel_verified_code(
                up_payload,
                k_parallel=eff_parallel_code_k,
                max_repairs=eff_max_repairs,
                auth_header=auth_header,
            )
            tsi_headers.update(code_hdrs)
            all_usages.extend(usages)
            code_already_verified = True
        else:
            status, resp = self._upstream_call(up_payload, auth_header, self.cfg.upstream_timeout_s)
            if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
                all_usages.append(resp["usage"])

        if status != 200 or not isinstance(resp, dict):
            return status, resp, tsi_headers

        # 2. Sequential Execution-Verified Bounded Repair (`-tsi-code`, `-r5` with `parallel_code_k=1`, `-tsi` fallback).
        if not code_already_verified and eff_verify_code and not has_tools and not is_json_mode and not _response_has_tool_calls(resp):
            resp, ver_hdrs, repair_usages = self._maybe_verify_and_repair_code(
                up_payload,
                resp,
                max_repairs=eff_max_repairs,
                auth_header=auth_header,
            )
            tsi_headers.update(ver_hdrs)
            all_usages.extend(repair_usages)

        # 3. SearchEvo L4 Redundant Retrieval Tool-Call Interception + Draft-07 Schema Validator & Repair.
        if (eff_verify_tools or resolved.searchevo) and has_tools and _response_has_tool_calls(resp):
            resp, tool_hdrs, tool_usages = self._maybe_verify_and_repair_tool_calls(
                up_payload,
                resp,
                se_prep=se_prep,
                enable_cache_guard=resolved.searchevo or (se_prep is not None and se_prep.loop.in_loop),
                auth_header=auth_header,
            )
            tsi_headers.update(tool_hdrs)
            all_usages.extend(tool_usages)

        # 4. Zero-Contamination Programmatic Constraint Verifier & Repair (`-auto` / `-searchevo` / smart `auto`).
        if eff_verify_constraints and not _response_has_tool_calls(resp):
            resp, cons_hdrs, cons_usages = self._maybe_verify_and_repair_constraints(
                up_payload,
                resp,
                auth_header=auth_header,
            )
            tsi_headers.update(cons_hdrs)
            all_usages.extend(cons_usages)

        # 4B. Opt-in Grace CPU Live `<think>` Micro-Arithmetic Verification (`-searchevo` / explicit opt-in).
        if eff_verify_think_math and not _response_has_tool_calls(resp):
            resp, math_hdrs, math_usages = self._maybe_verify_think_math(
                up_payload,
                resp,
                auth_header=auth_header,
            )
            tsi_headers.update(math_hdrs)
            all_usages.extend(math_usages)

        # 5. Optional deterministic reasoning loop-guard sanitization on returned reasoning_content.
        if resolved.loop_guard and isinstance(resp.get("choices"), list) and resp["choices"]:
            msg = resp["choices"][0].get("message")
            if isinstance(msg, dict) and isinstance(msg.get("reasoning_content"), str):
                clean_rc, did_san, _ = sanitize_looping_reasoning(msg["reasoning_content"])
                if did_san:
                    msg["reasoning_content"] = clean_rc

        if len(all_usages) > 1:
            resp = dict(resp)
            resp["usage"] = merge_usage_dicts(all_usages)

        # Echo the caller's requested alias model ID cleanly.
        resp = dict(resp)
        resp["model"] = resolved.requested_model
        return status, resp, tsi_headers

    def _run_self_consistency_vote(
        self,
        up_payload: dict[str, Any],
        *,
        k: int,
        short_circuit: bool = False,
        deepconf: bool = False,
        request_logprobs: bool = False,
        auth_header: str | None,
    ) -> tuple[int, dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        self._inc("vote_runs")
        base_seed = int(up_payload.get("seed") or 1000)
        raw_temp = up_payload.get("temperature")
        has_explicit_pos_temp = isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool) and float(raw_temp) > 0.0
        diverse_temps = (0.35, 0.60, 0.80) if k == 3 else (0.30, 0.55, 0.72, 0.88)

        # Track surviving active streams so early-abort NEVER kills the very last surviving branch.
        active_lock = threading.Lock()
        active_streams = [k]
        aborted_count = [0]

        def _try_claim_abort() -> bool:
            with active_lock:
                if active_streams[0] > 1:
                    active_streams[0] -= 1
                    aborted_count[0] += 1
                    return True
                return False

        def _worker(idx: int) -> tuple[int, dict[str, Any], bool]:
            p = dict(up_payload)
            p["seed"] = base_seed + idx * 1009 + 1
            if has_explicit_pos_temp:
                p["temperature"] = float(raw_temp)
            elif short_circuit and idx < len(diverse_temps):
                p["temperature"] = diverse_temps[idx]
            else:
                p["temperature"] = self.cfg.vote_temperature

            if request_logprobs and p.get("logprobs") is not False:
                p["logprobs"] = True
                p.setdefault("top_logprobs", 5)
                mon = StreamConfidenceMonitor(
                    window_size=self.cfg.deepconf_window_size,
                    warmup_tokens=self.cfg.deepconf_warmup_tokens,
                    abort_threshold=self.cfg.deepconf_abort_threshold,
                )
                return self._default_stream_call(p, mon, _try_claim_abort, auth_header, self.cfg.upstream_timeout_s)

            st, data = self._upstream_call(p, auth_header, self.cfg.upstream_timeout_s)
            return st, data, False

        ok_candidates: list[dict[str, Any]] = []
        aborted_candidates: list[dict[str, Any]] = []
        usages: list[dict[str, Any]] = []
        last_err: tuple[int, dict[str, Any]] | None = None
        early_winner: tuple[dict[str, Any], str, dict[str, int], ConsilienceScore | None] | None = None

        pool = ThreadPoolExecutor(max_workers=k)
        futs = [pool.submit(_worker, i) for i in range(k)]
        try:
            for fut in as_completed(futs):
                try:
                    st, data, was_aborted = fut.result()
                    if st == 200 and isinstance(data, dict) and data.get("choices"):
                        if isinstance(data.get("usage"), dict):
                            usages.append(data["usage"])
                        if was_aborted:
                            aborted_candidates.append(data)
                            continue
                        ok_candidates.append(data)
                    else:
                        last_err = (st, data)
                except Exception as exc:
                    last_err = (504, {"error": {"message": f"candidate failed: {exc}", "type": "timeout"}})

                if short_circuit and len(ok_candidates) >= (k // 2) + 1:
                    if deepconf:
                        w_resp, w_key, w_counts, w_cs = select_consilience_candidate(
                            ok_candidates,
                            total_expected=k,
                            window_size=self.cfg.deepconf_window_size,
                            allow_confidence_tiebreak=False,
                        )
                    else:
                        w_resp, w_key, w_counts = select_majority_candidate(ok_candidates, total_expected=k)
                        w_cs = None
                    if w_resp is not None:
                        early_winner = (w_resp, w_key, w_counts, w_cs)
                        break
        finally:
            if early_winner is not None:
                for f in futs:
                    f.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)

        n_aborted = aborted_count[0]
        if n_aborted > 0:
            self._inc("deepconf_streams_aborted", n_aborted)

        def _consilience_hdrs(cs: ConsilienceScore | None) -> dict[str, str]:
            h: dict[str, str] = {}
            if cs is not None and cs.has_logprobs:
                self._inc("deepconf_scored_runs")
                h["X-TSI-Consilience"] = (
                    f"score={cs.score:.3f};bot10={cs.bottom10_conf:.3f};"
                    f"slope={cs.temporal_slope:+.3f};aborted={n_aborted}"
                )
            elif n_aborted > 0:
                h["X-TSI-Consilience"] = f"aborted={n_aborted}"
            return h

        if early_winner is not None:
            w_resp, w_key, w_counts, w_cs = early_winner
            self._inc("vote_majority_hits")
            shorted = len(ok_candidates) < k
            if shorted:
                self._inc("vote_short_circuits")
            hdrs = {"X-TSI-Vote": f"majority({w_counts.get(w_key, len(ok_candidates))}/{k})"}
            if shorted:
                hdrs["X-TSI-Short-Circuit"] = "1"
            hdrs.update(_consilience_hdrs(w_cs))
            return 200, w_resp, hdrs, usages

        if not ok_candidates and aborted_candidates:
            ok_candidates = aborted_candidates

        if not ok_candidates:
            self._inc("fallbacks")
            if last_err is not None:
                return last_err[0], last_err[1], {"X-TSI-Vote": "failed"}, usages
            st, data = self._upstream_call(up_payload, auth_header, self.cfg.upstream_timeout_s)
            return st, data, {"X-TSI-Vote": "fallback"}, usages

        if deepconf:
            winner, win_key, counts, win_cs = select_consilience_candidate(
                ok_candidates,
                window_size=self.cfg.deepconf_window_size,
                allow_confidence_tiebreak=request_logprobs,
            )
        else:
            winner, win_key, counts = select_majority_candidate(ok_candidates)
            win_cs = None

        if winner is not None:
            self._inc("vote_majority_hits")
            cnt_win = counts.get(win_key, len(ok_candidates))
            needed = (len(ok_candidates) // 2) + 1
            vote_tag = (
                f"majority({cnt_win}/{len(ok_candidates)})"
                if (cnt_win >= needed or len(ok_candidates) == 1)
                else f"consilience_win({cnt_win}/{len(ok_candidates)})"
            )
            hdrs = {"X-TSI-Vote": vote_tag}
            hdrs.update(_consilience_hdrs(win_cs))
            return 200, winner, hdrs, usages

        # No strict majority: run 1 deterministic judge synthesis pass.
        self._inc("vote_synthesis_runs")
        synth_payload = dict(up_payload)
        synth_payload["messages"] = build_crosscheck_synthesis_messages(
            up_payload.get("messages") or [],
            ok_candidates,
        )
        synth_payload["temperature"] = 0.0
        synth_payload.pop("logprobs", None)
        synth_payload.pop("top_logprobs", None)
        try:
            st, synth_resp = self._upstream_call(synth_payload, auth_header, self.cfg.repair_timeout_s)
            if st == 200 and isinstance(synth_resp, dict) and synth_resp.get("choices"):
                if isinstance(synth_resp.get("usage"), dict):
                    usages.append(synth_resp["usage"])
                hdrs = {"X-TSI-Vote": f"synthesized(k={len(ok_candidates)})"}
                hdrs.update(_consilience_hdrs(None))
                return 200, synth_resp, hdrs, usages
        except Exception:
            pass

        # Clean fallback to highest-Consilience / plurality winner or first valid candidate.
        self._inc("fallbacks")
        if counts:
            top_k = max(counts.items(), key=lambda kv: kv[1])[0]
            for c in ok_candidates:
                if canonicalize_for_vote(extract_canonical_answer(_extract_response_content(c))) == top_k:
                    return 200, c, {"X-TSI-Vote": f"fallback_plurality(k={len(ok_candidates)})"}, usages
        return 200, ok_candidates[0], {"X-TSI-Vote": f"fallback_first(k={len(ok_candidates)})"}, usages

    def _execute_parallel_verified_code(
        self,
        up_payload: dict[str, Any],
        *,
        k_parallel: int = 3,
        max_repairs: int = 4,
        auth_header: str | None,
    ) -> tuple[int, dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        """Parallel First-Pass Execution-Verified Code (`K=3` simultaneous shared-prefix branches).

        Fires `K` diverse shared-prefix code candidates in parallel, runs extracted doctests /
        asserts / IO-pairs + boundary probes + JS/HTML/WebGL syntax checks simultaneously across
        idle CPU cores, and IMMEDIATELY returns the FIRST passing candidate while canceling
        remaining straggler branches! Only falls back to targeted repair if all `K` fail.
        """
        self._inc("code_parallel_runs")
        k = max(2, min(6, int(k_parallel)))
        base_seed = int(up_payload.get("seed") or 2026)
        raw_temp = up_payload.get("temperature")
        has_explicit_pos_temp = isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool) and float(raw_temp) > 0.0
        code_temps = (0.0, 0.35, 0.65, 0.80, 0.90, 0.50)
        prompt_text = _extract_focus_user_text(up_payload.get("messages") or [])

        def _gen_and_verify(idx: int) -> tuple[int, int, dict[str, Any], R5VerificationResult | None]:
            p = dict(up_payload)
            p["seed"] = base_seed + idx * 1009 + 1
            p["temperature"] = float(raw_temp) if has_explicit_pos_temp else code_temps[idx % len(code_temps)]
            st, data = self._upstream_call(p, auth_header, self.cfg.upstream_timeout_s)
            if st != 200 or not isinstance(data, dict) or not data.get("choices"):
                return idx, st, data, None
            content = _extract_response_content(data)
            ver = run_code_verification(prompt_text, content, timeout_s=self.cfg.code_timeout_s)
            return idx, st, data, ver

        usages: list[dict[str, Any]] = []
        failed_results: list[tuple[tuple[int, int, int], int, dict[str, Any], R5VerificationResult]] = []
        non_code_resp: dict[str, Any] | None = None
        blocked_resp: dict[str, Any] | None = None
        last_err: tuple[int, dict[str, Any]] | None = None
        first_winner: tuple[int, dict[str, Any], R5VerificationResult] | None = None

        pool = ThreadPoolExecutor(max_workers=k)
        futs = [pool.submit(_gen_and_verify, i) for i in range(k)]
        completed_cnt = 0
        try:
            for fut in as_completed(futs):
                completed_cnt += 1
                try:
                    idx, st, data, ver = fut.result()
                except Exception as exc:
                    last_err = (504, {"error": {"message": f"code branch failed: {exc}", "type": "timeout"}})
                    continue
                if st != 200 or not isinstance(data, dict) or not data.get("choices"):
                    last_err = (st, data)
                    continue
                if isinstance(data.get("usage"), dict):
                    usages.append(data["usage"])
                if ver is None or not ver.checked:
                    if non_code_resp is None:
                        non_code_resp = data
                    continue
                self._inc("code_checks")
                if ver.sandbox_skipped_reason:
                    self._inc("code_sandbox_blocked")
                    if blocked_resp is None:
                        blocked_resp = data
                    continue
                if ver.passed:
                    first_winner = (idx, data, ver)
                    break

                # Rank failing candidate cleanly so fallback repair starts from the closest-to-passing code
                art = extract_code_artifact(_extract_response_content(data))
                syn_ok = 0
                if art is not None and art.language == "python":
                    ok_s, _, _ = audit_python_ast_safety_ex(art.code, allow_stdin_io=True)
                    syn_ok = 1 if ok_s else 0
                elif ver.passed_checks > 0:
                    syn_ok = 1
                rank = (ver.passed_checks, syn_ok, 0 if ver.timed_out else 1)
                failed_results.append((rank, idx, data, ver))
        finally:
            if first_winner is not None:
                for f in futs:
                    f.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)

        if first_winner is not None:
            w_idx, w_resp, _ = first_winner
            self._inc("code_parallel_first_pass_hits")
            hdrs = {
                "X-TSI-Verified": "pass",
                "X-TSI-Code-Parallel": f"first_pass(branch={w_idx + 1}/{k})",
            }
            if completed_cnt < k:
                hdrs["X-TSI-Short-Circuit"] = "1"
            return 200, w_resp, hdrs, usages

        if blocked_resp is not None and not failed_results:
            return 200, blocked_resp, {"X-TSI-Verified": "sandbox_blocked", "X-TSI-Code-Parallel": f"k={k}"}, usages

        if non_code_resp is not None and not failed_results:
            return 200, non_code_resp, {"X-TSI-Verified": "skipped_no_code", "X-TSI-Code-Parallel": f"k={k}"}, usages

        if not failed_results:
            self._inc("fallbacks")
            if last_err is not None:
                return last_err[0], last_err[1], {"X-TSI-Verified": "parallel_failed"}, usages
            st, data = self._upstream_call(up_payload, auth_header, self.cfg.upstream_timeout_s)
            return st, data, {"X-TSI-Verified": "fallback"}, usages

        # All K parallel branches failed -> pick strictly best failing candidate and run targeted fallback repair.
        failed_results.sort(key=lambda item: item[0], reverse=True)
        best_rank_t, best_idx, best_resp, best_ver = failed_results[0]
        # Keep total upstream calls tightly bounded: e.g. K=3 + up to min(max_repairs, max(1, 5 - k)) repairs
        fallback_repairs = min(max_repairs, max(1, 5 - k)) if max_repairs > 0 else 0
        if fallback_repairs <= 0:
            return 200, best_resp, {"X-TSI-Verified": "fail_no_repair", "X-TSI-Code-Parallel": f"all_failed(k={k})"}, usages

        repaired_resp, rep_hdrs, rep_usages = self._run_targeted_code_repairs(
            up_payload,
            best_resp,
            initial_ver=best_ver,
            prompt_text=prompt_text,
            max_repairs=fallback_repairs,
            auth_header=auth_header,
        )
        usages.extend(rep_usages)
        rep_hdrs["X-TSI-Code-Parallel"] = f"fallback_repair(best_branch={best_idx + 1}/{k})"
        return 200, repaired_resp, rep_hdrs, usages

    def _run_targeted_code_repairs(
        self,
        up_payload: dict[str, Any],
        resp: dict[str, Any],
        *,
        initial_ver: R5VerificationResult,
        prompt_text: str,
        max_repairs: int,
        auth_header: str | None,
    ) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        content = _extract_response_content(resp)
        art0 = extract_code_artifact(content)
        orig_syn = False
        if art0 is not None and art0.language == "python":
            orig_syn, _, _ = audit_python_ast_safety_ex(art0.code, allow_stdin_io=True)
        elif initial_ver.passed_checks > 0:
            orig_syn = True

        best_resp = resp
        best_rank = (0, initial_ver.passed_checks, 1 if orig_syn else 0)
        cur_content = content
        cur_err = initial_ver.error or "Unknown execution error"
        usages: list[dict[str, Any]] = []
        last_fail_reason = "repair_unverified_fallback"

        for attempt in range(1, max_repairs + 1):
            self._inc("code_repairs_triggered")
            repair_payload = dict(up_payload)
            repair_payload["messages"] = build_code_repair_messages(
                up_payload.get("messages") or [],
                cur_content,
                cur_err,
                attempt=attempt,
                max_attempts=max_repairs,
            )
            try:
                st, rep_resp = self._upstream_call(repair_payload, auth_header, self.cfg.repair_timeout_s)
            except Exception:
                last_fail_reason = "repair_timeout_fallback"
                break

            if st != 200 or not isinstance(rep_resp, dict) or not rep_resp.get("choices"):
                last_fail_reason = "repair_error_fallback"
                break

            if isinstance(rep_resp.get("usage"), dict):
                usages.append(rep_resp["usage"])

            rep_content = _extract_response_content(rep_resp)
            rep_art = extract_code_artifact(rep_content)
            if rep_art is None:
                last_fail_reason = "repair_empty_fallback"
                break

            ver_next = run_code_verification(prompt_text, rep_content, timeout_s=self.cfg.code_timeout_s)
            if ver_next.passed and not ver_next.sandbox_skipped_reason:
                self._inc("code_repairs_accepted")
                hdrs = {"X-TSI-Verified": "repaired_pass", "X-TSI-Repair-Turns": str(attempt)}
                return rep_resp, hdrs, usages

            if rep_art.language == "python":
                rep_syn, _, rep_unsafe = audit_python_ast_safety_ex(rep_art.code, allow_stdin_io=True)
                syn_flag = 1 if (rep_syn and rep_unsafe is None) else 0
            else:
                syn_flag = 1 if ver_next.passed_checks > 0 else 0
            cand_rank = (0, ver_next.passed_checks, syn_flag)
            if cand_rank > best_rank:
                best_rank = cand_rank
                best_resp = rep_resp

            cur_content = rep_content
            cur_err = ver_next.error or "Unknown execution error"

        if best_resp is not resp:
            self._inc("code_repairs_accepted")
            tag = "repaired_syntax" if (not orig_syn and best_rank[2] == 1) else "repaired_best_effort"
            return best_resp, {"X-TSI-Verified": tag, "X-TSI-Repair-Turns": str(max_repairs)}, usages

        self._inc("fallbacks")
        return resp, {"X-TSI-Verified": last_fail_reason}, usages

    def _maybe_verify_and_repair_code(
        self,
        up_payload: dict[str, Any],
        resp: dict[str, Any],
        *,
        max_repairs: int = 1,
        auth_header: str | None,
    ) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        content = _extract_response_content(resp)
        art = extract_code_artifact(content)
        if art is None:
            return resp, {"X-TSI-Verified": "skipped_no_code"}, []

        prompt_text = _extract_focus_user_text(up_payload.get("messages") or [])
        self._inc("code_checks")
        ver = run_code_verification(prompt_text, content, timeout_s=self.cfg.code_timeout_s)
        if ver.sandbox_skipped_reason:
            self._inc("code_sandbox_blocked")
            return resp, {"X-TSI-Verified": "sandbox_blocked"}, []
        if ver.passed:
            return resp, {"X-TSI-Verified": "pass"}, []

        if max_repairs <= 0:
            return resp, {"X-TSI-Verified": "fail_no_repair"}, []

        return self._run_targeted_code_repairs(
            up_payload,
            resp,
            initial_ver=ver,
            prompt_text=prompt_text,
            max_repairs=max_repairs,
            auth_header=auth_header,
        )

    def _maybe_verify_think_math(
        self,
        up_payload: dict[str, Any],
        resp: dict[str, Any],
        *,
        auth_header: str | None,
    ) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        """Grace CPU sidecar `<think>` micro-arithmetic verifier (<5 ms) with 1 fast correction pass."""
        reasoning = _extract_response_reasoning(resp)
        content = _extract_response_content(resp)
        scan = reasoning if reasoning else content
        if not scan:
            return resp, {}, []

        rep = verify_thinking_arithmetic(scan)
        if rep.claims_checked == 0:
            return resp, {}, []
        self._inc("think_math_checks", rep.claims_checked)
        if rep.all_passed:
            return resp, {"X-TSI-Think-Math": f"pass({rep.passed_count})"}, []

        hint = format_math_correction_hint(rep)
        if not hint:
            return resp, {}, []
        self._inc("think_math_repairs")
        fix_payload = dict(up_payload)
        fix_msgs = [dict(m) for m in (up_payload.get("messages") or [])]
        fix_msgs.append({"role": "assistant", "content": content})
        fix_msgs.append({"role": "user", "content": hint})
        fix_payload["messages"] = fix_msgs
        try:
            st, fixed_resp = self._upstream_call(fix_payload, auth_header, self.cfg.repair_timeout_s)
            if st == 200 and isinstance(fixed_resp, dict) and fixed_resp.get("choices"):
                usages = [fixed_resp["usage"]] if isinstance(fixed_resp.get("usage"), dict) else []
                return fixed_resp, {"X-TSI-Think-Math": f"repaired(failed={rep.failed_count})"}, usages
        except Exception:
            pass
        return resp, {"X-TSI-Think-Math": f"mismatch(failed={rep.failed_count})"}, []

    def _maybe_verify_and_repair_constraints(
        self,
        up_payload: dict[str, Any],
        resp: dict[str, Any],
        *,
        max_repairs: int = 2,
        auth_header: str | None,
    ) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        prompt_text = _extract_focus_user_text(up_payload.get("messages") or [])
        content = _extract_response_content(resp)
        chk = check_prompt_constraints(prompt_text, content)
        if not chk.checked:
            return resp, {}, []

        self._inc("constraint_checks")
        if chk.passed:
            return resp, {"X-TSI-Constraints": f"pass({chk.constraints_found})"}, []

        best_resp = resp
        best_v = len(chk.violations)
        cur_content = content
        cur_violations = chk.violations
        usages: list[dict[str, Any]] = []

        for _ in range(max_repairs):
            self._inc("constraint_repairs_triggered")
            rep_payload = dict(up_payload)
            rep_payload["messages"] = build_constraint_repair_messages(
                up_payload.get("messages") or [],
                cur_content,
                cur_violations,
            )
            try:
                st, rep_resp = self._upstream_call(rep_payload, auth_header, self.cfg.repair_timeout_s)
            except Exception:
                break
            if st != 200 or not isinstance(rep_resp, dict) or not rep_resp.get("choices"):
                break
            if isinstance(rep_resp.get("usage"), dict):
                usages.append(rep_resp["usage"])
            rep_content = _extract_response_content(rep_resp)
            chk2 = check_prompt_constraints(prompt_text, rep_content)
            if chk2.passed:
                self._inc("constraint_repairs_accepted")
                return rep_resp, {"X-TSI-Constraints": f"repaired_pass({chk2.constraints_found})"}, usages
            if len(chk2.violations) < best_v:
                best_v = len(chk2.violations)
                best_resp = rep_resp
            cur_content = rep_content
            cur_violations = chk2.violations

        if best_resp is not resp:
            self._inc("constraint_repairs_accepted")
        return best_resp, {"X-TSI-Constraints": f"best_effort(violations={best_v})"}, usages

    def _maybe_verify_and_repair_tool_calls(
        self,
        up_payload: dict[str, Any],
        resp: dict[str, Any],
        *,
        max_repairs: int = 2,
        se_prep: SearchEvoPrepared | None = None,
        enable_cache_guard: bool = False,
        auth_header: str | None,
    ) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
        tools = up_payload.get("tools") or up_payload.get("functions")
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls")
        usages: list[dict[str, Any]] = []
        extra_hdrs: dict[str, str] = {}

        # SearchEvo L4: intercept redundant already-cached idempotent retrieval calls before wasting a turn!
        if enable_cache_guard and tcs:
            blocked_sigs = se_prep.loop.blocked_signatures if se_prep is not None else frozenset()
            guard_dec = self.searchevo.inspect_emitted_tool_calls(tcs, tools, blocked_signatures=blocked_sigs)
            if guard_dec.cached_hits:
                extra_hdrs["X-TSI-Cache-Hits"] = str(len(guard_dec.cached_hits))
            if guard_dec.all_calls_redundant and guard_dec.repair_prompt_note:
                rep_payload = dict(up_payload)
                rep_msgs = [dict(m) for m in (up_payload.get("messages") or [])]
                rep_msgs.append({"role": "user", "content": guard_dec.repair_prompt_note})
                rep_payload["messages"] = rep_msgs
                try:
                    st_l, resp_l = self._upstream_call(rep_payload, auth_header, self.cfg.repair_timeout_s)
                    if st_l == 200 and isinstance(resp_l, dict) and resp_l.get("choices"):
                        if isinstance(resp_l.get("usage"), dict):
                            usages.append(resp_l["usage"])
                        resp = resp_l
                        msg = (resp.get("choices") or [{}])[0].get("message") or {}
                        tcs = msg.get("tool_calls")
                        extra_hdrs["X-TSI-Loop-Intercepted"] = str(len(guard_dec.cached_hits))
                        if not tcs:
                            extra_hdrs.setdefault("X-TSI-Tool-Schema", "cache_resolved")
                            return resp, extra_hdrs, usages
                except Exception:
                    pass

        chk = validate_tool_calls_against_schemas(tcs, tools)
        if not chk.checked:
            return resp, extra_hdrs, usages

        self._inc("tool_schema_checks")
        if chk.passed:
            extra_hdrs["X-TSI-Tool-Schema"] = "pass"
            return resp, extra_hdrs, usages

        best_resp = resp
        best_errs = len(chk.errors)
        cur_msg = msg
        cur_errs = chk.errors

        for _ in range(max_repairs):
            self._inc("tool_schema_repairs_triggered")
            rep_payload = dict(up_payload)
            rep_payload["messages"] = build_tool_schema_repair_messages(
                up_payload.get("messages") or [],
                cur_msg,
                cur_errs,
            )
            try:
                st, rep_resp = self._upstream_call(rep_payload, auth_header, self.cfg.repair_timeout_s)
            except Exception:
                break
            if st != 200 or not isinstance(rep_resp, dict) or not rep_resp.get("choices"):
                break
            if isinstance(rep_resp.get("usage"), dict):
                usages.append(rep_resp["usage"])
            rep_msg = rep_resp["choices"][0].get("message") or {}
            rep_tcs = rep_msg.get("tool_calls")
            if not rep_tcs:
                continue
            chk2 = validate_tool_calls_against_schemas(rep_tcs, tools)
            if chk2.passed:
                self._inc("tool_schema_repairs_accepted")
                extra_hdrs["X-TSI-Tool-Schema"] = "repaired_pass"
                return rep_resp, extra_hdrs, usages
            if len(chk2.errors) < best_errs:
                best_errs = len(chk2.errors)
                best_resp = rep_resp
            cur_msg = rep_msg
            cur_errs = chk2.errors

        if best_resp is not resp:
            self._inc("tool_schema_repairs_accepted")
        extra_hdrs["X-TSI-Tool-Schema"] = f"fallback(errors={best_errs})"
        return best_resp, extra_hdrs, usages


# ============================================================================
# OpenAI-Compatible HTTP Server (ThreadingHTTPServer, Zero External Deps)
# ============================================================================


class TSIProxyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], engine: TSIEngine) -> None:
        self.engine = engine
        super().__init__(server_address, TSIProxyHandler)


class TSIProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet clean structured logging only when TSI_VERBOSE=1
        if os.environ.get("TSI_VERBOSE") == "1":
            sys.stderr.write(f"[tsi-proxy] {self.address_string()} - {format % args}\n")

    def _send_json(
        self,
        status: int,
        data: Any,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _read_body(self) -> bytes:
        clen = int(self.headers.get("Content-Length") or "0")
        return self.rfile.read(clen) if clen > 0 else b""

    def _proxy_raw_stream(
        self,
        method: str,
        path: str,
        body: bytes,
        *,
        extra_resp_headers: dict[str, str] | None = None,
    ) -> None:
        """Transparent zero-buffering HTTP/SSE pass-through to upstream."""
        engine: TSIEngine = self.server.engine  # type: ignore[attr-defined]
        fwd_headers: dict[str, str] = {"Connection": "close"}
        for h in ("Authorization", "Content-Type", "Accept", "x-api-key", "anthropic-version"):
            v = self.headers.get(h)
            if v:
                fwd_headers[h] = v
        if "Authorization" not in fwd_headers and engine.cfg.upstream_api_key:
            fwd_headers["Authorization"] = f"Bearer {engine.cfg.upstream_api_key}"
        if body:
            fwd_headers["Content-Length"] = str(len(body))
            fwd_headers.setdefault("Content-Type", "application/json")

        conn, prefix = _open_upstream_connection(engine.upstream_base, engine.cfg.upstream_timeout_s)
        try:
            conn.request(method, f"{prefix}{path}", body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or "application/octet-stream"
            is_sse = "text/event-stream" in ctype.lower()

            if is_sse:
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                if extra_resp_headers:
                    for k, v in extra_resp_headers.items():
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    if line in (b"\n", b"\r\n"):
                        self.wfile.flush()
                self.wfile.flush()
            else:
                data = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                if extra_resp_headers:
                    for k, v in extra_resp_headers.items():
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
        except Exception as exc:
            self._send_json(
                502,
                {"error": {"message": f"upstream proxy error: {exc}", "type": "server_error"}},
            )
        finally:
            conn.close()

    def do_GET(self) -> None:  # noqa: N802
        engine: TSIEngine = self.server.engine  # type: ignore[attr-defined]
        path = urllib.parse.urlsplit(self.path).path

        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "tsi-companion",
                    "upstream": engine.upstream_base,
                    "verify_code": engine.cfg.verify_code,
                    "cpu_workers": engine.sidecar_pool.max_workers,
                    "virtual_models": [s for s, _ in _TSI_SUFFIXES] + list(_PASSTHROUGH_VIRTUAL_SUFFIXES),
                    "uptime_s": round(max(0.0, time.monotonic() - engine._started_monotonic), 2),
                    "stats": engine.snapshot_stats(),
                },
            )
            return

        if path == "/v1/models":
            conn, prefix = _open_upstream_connection(engine.upstream_base, 15.0)
            try:
                hdrs = {"Connection": "close"}
                auth = self.headers.get("Authorization")
                if not auth and engine.cfg.upstream_api_key:
                    auth = f"Bearer {engine.cfg.upstream_api_key}"
                if auth:
                    hdrs["Authorization"] = auth
                conn.request("GET", f"{prefix}/v1/models", headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    self._send_json(resp.status, json.loads(raw.decode("utf-8", "replace")))
                    return
                obj = json.loads(raw.decode("utf-8", "replace"))
                data = list(obj.get("data") or [])
                existing_ids = {str(m.get("id")) for m in data if isinstance(m, dict)}
                # Expose opt-in TSI + pass-through virtual aliases ONLY on true base models (never double-suffix)
                base_models = [
                    m
                    for m in data
                    if isinstance(m, dict)
                    and m.get("id")
                    and (not m.get("root") or str(m.get("root")) == str(m["id"]))
                    and not any(str(m["id"]).endswith(s) for s in _ALL_VIRTUAL_SUFFIXES)
                ]
                exposed_suffixes = [s for s, _ in _TSI_SUFFIXES] + list(_PASSTHROUGH_VIRTUAL_SUFFIXES)
                for m in base_models:
                    mid = str(m["id"])
                    for suffix in exposed_suffixes:
                        alias_id = f"{mid}{suffix}"
                        if alias_id not in existing_ids:
                            alias_obj = dict(m)
                            alias_obj["id"] = alias_id
                            alias_obj["root"] = mid
                            data.append(alias_obj)
                            existing_ids.add(alias_id)
                obj["data"] = data
                self._send_json(200, obj)
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"upstream /v1/models failed: {exc}", "type": "server_error"}})
            finally:
                conn.close()
            return

        # Transparent pass-through for any other GET endpoint (e.g. /v1/models/{id})
        if path.startswith("/v1/models/"):
            req_id = urllib.parse.unquote(path[len("/v1/models/") :])
            base_id, alias_mode = strip_tsi_alias(req_id)
            if alias_mode is not None:
                self._send_json(
                    200,
                    {"id": req_id, "object": "model", "created": 0, "owned_by": "tsi-proxy", "root": base_id},
                )
                return
            pt_base, pt_suffix = strip_passthrough_virtual_alias(req_id)
            if pt_suffix is not None:
                self._send_json(
                    200,
                    {"id": req_id, "object": "model", "created": 0, "owned_by": "tsi-proxy", "root": pt_base},
                )
                return
        self._proxy_raw_stream("GET", self.path, b"")

    def do_POST(self) -> None:  # noqa: N802
        engine: TSIEngine = self.server.engine  # type: ignore[attr-defined]
        path = urllib.parse.urlsplit(self.path).path
        raw_body = self._read_body()

        if path == "/v1/messages":
            # Anthropic /v1/messages: stock models pass straight through untouched byte-for-byte;
            # opt-in virtual model suffixes strip cleanly to the upstream stock model.
            engine._inc("requests_total")
            try:
                ant_obj = json.loads(raw_body.decode("utf-8"))
                ant_model = str(ant_obj.get("model") or "") if isinstance(ant_obj, dict) else ""
                _, pt_suffix = strip_passthrough_virtual_alias(ant_model)
                if pt_suffix == "-adaptive":
                    engine._inc("passthrough_requests")
                    engine._inc("adaptive_passthrough_requests")
                    self._proxy_raw_stream(
                        "POST",
                        self.path,
                        raw_body,
                        extra_resp_headers={"X-TSI-Mode": "adaptive-passthrough"},
                    )
                    return
                base_m, ant_alias = strip_tsi_alias(ant_model)
                if ant_alias is not None and isinstance(ant_obj, dict):
                    engine._inc("tsi_requests")
                    ant_obj["model"] = base_m
                    fwd = json.dumps(ant_obj, ensure_ascii=False).encode("utf-8")
                    self._proxy_raw_stream("POST", self.path, fwd, extra_resp_headers={"X-TSI-Mode": ant_alias})
                    return
            except Exception:
                pass
            engine._inc("passthrough_requests")
            self._proxy_raw_stream("POST", self.path, raw_body)
            return

        if path != "/v1/chat/completions":
            engine._inc("requests_total")
            engine._inc("passthrough_requests")
            self._proxy_raw_stream("POST", self.path, raw_body)
            return

        try:
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("body must be JSON object")
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        resolved = resolve_tsi_request(payload, self.headers, engine.cfg)
        if not resolved.active:
            # 100% UNTOUCHED DEFAULT OR `-adaptive` VIRTUAL MODEL PASS-THROUGH (exact raw body, exact SSE, exact tool calls!)
            engine._inc("requests_total")
            engine._inc("passthrough_requests")
            if resolved.alias_mode == "adaptive_passthrough":
                engine._inc("adaptive_passthrough_requests")
                self._proxy_raw_stream(
                    "POST",
                    self.path,
                    raw_body,
                    extra_resp_headers={"X-TSI-Mode": "adaptive-passthrough"},
                )
            else:
                self._proxy_raw_stream("POST", self.path, raw_body)
            return

        is_stream = bool(payload.get("stream"))
        has_tools = bool(payload.get("tools") or payload.get("functions"))
        is_json_mode = isinstance(payload.get("response_format"), dict) and payload["response_format"].get("type") in (
            "json_object",
            "json_schema",
        )
        raw_msgs = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        smart_needs_post = False
        if resolved.smart_route and raw_msgs and not has_tools:
            s_route = classify_smart_route(raw_msgs, payload, compaction_cfg=resolved.compaction_cfg)
            smart_needs_post = s_route in ("r5", "best3") or (s_route == "auto" and bool(extract_prompt_constraints(_extract_focus_user_text(raw_msgs))))

        needs_post_processing = (
            (not has_tools and ((resolved.verify_code and not is_json_mode) or resolved.k_samples > 1 or resolved.verify_constraints))
            or (has_tools and resolved.verify_tool_schemas and not resolved.smart_route)
            or smart_needs_post
        )

        # Live zero-buffering SSE pass-through when only effort routing and/or SIM compaction applies
        # (including ALL tool-calling agent sessions!).
        if is_stream and not needs_post_processing:
            engine._inc("requests_total")
            engine._inc("tsi_requests")
            up_payload, _, tsi_headers = engine.prepare_upstream_payload(payload, resolved)
            fwd_bytes = json.dumps(up_payload, ensure_ascii=False).encode("utf-8")
            self._proxy_raw_stream("POST", self.path, fwd_bytes, extra_resp_headers=tsi_headers)
            return

        auth = self.headers.get("Authorization")
        if not auth and engine.cfg.upstream_api_key:
            auth = f"Bearer {engine.cfg.upstream_api_key}"
        status, resp, tsi_headers = engine.execute_tsi_completion(payload, resolved, auth_header=auth)
        if is_stream and status == 200 and isinstance(resp, dict):
            stream_opts = payload.get("stream_options")
            inc_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage"))
            frames = format_completion_as_sse(
                resp,
                requested_model=resolved.requested_model,
                include_usage=inc_usage,
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            for k, v in tsi_headers.items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            for fr in frames:
                self.wfile.write(fr)
                self.wfile.flush()
            return

        self._send_json(status, resp, extra_headers=tsi_headers)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Strictly opt-in Test-Time Superintelligence (TSI) OpenAI-compatible proxy for dsfront."
    )
    ap.add_argument("--listen", default="127.0.0.1:8889", help="HOST:PORT to bind (default 127.0.0.1:8889)")
    ap.add_argument("--upstream", default="http://127.0.0.1:8888/v1", help="Upstream OpenAI base URL")
    ap.add_argument("--low-effort", default="low", help="Effort tier for simple prompts (default: low)")
    ap.add_argument("--high-effort", default="high", help="Effort tier for complex prompts (default: high)")
    ap.add_argument("--complexity-threshold", type=float, default=0.42, help="Complexity threshold for high effort")
    ap.add_argument("--verify-code", dest="verify_code", action="store_true", default=True, help="Enable sandboxed Python syntax/runtime verification on -tsi")
    ap.add_argument("--no-verify-code", dest="verify_code", action="store_false", help="Disable code verification by default on -tsi")
    ap.add_argument("--code-timeout", type=float, default=2.5, help="Sandbox timeout seconds per code verification")
    ap.add_argument("--parallel-code-k", type=int, default=3, help="Parallel first-pass candidate count on -r5 / -code-fast (default: 3)")
    ap.add_argument("--max-repair-turns", type=int, default=1, help="Default bounded repair turns on -tsi-code (default: 1; -r5 uses 4)")
    ap.add_argument("--k", type=int, default=1, help="Default parallel self-consistency sample count on -tsi (e.g. --k 3)")
    ap.add_argument("--vote-temperature", type=float, default=0.6, help="Sampling temperature for parallel voting")
    ap.add_argument("--deepconf-abort-threshold", type=float, default=0.18, help="Consilience DeepConf sliding-window early-abort threshold")
    ap.add_argument("--long-context-anchor-tokens", type=int, default=16_000, help="Token threshold for SearchEvo L3 Lost-in-the-Middle context anchoring")
    ap.add_argument("--verify-think-math", action="store_true", default=False, help="Enable Grace CPU <think> micro-arithmetic verifier on opt-in modes")
    ap.add_argument("--compact-context", action="store_true", default=False, help="Enable SIM sticky compaction by default on -tsi")
    ap.add_argument("--emergency-tokens", type=int, default=750_000, help="SIM compaction emergency token ceiling (default 750,000 for 1M ctx)")
    ap.add_argument("--recompact-min-new-turns", type=int, default=20, help="SIM compaction anti-thrash min new turns")
    ap.add_argument("--loop-guard", action="store_true", default=False, help="Enable deterministic reasoning loop sanitizer on -tsi")
    ap.add_argument("--cpu-workers", type=int, default=0, help="Grace CPU sidecar worker count (0 = auto-cap strictly to spare cores)")
    ap.add_argument("--api-key", default="", help="Optional upstream bearer API key (defaults to --api-key-file / DSGB10_KEY_FILE / ~/.ds1214_token / ~/api-key)")
    ap.add_argument("--api-key-file", default="", help="Optional file containing upstream bearer API key")
    ap.add_argument("--upstream-timeout", type=float, default=300.0, help="Upstream request timeout seconds")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    host, port_s = args.listen.rsplit(":", 1)
    port = int(port_s)
    cpu_workers = args.cpu_workers if args.cpu_workers > 0 else compute_spare_cpu_workers()
    api_key = load_upstream_api_key(api_key=args.api_key, api_key_file=args.api_key_file)
    cfg = TSIServerConfig(
        upstream=args.upstream,
        low_effort=args.low_effort,
        high_effort=args.high_effort,
        complexity_threshold=args.complexity_threshold,
        verify_code=args.verify_code,
        code_timeout_s=args.code_timeout,
        parallel_code_k=max(1, args.parallel_code_k),
        default_k=max(1, args.k),
        vote_temperature=args.vote_temperature,
        deepconf_abort_threshold=args.deepconf_abort_threshold,
        long_context_anchor_tokens=args.long_context_anchor_tokens,
        verify_think_math=args.verify_think_math,
        compact_context_on_tsi=args.compact_context,
        compaction_cfg=CompactionConfig(
            max_emergency_tokens=args.emergency_tokens,
            recompact_min_new_turns=args.recompact_min_new_turns,
        ),
        upstream_timeout_s=args.upstream_timeout,
        max_repair_turns=max(0, args.max_repair_turns),
        loop_guard=args.loop_guard,
        cpu_workers=cpu_workers,
        upstream_api_key=api_key,
    )
    engine = TSIEngine(cfg)
    srv = TSIProxyHTTPServer((host, port), engine)
    print(
        f"tsi-proxy listening on http://{host}:{port}/v1 -> {engine.upstream_base}/v1 "
        f"(low={cfg.low_effort}, high={cfg.high_effort}, k={cfg.default_k}, "
        f"verify_code={cfg.verify_code}, cpu_workers={engine.sidecar_pool.max_workers}, "
        f"api_key={'loaded' if bool(api_key) else 'passthrough'}, compact={cfg.compact_context_on_tsi}, "
        f"emergency_tokens={cfg.compaction_cfg.max_emergency_tokens})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()

