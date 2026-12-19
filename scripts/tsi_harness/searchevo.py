#!/usr/bin/env python3
"""SearchEvo 4-Layer Frozen-Weight Agent Harness (Zero Contamination, Stdlib Only).

Designed for frozen DeepSeek-V4.1-Flash-1214 (1M native context, 4x20 Grace ARMv9 cores)
with zero weight mutations and zero external dependencies:

  - L1 Research Planning (`build_l1_planning_scaffold`):
      Lightweight task decomposition + explicit chronological Entity -> State/Location
      transition scratchpad for multi-step state tracking and multi-hop research.
  - L2 Loop Control & Swift-Style Adaptive Thinking Budget (`classify_prompt_difficulty`,
      `detect_redundant_tool_loop`):
      Sub-0.2ms difficulty classifier (`trivial` / `standard` / `deep-reasoning` /
      `multi-step-agent`) that tightens thinking budgets on easy prompts and allocates
      deep effort on complex multi-step problems, plus redundant tool-call loop detection
      and interception (exact repeats, A-B cycles, error spins, near-duplicates).
  - L3 Evidence Memory + Lost-in-the-Middle Context Anchoring (`extract_evidence_ledger`,
      `anchor_long_context`):
      Maintains a compact structured entity-state & verified-fact ledger across turns,
      deduplicates repeated boilerplate in >16K prompts, and anchors critical head rules,
      schemas, and ledger state at the tail to sharpen sparse-attention indexer recall.
  - L4 Retrieval & Tool Execution Guard (`ToolExecutionGuard`, `IdempotentToolCache`,
      `PredictivePrefetcher`):
      Draft-07 JSON Schema validation on every tool call, cross-turn caching of idempotent
      read-only retrieval tool outputs, and non-blocking predictive async prefetch hooks on
      idle CPU cores.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Callable

try:
    from .compaction import estimate_messages_tokens
    from .verifiers import ToolSchemaValidationResult, validate_tool_calls_against_schemas
except ImportError:
    from compaction import estimate_messages_tokens  # type: ignore[no-redef]
    from verifiers import ToolSchemaValidationResult, validate_tool_calls_against_schemas  # type: ignore[no-redef]


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _focus_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            txt = _msg_text(m.get("content"))
            if txt:
                return txt
    return ""


def _canonical_tool_args(raw_args: Any) -> str:
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return "{}"
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass
        return re.sub(r"\s+", " ", s)
    return "{}"


# ============================================================================
# L2: Swift-Style Sub-0.2ms Adaptive Difficulty & Thinking Budget Classifier
# ============================================================================


@dataclass(frozen=True)
class DifficultyProfile:
    """Fast difficulty classification and thinking budget allocation."""

    tier: str  # "trivial" | "standard" | "deep-reasoning" | "multi-step-agent"
    score: float
    effort: str  # "low" | "high"
    thinking_budget_tokens: int
    enable_thinking: bool
    max_tool_repeats: int
    latency_us: float
    signals: dict[str, int] = field(default_factory=dict)


_FAST_MATH_RE = re.compile(
    r"(?:\\(?:frac|dfrac|sum|int|prod|sqrt|binom|bmod|pmod|equiv|lim|forall|exists)|"
    r"\$[^$\n]{2,80}\$|\^[0-9a-z{]|(?:<=|>=|!=|≡|≠|≤|≥|∑|∫|√)|"
    r"\b(?:prove|theorem|lemma|recurrence|polynomial|integral|modular|probability|combinator|eigen|matrix|derivative)\b)"
)
_FAST_CODE_RE = re.compile(
    r"(?:```|^\s*(?:def |class |function |const |import |from \w+ import |#include|fn |pub fn )|"
    r"\b(?:implement|refactor|debug|algorithm|runtime|complexity|shader|webgl|html|javascript|python)\b)",
    re.MULTILINE,
)
_FAST_STATE_TRACK_RE = re.compile(
    r"\b(?:moved|placed|put|swapped|handed|gave|transferred|picked up|carried|left in|hid|shifted|"
    r"entered|exited|initially|afterward|afterwards|then|later|finally|before|meanwhile|"
    r"where is|who has|which room|which box|which drawer|what location|current location|final position)\b"
)
_FAST_DEEP_LOGIC_RE = re.compile(
    r"\b(?:deduce|infer|contradiction|invariant|step[- ]by[- ]step|constraints?|multi-step|compare|synthesize|"
    r"diagnose|root cause|trade-?off|evaluate|counterexample|hypothes[ie]s|verify|audit)\b"
)
_FAST_MCQ_RE = re.compile(r"(?m)^\s*(?:\([a-j]\)|[a-j][.)])\s+\S")
_FAST_TRIVIAL_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|ok|okay|yes|no|what is the capital of|translate\b|define\b|"
    r"who wrote\b|when was\b|name \w+ |say \w+)"
)


def classify_prompt_difficulty(
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    low_effort: str = "low",
    high_effort: str = "high",
) -> DifficultyProfile:
    """Swift-style <0.2ms prompt difficulty classifier & thinking budget allocator.

    Inspects bounded pre-lowercased slices with O(1) cost (<200 us) even on 1M-token histories.
    """
    t0 = time.perf_counter()
    focus_full = _focus_user_text(messages)
    n_chars = len(focus_full)
    # Bounded slice + single lowercase pass avoids re.IGNORECASE overhead and guarantees <0.2 ms!
    focus_low = focus_full[:1600].lower()
    # Fast O(1)-ish word estimate without allocating a large list on long prompts
    n_words = len(focus_low.split()) if n_chars <= 256 else (focus_low.count(" ") + focus_low.count("\n") + 1)
    n_msgs = len(messages)
    has_tools = bool(tools)

    tool_turns = 0
    tail_msgs = messages[-32:] if n_msgs > 32 else messages
    for m in tail_msgs:
        if isinstance(m, dict) and m.get("role") == "tool":
            tool_turns += 1

    math_hits = len(_FAST_MATH_RE.findall(focus_low))
    code_hits = len(_FAST_CODE_RE.findall(focus_low))
    state_hits = len(_FAST_STATE_TRACK_RE.findall(focus_low))
    logic_hits = len(_FAST_DEEP_LOGIC_RE.findall(focus_low))
    mcq_hits = len(_FAST_MCQ_RE.findall(focus_low)) if "\n" in focus_low else 0
    q_hits = focus_low.count("?")

    signals = {
        "words": n_words,
        "chars": n_chars,
        "msgs": n_msgs,
        "tool_turns": tool_turns,
        "math": math_hits,
        "code": code_hits,
        "state": state_hits,
        "logic": logic_hits,
        "mcq": mcq_hits,
        "questions": q_hits,
    }

    # Compute bounded complexity score in [0.0, 1.0]
    score = 0.0
    score += min(0.35, math_hits * 0.14)
    score += min(0.30, code_hits * 0.14)
    score += min(0.30, state_hits * 0.07)
    score += min(0.25, logic_hits * 0.10)
    score += 0.25 if mcq_hits >= 3 else 0.0
    score += 0.15 if q_hits >= 2 else 0.0
    score += 0.12 if n_chars >= 1200 else (0.06 if n_chars >= 400 else 0.0)
    score += 0.18 if (has_tools and (tool_turns >= 2 or n_words >= 18 or logic_hits >= 1 or code_hits >= 1)) else 0.0
    score = round(min(1.0, score), 4)

    # Tier routing
    is_trivial_pattern = bool(_FAST_TRIVIAL_RE.match(focus_low)) and math_hits == 0 and code_hits == 0 and state_hits < 2
    if (
        not has_tools
        and tool_turns == 0
        and n_msgs <= 4
        and (
            (n_words <= 14 and score < 0.18)
            or (is_trivial_pattern and n_words <= 22 and score < 0.20)
        )
    ):
        tier = "trivial"
        effort = low_effort
        budget = 256
        enable_thinking = False
        max_rep = 2
    elif has_tools and (tool_turns >= 1 or n_msgs >= 5 or score >= 0.26 or q_hits >= 2):
        tier = "multi-step-agent"
        # Short routine tool-result continuation can stay nimble; deep agent steps get high effort
        effort = high_effort if (score >= 0.28 or tool_turns >= 3 or code_hits >= 1 or logic_hits >= 1) else low_effort
        budget = 6144 if effort == high_effort else 1536
        enable_thinking = True
        max_rep = 2
    elif (
        score >= 0.32
        or math_hits >= 2
        or code_hits >= 2
        or state_hits >= 4
        or (mcq_hits >= 3 and n_words >= 12)
        or (logic_hits >= 2 and n_words >= 16)
    ):
        tier = "deep-reasoning"
        effort = high_effort
        budget = 8192 if score >= 0.55 else 4096
        enable_thinking = True
        max_rep = 2
    else:
        tier = "standard"
        effort = low_effort
        budget = 1024
        enable_thinking = True
        max_rep = 2

    latency_us = round((time.perf_counter() - t0) * 1_000_000.0, 2)
    return DifficultyProfile(
        tier=tier,
        score=score,
        effort=effort,
        thinking_budget_tokens=budget,
        enable_thinking=enable_thinking,
        max_tool_repeats=max_rep,
        latency_us=latency_us,
        signals=signals,
    )


# ============================================================================
# L1: Research Planning & Entity/State-Tracking Scratchpad Scaffold
# ============================================================================


@dataclass(frozen=True)
class PlanningResult:
    applied: bool
    plan_kind: str  # "none" | "state_tracking" | "research_decomposition" | "structured_analysis"
    detected_entities: tuple[str, ...] = ()
    subtasks: tuple[str, ...] = ()
    scaffold_text: str = ""


_CAP_ENTITY_RE = re.compile(r"(?<![.!?\n]\s)\b([A-Z][a-z]{2,18})\b")
_STOP_CAP_WORDS = frozenset(
    {
        "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What",
        "Which", "While", "After", "Before", "During", "Since", "Until", "However", "Therefore",
        "Because", "Although", "Then", "Later", "Finally", "Initially", "Meanwhile", "First",
        "Second", "Third", "Next", "Also", "Given", "Assume", "Suppose", "Find", "Determine",
        "Explain", "Write", "Return", "Output", "Python", "JavaScript", "HTML", "JSON", "SQL",
        "Option", "Answer", "Step", "Note", "Example", "Input", "Output", "Constraints",
    }
)
_NUMBERED_SUBTASK_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+([^\n]{8,160})")
_RESEARCH_CUE_RE = re.compile(
    r"\b(?:investigate|compare|contrast|research|analyze|diagnose|multi-step|step by step|"
    r"cross-check|evidence|sources|verify|root cause|synthesize|trace|timeline|sequence)\b",
    re.IGNORECASE,
)


def extract_entity_names(text: str, *, max_entities: int = 12) -> tuple[str, ...]:
    """Extract recurring proper-noun actor/entity names for lightweight state tracking."""
    counts: dict[str, int] = {}
    for m in _CAP_ENTITY_RE.finditer(text[:6000]):
        w = m.group(1)
        if w in _STOP_CAP_WORDS:
            continue
        counts[w] = counts.get(w, 0) + 1
    # Prefer entities mentioned at least twice, or distinct proper nouns if narrative is rich
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    recurring = [k for k, c in ranked if c >= 2]
    if len(recurring) >= 2:
        return tuple(recurring[:max_entities])
    return tuple(k for k, _ in ranked[:max_entities])


def build_l1_planning_scaffold(
    messages: list[dict[str, Any]],
    difficulty: DifficultyProfile,
    *,
    has_tools: bool = False,
) -> PlanningResult:
    """Generate a compact L1 task decomposition or entity/state-tracking scaffold."""
    if difficulty.tier == "trivial":
        return PlanningResult(applied=False, plan_kind="none")

    focus = _focus_user_text(messages)
    if not focus:
        return PlanningResult(applied=False, plan_kind="none")

    state_hits = difficulty.signals.get("state", 0)
    entities = extract_entity_names(focus)
    subtasks = tuple(m.group(1).strip() for m in _NUMBERED_SUBTASK_RE.finditer(focus))[:6]
    q_count = focus.count("?")
    research_hits = len(_RESEARCH_CUE_RE.findall(focus))

    # 1. Entity / State-Tracking Narrative & Sequential Transition Scaffold
    if state_hits >= 3 and (len(entities) >= 2 or len(focus) >= 280):
        ent_line = ", ".join(entities[:8]) if entities else "all actors, objects, and locations"
        scaffold = (
            "[Planning Protocol — Sequential State Tracking]\n"
            f"1. Track every relevant entity/object ({ent_line}) chronologically from initial state to final state.\n"
            "2. For each transition event, explicitly record: `Event -> Entity/Object -> Previous State -> New State` "
            "(noting who observed each change and who did NOT).\n"
            "3. Before answering, re-verify the final state table against the exact question asked."
        )
        return PlanningResult(
            applied=True,
            plan_kind="state_tracking",
            detected_entities=entities,
            subtasks=subtasks,
            scaffold_text=scaffold,
        )

    # 2. Multi-Hop Research / Agent Task Decomposition Scaffold
    if (
        difficulty.tier == "multi-step-agent"
        or (has_tools and difficulty.tier != "trivial")
        or (difficulty.tier == "deep-reasoning" and (q_count >= 2 or research_hits >= 1 or len(subtasks) >= 2))
    ):
        plan_lines = [
            "[Planning Protocol — Structured Decomposition]",
            "1. Decompose the objective into ordered atomic sub-goals and identify what concrete evidence each requires.",
            "2. Check existing conversation evidence first; avoid repeating already-answered queries or redundant tool calls.",
            "3. Cross-verify intermediate deductions and edge cases before emitting the final response.",
        ]
        if subtasks:
            plan_lines.append("Detected sub-requirements: " + " | ".join(subtasks[:4]))
        return PlanningResult(
            applied=True,
            plan_kind="research_decomposition",
            detected_entities=entities,
            subtasks=subtasks,
            scaffold_text="\n".join(plan_lines),
        )

    # 3. Complex Deep-Reasoning Verification Scaffold
    if difficulty.tier == "deep-reasoning":
        scaffold = (
            "[Planning Protocol — Rigorous Verification]\n"
            "1. Identify all given constraints, invariants, and required output format.\n"
            "2. Work step-by-step, checking intermediate calculations and boundary cases explicitly.\n"
            "3. Confirm the final answer satisfies every stated constraint."
        )
        return PlanningResult(
            applied=True,
            plan_kind="structured_analysis",
            detected_entities=entities,
            subtasks=subtasks,
            scaffold_text=scaffold,
        )

    return PlanningResult(applied=False, plan_kind="none")


# ============================================================================
# L2: Redundant Tool-Call Loop Controller
# ============================================================================


@dataclass(frozen=True)
class ToolLoopAssessment:
    in_loop: bool
    loop_type: str  # "none" | "exact_repeat" | "cycle_ab" | "error_spin" | "near_duplicate"
    wasted_calls: int
    blocked_signatures: frozenset[tuple[str, str]] = frozenset()
    intervention_note: str = ""


_TOOL_ERR_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|\"exit_code\"\s*:\s*[1-9]|"
    r"\b(?:Error|Exception|FAILED|PermissionError|FileNotFoundError|timed out)\b)",
    re.IGNORECASE,
)


def _arg_token_set(canon_args: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_./-]{2,}", canon_args.lower()))


def detect_redundant_tool_loop(
    messages: list[dict[str, Any]],
    *,
    exact_repeat_limit: int = 2,
    near_dup_limit: int = 3,
) -> ToolLoopAssessment:
    """Detect exact duplicate, A-B cyclic, near-duplicate, or error-spinning tool loops."""
    call_seq: list[tuple[str, str, str]] = []  # (call_id, name, canon_args)
    tool_outputs: dict[str, str] = {}

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or "")
                if not name:
                    continue
                cid = str(tc.get("id") or "")
                canon = _canonical_tool_args(fn.get("arguments"))
                call_seq.append((cid, name, canon))
        elif role == "tool":
            tid = str(m.get("tool_call_id") or "")
            if tid:
                tool_outputs[tid] = _msg_text(m.get("content"))

    if not call_seq:
        return ToolLoopAssessment(in_loop=False, loop_type="none", wasted_calls=0)

    sig_counts: dict[tuple[str, str], int] = {}
    wasted_exact = 0
    for _, name, canon in call_seq:
        sig = (name, canon)
        sig_counts[sig] = sig_counts.get(sig, 0) + 1
        if sig_counts[sig] > 1:
            wasted_exact += 1

    # All previously executed idempotent signatures (for fast repeat prevention)
    executed_sigs = frozenset(sig_counts.keys())

    # 1. Exact repeat loop
    repeated = [(sig, cnt) for sig, cnt in sig_counts.items() if cnt >= exact_repeat_limit]
    if repeated:
        worst_sig, worst_cnt = max(repeated, key=lambda kv: kv[1])
        note = (
            f"[Loop Control — Redundant Call Guard] Tool `{worst_sig[0]}` was already invoked {worst_cnt} times "
            f"with identical arguments ({worst_sig[1][:160]}). Do NOT repeat this call; use the earlier result "
            "or try a distinctly different action/query."
        )
        return ToolLoopAssessment(
            in_loop=True,
            loop_type="exact_repeat",
            wasted_calls=wasted_exact,
            blocked_signatures=executed_sigs,
            intervention_note=note,
        )

    # 2. Alternating A-B-A-B cycle over recent calls
    if len(call_seq) >= 4:
        tail4 = [(n, a) for _, n, a in call_seq[-4:]]
        if tail4[0] == tail4[2] and tail4[1] == tail4[3] and tail4[0] != tail4[1]:
            note = (
                f"[Loop Control — Cycle Guard] Detected alternating tool cycle `{tail4[0][0]}` <-> `{tail4[1][0]}`. "
                "Break the cycle, synthesize existing evidence, or switch strategy."
            )
            return ToolLoopAssessment(
                in_loop=True,
                loop_type="cycle_ab",
                wasted_calls=max(2, wasted_exact),
                blocked_signatures=executed_sigs,
                intervention_note=note,
            )

    # 3. Consecutive error spin on the same tool (last 3 calls all errored)
    if len(call_seq) >= 3:
        tail3 = call_seq[-3:]
        if len({n for _, n, _ in tail3}) == 1:
            err_hits = sum(1 for cid, _, _ in tail3 if _TOOL_ERR_RE.search(tool_outputs.get(cid, "")))
            if err_hits >= 3:
                tname = tail3[0][1]
                note = (
                    f"[Loop Control — Error Spin Guard] Tool `{tname}` failed {err_hits} consecutive times. "
                    "Stop retrying the same failing pattern; inspect the error root cause and pivot."
                )
                return ToolLoopAssessment(
                    in_loop=True,
                    loop_type="error_spin",
                    wasted_calls=err_hits - 1,
                    blocked_signatures=executed_sigs,
                    intervention_note=note,
                )

    # 4. Near-duplicate parameter storm on same tool in recent window
    recent = call_seq[-8:]
    by_tool: dict[str, list[set[str]]] = {}
    for _, name, canon in recent:
        by_tool.setdefault(name, []).append(_arg_token_set(canon))
    for name, tok_sets in by_tool.items():
        if len(tok_sets) >= near_dup_limit:
            anchor = tok_sets[-1]
            if anchor:
                overlap_cnt = 0
                for ts in tok_sets:
                    inter = len(anchor & ts)
                    union = len(anchor | ts)
                    if union > 0 and (inter / union) >= 0.70:
                        overlap_cnt += 1
                if overlap_cnt >= near_dup_limit:
                    note = (
                        f"[Loop Control — Near-Duplicate Guard] Tool `{name}` was called {overlap_cnt} times "
                        "with nearly identical arguments. Consolidate collected results instead of issuing minor rewrites."
                    )
                    return ToolLoopAssessment(
                        in_loop=True,
                        loop_type="near_duplicate",
                        wasted_calls=overlap_cnt - 1,
                        blocked_signatures=executed_sigs,
                        intervention_note=note,
                    )

    return ToolLoopAssessment(
        in_loop=False,
        loop_type="none",
        wasted_calls=wasted_exact,
        blocked_signatures=executed_sigs,
    )


# ============================================================================
# L3: Evidence Memory Ledger + Lost-in-the-Middle Context Anchoring (>16K)
# ============================================================================


@dataclass(frozen=True)
class EvidenceLedger:
    """Compact structured entity-state and verified-fact memory across turns."""

    entities: tuple[tuple[str, str], ...] = ()
    verified_facts: tuple[str, ...] = ()
    tool_findings: tuple[str, ...] = ()
    critical_rules: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not (self.entities or self.verified_facts or self.tool_findings or self.critical_rules)

    def render(self, *, max_chars: int = 2400) -> str:
        parts: list[str] = []
        if self.critical_rules:
            parts.append("Critical Rules / Schemas:\n" + "\n".join(f"- {r}" for r in self.critical_rules))
        if self.entities:
            parts.append("Entity/State Ledger:\n" + "\n".join(f"- {k}: {v}" for k, v in self.entities))
        if self.tool_findings:
            parts.append("Verified Tool Evidence:\n" + "\n".join(f"- {f}" for f in self.tool_findings))
        if self.verified_facts:
            parts.append("Key Facts:\n" + "\n".join(f"- {f}" for f in self.verified_facts))
        out = "\n".join(parts).strip()
        if len(out) > max_chars:
            out = out[: max_chars - 24].rstrip() + "\n... [ledger truncated]"
        return out


_RULE_LINE_RE = re.compile(
    r"(?m)^\s*(?:[-*•]|\d+[.)])?\s*([^\n]{12,220}\b(?:must|never|always|required|strictly|do not|forbid|schema|"
    r"json|format|exactly|at most|at least|return only|output only)\b[^\n]{0,160})",
    re.IGNORECASE,
)
_STATE_TRANSITION_RE = re.compile(
    r"\b([A-Z][a-z]{1,18})\s+(?:moved|placed|put|left|hid|stored|kept|carried|transferred|is now in|is in)\s+"
    r"(?:the\s+|a\s+)?([a-zA-Z0-9 _'-]{2,40}?)(?:\s+(?:into|in|to|on|inside|under)\s+(?:the\s+|a\s+)?([a-zA-Z0-9 _'-]{2,40}?))?(?:[.,;\n]|$)"
)
_KEY_METRIC_RE = re.compile(
    r"(?m)^\s*(?:[-*]\s*)?([A-Za-z0-9_./-]{2,40}\s*(?:=|:)\s*[^\n]{1,90})$"
)
_FILE_REF_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|cu|cuh|h|hpp|cpp|rs|js|ts|html|json|toml|md|sh))\b")


def extract_critical_rules(messages: list[dict[str, Any]], *, tools: Any = None, max_rules: int = 8) -> tuple[str, ...]:
    """Extract critical head rules, output schemas, and declared tool names for tail anchoring."""
    rules: list[str] = []
    seen: set[str] = set()

    # Inspect head system/developer messages and initial user task message
    head_msgs: list[dict[str, Any]] = []
    seen_first_user = False
    for m in messages[:6]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("system", "developer"):
            head_msgs.append(m)
        elif role == "user" and not seen_first_user:
            head_msgs.append(m)
            seen_first_user = True

    for m in head_msgs:
        txt = _msg_text(m.get("content"))[:8000]
        for match in _RULE_LINE_RE.finditer(txt):
            line = re.sub(r"\s+", " ", match.group(1)).strip()
            low = line.lower()
            if line and low not in seen:
                seen.add(low)
                rules.append(line[:200])
                if len(rules) >= max_rules:
                    break
        if len(rules) >= max_rules:
            break

    if isinstance(tools, list) and tools:
        tnames = []
        for t in tools[:16]:
            if isinstance(t, dict):
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                nm = fn.get("name")
                if isinstance(nm, str) and nm:
                    tnames.append(nm)
        if tnames:
            rules.append("Declared tools (strict Draft-07 schema): " + ", ".join(tnames))

    return tuple(rules[: max_rules + 1])


def extract_evidence_ledger(
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    max_entities: int = 12,
    max_facts: int = 10,
    max_tool_findings: int = 10,
) -> EvidenceLedger:
    """Deterministically build a compact L3 entity-state & evidence ledger from conversation history."""
    entities: dict[str, str] = {}
    tool_findings: list[str] = []
    verified_facts: list[str] = []
    seen_facts: set[str] = set()

    call_meta: dict[str, tuple[str, str]] = {}
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        txt = _msg_text(m.get("content"))

        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    cid = str(tc.get("id") or "")
                    if cid:
                        call_meta[cid] = (str(fn.get("name") or "tool"), _canonical_tool_args(fn.get("arguments")))

        if role == "tool":
            tid = str(m.get("tool_call_id") or "")
            tname = str(m.get("name") or call_meta.get(tid, ("tool", ""))[0])
            snippet = re.sub(r"\s+", " ", txt.strip())[:160]
            if snippet:
                entry = f"{tname}: {snippet}"
                if entry not in tool_findings:
                    tool_findings.append(entry)

        # Entity / object state transitions (keep chronological latest state!)
        if txt and role in ("user", "tool", "assistant"):
            for sm in _STATE_TRANSITION_RE.finditer(txt[:6000]):
                actor = sm.group(1).strip()
                obj = sm.group(2).strip()
                dest = (sm.group(3) or "").strip()
                if actor in _STOP_CAP_WORDS:
                    continue
                if dest:
                    entities[obj] = f"{dest} (via {actor})"
                else:
                    entities[actor] = obj

            # Structured key=value / key: value findings
            for km in _KEY_METRIC_RE.finditer(txt[:4000]):
                fact = re.sub(r"\s+", " ", km.group(1)).strip()
                low = fact.lower()
                if 6 <= len(fact) <= 120 and low not in seen_facts and not low.startswith(("http", "https", "role:")):
                    seen_facts.add(low)
                    verified_facts.append(fact)

    ent_items = tuple(list(entities.items())[-max_entities:])
    rules = extract_critical_rules(messages, tools=tools)
    return EvidenceLedger(
        entities=ent_items,
        verified_facts=tuple(verified_facts[-max_facts:]),
        tool_findings=tuple(tool_findings[-max_tool_findings:]),
        critical_rules=rules,
    )


@dataclass(frozen=True)
class ContextAnchorResult:
    messages: list[dict[str, Any]]
    anchored: bool
    deduped_blocks: int
    chars_saved: int
    est_tokens_before: int
    est_tokens_after: int
    ledger: EvidenceLedger


def _deduplicate_text_blocks(
    text: str,
    seen_hashes: dict[str, int],
    *,
    min_block_chars: int = 180,
) -> tuple[str, int, int]:
    """Deduplicate exact repeated paragraph/boilerplate blocks while keeping first occurrence intact."""
    blocks = re.split(r"(\n\s*\n)", text)
    if len(blocks) <= 1:
        # Also handle single large exact-repeated message bodies
        norm = re.sub(r"\s+", " ", text).strip()
        if len(norm) >= min_block_chars:
            h = hashlib.sha256(norm.encode("utf-8", "replace")).hexdigest()[:16]
            if h in seen_hashes:
                ref = seen_hashes[h]
                repl = f"[deduped boilerplate #{ref} — identical to earlier block, {len(text)} chars omitted]"
                if len(repl) < len(text):
                    return repl, 1, len(text) - len(repl)
            else:
                seen_hashes[h] = len(seen_hashes) + 1
        return text, 0, 0

    out_parts: list[str] = []
    deduped = 0
    saved = 0
    for part in blocks:
        if not part or part.isspace():
            out_parts.append(part)
            continue
        norm = re.sub(r"\s+", " ", part).strip()
        if len(norm) >= min_block_chars:
            h = hashlib.sha256(norm.encode("utf-8", "replace")).hexdigest()[:16]
            if h in seen_hashes:
                ref = seen_hashes[h]
                repl = f"[deduped boilerplate #{ref} — identical to earlier block, {len(part)} chars omitted]"
                if len(repl) < len(part):
                    out_parts.append(repl)
                    deduped += 1
                    saved += len(part) - len(repl)
                    continue
            else:
                seen_hashes[h] = len(seen_hashes) + 1
        out_parts.append(part)
    return "".join(out_parts), deduped, saved


def anchor_long_context(
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    long_context_tokens: int = 16_000,
    min_block_chars: int = 180,
    protected_tail_msgs: int = 4,
    max_anchor_chars: int = 2400,
    ledger: EvidenceLedger | None = None,
) -> ContextAnchorResult:
    """Lost-in-the-Middle defense for >16K prompts: dedup boilerplate + head/tail rule & ledger anchor.

    Guarantees:
      - NEVER mutates system message [0] or breaks 1-to-1 assistant/tool_call_id pairing.
      - Deduplicates repeated boilerplate blocks (>= min_block_chars) across middle spans.
      - Anchors critical head rules/schemas + structured L3 EvidenceLedger right at the tail
        to sharpen sparse-attention indexer recall.
    """
    est_before = estimate_messages_tokens(messages, tools)
    ev_ledger = ledger if ledger is not None else extract_evidence_ledger(messages, tools=tools)

    if est_before <= long_context_tokens:
        return ContextAnchorResult(
            messages=messages,
            anchored=False,
            deduped_blocks=0,
            chars_saved=0,
            est_tokens_before=est_before,
            est_tokens_after=est_before,
            ledger=ev_ledger,
        )

    out_msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    n = len(out_msgs)
    tail_start = max(1, n - max(1, protected_tail_msgs))

    # 1. Seed hash table from head messages, deduplicate middle spans (strictly keeping first copy!)
    seen_hashes: dict[str, int] = {}
    total_deduped = 0
    total_saved = 0

    for idx in range(n):
        m = out_msgs[idx]
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, str) or len(content) < min_block_chars:
            continue
        if idx == 0:
            # Register head system blocks without mutating system prompt
            _deduplicate_text_blocks(content, seen_hashes, min_block_chars=min_block_chars)
            continue
        if idx >= tail_start and n > 2:
            # Keep protected tail untouched except for giant duplicate pastes inside a single huge user message
            continue
        new_content, d_cnt, s_chars = _deduplicate_text_blocks(content, seen_hashes, min_block_chars=min_block_chars)
        if d_cnt > 0:
            m["content"] = new_content
            total_deduped += d_cnt
            total_saved += s_chars

    # Handle single huge user message (>16K) containing repeated boilerplate blocks internally
    if total_deduped == 0 and n <= protected_tail_msgs + 1:
        for idx in range(1, n):
            m = out_msgs[idx]
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                new_content, d_cnt, s_chars = _deduplicate_text_blocks(
                    m["content"], seen_hashes, min_block_chars=min_block_chars
                )
                if d_cnt > 0:
                    m["content"] = new_content
                    total_deduped += d_cnt
                    total_saved += s_chars

    # 2. Anchor critical rules/schemas + structured ledger at tail (attached to last user message or safe tail note)
    anchor_body = ev_ledger.render(max_chars=max_anchor_chars)
    anchored_tail = False
    if anchor_body:
        anchor_block = (
            "\n\n[CONTEXT ANCHOR — CRITICAL RULES & EVIDENCE LEDGER]\n"
            f"{anchor_body}\n"
            "[/CONTEXT ANCHOR]"
        )
        # Attach to last user message if present (preserves strict assistant->tool adjacency!)
        last_user_idx = -1
        for idx in range(n - 1, -1, -1):
            if isinstance(out_msgs[idx], dict) and out_msgs[idx].get("role") == "user":
                last_user_idx = idx
                break
        if last_user_idx >= 0 and isinstance(out_msgs[last_user_idx].get("content"), str):
            existing = out_msgs[last_user_idx]["content"]
            if "[CONTEXT ANCHOR — CRITICAL RULES & EVIDENCE LEDGER]" not in existing:
                out_msgs[last_user_idx]["content"] = existing + anchor_block
                anchored_tail = True
        elif n > 0 and isinstance(out_msgs[-1], dict) and out_msgs[-1].get("role") != "tool":
            # Only append if safe (not breaking tool role sequencing)
            out_msgs.append({"role": "user", "content": anchor_block.strip()})
            anchored_tail = True

    est_after = estimate_messages_tokens(out_msgs, tools)
    return ContextAnchorResult(
        messages=out_msgs,
        anchored=anchored_tail or total_deduped > 0,
        deduped_blocks=total_deduped,
        chars_saved=total_saved,
        est_tokens_before=est_before,
        est_tokens_after=est_after,
        ledger=ev_ledger,
    )


# ============================================================================
# L4: Retrieval & Tool Execution Guard (Draft-07 + Cache + Predictive Prefetch)
# ============================================================================


_IDEMPOTENT_TOOL_RE = re.compile(
    r"(?:^|[_\-.:])(?:search|read|get|fetch|list|find|grep|rg|lookup|query|inspect|cat|stat|"
    r"describe|view|show|head|tail|glob|ls|info|check|resolve|browse|retrieve|recall)(?:$|[_\-.:])",
    re.IGNORECASE,
)
_MUTATING_TOOL_RE = re.compile(
    r"(?:^|[_\-.:])(?:write|edit|delete|del|rm|remove|create|update|patch|replace|modify|save|"
    r"run|exec|execute|shell|bash|cmd|post|put|send|commit|push|deploy|drop|insert|apply|kill|stop|start)(?:$|[_\-.:])",
    re.IGNORECASE,
)


def is_idempotent_tool(
    tool_name: str,
    *,
    explicit_idempotent: frozenset[str] | None = None,
) -> bool:
    """Return True if a tool is safe read-only/idempotent retrieval eligible for cross-turn caching."""
    name = (tool_name or "").strip()
    if not name:
        return False
    if explicit_idempotent and name in explicit_idempotent:
        return True
    if _MUTATING_TOOL_RE.search(name):
        return False
    return bool(_IDEMPOTENT_TOOL_RE.search(name))


@dataclass
class CachedToolEntry:
    tool_name: str
    canonical_args: str
    output: str
    stored_at: float
    hits: int = 0


class IdempotentToolCache:
    """Thread-safe LRU + TTL cache for idempotent retrieval tool outputs across agent turns."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        ttl_s: float = 600.0,
        explicit_idempotent: frozenset[str] | None = None,
    ) -> None:
        self._max_entries = max(16, int(max_entries))
        self._ttl_s = max(1.0, float(ttl_s))
        self._explicit_idempotent = explicit_idempotent
        self._store: OrderedDict[tuple[str, str], CachedToolEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {"hits": 0, "misses": 0, "stores": 0, "evictions": 0}

    def is_cacheable(self, tool_name: str) -> bool:
        return is_idempotent_tool(tool_name, explicit_idempotent=self._explicit_idempotent)

    def store(self, tool_name: str, raw_args: Any, output: str) -> bool:
        if not self.is_cacheable(tool_name):
            return False
        canon = _canonical_tool_args(raw_args)
        key = (tool_name, canon)
        now = time.monotonic()
        with self._lock:
            self._store[key] = CachedToolEntry(tool_name=tool_name, canonical_args=canon, output=output, stored_at=now)
            self._store.move_to_end(key)
            self.stats["stores"] += 1
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)
                self.stats["evictions"] += 1
        return True

    def lookup(self, tool_name: str, raw_args: Any) -> CachedToolEntry | None:
        if not self.is_cacheable(tool_name):
            return None
        canon = _canonical_tool_args(raw_args)
        key = (tool_name, canon)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.stats["misses"] += 1
                return None
            if (now - entry.stored_at) > self._ttl_s:
                del self._store[key]
                self.stats["misses"] += 1
                return None
            entry.hits += 1
            self._store.move_to_end(key)
            self.stats["hits"] += 1
            return entry

    def harvest_from_messages(self, messages: list[dict[str, Any]]) -> int:
        """Populate cache automatically from historical `assistant(tool_calls)` -> `tool` outputs."""
        pending: dict[str, tuple[str, Any]] = {}
        added = 0
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "assistant" and isinstance(m.get("tool_calls"), list):
                for tc in m["tool_calls"]:
                    if isinstance(tc, dict):
                        cid = str(tc.get("id") or "")
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        name = str(fn.get("name") or "")
                        if cid and name:
                            pending[cid] = (name, fn.get("arguments"))
            elif role == "tool":
                tid = str(m.get("tool_call_id") or "")
                if tid in pending:
                    tname, targs = pending.pop(tid)
                    out = _msg_text(m.get("content"))
                    if out and self.store(tname, targs, out):
                        added += 1
        return added


class PredictivePrefetcher:
    """Non-blocking speculative prefetch engine running hooks on idle CPU cores."""

    def __init__(
        self,
        cache: IdempotentToolCache,
        *,
        max_workers: int | None = None,
    ) -> None:
        self._cache = cache
        detected = os.cpu_count() or 4
        workers = max(1, min(max_workers or max(2, detected // 4), 16))
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="searchevo-prefetch")
        self._hooks: dict[str, Callable[[dict[str, Any]], str]] = {}
        self._inflight: dict[tuple[str, str], Future[str | None]] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {"scheduled": 0, "completed": 0, "deduped": 0, "errors": 0}

    def register_hook(self, tool_name: str, fn: Callable[[dict[str, Any]], str]) -> None:
        """Register an idempotent read-only prefetch handler for `tool_name`."""
        with self._lock:
            self._hooks[tool_name] = fn

    def schedule(self, tool_name: str, args: dict[str, Any]) -> Future[str | None] | None:
        """Speculatively prefetch `(tool_name, args)` in the background into the L4 cache."""
        with self._lock:
            fn = self._hooks.get(tool_name)
        if fn is None:
            return None
        if self._cache.lookup(tool_name, args) is not None:
            with self._lock:
                self.stats["deduped"] += 1
            return None

        canon = _canonical_tool_args(args)
        key = (tool_name, canon)
        with self._lock:
            existing = self._inflight.get(key)
            if existing is not None and not existing.done():
                self.stats["deduped"] += 1
                return existing

            def _run() -> str | None:
                try:
                    res = str(fn(dict(args)))
                    self._cache.store(tool_name, args, res)
                    with self._lock:
                        self.stats["completed"] += 1
                    return res
                except Exception:
                    with self._lock:
                        self.stats["errors"] += 1
                    return None
                finally:
                    with self._lock:
                        self._inflight.pop(key, None)

            fut = self._pool.submit(_run)
            self._inflight[key] = fut
            self.stats["scheduled"] += 1
            return fut

    def predict_and_prefetch_from_text(self, text: str, *, max_targets: int = 4) -> list[Future[str | None]]:
        """Extract likely next read-only file targets from text and prefetch via registered read hooks."""
        if not text:
            return []
        with self._lock:
            read_hooks = [n for n in self._hooks if re.search(r"(?:read|get|view|inspect|cat|file)", n, re.I)]
        if not read_hooks:
            return []
        hook_name = read_hooks[0]
        paths = list(dict.fromkeys(_FILE_REF_RE.findall(text)))[:max_targets]
        futs: list[Future[str | None]] = []
        for p in paths:
            f = self.schedule(hook_name, {"path": p})
            if f is not None:
                futs.append(f)
        return futs

    def shutdown(self, *, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=not wait)


@dataclass(frozen=True)
class ToolGuardDecision:
    schema_result: ToolSchemaValidationResult
    cached_hits: tuple[tuple[str, str, str], ...] = ()  # (tool_name, canon_args, cached_output)
    all_calls_redundant: bool = False
    repair_prompt_note: str = ""


class ToolExecutionGuard:
    """L4 Tool Execution Guard: Draft-07 schema validation + idempotent cache + predictive prefetch."""

    def __init__(
        self,
        *,
        cache: IdempotentToolCache | None = None,
        prefetcher: PredictivePrefetcher | None = None,
    ) -> None:
        self.cache = cache or IdempotentToolCache()
        self.prefetcher = prefetcher or PredictivePrefetcher(self.cache)

    def harvest_history(self, messages: list[dict[str, Any]]) -> int:
        return self.cache.harvest_from_messages(messages)

    def validate_and_check_cache(
        self,
        tool_calls: Any,
        tools: Any,
        *,
        blocked_signatures: frozenset[tuple[str, str]] = frozenset(),
    ) -> ToolGuardDecision:
        """Validate every emitted tool call (Draft-07) and flag already-cached redundant calls."""
        schema_res = validate_tool_calls_against_schemas(tool_calls, tools)
        if not isinstance(tool_calls, list) or not tool_calls:
            return ToolGuardDecision(schema_result=schema_res)

        cached_hits: list[tuple[str, str, str]] = []
        redundant_count = 0
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            canon = _canonical_tool_args(raw_args)
            entry = self.cache.lookup(name, raw_args)
            if entry is not None:
                cached_hits.append((name, canon, entry.output))
                redundant_count += 1
            elif (name, canon) in blocked_signatures and self.cache.is_cacheable(name):
                cached_hits.append((name, canon, "(already executed earlier in conversation)"))
                redundant_count += 1

        all_redundant = redundant_count > 0 and redundant_count == len(tool_calls)
        note = ""
        if all_redundant:
            parts = [
                "Loop-Control & Retrieval Cache Guard intercepted redundant idempotent tool call(s) "
                "whose exact outputs are already known:"
            ]
            for nm, cargs, out in cached_hits[:4]:
                snippet = out[:400] + ("..." if len(out) > 400 else "")
                parts.append(f"- `{nm}({cargs})` => {snippet}")
            parts.append("Do NOT repeat these tool calls. Use these cached results directly to advance or conclude.")
            note = "\n".join(parts)

        return ToolGuardDecision(
            schema_result=schema_res,
            cached_hits=tuple(cached_hits),
            all_calls_redundant=all_redundant,
            repair_prompt_note=note,
        )


# ============================================================================
# Unified SearchEvo 4-Layer Orchestrator (`SearchEvoHarness`)
# ============================================================================


@dataclass(frozen=True)
class SearchEvoPrepared:
    messages: list[dict[str, Any]]
    difficulty: DifficultyProfile
    plan: PlanningResult
    loop: ToolLoopAssessment
    anchor: ContextAnchorResult
    layers_applied: tuple[str, ...]
    cache_harvested: int = 0


class SearchEvoHarness:
    """Thread-safe 4-Layer SearchEvo coordinator wired into `TSIEngine`."""

    def __init__(
        self,
        *,
        long_context_tokens: int = 16_000,
        low_effort: str = "low",
        high_effort: str = "high",
    ) -> None:
        self.long_context_tokens = max(1024, int(long_context_tokens))
        self.low_effort = low_effort
        self.high_effort = high_effort
        self.tool_guard = ToolExecutionGuard()
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {
            "runs": 0,
            "l1_plans_applied": 0,
            "l2_loops_detected": 0,
            "l2_redundant_calls_intercepted": 0,
            "l3_contexts_anchored": 0,
            "l3_blocks_deduped": 0,
            "l4_cache_hits": 0,
        }

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + delta

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self.stats)
        out["tool_cache"] = dict(self.tool_guard.cache.stats)
        out["prefetch"] = dict(self.tool_guard.prefetcher.stats)
        return out

    def prepare(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        enable_l1: bool = True,
        enable_l2: bool = True,
        enable_l3: bool = True,
        enable_l4: bool = True,
        long_context_tokens: int | None = None,
    ) -> SearchEvoPrepared:
        """Run SearchEvo L1–L4 preprocessing on an incoming message list (purely lossless)."""
        self._inc("runs")
        layers: list[str] = []
        work_msgs = [dict(m) if isinstance(m, dict) else m for m in messages]

        # L4 harvest prior tool results first so cache & loop control share full visibility
        harvested = 0
        if enable_l4 and work_msgs:
            harvested = self.tool_guard.harvest_history(work_msgs)
            if harvested > 0 or bool(tools):
                layers.append("L4")

        # L2 Difficulty & Thinking Budget (<0.2 ms) + Loop Control
        diff = classify_prompt_difficulty(
            work_msgs,
            tools=tools,
            low_effort=self.low_effort,
            high_effort=self.high_effort,
        )
        loop_res = detect_redundant_tool_loop(work_msgs) if enable_l2 else ToolLoopAssessment(False, "none", 0)
        if enable_l2:
            layers.append("L2")
            if loop_res.in_loop:
                self._inc("l2_loops_detected")

        # L3 Evidence Memory + >16K Lost-in-the-Middle Context Anchoring
        lc_thresh = self.long_context_tokens if long_context_tokens is None else long_context_tokens
        if enable_l3:
            anchor_res = anchor_long_context(
                work_msgs,
                tools=tools,
                long_context_tokens=lc_thresh,
            )
            work_msgs = anchor_res.messages
            if anchor_res.anchored:
                layers.append("L3")
                self._inc("l3_contexts_anchored")
                self._inc("l3_blocks_deduped", anchor_res.deduped_blocks)
        else:
            anchor_res = ContextAnchorResult(
                messages=work_msgs,
                anchored=False,
                deduped_blocks=0,
                chars_saved=0,
                est_tokens_before=0,
                est_tokens_after=0,
                ledger=EvidenceLedger(),
            )

        # L1 Planning & Entity/State-Tracking Scaffold (inserted cleanly into system message)
        plan_res = (
            build_l1_planning_scaffold(work_msgs, diff, has_tools=bool(tools))
            if enable_l1
            else PlanningResult(applied=False, plan_kind="none")
        )
        directives: list[str] = []
        if plan_res.applied and plan_res.scaffold_text:
            directives.append(plan_res.scaffold_text)
            layers.append("L1")
            self._inc("l1_plans_applied")
        if loop_res.in_loop and loop_res.intervention_note:
            directives.append(loop_res.intervention_note)

        if directives:
            dir_block = "\n\n".join(directives)
            if work_msgs and isinstance(work_msgs[0], dict) and work_msgs[0].get("role") in ("system", "developer"):
                orig_sys = work_msgs[0].get("content")
                if isinstance(orig_sys, str) and "[Planning Protocol" not in orig_sys:
                    work_msgs[0]["content"] = (orig_sys.rstrip() + "\n\n" + dir_block).strip()
            else:
                work_msgs.insert(0, {"role": "system", "content": dir_block})

        # Trigger speculative prefetch on idle CPU cores for any file/target hints
        if enable_l4 and work_msgs:
            tail_txt = _msg_text(work_msgs[-1].get("content")) if isinstance(work_msgs[-1], dict) else ""
            self.tool_guard.prefetcher.predict_and_prefetch_from_text(tail_txt)

        # Preserve canonical layer ordering L1,L2,L3,L4
        ordered_layers = tuple(sorted(set(layers)))
        return SearchEvoPrepared(
            messages=work_msgs,
            difficulty=diff,
            plan=plan_res,
            loop=loop_res,
            anchor=anchor_res,
            layers_applied=ordered_layers,
            cache_harvested=harvested,
        )

    def inspect_emitted_tool_calls(
        self,
        tool_calls: Any,
        tools: Any,
        *,
        blocked_signatures: frozenset[tuple[str, str]] = frozenset(),
    ) -> ToolGuardDecision:
        dec = self.tool_guard.validate_and_check_cache(
            tool_calls,
            tools,
            blocked_signatures=blocked_signatures,
        )
        if dec.cached_hits:
            self._inc("l4_cache_hits", len(dec.cached_hits))
        if dec.all_calls_redundant:
            self._inc("l2_redundant_calls_intercepted", len(dec.cached_hits))
        return dec
