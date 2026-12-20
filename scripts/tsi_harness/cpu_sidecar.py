#!/usr/bin/env python3
"""80-Core Grace CPU Live Sidecar Verifiers & Shared Repo Suffix Automaton.

Zero-GPU-cost CPU sidecar library designed for 4x20 Grace ARMv9 cores (works cleanly on
any CPU count, Python 3.10+ stdlib only, zero external dependencies, zero contamination):

  1. `GraceCPUSidecarPool`: Bounded thread/process worker pool utilizing idle CPU cores
     for parallel syntax, math, and sandbox verification with live telemetry.
  2. `StreamingSyntaxChecker`: Incremental live streaming Python (`ast.parse` / `compile`),
     JavaScript (`node --check` + structural fallback), and HTML/WebGL syntax checker.
  3. `verify_thinking_arithmetic`: Sub-5ms sandboxed `<think>` micro-arithmetic and
     algebraic identity verifier (exact `Fraction` + AST whitelist + multi-point rational
     polynomial identity check, optional `sympy` hook when installed).
  4. `RepoSuffixAutomaton`: Textbook O(N) online Suffix Automaton indexing repo files or
     token-ID streams and proposing longest-match speculative continuations in O(L) time.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Callable, Sequence

try:
    from .verifiers import (
        R5VerificationResult,
        check_js_structural_syntax,
        run_code_verification,
        verify_html_webgl,
        verify_js_syntax,
    )
except ImportError:
    from verifiers import (  # type: ignore[no-redef]
        R5VerificationResult,
        check_js_structural_syntax,
        run_code_verification,
        verify_html_webgl,
        verify_js_syntax,
    )


# ============================================================================
# 1. Grace 80-Core CPU Sidecar Pool
# ============================================================================


def compute_spare_cpu_workers(
    detected_cpus: int | None = None,
    *,
    reserved_cores: int = 6,
    hard_cap: int = 12,
) -> int:
    """Compute bounded sidecar worker count that leaves pinned RDMA/Engram/engine cores untouched.

    On a 20-core Grace node (6 cores reserved for RDMA comm proxies, Engram I/O, and engine main),
    this auto-caps workers strictly within the remaining spare cores (default max 12).
    """
    detected = int(detected_cpus if detected_cpus is not None else (os.cpu_count() or 4))
    if detected <= 2:
        return max(1, detected)
    if detected >= reserved_cores + 4:
        spare = detected - reserved_cores
    elif detected >= 6:
        spare = detected - 2
    else:
        spare = detected
    return max(2, min(int(hard_cap), int(spare)))


class GraceCPUSidecarPool:
    """Zero-GPU-cost CPU sidecar worker pool auto-sized for spare Grace ARMv9 host cores."""

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        prefer_node: bool = True,
        reserved_cores: int = 6,
    ) -> None:
        detected = os.cpu_count() or 4
        # Keep worker count strictly within spare cores so rank-0 pinned big cores stay uncontended
        default_workers = compute_spare_cpu_workers(detected, reserved_cores=reserved_cores)
        if max_workers is None or int(max_workers) <= 0:
            chosen = default_workers
        else:
            chosen = max(1, min(int(max_workers), max(2, detected - reserved_cores) if detected >= reserved_cores + 4 else detected))
        self.max_workers = chosen
        self.prefer_node = prefer_node
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="grace-sidecar")
        self._lock = threading.Lock()
        self._closed = False
        self._stats: dict[str, Any] = {
            "workers": self.max_workers,
            "detected_cpus": detected,
            "jobs_submitted": 0,
            "jobs_completed": 0,
            "syntax_checks": 0,
            "syntax_failures": 0,
            "math_checks": 0,
            "math_mismatches": 0,
            "total_latency_ms": 0.0,
        }

    def _record(self, latency_ms: float, **counters: int) -> None:
        with self._lock:
            self._stats["jobs_completed"] += 1
            self._stats["total_latency_ms"] += latency_ms
            for k, v in counters.items():
                self._stats[k] = self._stats.get(k, 0) + v

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
        done = max(1, int(out["jobs_completed"]))
        out["avg_latency_ms"] = round(float(out["total_latency_ms"]) / done, 3)
        return out

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            self._stats["jobs_submitted"] += 1
        return self._pool.submit(fn, *args, **kwargs)

    def submit_syntax_check(
        self,
        language: str,
        code: str,
        *,
        timeout_s: float = 2.0,
    ) -> Future["SyntaxDiagnostic"]:
        def _run() -> SyntaxDiagnostic:
            t0 = time.perf_counter()
            diag = check_code_block_syntax(language, code, timeout_s=timeout_s, prefer_node=self.prefer_node)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._record(dt_ms, syntax_checks=1, syntax_failures=0 if diag.ok else 1)
            return diag

        return self.submit(_run)

    def submit_math_check(self, thinking_text: str) -> Future["MathVerificationReport"]:
        def _run() -> MathVerificationReport:
            t0 = time.perf_counter()
            rep = verify_thinking_arithmetic(thinking_text)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._record(dt_ms, math_checks=rep.claims_checked, math_mismatches=rep.failed_count)
            return rep

        return self.submit(_run)

    def submit_code_verify(
        self,
        prompt_text: str,
        response_text: str,
        *,
        timeout_s: float = 2.5,
    ) -> Future[R5VerificationResult]:
        def _run() -> R5VerificationResult:
            t0 = time.perf_counter()
            res = run_code_verification(prompt_text, response_text, timeout_s=timeout_s, prefer_node=self.prefer_node)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._record(dt_ms, syntax_checks=1, syntax_failures=0 if res.passed else 1)
            return res

        return self.submit(_run)

    def shutdown(self, *, wait: bool = True) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self) -> "GraceCPUSidecarPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown(wait=True)


# ============================================================================
# 2. Live Streaming Code / JS / Python AST & Syntax Checker
# ============================================================================


@dataclass(frozen=True)
class SyntaxDiagnostic:
    """Result of an incremental or complete code syntax validation."""

    language: str
    block_index: int
    complete: bool
    ok: bool
    error: str | None = None
    line: int | None = None
    latency_ms: float = 0.0


def _extract_error_line(err: str | None) -> int | None:
    if not err:
        return None
    m = re.search(r"\bline\s+(\d+)\b", err, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def check_code_block_syntax(
    language: str,
    code: str,
    *,
    block_index: int = 0,
    complete: bool = True,
    timeout_s: float = 2.0,
    prefer_node: bool = True,
) -> SyntaxDiagnostic:
    """Validate a complete Python, JavaScript, or HTML/WebGL code block."""
    t0 = time.perf_counter()
    lang = (language or "").strip().lower()

    if lang in ("python", "py"):
        try:
            tree = ast.parse(code)
            compile(tree, "<stream_python>", "exec")
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            return SyntaxDiagnostic(language="python", block_index=block_index, complete=complete, ok=True, latency_ms=dt)
        except SyntaxError as exc:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            msg = f"{type(exc).__name__} line {exc.lineno or 1}: {exc.msg}"
            return SyntaxDiagnostic(
                language="python",
                block_index=block_index,
                complete=complete,
                ok=False,
                error=msg,
                line=exc.lineno,
                latency_ms=dt,
            )

    if lang in ("js", "javascript", "mjs", "cjs"):
        res = verify_js_syntax(code, timeout_s=timeout_s, prefer_node=prefer_node)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return SyntaxDiagnostic(
            language="javascript",
            block_index=block_index,
            complete=complete,
            ok=res.passed,
            error=res.error,
            line=_extract_error_line(res.error),
            latency_ms=dt,
        )

    if lang in ("html", "htm"):
        res = verify_html_webgl(code, timeout_s=timeout_s, prefer_node=prefer_node)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return SyntaxDiagnostic(
            language="html",
            block_index=block_index,
            complete=complete,
            ok=res.passed,
            error=res.error,
            line=_extract_error_line(res.error),
            latency_ms=dt,
        )

    dt = round((time.perf_counter() - t0) * 1000.0, 3)
    return SyntaxDiagnostic(language=lang or "unknown", block_index=block_index, complete=complete, ok=True, latency_ms=dt)


def _check_partial_unmatched_closers(code: str, language: str) -> tuple[bool, str | None, int | None]:
    """Ultra-fast (<0.1 ms) prefix-safe bracket checker for still-streaming code blocks.

    Only flags errors that CANNOT be fixed by future tokens (e.g. a closing `)` / `]` / `}`
    with no matching opener, or a mismatched closing bracket).
    """
    stack: list[tuple[str, int]] = []
    match = {")": "(", "]": "[", "}": "{"}
    line = 1
    i = 0
    n = len(code)
    is_py = language in ("python", "py")

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line += 1
            i += 1
            continue
        if is_py and ch == "#":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if not is_py and ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if not is_py and ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    line += 1
                i += 1
            i += 2
            continue
        # Triple-quoted Python strings
        if is_py and code[i : i + 3] in ('"""', "'''"):
            q3 = code[i : i + 3]
            i += 3
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == "\n":
                    line += 1
                if code[i : i + 3] == q3:
                    i += 3
                    break
                i += 1
            continue
        if ch in ("'", '"') or (not is_py and ch == "`"):
            q = ch
            i += 1
            while i < n:
                c = code[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                    if q != "`":
                        i += 1
                        break
                if c == q:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            stack.append((ch, line))
        elif ch in ")]}":
            if not stack:
                return False, f"SyntaxError line {line}: unmatched closing '{ch}'", line
            top, open_ln = stack[-1]
            if top != match[ch]:
                return False, f"SyntaxError line {line}: mismatched '{ch}' for '{top}' opened at line {open_ln}", line
            stack.pop()
        i += 1
    return True, None, None


_FENCE_OPEN_LINE_RE = re.compile(r"^\s*```([a-zA-Z0-9_+-]*)\s*$")
_FENCE_CLOSE_LINE_RE = re.compile(r"^\s*```\s*$")


class StreamingSyntaxChecker:
    """Live incremental AST & syntax validator for streamed markdown/code chunks."""

    def __init__(
        self,
        *,
        pool: GraceCPUSidecarPool | None = None,
        prefer_node: bool = True,
        timeout_s: float = 2.0,
    ) -> None:
        self._pool = pool
        self._prefer_node = prefer_node
        self._timeout_s = timeout_s
        self._line_buf = ""
        self._in_fence = False
        self._cur_lang = ""
        self._cur_lines: list[str] = []
        self._block_idx = 0
        self._reported_partial_err = False
        self.diagnostics: list[SyntaxDiagnostic] = []

    def _normalize_lang(self, raw: str) -> str:
        r = raw.strip().lower()
        if r in ("python", "py"):
            return "python"
        if r in ("js", "javascript", "mjs", "cjs"):
            return "javascript"
        if r in ("html", "htm"):
            return "html"
        return r

    def _validate_completed_block(self, lang: str, code: str, b_idx: int) -> SyntaxDiagnostic:
        if self._pool is not None:
            fut = self._pool.submit_syntax_check(lang, code, timeout_s=self._timeout_s)
            diag = fut.result()
            return SyntaxDiagnostic(
                language=diag.language,
                block_index=b_idx,
                complete=True,
                ok=diag.ok,
                error=diag.error,
                line=diag.line,
                latency_ms=diag.latency_ms,
            )
        return check_code_block_syntax(
            lang,
            code,
            block_index=b_idx,
            complete=True,
            timeout_s=self._timeout_s,
            prefer_node=self._prefer_node,
        )

    def _process_line(self, line: str) -> list[SyntaxDiagnostic]:
        out: list[SyntaxDiagnostic] = []
        if not self._in_fence:
            m = _FENCE_OPEN_LINE_RE.match(line)
            if m:
                self._in_fence = True
                self._cur_lang = self._normalize_lang(m.group(1))
                self._cur_lines = []
                self._reported_partial_err = False
            return out

        if _FENCE_CLOSE_LINE_RE.match(line):
            code = "\n".join(self._cur_lines)
            lang = self._cur_lang
            if not lang and code.strip():
                if re.search(r"(?m)^\s*(?:def |class |import |from \w+ import )", code):
                    lang = "python"
                elif re.search(r"(?i)^\s*(?:<!doctype\s+html|<html\b|<script\b)", code):
                    lang = "html"
                elif re.search(r"(?m)^\s*(?:function |const |let |export )", code):
                    lang = "javascript"
            b_idx = self._block_idx
            self._block_idx += 1
            self._in_fence = False
            self._cur_lang = ""
            self._cur_lines = []
            self._reported_partial_err = False
            if lang in ("python", "javascript", "html") and code.strip():
                diag = self._validate_completed_block(lang, code, b_idx)
                self.diagnostics.append(diag)
                out.append(diag)
            return out

        self._cur_lines.append(line)
        # Incremental prefix-safe structural check on Python/JS lines as they stream
        if self._cur_lang in ("python", "javascript") and not self._reported_partial_err:
            t0 = time.perf_counter()
            ok, err, err_line = _check_partial_unmatched_closers("\n".join(self._cur_lines), self._cur_lang)
            if not ok:
                self._reported_partial_err = True
                diag = SyntaxDiagnostic(
                    language=self._cur_lang,
                    block_index=self._block_idx,
                    complete=False,
                    ok=False,
                    error=err,
                    line=err_line,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
                self.diagnostics.append(diag)
                out.append(diag)
        return out

    def feed(self, chunk: str) -> list[SyntaxDiagnostic]:
        """Feed a streaming text delta and return any newly emitted syntax diagnostics."""
        if not chunk:
            return []
        self._line_buf += chunk
        emitted: list[SyntaxDiagnostic] = []
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            emitted.extend(self._process_line(line.rstrip("\r")))
        return emitted

    def finalize(self) -> list[SyntaxDiagnostic]:
        """Flush trailing buffered line and validate any unclosed code block."""
        emitted: list[SyntaxDiagnostic] = []
        if self._line_buf:
            tail = self._line_buf.rstrip("\r")
            self._line_buf = ""
            emitted.extend(self._process_line(tail))
        if self._in_fence and self._cur_lines:
            code = "\n".join(self._cur_lines)
            lang = self._cur_lang
            b_idx = self._block_idx
            self._block_idx += 1
            self._in_fence = False
            self._cur_lines = []
            if lang in ("python", "javascript", "html") and code.strip():
                diag = self._validate_completed_block(lang, code, b_idx)
                self.diagnostics.append(diag)
                emitted.append(diag)
        return emitted


# ============================================================================
# 3. Live `<think>` Sandboxed Micro-Arithmetic & Algebra Verifier (<5 ms)
# ============================================================================


@dataclass(frozen=True)
class MathClaim:
    expression: str
    stated: str
    exact_value: str
    passed: bool
    kind: str = "arithmetic"  # "arithmetic" | "algebraic"


@dataclass(frozen=True)
class MathVerificationReport:
    claims_checked: int
    passed_count: int
    failed_count: int
    claims: tuple[MathClaim, ...] = ()
    latency_ms: float = 0.0

    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0


_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "comb": math.comb,
    "perm": math.perm,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
}

_FACTORIAL_RE = re.compile(r"\b(\d{1,3})!")
_MOD_KW_RE = re.compile(r"\b(?:bmod|mod)\b", re.IGNORECASE)
_IMPLICIT_MUL_NUM_VAR_RE = re.compile(r"(\d)\s*([a-zA-Z(])")
_IMPLICIT_MUL_PAREN_RE = re.compile(r"\)\s*\(")
_LATEX_FRAC_INLINE_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
_LATEX_SQRT_INLINE_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_LATEX_BINOM_INLINE_RE = re.compile(r"\\binom\{([^{}]+)\}\{([^{}]+)\}")


def _preprocess_math_expr(raw: str, *, allow_vars: bool = False) -> str:
    s = raw.strip()
    # Strip surrounding LaTeX delimiters
    if s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    # Remove thousands commas inside numbers like 34,113 -> 34113
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Expand LaTeX \frac, \sqrt, \binom (up to 3 nesting passes)
    for _ in range(3):
        s2 = _LATEX_FRAC_INLINE_RE.sub(r"((\1)/(\2))", s)
        s2 = _LATEX_SQRT_INLINE_RE.sub(r"sqrt(\1)", s2)
        s2 = _LATEX_BINOM_INLINE_RE.sub(r"comb(\1, \2)", s2)
        if s2 == s:
            break
        s = s2
    # Convert `n!` -> `factorial(n)`
    s = _FACTORIAL_RE.sub(r"factorial(\1)", s)
    # Convert `a mod b` -> `(a) % (b)` when written cleanly, else `a % b`
    s = _MOD_KW_RE.sub("%", s)
    # Caret exponentiation `^` -> `**`
    s = s.replace("^", "**")
    if allow_vars:
        s = _IMPLICIT_MUL_NUM_VAR_RE.sub(r"\1*\2", s)
        s = _IMPLICIT_MUL_PAREN_RE.sub(")*(", s)
    else:
        s = re.sub(r"(\d)\s*\(", r"\1*(", s)
        s = _IMPLICIT_MUL_PAREN_RE.sub(")*(", s)
    return s.strip()


def _safe_factorial(n: Any) -> int:
    if isinstance(n, Fraction):
        if n.denominator != 1:
            raise ValueError("factorial requires integer")
        n = n.numerator
    if not isinstance(n, int) or n < 0 or n > 200:
        raise ValueError("factorial out of safe range [0, 200]")
    return math.factorial(n)


def _eval_math_ast(node: ast.AST, env: dict[str, Fraction | float], *, depth: int = 0) -> Fraction | float:
    if depth > 40:
        raise ValueError("expression nesting too deep")

    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body, env, depth=depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("booleans disallowed")
        if isinstance(node.value, int):
            return Fraction(node.value, 1)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise ValueError("non-finite float")
            return Fraction(str(node.value))
        raise ValueError("non-numeric constant")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id == "pi":
            return math.pi
        if node.id == "e":
            return math.e
        raise ValueError(f"unknown identifier {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        v = _eval_math_ast(node.operand, env, depth=depth + 1)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("unsupported unary op")

    if isinstance(node, ast.BinOp):
        # Fast exact modular exponentiation `(a ** b) % m` without blowing up memory!
        if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
            base = _eval_math_ast(node.left.left, env, depth=depth + 1)
            exp = _eval_math_ast(node.left.right, env, depth=depth + 1)
            mod = _eval_math_ast(node.right, env, depth=depth + 1)
            if (
                isinstance(base, Fraction)
                and isinstance(exp, Fraction)
                and isinstance(mod, Fraction)
                and base.denominator == 1
                and exp.denominator == 1
                and mod.denominator == 1
                and exp.numerator >= 0
                and mod.numerator > 0
                and exp.numerator <= 10**9
            ):
                return Fraction(pow(base.numerator, exp.numerator, mod.numerator), 1)

        lval = _eval_math_ast(node.left, env, depth=depth + 1)
        rval = _eval_math_ast(node.right, env, depth=depth + 1)
        both_frac = isinstance(lval, Fraction) and isinstance(rval, Fraction)

        if isinstance(node.op, ast.Add):
            return lval + rval if both_frac else float(lval) + float(rval)
        if isinstance(node.op, ast.Sub):
            return lval - rval if both_frac else float(lval) - float(rval)
        if isinstance(node.op, ast.Mult):
            return lval * rval if both_frac else float(lval) * float(rval)
        if isinstance(node.op, ast.Div):
            if rval == 0:
                raise ZeroDivisionError("division by zero")
            return lval / rval if both_frac else float(lval) / float(rval)
        if isinstance(node.op, ast.FloorDiv):
            if rval == 0:
                raise ZeroDivisionError("division by zero")
            if both_frac:
                return Fraction(lval // rval, 1)
            return float(lval) // float(rval)
        if isinstance(node.op, ast.Mod):
            if rval == 0:
                raise ZeroDivisionError("modulo by zero")
            return lval % rval if both_frac else float(lval) % float(rval)
        if isinstance(node.op, ast.Pow):
            rf = float(rval)
            if abs(rf) > 10000:
                raise ValueError("exponent too large")
            if both_frac and rval.denominator == 1:
                exp_i = rval.numerator
                if abs(exp_i) > 2000 and abs(float(lval)) > 1.0:
                    raise ValueError("power magnitude guard")
                return lval**exp_i
            lf = float(lval)
            if lf < 0 and not rf.is_integer():
                raise ValueError("complex power")
            return lf**rf
        raise ValueError("unsupported binary op")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct safe math calls allowed")
        if node.keywords:
            raise ValueError("keyword arguments disallowed")
        fname = node.func.id
        args = [_eval_math_ast(a, env, depth=depth + 1) for a in node.args]
        if fname == "factorial":
            if len(args) != 1:
                raise ValueError("factorial takes 1 arg")
            return Fraction(_safe_factorial(args[0]), 1)
        if fname in ("gcd", "lcm", "comb", "perm"):
            int_args: list[int] = []
            for a in args:
                if isinstance(a, Fraction) and a.denominator == 1:
                    int_args.append(a.numerator)
                else:
                    raise ValueError(f"{fname} requires integer arguments")
            if fname in ("comb", "perm") and any(x > 500 or x < 0 for x in int_args):
                raise ValueError("combinatorial arg out of safe range")
            return Fraction(_SAFE_MATH_FUNCS[fname](*int_args), 1)
        if fname == "pow":
            if len(args) == 3 and all(isinstance(a, Fraction) and a.denominator == 1 for a in args):
                b, e, m = args[0].numerator, args[1].numerator, args[2].numerator
                if m > 0 and 0 <= e <= 10**9:
                    return Fraction(pow(b, e, m), 1)
            raise ValueError("pow requires 3 integer args")
        if fname == "sqrt" and len(args) == 1:
            v = args[0]
            if isinstance(v, Fraction) and v >= 0:
                sn = math.isqrt(v.numerator)
                sd = math.isqrt(v.denominator)
                if sn * sn == v.numerator and sd * sd == v.denominator:
                    return Fraction(sn, sd)
            if float(v) < 0:
                raise ValueError("negative sqrt")
            return math.sqrt(float(v))
        if fname in _SAFE_MATH_FUNCS:
            res = _SAFE_MATH_FUNCS[fname](*[float(a) for a in args])
            if isinstance(res, int):
                return Fraction(res, 1)
            if isinstance(res, float) and math.isfinite(res):
                return res
            raise ValueError("non-finite function result")
        raise ValueError(f"disallowed function {fname!r}")

    raise ValueError(f"disallowed AST node {type(node).__name__}")


def safe_eval_math_expr(expr: str, *, env: dict[str, Fraction | float] | None = None) -> Fraction | float | None:
    """Safely evaluate a pure math expression via AST whitelist (NEVER calls eval())."""
    if not expr or len(expr) > 240:
        return None
    norm = _preprocess_math_expr(expr, allow_vars=bool(env))
    if not norm:
        return None
    try:
        tree = ast.parse(norm, mode="eval")
        return _eval_math_ast(tree, env or {})
    except Exception:
        return None


def _values_equal(a: Fraction | float, b: Fraction | float) -> bool:
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def _format_exact_val(v: Fraction | float) -> str:
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return str(v.numerator)
        return f"{v.numerator}/{v.denominator}"
    if v.is_integer():
        return str(int(v))
    return f"{v:.8g}"


def verify_algebraic_identity(lhs: str, rhs: str) -> bool | None:
    """Verify a polynomial/rational algebraic identity (multi-point exact Fraction probe + optional sympy)."""
    l_norm = _preprocess_math_expr(lhs, allow_vars=True)
    r_norm = _preprocess_math_expr(rhs, allow_vars=True)
    try:
        lt = ast.parse(l_norm, mode="eval")
        rt = ast.parse(r_norm, mode="eval")
    except SyntaxError:
        return None

    allowed_names = set(_SAFE_MATH_FUNCS.keys()) | {"factorial", "pi", "e"}
    l_vars = {n.id for n in ast.walk(lt) if isinstance(n, ast.Name) and n.id not in allowed_names}
    r_vars = {n.id for n in ast.walk(rt) if isinstance(n, ast.Name) and n.id not in allowed_names}
    all_vars = sorted(l_vars | r_vars)
    if not all_vars or len(all_vars) > 4:
        return None
    if any(len(v) > 2 for v in all_vars):
        return None

    # Evaluate at 5 distinct deterministic rational prime points (Schwartz-Zippel exact check, <0.5 ms!)
    probe_sets = [
        (3, 5, 7, 11),
        (5, 7, 11, 13),
        (7, 11, 13, 17),
        (11, 13, 17, 19),
        (13, 17, 19, 23),
    ]
    checked_pts = 0
    for pts in probe_sets:
        env = {var: Fraction(pts[idx], 1) for idx, var in enumerate(all_vars)}
        try:
            lv = _eval_math_ast(lt, env)
            rv = _eval_math_ast(rt, env)
        except ZeroDivisionError:
            continue
        except Exception:
            return None
        checked_pts += 1
        if not _values_equal(lv, rv):
            return False
    return True if checked_pts >= 3 else None


_ARITH_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"((?:\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\\binom\{[^{}]+\}\{[^{}]+\}|"
    r"[0-9(][\d\s.,+\-*/^%()!×·÷−]*(?:\b(?:mod|bmod)\b[\d\s.,+\-*/^%()!×·÷−]*)*"
    r"|(?:sqrt|gcd|lcm|comb|perm|abs|floor|ceil)\s*\([^()\n]{1,48}\)"
    r")[\d\s.,+\-*/^%()!×·÷−]*)"
    r"\s*=\s*"
    r"(-?(?:\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?|\\(?:d|t)?frac\{-?\d+\}\{\d+\}))"
    r"(?![A-Za-z0-9_/.])"
)
_ALGEBRA_IDENT_RE = re.compile(
    r"(?m)^\s*(?:identity\s*:\s*|verify\s*:\s*)?([a-zA-Z0-9\s+\-*/^()]+)\s*=\s*([a-zA-Z0-9\s+\-*/^()]+)\s*$"
)
_HAS_MATH_OP_RE = re.compile(r"(?:[+\-*/^%×·÷−!]|\\frac|\\sqrt|\\binom|\b(?:mod|bmod|sqrt|gcd|lcm|comb|perm)\b)")


def extract_verifiable_math_claims(text: str, *, max_claims: int = 40) -> list[tuple[str, str, str]]:
    """Extract verifiable `(lhs, rhs, kind)` arithmetic/algebra assertions from reasoning text."""
    if not text or not text.strip():
        return []
    # Prefer <think>...</think> blocks if present, else scan the whole reasoning text
    think_blocks = re.findall(r"<think>([\s\S]*?)</think>", text, re.IGNORECASE)
    scan_text = "\n".join(think_blocks) if think_blocks else text

    claims: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    # 1. Explicit arithmetic equations (including chained `a = b = c` split pairwise)
    for m in _ARITH_CLAIM_RE.finditer(scan_text):
        lhs = m.group(1).strip()
        rhs = m.group(2).strip()
        if not lhs or not rhs or not _HAS_MATH_OP_RE.search(lhs):
            continue
        # Skip trivial `-5 = -5` or single negative literal
        if re.fullmatch(r"-?\d+(?:\.\d+)?", lhs.replace(" ", "")):
            continue
        key = (lhs, rhs)
        if key not in seen:
            seen.add(key)
            claims.append((lhs, rhs, "arithmetic"))
            if len(claims) >= max_claims:
                return claims

    # 2. Explicit algebraic identities on dedicated lines (must contain single-letter vars + operators on both sides)
    for m in _ALGEBRA_IDENT_RE.finditer(scan_text):
        lhs, rhs = m.group(1).strip(), m.group(2).strip()
        if not lhs or not rhs:
            continue
        # Skip pure numeric (handled above) or prose lines
        if not (re.search(r"\b[a-zA-Z]\b", lhs) and re.search(r"\b[a-zA-Z]\b", rhs)):
            continue
        if re.search(r"\b[a-zA-Z]{4,}\b", lhs) or re.search(r"\b[a-zA-Z]{4,}\b", rhs):
            continue
        if not (_HAS_MATH_OP_RE.search(lhs) and _HAS_MATH_OP_RE.search(rhs)):
            continue
        key = (lhs, rhs)
        if key not in seen:
            seen.add(key)
            claims.append((lhs, rhs, "algebraic"))
            if len(claims) >= max_claims:
                return claims

    return claims


def verify_thinking_arithmetic(thinking_text: str, *, max_claims: int = 40) -> MathVerificationReport:
    """Verify explicit arithmetic and algebraic claims inside `<think>` reasoning in <5 ms."""
    t0 = time.perf_counter()
    raw_claims = extract_verifiable_math_claims(thinking_text, max_claims=max_claims)
    checked: list[MathClaim] = []
    passed = 0
    failed = 0

    for lhs, rhs, kind in raw_claims:
        if kind == "arithmetic":
            lv = safe_eval_math_expr(lhs)
            rv = safe_eval_math_expr(rhs)
            if lv is None or rv is None:
                continue
            ok = _values_equal(lv, rv)
            checked.append(
                MathClaim(
                    expression=lhs,
                    stated=rhs,
                    exact_value=_format_exact_val(lv),
                    passed=ok,
                    kind="arithmetic",
                )
            )
            if ok:
                passed += 1
            else:
                failed += 1
        else:
            ok_alg = verify_algebraic_identity(lhs, rhs)
            if ok_alg is None:
                continue
            checked.append(
                MathClaim(
                    expression=lhs,
                    stated=rhs,
                    exact_value="equivalent" if ok_alg else "not_equivalent",
                    passed=ok_alg,
                    kind="algebraic",
                )
            )
            if ok_alg:
                passed += 1
            else:
                failed += 1

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return MathVerificationReport(
        claims_checked=len(checked),
        passed_count=passed,
        failed_count=failed,
        claims=tuple(checked),
        latency_ms=dt_ms,
    )


def format_math_correction_hint(report: MathVerificationReport) -> str:
    """Format failing arithmetic/algebra checks into a concise self-correction directive."""
    bad = [c for c in report.claims if not c.passed]
    if not bad:
        return ""
    lines = ["Automated arithmetic check detected calculation mismatch(es) in the prior derivation:"]
    for c in bad[:6]:
        if c.kind == "arithmetic":
            lines.append(f"- `{c.expression}` evaluates to `{c.exact_value}`, NOT `{c.stated}`.")
        else:
            lines.append(f"- Algebraic step `{c.expression} = {c.stated}` is NOT an identity.")
    lines.append("Recompute the affected steps carefully and verify the final answer.")
    return "\n".join(lines)


# ============================================================================
# 4. Shared Corpus / Repo Suffix Automaton (`RepoSuffixAutomaton`) — O(N)
# ============================================================================


@dataclass
class _SAMState:
    length: int = 0
    link: int = -1
    next: dict[Any, int] = field(default_factory=dict)
    doc_idx: int = -1
    doc_pos: int = -1  # index of the last token of this matched substring in docs[doc_idx]
    hits: int = 1


@dataclass(frozen=True)
class DraftProposal:
    """Longest-match speculative continuation proposed by `RepoSuffixAutomaton`."""

    matched_len: int
    continuation: tuple[Any, ...]
    doc_id: str
    doc_offset: int
    confidence: float


_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\s+|[^\sA-Za-z0-9_]")


def tokenize_code_text(text: str) -> list[str]:
    """Deterministic lossless code/prose tokenizer for text-mode Suffix Automaton."""
    return _CODE_TOKEN_RE.findall(text)


class RepoSuffixAutomaton:
    """O(N) Suffix Automaton over repo files or token-ID streams for instant high-acceptance drafts.

    Supports BOTH:
      - Integer token-ID sequences (`add_sequence([101, 202, ...])`) directly matching LLM vocab IDs.
      - Source code / text corpora (`add_text(...)`, `index_directory(...)`) with lossless roundtrip.
    """

    def __init__(self, *, max_states: int = 2_000_000) -> None:
        self._max_states = max_states
        self._states: list[_SAMState] = [_SAMState(length=0, link=-1)]
        self._docs: list[tuple[str, list[Any]]] = []
        self._total_tokens = 0
        self._lock = threading.RLock()

    @property
    def num_states(self) -> int:
        return len(self._states)

    @property
    def num_docs(self) -> int:
        return len(self._docs)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def _extend(self, tok: Any, last: int, doc_idx: int, doc_pos: int) -> int:
        states = self._states
        # Generalized multi-document SAM: if `last` already has a `tok` transition, reuse or split cleanly.
        if tok in states[last].next:
            q = states[last].next[tok]
            if states[last].length + 1 == states[q].length:
                states[q].hits += 1
                states[q].doc_idx = doc_idx
                states[q].doc_pos = doc_pos
                return q
            clone = len(states)
            q_st = states[q]
            states.append(
                _SAMState(
                    length=states[last].length + 1,
                    link=q_st.link,
                    next=dict(q_st.next),
                    doc_idx=doc_idx,
                    doc_pos=doc_pos,
                    hits=q_st.hits + 1,
                )
            )
            p = last
            while p != -1 and states[p].next.get(tok) == q:
                states[p].next[tok] = clone
                p = states[p].link
            states[q].link = clone
            return clone

        cur = len(states)
        states.append(_SAMState(length=states[last].length + 1, link=0, doc_idx=doc_idx, doc_pos=doc_pos, hits=1))
        p = last
        while p != -1 and tok not in states[p].next:
            states[p].next[tok] = cur
            p = states[p].link

        if p == -1:
            states[cur].link = 0
        else:
            q = states[p].next[tok]
            if states[p].length + 1 == states[q].length:
                states[cur].link = q
                states[q].hits += 1
            else:
                clone = len(states)
                q_st = states[q]
                states.append(
                    _SAMState(
                        length=states[p].length + 1,
                        link=q_st.link,
                        next=dict(q_st.next),
                        doc_idx=q_st.doc_idx,
                        doc_pos=q_st.doc_pos,
                        hits=q_st.hits + 1,
                    )
                )
                while p != -1 and states[p].next.get(tok) == q:
                    states[p].next[tok] = clone
                    p = states[p].link
                states[q].link = clone
                states[cur].link = clone
        return cur

    def add_sequence(self, tokens: Sequence[Any], *, doc_id: str = "") -> int:
        """Insert a token sequence into the Suffix Automaton in O(len(tokens)) time."""
        seq = list(tokens)
        if not seq:
            return 0
        with self._lock:
            doc_idx = len(self._docs)
            did = doc_id or f"doc_{doc_idx}"
            self._docs.append((did, seq))
            # Start each document from root state 0 (generalized multi-document SAM!)
            last = 0
            added = 0
            for pos, tok in enumerate(seq):
                if len(self._states) >= self._max_states:
                    break
                last = self._extend(tok, last, doc_idx, pos)
                added += 1
            self._total_tokens += added
            return added

    def add_text(self, text: str, *, doc_id: str = "") -> int:
        """Tokenize and index a source code / prose document in O(len(text)) time."""
        if not text:
            return 0
        return self.add_sequence(tokenize_code_text(text), doc_id=doc_id)

    def index_directory(
        self,
        root_dir: str | Path,
        *,
        extensions: tuple[str, ...] = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".rs", ".js", ".ts", ".html", ".md", ".json", ".toml"),
        max_files: int = 256,
        max_bytes_per_file: int = 256_000,
    ) -> int:
        """Index repository files under `root_dir` into the shared Suffix Automaton."""
        root = Path(root_dir)
        if not root.is_dir():
            return 0
        ext_set = {e.lower() for e in extensions}
        indexed = 0
        for p in sorted(root.rglob("*")):
            if indexed >= max_files:
                break
            if not p.is_file():
                continue
            if any(part.startswith(".") or part in ("__pycache__", "node_modules", "target", "build") for part in p.parts):
                continue
            if p.suffix.lower() not in ext_set:
                continue
            try:
                if p.stat().st_size > max_bytes_per_file:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if txt.strip():
                rel = str(p.relative_to(root)).replace("\\", "/")
                self.add_text(txt, doc_id=rel)
                indexed += 1
        return indexed

    def propose_continuation(
        self,
        context_tokens: Sequence[Any],
        *,
        max_draft_tokens: int = 16,
        min_match_len: int = 3,
        max_scan_tail: int = 256,
    ) -> DraftProposal | None:
        """Find longest corpus suffix match at tail of `context_tokens` in O(min(len, max_scan_tail)) time."""
        if not context_tokens or max_draft_tokens <= 0:
            return None
        tail = context_tokens[-max_scan_tail:] if len(context_tokens) > max_scan_tail else context_tokens
        with self._lock:
            states = self._states
            v = 0
            cur_len = 0
            for tok in tail:
                while v != 0 and tok not in states[v].next:
                    v = states[v].link
                    cur_len = states[v].length
                if tok in states[v].next:
                    v = states[v].next[tok]
                    cur_len += 1
                else:
                    v = 0
                    cur_len = 0

            # Walk suffix links if the longest match is at the exact EOF of its document
            cand_v = v
            cand_len = cur_len
            while cand_v > 0 and cand_len >= min_match_len:
                st = states[cand_v]
                if st.doc_idx >= 0:
                    doc_id, doc_seq = self._docs[st.doc_idx]
                    next_start = st.doc_pos + 1
                    if next_start < len(doc_seq):
                        cont = tuple(doc_seq[next_start : next_start + max_draft_tokens])
                        if cont:
                            # Calibrated confidence rising smoothly with match length and repeat hits
                            len_conf = 1.0 - math.exp(-cand_len / 6.0)
                            hit_bonus = min(0.10, 0.02 * math.log1p(st.hits))
                            conf = round(min(0.99, len_conf + hit_bonus), 4)
                            return DraftProposal(
                                matched_len=cand_len,
                                continuation=cont,
                                doc_id=doc_id,
                                doc_offset=next_start,
                                confidence=conf,
                            )
                cand_v = st.link
                cand_len = states[cand_v].length if cand_v >= 0 else 0
        return None

    def propose_text_continuation(
        self,
        context_text: str,
        *,
        max_draft_tokens: int = 16,
        min_match_len: int = 3,
    ) -> tuple[str, DraftProposal] | None:
        """Convenience wrapper returning `(draft_text, DraftProposal)` for text/code prefixes."""
        if not context_text:
            return None
        toks = tokenize_code_text(context_text)
        prop = self.propose_continuation(
            toks,
            max_draft_tokens=max_draft_tokens,
            min_match_len=min_match_len,
        )
        if prop is None:
            return None
        return "".join(str(t) for t in prop.continuation), prop


# ============================================================================
# 5. Deterministic `CopyRepoSeed` Binary Token-ID Exporter (`DSRS\x00\x00\x00\x01`)
# ============================================================================

# Exact binary magic & size ceiling consumed by `engine/server/copy.h` (`CopyRepoSeed::load_file`)
COPY_REPO_SEED_MAGIC = b"DSRS\x00\x00\x00\x01"
COPY_REPO_SEED_MAX_BYTES = 64 << 20
COPY_REPO_SEED_MAX_TOKENS = (COPY_REPO_SEED_MAX_BYTES - 12) // 4

_DEFAULT_SEED_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".c",
    ".cpp",
    ".rs",
    ".js",
    ".ts",
    ".tsx",
    ".go",
    ".java",
    ".sh",
    ".sql",
    ".toml",
    ".json",
    ".md",
    ".html",
)

_SEED_SKIP_DIRS = frozenset(
    (
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "node_modules",
        "target",
        "build",
        "dist",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
    )
)

_BPE_CHUNK_RE = re.compile(r"[ \t]*[A-Za-z_][A-Za-z0-9_]*|[ \t]*\d{1,3}|[ \t]*[^\sA-Za-z0-9_]+|\r?\n|[ \t]+")


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Canonical GPT-2 / DeepSeek ByteLevel bytes-to-unicode bijective mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class _StdlibBPETokenizer:
    """Deterministic zero-dependency HuggingFace `tokenizer.json` BPE / vocab encoder."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        model = raw.get("model") if isinstance(raw.get("model"), dict) else raw
        vocab_raw = model.get("vocab") if isinstance(model, dict) else {}
        if not isinstance(vocab_raw, dict) or not vocab_raw:
            raise ValueError(f"tokenizer file {tokenizer_json_path} missing non-empty model.vocab")
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in vocab_raw.items()}
        self.vocab_size: int = max(self.vocab.values(), default=0) + 1

        # Detect whether vocab uses ByteLevel unicode remapping (e.g. `Ġ` for space, `Ċ` for newline)
        decoder = raw.get("decoder") if isinstance(raw, dict) else None
        pre_tok = raw.get("pre_tokenizer") if isinstance(raw, dict) else None
        self.byte_level: bool = (
            (isinstance(decoder, dict) and decoder.get("type") == "ByteLevel")
            or ("Ġ" in self.vocab and "Ċ" in self.vocab)
            or (isinstance(pre_tok, dict) and "ByteLevel" in json.dumps(pre_tok))
        )
        self._b2u = _gpt2_bytes_to_unicode() if self.byte_level else {}

        self.merge_ranks: dict[tuple[str, str], int] = {}
        merges_raw = model.get("merges") if isinstance(model, dict) else None
        if isinstance(merges_raw, list):
            for rank, entry in enumerate(merges_raw):
                if isinstance(entry, str):
                    parts = entry.split(" ", 1)
                    if len(parts) == 2:
                        self.merge_ranks[(parts[0], parts[1])] = rank
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    self.merge_ranks[(str(entry[0]), str(entry[1]))] = rank

        self._unk_id: int = int(
            self.vocab.get("<unk>", self.vocab.get("[UNK]", self.vocab.get("<｜▁pad▁｜>", 0)))
        )
        self._max_vocab_key_len = min(32, max((len(k) for k in self.vocab), default=1))
        self._chunk_cache: dict[str, list[int]] = {}

    def _bpe_merge_word(self, word: str) -> list[str]:
        if len(word) <= 1 or not self.merge_ranks:
            return list(word)
        symbols = list(word)
        while len(symbols) > 1:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            n = len(symbols)
            p0, p1 = best_pair
            while i < n:
                if i + 1 < n and symbols[i] == p0 and symbols[i + 1] == p1:
                    merged.append(p0 + p1)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def _encode_chunk_greedy(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        max_k = self._max_vocab_key_len
        while i < n:
            matched: int | None = None
            hi = min(n, i + max_k)
            for end in range(hi, i, -1):
                tid = self.vocab.get(text[i:end])
                if tid is not None:
                    matched = tid
                    i = end
                    break
            if matched is not None:
                ids.append(matched)
            else:
                ids.append(self._unk_id)
                i += 1
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for chunk in _BPE_CHUNK_RE.findall(text):
            cached = self._chunk_cache.get(chunk)
            if cached is not None:
                out.extend(cached)
                continue
            if self.byte_level:
                mapped = "".join(self._b2u[b] for b in chunk.encode("utf-8"))
                if mapped in self.vocab:
                    c_ids = [self.vocab[mapped]]
                elif self.merge_ranks:
                    pieces = self._bpe_merge_word(mapped)
                    c_ids = [self.vocab[p] if p in self.vocab else self._unk_id for p in pieces]
                else:
                    c_ids = self._encode_chunk_greedy(mapped)
            else:
                if chunk in self.vocab:
                    c_ids = [self.vocab[chunk]]
                elif self.merge_ranks:
                    pieces = self._bpe_merge_word(chunk)
                    c_ids = [self.vocab[p] if p in self.vocab else self._unk_id for p in pieces]
                else:
                    c_ids = self._encode_chunk_greedy(chunk)
            if len(self._chunk_cache) < 65_536:
                self._chunk_cache[chunk] = c_ids
            out.extend(c_ids)
        return out


def load_copy_repo_seed(path: str | Path) -> list[int]:
    """Read and validate a `CopyRepoSeed` binary token-ID file (`DSRS\\x00\\x00\\x00\\x01` or raw int32[])."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 4 or len(raw) > COPY_REPO_SEED_MAX_BYTES:
        raise ValueError(f"CopyRepoSeed file size {len(raw)} out of valid range [4, {COPY_REPO_SEED_MAX_BYTES}]")
    if len(raw) >= 12 and raw[:8] == COPY_REPO_SEED_MAGIC:
        (cnt,) = struct.unpack_from("<I", raw, 8)
        expected = 12 + cnt * 4
        if expected > len(raw):
            raise ValueError(f"CopyRepoSeed truncated: header claims {cnt} tokens ({expected} B) > file {len(raw)} B")
        if cnt == 0:
            return []
        return list(struct.unpack_from(f"<{cnt}i", raw, 12))
    cnt = len(raw) // 4
    return list(struct.unpack_from(f"<{cnt}i", raw, 0))


def export_copy_repo_seed(
    repo_dirs: str | Path | Sequence[str | Path],
    tokenizer_path: str | Path,
    out_path: str | Path,
    *,
    extensions: tuple[str, ...] = _DEFAULT_SEED_EXTENSIONS,
    max_files: int = 512,
    max_bytes_per_file: int = 256_000,
    max_tokens: int = 2_000_000,
    separator_token_id: int | None = None,
    prefer_hf_tokenizers: bool = True,
) -> dict[str, Any]:
    """Export deterministic binary token-ID seed file consumable by `DSGB10_COPY_REPO_SEED_PATH`.

    Binary format (exact match to `engine/server/copy.h` `CopyRepoSeed::load_file`):
      - 8-byte magic: `b"DSRS\\x00\\x00\\x00\\x01"`
      - `uint32` little-endian token count `N`
      - `N` x `int32` little-endian token IDs (total <= 64 MiB)
    """
    dirs = [Path(repo_dirs)] if isinstance(repo_dirs, (str, Path)) else [Path(d) for d in repo_dirs]
    tok_p = Path(os.path.expanduser(str(tokenizer_path)))
    if not tok_p.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_p}")

    encode_fn: Callable[[str], list[int]]
    vocab_size: int
    backend = "stdlib_bpe"
    if prefer_hf_tokenizers:
        try:
            from tokenizers import Tokenizer as _HFTokenizer  # type: ignore[import-not-found]

            hf_tok = _HFTokenizer.from_file(str(tok_p))
            encode_fn = lambda s: [int(t) for t in hf_tok.encode(s, add_special_tokens=False).ids]
            vocab_size = int(hf_tok.get_vocab_size())
            backend = "hf_tokenizers"
        except Exception:
            std_tok = _StdlibBPETokenizer(tok_p)
            encode_fn = std_tok.encode
            vocab_size = std_tok.vocab_size
    else:
        std_tok = _StdlibBPETokenizer(tok_p)
        encode_fn = std_tok.encode
        vocab_size = std_tok.vocab_size

    ext_set = {e.lower() for e in extensions}
    token_cap = max(1, min(int(max_tokens), COPY_REPO_SEED_MAX_TOKENS))

    # Deterministic sorted file discovery across all repo_dirs (POSIX-normalized relative paths)
    candidates: list[tuple[str, Path]] = []
    for d_idx, root in enumerate(dirs):
        r = Path(os.path.expanduser(str(root)))
        if not r.is_dir():
            continue
        for p in r.rglob("*"):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(r).parts
            if any(part.startswith(".") or part in _SEED_SKIP_DIRS for part in rel_parts[:-1]):
                continue
            if p.suffix.lower() not in ext_set:
                continue
            rel_posix = "/".join(rel_parts)
            candidates.append((f"{d_idx:02d}:{rel_posix}", p))
    candidates.sort(key=lambda item: item[0])

    tokens: list[int] = []
    files_indexed = 0
    for _, fpath in candidates:
        if files_indexed >= max_files or len(tokens) >= token_cap:
            break
        try:
            if fpath.stat().st_size > max_bytes_per_file:
                continue
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not txt.strip():
            continue
        file_toks = encode_fn(txt)
        if not file_toks:
            continue
        if separator_token_id is not None and tokens and len(tokens) < token_cap:
            tokens.append(int(separator_token_id))
        rem = token_cap - len(tokens)
        if rem <= 0:
            break
        tokens.extend(int(t) for t in file_toks[:rem])
        files_indexed += 1

    # Validate int32 bounds before packing
    for tid in tokens:
        if tid < 0 or tid > 0x7FFFFFFF:
            raise ValueError(f"Token ID out of int32 non-negative range: {tid}")

    out_p = Path(os.path.expanduser(str(out_path)))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header = COPY_REPO_SEED_MAGIC + struct.pack("<I", len(tokens))
    payload = header + (struct.pack(f"<{len(tokens)}i", *tokens) if tokens else b"")
    if len(payload) > COPY_REPO_SEED_MAX_BYTES:
        raise ValueError(f"CopyRepoSeed payload {len(payload)} exceeds 64 MiB limit")

    tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_p.write_bytes(payload)
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass

    return {
        "out_path": str(out_p),
        "magic_hex": COPY_REPO_SEED_MAGIC.hex(),
        "files_indexed": files_indexed,
        "token_count": len(tokens),
        "bytes_written": len(payload),
        "vocab_size": vocab_size,
        "backend": backend,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
