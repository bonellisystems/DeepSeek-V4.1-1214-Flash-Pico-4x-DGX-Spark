#!/usr/bin/env python3
"""Wave 5 KL Drift Bisect & Per-Layer MXFP4 Sensitivity Audit Tool (Stdlib Only).

Diagnoses the Wave 4 Pure-FP8 KL drift jump (`0.000556 -> 0.006181` mean prefix KL vs Wave 1F
golden baseline) and sweeps per-layer MXFP4 quantization sensitivity (`DEC_FP8_LAYERS` +
`DEC_HADAMARD`) across all 40 layers of `DeepSeek-V4.1-Flash-1214` so we can select the exact
Pareto-optimal Wave 5 launch flags in minutes!

Supported Flags Audited:
  - Prefill flags: `PF_MOE_AT`, `PF_DP`, `PF_ATTN32`, `PF_DENSE_FP4`, `PF_MOE_FP4`, `PF_MOE_BF16RS`
  - Decode / quantization flags: `DEC_FP4`, `DEC_FP8_LAYERS`, `DEC_HADAMARD`, `OEA`

Subcommands:
  1. `plan-bisect`: Emit leave-one-out + binary-bisect flag sweep matrix (`--setenv` lines + JSON).
  2. `plan-layers`: Emit coarse 4-layer block & fine per-layer `DEC_FP8_LAYERS` + `DEC_HADAMARD` sweep.
  3. `analyze`:     Compare recorded trial JSONs against golden baseline (`kl_vs_gold.json`),
                    outputting a ranked sensitivity table `(flag/layer -> KL impact, speed impact)`,
                    worst-offending prompt breakdown, Pareto frontier, and recommended Wave 5 flags!
  4. `probe`:       Run a single live KL + quick decode-speed probe against a running OpenAI endpoint
                    using the exact 8 prompts & `approx_kl` metric from `kl_parity_gate.py`
                    (NEVER restarts the cluster!).

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence
import urllib.request

# Exact 8 canonical prompts matching `~/ds1214/kl_parity_gate.py`
KL_AUDIT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("math_modular", "Compute 7^123 mod 101 step by step and end with the integer answer."),
    ("code_dijkstra", "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq."),
    ("code_rust", "Write a small Rust function implementing binary search on a sorted slice `&[i32]`."),
    ("json_struct", "Return a compact JSON object with keys `name`, `primes` (first 8 primes), and `sum`."),
    ("reasoning_logic", "Three boxes are labeled Apples, Oranges, and Mixed; all labels are wrong. You pick one fruit from Mixed and get an apple. Deduce every box's true contents concisely."),
    ("systems_cuda", "Explain in 4 sentences why warp-level reductions use `__shfl_down_sync` instead of shared memory on modern NVIDIA GPUs."),
    ("sql_query", "Write a SQL query finding the top 3 customers by total spend in 2026 from tables `customers(id, name)` and `orders(id, customer_id, amount, order_date)`."),
    ("prose_physics", "Explain the physical difference between group velocity and phase velocity in a dispersive wave medium in one concise paragraph."),
)


@dataclass(frozen=True)
class FlagSpec:
    short_name: str
    env_var: str
    category: str  # "prefill" | "decode" | "routing"
    golden_value: str
    wave4_value: str
    candidates: tuple[str, ...]
    description: str


# Exact 10 Wave 5 KL-sensitivity audit flags
FLAG_CATALOG: dict[str, FlagSpec] = {
    "PF_MOE_AT": FlagSpec(
        short_name="PF_MOE_AT",
        env_var="DSGB10_PF_MOE_AT",
        category="prefill",
        golden_value="0",
        wave4_value="10",
        candidates=("0", "8", "10", "20", "40"),
        description="L2-resident atomic strip MoE combine + RS during prefill",
    ),
    "PF_DP": FlagSpec(
        short_name="PF_DP",
        env_var="DSGB10_PF_DP",
        category="prefill",
        golden_value="0",
        wave4_value="1",
        candidates=("0", "1"),
        description="Row-sharded DP=4 64-head encoder attention on layers 0..19",
    ),
    "PF_ATTN32": FlagSpec(
        short_name="PF_ATTN32",
        env_var="DSGB10_PF_ATTN32",
        category="prefill",
        golden_value="0",
        wave4_value="3",
        candidates=("0", "1", "3"),
        description="32-head fused DP sparse attention (1=FP8, 3=NVFP4 sparse QK)",
    ),
    "PF_DENSE_FP4": FlagSpec(
        short_name="PF_DENSE_FP4",
        env_var="DSGB10_PF_DENSE_FP4",
        category="prefill",
        golden_value="0",
        wave4_value="12",
        candidates=("0", "4", "8", "12", "15"),
        description="MXFP4 prefill dense projections bitmask (1=wqb, 2=woa, 4=wob, 8=sh)",
    ),
    "PF_MOE_FP4": FlagSpec(
        short_name="PF_MOE_FP4",
        env_var="DSGB10_PF_MOE_FP4",
        category="prefill",
        golden_value="0",
        wave4_value="1",
        candidates=("0", "1"),
        description="488-TFLOPS MXFP4 x MXFP4 MoE prefill GEMMs + half-size MXFP4 agF",
    ),
    "PF_MOE_BF16RS": FlagSpec(
        short_name="PF_MOE_BF16RS",
        env_var="DSGB10_PF_MOE_BF16RS",
        category="prefill",
        golden_value="0",
        wave4_value="1",
        candidates=("0", "1"),
        description="BF16 wire format in prefill MoE strip/combine ReduceScatter",
    ),
    "DEC_FP4": FlagSpec(
        short_name="DEC_FP4",
        env_var="DSGB10_DEC_FP4",
        category="decode",
        golden_value="0",
        wave4_value="15",
        candidates=("0", "1", "3", "7", "15"),
        description="Decode-only L3 MXFP4 weights bitmask (1=sh, 2=wob, 4=woa, 8=wqb)",
    ),
    "DEC_FP8_LAYERS": FlagSpec(
        short_name="DEC_FP8_LAYERS",
        env_var="DSGB10_DEC_FP8_LAYERS",
        category="decode",
        golden_value="0..39",
        wave4_value="0,1,39",
        candidates=("0..39", "0,1,39", "0,1,2,38,39", "0,1,2,3,37,38,39"),
        description="Layer list kept in pure FP8 during decode when DEC_FP4>0",
    ),
    "DEC_HADAMARD": FlagSpec(
        short_name="DEC_HADAMARD",
        env_var="DSGB10_DEC_HADAMARD",
        category="decode",
        golden_value="0",
        wave4_value="0",
        candidates=("0", "1"),
        description="Online Walsh-Hadamard rotation before MXFP4 quantization to crush outliers",
    ),
    "OEA": FlagSpec(
        short_name="OEA",
        env_var="DSGB10_OEA",
        category="routing",
        golden_value="",
        wave4_value="",
        candidates=("", "4,12,9", "2,24,9"),
        description="Batch-aware expert re-routing (K0,KP,MINROWS; lossy when active)",
    ),
}

PURE_FP8_BISECT_FLAGS: tuple[str, ...] = (
    "PF_MOE_AT",
    "PF_DP",
    "PF_ATTN32",
    "PF_DENSE_FP4",
    "PF_MOE_FP4",
    "PF_MOE_BF16RS",
)


@dataclass(frozen=True)
class AuditTrialSpec:
    trial_id: str
    group: str  # "baseline" | "pure_fp8_bisect" | "decode_quant" | "layer_sweep" | "oea"
    target_flag: str
    target_value: str
    env_overrides: dict[str, str]
    notes: str = ""

    def format_setenv_args(self) -> str:
        parts = [f"--setenv {k}={v}" for k, v in sorted(self.env_overrides.items())]
        return " ".join(parts)


@dataclass(frozen=True)
class TrialMeasurement:
    trial_id: str
    target_flag: str
    target_value: str
    mean_prefix_kl: float
    max_prefix_kl: float
    token_match_rate: float
    exact_texts: str
    first_token_exact: str
    mean_abs_lp_diff: float
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None
    worst_prompt: str = ""
    worst_prompt_kl: float = 0.0
    env_overrides: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SensitivityRow:
    trial_id: str
    target_flag: str
    target_value: str
    mean_prefix_kl: float
    delta_kl_vs_gold: float
    delta_kl_vs_pure_fp8: float | None
    token_match_rate: float
    exact_texts: str
    decode_tok_s: float | None
    prefill_tok_s: float | None
    speed_delta_pct: float | None
    kl_per_pct_speed: float | None
    worst_prompt: str
    pareto_optimal: bool = False
    verdict: str = ""


# ============================================================================
# 1. Exact KL Computation (Matches `kl_parity_gate.py`)
# ============================================================================


def approx_kl(gold_top: dict[str, float], cand_top: dict[str, float]) -> float:
    """KL(P_gold || P_cand) over gold top-k support using true top-k tail bound."""
    keys = list(gold_top.keys())
    if not keys:
        return 0.0
    g_raw = [math.exp(gold_top[k]) for k in keys]
    g_sum = sum(g_raw) or 1.0
    g_p = [v / g_sum for v in g_raw]
    tail_lp = (min(cand_top.values()) - 0.25) if cand_top else -10.0
    c_raw = [math.exp(cand_top.get(k, tail_lp)) for k in keys]
    c_sum = sum(c_raw) or 1e-12
    c_p = [max(v / c_sum, 1e-12) for v in c_raw]
    return max(0.0, sum(gp * math.log(max(gp, 1e-12) / cp) for gp, cp in zip(g_p, c_p)))


def compare_prompts_against_gold(
    gold_prompts: dict[str, Any],
    cand_prompts: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact summary + per-prompt KL parity metrics against `gold_logprobs.json`."""
    total_toks = 0
    exact_toks = 0
    exact_texts = 0
    first_tok_exact = 0
    kls: list[float] = []
    lp_diffs: list[float] = []
    per_prompt: dict[str, Any] = {}

    for name, g in gold_prompts.items():
        if name not in cand_prompts:
            continue
        c = cand_prompts[name]
        gt = g.get("tokens") or []
        ct = c.get("tokens") or []
        n = min(len(gt), len(ct))
        matches = sum(1 for i in range(n) if gt[i]["token"] == ct[i]["token"])
        first_div = next((i for i in range(n) if gt[i]["token"] != ct[i]["token"]), n)
        if n > 0 and gt[0]["token"] == ct[0]["token"]:
            first_tok_exact += 1
        p_kls: list[float] = []
        p_lpd: list[float] = []
        for i in range(min(first_div + 1, n)):
            p_kls.append(approx_kl(gt[i].get("top") or {}, ct[i].get("top") or {}))
            p_lpd.append(abs(float(gt[i]["logprob"]) - float(ct[i]["logprob"])))
        kls.extend(p_kls)
        lp_diffs.extend(p_lpd)
        total_toks += n
        exact_toks += matches
        text_match = g.get("content", "") == c.get("content", "")
        exact_texts += int(text_match)
        per_prompt[name] = {
            "exact_text": text_match,
            "first_div_pos": first_div,
            "prefix_match": f"{first_div}/{n}",
            "mean_kl": round(sum(p_kls) / max(len(p_kls), 1), 6),
            "max_lp_diff": round(max(p_lpd) if p_lpd else 0.0, 5),
        }

    summary = {
        "exact_texts": f"{exact_texts}/{len(per_prompt)}",
        "first_token_exact": f"{first_tok_exact}/{len(per_prompt)}",
        "token_match_rate": round(exact_toks / max(total_toks, 1), 4),
        "mean_prefix_kl": round(sum(kls) / max(len(kls), 1), 6),
        "max_prefix_kl": round(max(kls) if kls else 0.0, 6),
        "mean_abs_lp_diff": round(sum(lp_diffs) / max(len(lp_diffs), 1), 5),
    }
    return {"summary": summary, "per_prompt": per_prompt}


# ============================================================================
# 2. Bisect & Per-Layer MXFP4 Sensitivity Plan Builders
# ============================================================================


def build_bisect_plan(
    *,
    mode: str = "leave-one-out",
    include_decode_flags: bool = True,
) -> list[AuditTrialSpec]:
    """Generate minimal flag trials to bisect the Wave 4 Pure-FP8 `0.000556 -> 0.006181` KL jump.

    Modes:
      - `leave-one-out`: Starts from Wave 4 Pure-FP8 config (`DEC_FP4=0`) and disables each
        prefill flag one at a time, PLUS binary group splits (prefill-FP4 vs prefill-attn/RS).
      - `add-one-in`: Starts from Wave 1F golden pure-FP8 baseline and enables one flag at a time.
    """
    trials: list[AuditTrialSpec] = []

    w4_pure_fp8 = {
        "DSGB10_DEC_FP4": "0",
        "DSGB10_PF_MOE_AT": "10",
        "DSGB10_PF_DP": "1",
        "DSGB10_PF_ATTN32": "3",
        "DSGB10_PF_DENSE_FP4": "12",
        "DSGB10_PF_MOE_FP4": "1",
        "DSGB10_PF_MOE_BF16RS": "1",
        "DSGB10_DEC_HADAMARD": "0",
        "DSGB10_OEA": "",
    }
    w1f_golden = {
        "DSGB10_DEC_FP4": "0",
        "DSGB10_PF_MOE_AT": "0",
        "DSGB10_PF_DP": "0",
        "DSGB10_PF_ATTN32": "0",
        "DSGB10_PF_DENSE_FP4": "0",
        "DSGB10_PF_MOE_FP4": "0",
        "DSGB10_PF_MOE_BF16RS": "0",
        "DSGB10_DEC_HADAMARD": "0",
        "DSGB10_OEA": "",
    }

    trials.append(
        AuditTrialSpec(
            trial_id="base_golden_pure_fp8",
            group="baseline",
            target_flag="BASELINE",
            target_value="w1f_golden",
            env_overrides=dict(w1f_golden),
            notes="Reference pure-FP8 lossless baseline (target mean_prefix_kl ~= 0.000556)",
        )
    )
    trials.append(
        AuditTrialSpec(
            trial_id="base_w4_pure_fp8",
            group="baseline",
            target_flag="PURE_FP8_ALL",
            target_value="w4_all_pf_on",
            env_overrides=dict(w4_pure_fp8),
            notes="Wave 4 Pure-FP8 anchor (measured mean_prefix_kl = 0.006181)",
        )
    )

    if mode == "leave-one-out":
        # Fast binary split first: FP4 prefill group vs DP/AT/BF16RS group (2 trials isolate half!)
        fp4_off = dict(w4_pure_fp8)
        fp4_off["DSGB10_PF_ATTN32"] = "1"
        fp4_off["DSGB10_PF_DENSE_FP4"] = "0"
        fp4_off["DSGB10_PF_MOE_FP4"] = "0"
        trials.append(
            AuditTrialSpec(
                trial_id="bisect_group_pf_fp4_off",
                group="pure_fp8_bisect",
                target_flag="GROUP_PF_FP4",
                target_value="OFF",
                env_overrides=fp4_off,
                notes="Binary bisect half A: disable PF_DENSE_FP4 + PF_MOE_FP4 + downgrade PF_ATTN32=3->1",
            )
        )
        comm_off = dict(w4_pure_fp8)
        comm_off["DSGB10_PF_MOE_AT"] = "0"
        comm_off["DSGB10_PF_DP"] = "0"
        comm_off["DSGB10_PF_MOE_BF16RS"] = "0"
        trials.append(
            AuditTrialSpec(
                trial_id="bisect_group_pf_comm_off",
                group="pure_fp8_bisect",
                target_flag="GROUP_PF_COMM",
                target_value="OFF",
                env_overrides=comm_off,
                notes="Binary bisect half B: disable PF_MOE_AT + PF_DP + PF_MOE_BF16RS",
            )
        )
        # Leave-one-out per prefill flag
        for fname in PURE_FP8_BISECT_FLAGS:
            spec = FLAG_CATALOG[fname]
            ov = dict(w4_pure_fp8)
            ov[spec.env_var] = spec.golden_value
            trials.append(
                AuditTrialSpec(
                    trial_id=f"loo_{fname.lower()}_off",
                    group="pure_fp8_bisect",
                    target_flag=fname,
                    target_value=spec.golden_value,
                    env_overrides=ov,
                    notes=f"Leave-one-out: turn {fname} {spec.wave4_value} -> {spec.golden_value}",
                )
            )
            # Also test intermediate PF_ATTN32=1 (FP8 sparse attn without NVFP4 QK)
            if fname == "PF_ATTN32":
                ov_fp8 = dict(w4_pure_fp8)
                ov_fp8[spec.env_var] = "1"
                trials.append(
                    AuditTrialSpec(
                        trial_id="loo_pf_attn32_fp8",
                        group="pure_fp8_bisect",
                        target_flag=fname,
                        target_value="1",
                        env_overrides=ov_fp8,
                        notes="Test PF_ATTN32=1 (FP8 sparse QK) vs PF_ATTN32=3 (NVFP4 sparse QK)",
                    )
                )
    else:
        # Add-one-in from Wave 1F golden
        for fname in PURE_FP8_BISECT_FLAGS:
            spec = FLAG_CATALOG[fname]
            ov = dict(w1f_golden)
            ov[spec.env_var] = spec.wave4_value
            trials.append(
                AuditTrialSpec(
                    trial_id=f"aoi_{fname.lower()}_on",
                    group="pure_fp8_bisect",
                    target_flag=fname,
                    target_value=spec.wave4_value,
                    env_overrides=ov,
                    notes=f"Add-one-in: enable {fname}={spec.wave4_value} on golden baseline",
                )
            )

    if include_decode_flags:
        for mask in ("1", "3", "7", "15"):
            ov = dict(w4_pure_fp8)
            ov["DSGB10_DEC_FP4"] = mask
            ov["DSGB10_DEC_FP8_LAYERS"] = "0,1,39"
            trials.append(
                AuditTrialSpec(
                    trial_id=f"dec_fp4_mask_{mask}",
                    group="decode_quant",
                    target_flag="DEC_FP4",
                    target_value=mask,
                    env_overrides=ov,
                    notes=f"Decode MXFP4 bitmask={mask} with L0,1,39 protected",
                )
            )
        ov_had = dict(w4_pure_fp8)
        ov_had["DSGB10_DEC_FP4"] = "15"
        ov_had["DSGB10_DEC_FP8_LAYERS"] = "0,1,39"
        ov_had["DSGB10_DEC_HADAMARD"] = "1"
        trials.append(
            AuditTrialSpec(
                trial_id="dec_fp4_15_hadamard_on",
                group="decode_quant",
                target_flag="DEC_HADAMARD",
                target_value="1",
                env_overrides=ov_had,
                notes="Decode MXFP4=15 + online Walsh-Hadamard outlier rotation",
            )
        )
        for oea_val in ("4,12,9", "2,24,9"):
            ov_oea = dict(w4_pure_fp8)
            ov_oea["DSGB10_OEA"] = oea_val
            trials.append(
                AuditTrialSpec(
                    trial_id=f"oea_{oea_val.replace(',', '_')}",
                    group="oea",
                    target_flag="OEA",
                    target_value=oea_val,
                    env_overrides=ov_oea,
                    notes=f"Batch-aware OEA routing {oea_val} impact check",
                )
            )

    return trials


def build_layer_sweep_plan(
    *,
    num_layers: int = 40,
    block_size: int = 4,
    granularity: str = "blocks",
    with_hadamard: bool = True,
    protected_layers: tuple[int, ...] = (0, 1, 39),
) -> list[AuditTrialSpec]:
    """Build per-layer or block-wise MXFP4 KL sensitivity sweep over `DSGB10_DEC_FP8_LAYERS`.

    In each trial, `DEC_FP4=15` is active and ONLY the tested block/layer is switched from
    FP8 -> MXFP4 (or conversely promoted to FP8) so per-layer KL contribution is isolated cleanly!
    """
    trials: list[AuditTrialSpec] = []
    all_layers = list(range(num_layers))
    prot_set = set(protected_layers)
    base_env = {
        "DSGB10_DEC_FP4": "15",
        "DSGB10_DEC_HADAMARD": "0",
    }

    if granularity == "single":
        groups = [[L] for L in all_layers if L not in prot_set]
    else:
        step = max(1, int(block_size))
        groups = []
        for s in range(0, num_layers, step):
            blk = [L for L in range(s, min(num_layers, s + step)) if L not in prot_set]
            if blk:
                groups.append(blk)

    # Strategy: keep ALL OTHER layers in FP8, quantize ONLY `blk` to MXFP4 -> exact additive KL per block/layer!
    for blk in groups:
        blk_set = set(blk)
        fp8_layers = [str(L) for L in all_layers if L not in blk_set]
        label = f"L{blk[0]}" if len(blk) == 1 else f"L{blk[0]}_{blk[-1]}"
        ov = dict(base_env)
        ov["DSGB10_DEC_FP8_LAYERS"] = ",".join(fp8_layers)
        trials.append(
            AuditTrialSpec(
                trial_id=f"layer_mxfp4_{label}",
                group="layer_sweep",
                target_flag="DEC_FP8_LAYERS",
                target_value=f"quantize:{label}",
                env_overrides=ov,
                notes=f"Isolate MXFP4 KL contribution of {label} (all other layers kept FP8)",
            )
        )
        if with_hadamard:
            ov_h = dict(ov)
            ov_h["DSGB10_DEC_HADAMARD"] = "1"
            trials.append(
                AuditTrialSpec(
                    trial_id=f"layer_mxfp4_{label}_had",
                    group="layer_sweep",
                    target_flag="DEC_HADAMARD",
                    target_value=f"quantize:{label}+had",
                    env_overrides=ov_h,
                    notes=f"Isolate MXFP4 + Hadamard KL contribution of {label}",
                )
            )
    return trials


# ============================================================================
# 2B. Fast 5-Step Binary-Group 40-Layer Bisect & Pareto Ranking (`L=2..38`)
# ============================================================================


def format_layer_range_spec(layers: Sequence[int]) -> str:
    """Compress sorted layer indices into `DSGB10_*_FP8_LAYERS` syntax (e.g. `0-1,18-19,38-39`)."""
    uniq = sorted({int(x) for x in layers})
    if not uniq:
        return ""
    ranges: list[str] = []
    start = prev = uniq[0]
    for x in uniq[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = x
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def parse_layer_range_spec(spec: str, *, num_layers: int = 40) -> list[int]:
    """Parse `DSGB10_*_FP8_LAYERS` syntax (e.g. `2-38` or `0,1,18-19,39`) into sorted layer indices."""
    out: set[int] = set()
    for tok in (spec or "").replace(" ", "").split(","):
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            if a > b:
                a, b = b, a
            for L in range(max(0, a), min(num_layers - 1, b) + 1):
                out.add(L)
        else:
            L = int(tok)
            if 0 <= L < num_layers:
                out.add(L)
    return sorted(out)


@dataclass(frozen=True)
class BinaryBisectCandidate:
    rank: int
    top_k_layers: tuple[int, ...]
    protected_layers: tuple[int, ...]
    dec_fp8_layers: str
    pf_fp8_layers: str
    kl_reduction: float
    estimated_speed_cost_pct: float
    pareto_efficiency: float  # kl_reduction / estimated_speed_cost_pct
    pareto_optimal: bool = False
    setenv_cli: str = ""


def build_binary_group_bisect_plan(
    *,
    start_layer: int = 2,
    end_layer: int = 38,
    protected_layers: tuple[int, ...] = (0, 1, 39),
    max_steps: int = 5,
    cost_per_layer_pct: float = 0.45,
) -> dict[str, Any]:
    """Build the 5-step binary-group bisect tree across `L=2..38` (37 layers -> ~8-10 adaptive probes).

    At each binary step, promoting a group `G` to FP8 (`DSGB10_DEC_FP8_LAYERS` + `DSGB10_PF_FP8_LAYERS`)
    measures `ΔKL(G)` while its complement `parent \\ G` is inferred immediately (`ΔKL(parent) - ΔKL(G)`),
    cutting 40 single-layer probes down to ~8-10 probes to pinpoint the top-4 KL-sensitive layers!
    """
    prot = tuple(sorted(set(protected_layers)))
    all_cands = [L for L in range(start_layer, end_layer + 1) if L not in prot]
    steps: list[dict[str, Any]] = []
    cur_groups: list[list[int]] = [all_cands]

    for step_idx in range(1, max_steps + 1):
        next_groups: list[list[int]] = []
        step_probes: list[dict[str, Any]] = []
        for g in cur_groups:
            if len(g) <= 1:
                next_groups.append(g)
                continue
            mid = len(g) // 2
            left, right = g[:mid], g[mid:]
            next_groups.append(left)
            next_groups.append(right)
            dec_spec = format_layer_range_spec(list(prot) + left)
            pf_spec = format_layer_range_spec(list(prot) + left)
            step_probes.append(
                {
                    "probe_id": f"s{step_idx}_L{left[0]}_{left[-1]}",
                    "parent_range": format_layer_range_spec(g),
                    "probe_group": left,
                    "complement_group": right,
                    "DSGB10_DEC_FP8_LAYERS": dec_spec,
                    "DSGB10_PF_FP8_LAYERS": pf_spec,
                    "setenv_cli": f"--setenv DSGB10_DEC_FP8_LAYERS={dec_spec} --setenv DSGB10_PF_FP8_LAYERS={pf_spec}",
                    "estimated_speed_cost_pct": round(len(left) * cost_per_layer_pct, 3),
                }
            )
        steps.append(
            {
                "step": step_idx,
                "active_groups": len(next_groups),
                "max_group_size": max((len(x) for x in next_groups), default=0),
                "split_probes": step_probes,
            }
        )
        cur_groups = next_groups

    return {
        "candidate_range": f"{start_layer}-{end_layer}",
        "num_candidate_layers": len(all_cands),
        "protected_layers": list(prot),
        "max_steps": max_steps,
        "expected_adaptive_probes_top4": "8-10",
        "cost_per_layer_pct": cost_per_layer_pct,
        "anchor_all_mxfp4": {
            "DSGB10_DEC_FP8_LAYERS": format_layer_range_spec(prot),
            "DSGB10_PF_FP8_LAYERS": format_layer_range_spec(prot),
        },
        "anchor_all_fp8": {
            "DSGB10_DEC_FP8_LAYERS": format_layer_range_spec(list(prot) + all_cands),
            "DSGB10_PF_FP8_LAYERS": format_layer_range_spec(list(prot) + all_cands),
        },
        "steps": steps,
    }


def rank_layer_candidates_pareto(
    layer_scores: dict[int, float],
    *,
    protected_layers: tuple[int, ...] = (0, 1, 39),
    candidate_ks: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    cost_per_layer_pct: float = 0.45,
) -> list[BinaryBisectCandidate]:
    """Build cumulative FP8-promoted layer candidates and rank by `(KL_reduction / speed_cost)` Pareto frontier."""
    prot = tuple(sorted(set(protected_layers)))
    ranked_layers = sorted(layer_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    raw_cands: list[BinaryBisectCandidate] = []

    for k in candidate_ks:
        if k <= 0 or k > len(ranked_layers):
            continue
        chosen = [L for L, _ in ranked_layers[:k]]
        kl_red = sum(max(0.0, float(v)) for _, v in ranked_layers[:k])
        spd_cost = max(1e-6, k * float(cost_per_layer_pct))
        eff = kl_red / spd_cost
        spec = format_layer_range_spec(list(prot) + chosen)
        raw_cands.append(
            BinaryBisectCandidate(
                rank=0,
                top_k_layers=tuple(chosen),
                protected_layers=prot,
                dec_fp8_layers=spec,
                pf_fp8_layers=spec,
                kl_reduction=round(kl_red, 6),
                estimated_speed_cost_pct=round(spd_cost, 3),
                pareto_efficiency=round(eff, 6),
                pareto_optimal=False,
                setenv_cli=f"--setenv DSGB10_DEC_FP8_LAYERS={spec} --setenv DSGB10_PF_FP8_LAYERS={spec}",
            )
        )

    # Pareto frontier: maximize kl_reduction while minimizing estimated_speed_cost_pct
    pareto_ks: set[tuple[int, ...]] = set()
    for a in raw_cands:
        dominated = False
        for b in raw_cands:
            if a.top_k_layers == b.top_k_layers:
                continue
            if (b.kl_reduction >= a.kl_reduction) and (b.estimated_speed_cost_pct <= a.estimated_speed_cost_pct):
                if (b.kl_reduction > a.kl_reduction + 1e-9) or (b.estimated_speed_cost_pct < a.estimated_speed_cost_pct - 1e-9):
                    dominated = True
                    break
        if not dominated:
            pareto_ks.add(a.top_k_layers)

    # Sort primarily by pareto_efficiency descending, then kl_reduction descending
    raw_cands.sort(key=lambda c: (-c.pareto_efficiency, -c.kl_reduction))
    return [
        BinaryBisectCandidate(
            **{
                **asdict(c),
                "rank": idx,
                "pareto_optimal": c.top_k_layers in pareto_ks,
            }
        )
        for idx, c in enumerate(raw_cands, 1)
    ]


def run_adaptive_binary_bisect(
    measure_group_kl_reduction: Callable[[list[int]], float],
    *,
    start_layer: int = 2,
    end_layer: int = 38,
    protected_layers: tuple[int, ...] = (0, 1, 39),
    top_k: int = 4,
    max_probes: int = 12,
    cost_per_layer_pct: float = 0.45,
    baseline_total_kl: float | None = None,
) -> dict[str, Any]:
    """Adaptive 5-step priority-queue binary-group bisector isolating top-K sensitive layers in ~8-10 probes.

    Each binary split of group `G = L ∪ R` measures ONLY `L` (1 probe) and infers `R ≈ max(0, kl(G) - kl(L))`,
    always expanding the highest-KL unsplit interval until the top-K singletons strictly dominate all
    remaining unsplit intervals (or `max_probes` is reached).
    """
    prot = tuple(sorted(set(protected_layers)))
    all_cands = [L for L in range(start_layer, end_layer + 1) if L not in prot]
    probe_log: list[dict[str, Any]] = []

    def _probe(group: list[int], step: int, reason: str) -> float:
        val = max(0.0, float(measure_group_kl_reduction(list(group))))
        spec = format_layer_range_spec(list(prot) + group)
        probe_log.append(
            {
                "probe_idx": len(probe_log) + 1,
                "step": step,
                "group": list(group),
                "group_range": format_layer_range_spec(group),
                "kl_reduction": round(val, 6),
                "DSGB10_DEC_FP8_LAYERS": spec,
                "DSGB10_PF_FP8_LAYERS": spec,
                "reason": reason,
            }
        )
        return val

    total_kl = float(baseline_total_kl) if baseline_total_kl is not None else _probe(all_cands, 0, "anchor_all_candidates")

    # Max-heap of (-kl_est, step, tie_id, group_tuple) for unsplit intervals with len > 1
    heap: list[tuple[float, int, int, tuple[int, ...]]] = []
    tie = 0
    heapq.heappush(heap, (-total_kl, 0, tie, tuple(all_cands)))
    singletons: dict[int, float] = {}

    while heap and len(probe_log) < max_probes:
        neg_est, depth, _, grp_t = heapq.heappop(heap)
        est = -neg_est
        grp = list(grp_t)

        # Early stop when we already isolated >= top_k singletons whose k-th score strictly beats the best remaining group
        if len(singletons) >= top_k:
            kth_score = sorted(singletons.values(), reverse=True)[top_k - 1]
            if kth_score >= est:
                heapq.heappush(heap, (neg_est, depth, tie, grp_t))
                break

        if len(grp) == 1:
            singletons[grp[0]] = est
            continue

        mid = len(grp) // 2
        left, right = grp[:mid], grp[mid:]
        left_kl = _probe(left, depth + 1, f"bisect_left_of_{format_layer_range_spec(grp)}")
        right_kl = max(0.0, est - left_kl)

        for sub, sub_kl in ((left, left_kl), (right, right_kl)):
            if len(sub) == 1:
                singletons[sub[0]] = sub_kl
            else:
                tie += 1
                heapq.heappush(heap, (-sub_kl, depth + 1, tie, tuple(sub)))

    # Distribute any remaining unsplit interval mass uniformly across its constituent layers as upper-bound estimates
    layer_scores = dict(singletons)
    for neg_est, _, _, grp_t in heap:
        per_l = max(0.0, -neg_est) / max(len(grp_t), 1)
        for L in grp_t:
            layer_scores.setdefault(L, per_l)

    top_layers = [L for L, _ in sorted(singletons.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]
    if len(top_layers) < top_k:
        for L, _ in sorted(layer_scores.items(), key=lambda kv: (-kv[1], kv[0])):
            if L not in top_layers:
                top_layers.append(L)
            if len(top_layers) >= top_k:
                break

    cand_ks = tuple(sorted({1, 2, min(top_k, len(layer_scores)), min(6, len(layer_scores))}))
    pareto_cands = rank_layer_candidates_pareto(
        layer_scores,
        protected_layers=prot,
        candidate_ks=cand_ks,
        cost_per_layer_pct=cost_per_layer_pct,
    )
    return {
        "probes_used": len(probe_log),
        "max_probes": max_probes,
        "top_k": top_k,
        "top_layers": top_layers,
        "isolated_singletons": {str(k): round(v, 6) for k, v in sorted(singletons.items(), key=lambda kv: -kv[1])},
        "recommended_dec_fp8_layers": format_layer_range_spec(list(prot) + top_layers),
        "recommended_pf_fp8_layers": format_layer_range_spec(list(prot) + top_layers),
        "pareto_candidates": [asdict(c) for c in pareto_cands],
        "probe_log": probe_log,
    }


# ============================================================================
# 2C. Long-Context (32K-128K) `DSGB10_PF_IDX_TOPK_SCHED` Validator
# ============================================================================

DEFAULT_UNIFORM_TOPK_SCHED = "2-39:512"
DEFAULT_BALANCED_TOPK_SCHED = "2-11:384,12-27:768,28-39:384"


def parse_topk_schedule(
    sched_str: str | None,
    *,
    num_layers: int = 40,
    default_k: int = 512,
    k_min: int = 64,
    k_max: int = 4096,
) -> list[int]:
    """Exact mirror of `engine/model/prefill.h` `parse_idx_topk_sched` (L0..1=0 dense; L2..39 rounded to mult of 64)."""
    layer_k = [0, 0] + [default_k] * max(0, num_layers - 2)
    if not sched_str or not sched_str.strip():
        return layer_k
    for item in sched_str.split(","):
        tok = item.strip()
        if not tok or ":" not in tok:
            continue
        rng_s, k_s = tok.split(":", 1)
        try:
            kv = int(k_s.strip())
        except ValueError:
            continue
        k = 0 if kv <= 0 else max(k_min, min(k_max, ((kv + 32) // 64) * 64))
        rng_s = rng_s.strip()
        if "-" in rng_s:
            a_s, b_s = rng_s.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
        else:
            a = b = int(rng_s)
        if a > b:
            a, b = b, a
        for L in range(max(2, a), min(num_layers - 1, b) + 1):
            layer_k[L] = k
    return layer_k


def compare_topk_schedules(
    baseline_sched: str = DEFAULT_UNIFORM_TOPK_SCHED,
    candidate_sched: str = DEFAULT_BALANCED_TOPK_SCHED,
    *,
    num_layers: int = 40,
) -> dict[str, Any]:
    """Compare per-band KV read budgets and middle-layer visibility between two `TOPK_SCHED` policies."""
    base_k = parse_topk_schedule(baseline_sched, num_layers=num_layers)
    cand_k = parse_topk_schedule(candidate_sched, num_layers=num_layers)

    def _stats(arr: list[int]) -> dict[str, Any]:
        sparse = arr[2:]
        early = arr[2:12]
        mid = arr[12:28]
        late = arr[28:num_layers]
        return {
            "total_kv_reads": sum(sparse),
            "mean_k": round(sum(sparse) / max(len(sparse), 1), 2),
            "early_mean_k": round(sum(early) / max(len(early), 1), 2),
            "middle_mean_k": round(sum(mid) / max(len(mid), 1), 2),
            "late_mean_k": round(sum(late) / max(len(late), 1), 2),
            "max_k": max(sparse) if sparse else 0,
            "per_layer_k": arr,
        }

    b_st = _stats(base_k)
    c_st = _stats(cand_k)
    mid_gain_pct = round(((c_st["middle_mean_k"] - b_st["middle_mean_k"]) / max(b_st["middle_mean_k"], 1e-6)) * 100.0, 2)
    kv_delta_pct = round(((c_st["total_kv_reads"] - b_st["total_kv_reads"]) / max(b_st["total_kv_reads"], 1e-6)) * 100.0, 2)
    return {
        "baseline_sched": baseline_sched,
        "candidate_sched": candidate_sched,
        "baseline": b_st,
        "candidate": c_st,
        "middle_visibility_gain_pct": mid_gain_pct,
        "total_kv_reads_delta_pct": kv_delta_pct,
    }


def _make_filler_block(block_idx: int, rng: random.Random) -> str:
    """Deterministic unique telemetry prose filler (~42 tokens/block) avoiding repetitive token collapse."""
    subsystems = ("ring_fabric", "kv_paging", "sparse_indexer", "mhc_router", "engram_cache", "dma_scheduler")
    regions = ("sector-A", "sector-B", "sector-C", "sector-D", "rack-01", "rack-02")
    sub = subsystems[block_idx % len(subsystems)]
    reg = regions[(block_idx // 3) % len(regions)]
    lat = round(1.1 + rng.random() * 18.5, 2)
    bw = round(180.0 + rng.random() * 75.0, 1)
    crc = f"{rng.randrange(0x10000000, 0xFFFFFFFF):08x}"
    return (
        f"[LOG-{block_idx:05d}] subsystem={sub} zone={reg} latency_ms={lat:.2f} "
        f"bandwidth_gbs={bw:.1f} checksum=0x{crc} status=nominal; routine telemetry heartbeat recorded.\n"
    )


def build_long_context_eval_suite(
    *,
    context_tokens: int = 32_768,
    seed: int = 20261220,
) -> list[dict[str, Any]]:
    """Generate deterministic long-context (32K-128K) multi-needle, exact-copy & multi-hop state tasks."""
    rng = random.Random(seed)
    # ~4 chars per token; each filler line is ~155 chars (~39 tokens)
    target_chars = max(2048, int(context_tokens) * 4)
    est_blocks = max(12, target_chars // 155)

    def _assemble_with_inserts(inserts: list[tuple[float, str]]) -> str:
        by_pos: dict[int, list[str]] = {}
        for frac, text in inserts:
            idx = max(1, min(est_blocks - 1, int(round(frac * est_blocks))))
            by_pos.setdefault(idx, []).append(text)
        parts: list[str] = []
        for i in range(est_blocks):
            parts.append(_make_filler_block(i, rng))
            if i in by_pos:
                parts.extend(by_pos[i])
        return "".join(parts)

    # Task 1: Multi-Needle (4 passkeys spanning early, lost-in-the-middle 38%/62%, and late)
    needles = [
        ("ALPHA_KEY", f"NK-{rng.randrange(100000, 999999)}-A", 0.12),
        ("BETA_KEY", f"NK-{rng.randrange(100000, 999999)}-B", 0.38),
        ("GAMMA_KEY", f"NK-{rng.randrange(100000, 999999)}-G", 0.62),
        ("DELTA_KEY", f"NK-{rng.randrange(100000, 999999)}-D", 0.88),
    ]
    t1_ctx = _assemble_with_inserts(
        [(frac, f"\n>>> VERIFIED_RECORD {k} = {v} <<<\n") for k, v, frac in needles]
    )
    t1_expected = {k: v for k, v, _ in needles}
    t1_prompt = (
        f"{t1_ctx}\n\n"
        "Extract the exact values of ALPHA_KEY, BETA_KEY, GAMMA_KEY, and DELTA_KEY from the logs above. "
        "Return ONLY a JSON object mapping each key name to its exact string value."
    )

    # Task 2: Exact-Copy Verbatim Block at 50% middle depth
    copy_block = "\n".join(
        [
            "def compute_layer_budget(layer_idx: int) -> int:",
            "    if layer_idx < 2:",
            "        return 0",
            "    if 12 <= layer_idx <= 27:",
            "        return 768",
            "    return 384",
        ]
    )
    t2_ctx = _assemble_with_inserts(
        [(0.50, f"\n--- BEGIN_VERBATIM_SNIPPET ---\n{copy_block}\n--- END_VERBATIM_SNIPPET ---\n")]
    )
    t2_prompt = (
        f"{t2_ctx}\n\n"
        "Reproduce the exact contents between BEGIN_VERBATIM_SNIPPET and END_VERBATIM_SNIPPET verbatim "
        "inside a single fenced code block without modifying any characters."
    )

    # Task 3: Multi-Hop State-Tracking Chain across 4 distant depths (15%, 40%, 65%, 85%)
    v0 = 17
    v1 = v0 + 29  # 46
    v2 = v1 * 3   # 138
    v3 = v2 - 19  # 119
    final_tag = f"STATE-FINAL-{v3}"
    hops = [
        (0.15, f"\n[STATE_HOP_1] register=OMEGA set_initial={v0} next_register=SIGMA\n"),
        (0.40, "\n[STATE_HOP_2] register=SIGMA op=add(OMEGA, 29) next_register=THETA\n"),
        (0.65, "\n[STATE_HOP_3] register=THETA op=mul(SIGMA, 3) next_register=KAPPA\n"),
        (0.85, "\n[STATE_HOP_4] register=KAPPA op=sub(THETA, 19) format='STATE-FINAL-<KAPPA>'\n"),
    ]
    t3_ctx = _assemble_with_inserts(hops)
    t3_prompt = (
        f"{t3_ctx}\n\n"
        "Follow STATE_HOP_1 through STATE_HOP_4 in order, compute OMEGA, SIGMA, THETA, and KAPPA, "
        "and end your answer with the exact formatted token `STATE-FINAL-<KAPPA>`."
    )

    return [
        {
            "task_id": f"multi_needle_{context_tokens}",
            "category": "multi_needle",
            "context_tokens_target": context_tokens,
            "prompt_chars": len(t1_prompt),
            "est_prompt_tokens": len(t1_prompt) // 4,
            "prompt": t1_prompt,
            "expected": t1_expected,
            "reference_answer": json.dumps(t1_expected),
        },
        {
            "task_id": f"exact_copy_{context_tokens}",
            "category": "exact_copy",
            "context_tokens_target": context_tokens,
            "prompt_chars": len(t2_prompt),
            "est_prompt_tokens": len(t2_prompt) // 4,
            "prompt": t2_prompt,
            "expected": copy_block,
            "reference_answer": f"```python\n{copy_block}\n```",
        },
        {
            "task_id": f"multihop_state_{context_tokens}",
            "category": "multihop_state",
            "context_tokens_target": context_tokens,
            "prompt_chars": len(t3_prompt),
            "est_prompt_tokens": len(t3_prompt) // 4,
            "prompt": t3_prompt,
            "expected": {"final_token": final_tag, "hops": [str(v0), str(v1), str(v2), str(v3)]},
            "reference_answer": f"OMEGA={v0}, SIGMA={v1}, THETA={v2}, KAPPA={v3}. {final_tag}",
        },
    ]


def score_long_context_response(task: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Deterministically score multi-needle, exact-copy, or multi-hop state response in `[0.0, 1.0]`."""
    cat = task["category"]
    text = response_text or ""
    if cat == "multi_needle":
        exp: dict[str, str] = task["expected"]
        hits = sum(1 for v in exp.values() if v in text)
        score = hits / max(len(exp), 1)
        return {"passed": hits == len(exp), "score": round(score, 4), "hits": hits, "total": len(exp)}
    if cat == "exact_copy":
        exp_block = str(task["expected"]).strip()
        m = re.search(r"```[a-zA-Z0-9_+-]*\n([\s\S]*?)```", text)
        cand = (m.group(1) if m else text).strip()
        exact = cand == exp_block or exp_block in cand
        exp_lines = exp_block.splitlines()
        line_hits = sum(1 for ln in exp_lines if ln in cand)
        score = 1.0 if exact else (line_hits / max(len(exp_lines), 1))
        return {"passed": exact, "score": round(score, 4), "exact_copy": exact, "line_hits": line_hits, "total_lines": len(exp_lines)}
    # multihop_state
    exp_d = task["expected"]
    final_ok = exp_d["final_token"] in text
    hop_hits = sum(1 for h in exp_d["hops"] if re.search(rf"\b{re.escape(h)}\b", text))
    score = 1.0 if final_ok else 0.5 * (hop_hits / max(len(exp_d["hops"]), 1))
    return {"passed": final_ok, "score": round(score, 4), "final_exact": final_ok, "hop_hits": hop_hits, "total_hops": len(exp_d["hops"])}


def run_topk_sched_eval(
    *,
    context_lengths: Sequence[int] = (32_768, 65_536, 131_072),
    baseline_sched: str = DEFAULT_UNIFORM_TOPK_SCHED,
    candidate_sched: str = DEFAULT_BALANCED_TOPK_SCHED,
    dry_run: bool = True,
    url: str = "http://127.0.0.1:8888/v1",
    api_key: str = "",
    model: str = "DeepSeek-V4.1-Flash-1214",
    max_tokens: int = 256,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Validate `TOPK_SCHED` schedules & execute long-context suite (dry-run offline OR live endpoint)."""
    sched_cmp = compare_topk_schedules(baseline_sched, candidate_sched)
    task_results: list[dict[str, Any]] = []
    for ctx_len in context_lengths:
        suite = build_long_context_eval_suite(context_tokens=int(ctx_len), seed=seed + int(ctx_len))
        for task in suite:
            if dry_run:
                resp_txt = task["reference_answer"]
                wall_s = 0.0
            else:
                res = _query_probe_prompt(url, api_key, model, task["prompt"], max_tokens=max_tokens, timeout_s=300.0)
                resp_txt = res["content"]
                wall_s = res["wall_s"]
            sc = score_long_context_response(task, resp_txt)
            task_results.append(
                {
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "context_tokens_target": task["context_tokens_target"],
                    "est_prompt_tokens": task["est_prompt_tokens"],
                    "wall_s": wall_s,
                    **sc,
                }
            )
    mean_score = round(sum(r["score"] for r in task_results) / max(len(task_results), 1), 4)
    passed_cnt = sum(1 for r in task_results if r["passed"])
    return {
        "mode": "dry_run" if dry_run else "live",
        "schedule_comparison": sched_cmp,
        "summary": {
            "tasks_total": len(task_results),
            "tasks_passed": passed_cnt,
            "mean_score": mean_score,
            "context_lengths": [int(c) for c in context_lengths],
        },
        "tasks": task_results,
    }


# ============================================================================
# 3. Loading Results, Pareto Ranking & Sensitivity Table Formatting
# ============================================================================


def load_trial_measurement(
    kl_json_path: Path,
    *,
    trial_id: str | None = None,
    target_flag: str = "",
    target_value: str = "",
    decode_tok_s: float | None = None,
    prefill_tok_s: float | None = None,
    env_overrides: dict[str, str] | None = None,
) -> TrialMeasurement:
    """Load a `kl_parity_gate.py` / `kl_vs_gold.json` output file into a `TrialMeasurement`."""
    data = json.loads(kl_json_path.read_text(encoding="utf-8"))
    summ = data.get("summary") or {}
    per_p = data.get("per_prompt") or {}
    meta = data.get("meta") or {}

    worst_p = ""
    worst_kl = -1.0
    for pname, pinfo in per_p.items():
        if isinstance(pinfo, dict):
            mkl = float(pinfo.get("mean_kl", 0.0))
            if mkl > worst_kl:
                worst_kl = mkl
                worst_p = pname

    return TrialMeasurement(
        trial_id=trial_id or str(meta.get("trial_id") or kl_json_path.stem),
        target_flag=target_flag or str(meta.get("target_flag") or kl_json_path.stem),
        target_value=target_value or str(meta.get("target_value") or ""),
        mean_prefix_kl=float(summ.get("mean_prefix_kl", 0.0)),
        max_prefix_kl=float(summ.get("max_prefix_kl", 0.0)),
        token_match_rate=float(summ.get("token_match_rate", 0.0)),
        exact_texts=str(summ.get("exact_texts", "0/0")),
        first_token_exact=str(summ.get("first_token_exact", "0/0")),
        mean_abs_lp_diff=float(summ.get("mean_abs_lp_diff", 0.0)),
        decode_tok_s=decode_tok_s if decode_tok_s is not None else meta.get("decode_tok_s"),
        prefill_tok_s=prefill_tok_s if prefill_tok_s is not None else meta.get("prefill_tok_s"),
        worst_prompt=worst_p,
        worst_prompt_kl=round(max(0.0, worst_kl), 6),
        env_overrides=dict(env_overrides or meta.get("env_overrides") or {}),
    )


def _effective_speed(m: TrialMeasurement) -> float | None:
    if m.decode_tok_s is not None and m.prefill_tok_s is not None:
        # Geometric composite index when both decode & prefill speeds are present
        return math.sqrt(max(m.decode_tok_s, 1e-6) * max(m.prefill_tok_s, 1e-6))
    if m.decode_tok_s is not None:
        return float(m.decode_tok_s)
    if m.prefill_tok_s is not None:
        return float(m.prefill_tok_s)
    return None


def compute_pareto_frontier(rows: list[SensitivityRow]) -> set[str]:
    """Identify Pareto-optimal trials: non-dominated in `(minimize mean_prefix_kl, maximize speed_delta_pct)`."""
    pareto_ids: set[str] = set()
    for a in rows:
        a_spd = a.speed_delta_pct if a.speed_delta_pct is not None else 0.0
        dominated = False
        for b in rows:
            if a.trial_id == b.trial_id:
                continue
            b_spd = b.speed_delta_pct if b.speed_delta_pct is not None else 0.0
            better_or_eq = (b.mean_prefix_kl <= a.mean_prefix_kl) and (b_spd >= a_spd)
            strictly_better = (b.mean_prefix_kl < a.mean_prefix_kl - 1e-9) or (b_spd > a_spd + 1e-9)
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto_ids.add(a.trial_id)
    return pareto_ids


def analyze_sensitivity(
    gold_baseline: TrialMeasurement,
    trials: list[TrialMeasurement],
    *,
    pure_fp8_anchor: TrialMeasurement | None = None,
    kl_budget_nats: float = 0.0020,
) -> list[SensitivityRow]:
    """Rank all trials by KL sensitivity, speed impact, and Pareto optimality."""
    base_spd = _effective_speed(gold_baseline)
    anchor_kl = pure_fp8_anchor.mean_prefix_kl if pure_fp8_anchor is not None else None

    raw_rows: list[SensitivityRow] = []
    for t in trials:
        d_gold = round(t.mean_prefix_kl - gold_baseline.mean_prefix_kl, 6)
        d_pf8 = round(t.mean_prefix_kl - anchor_kl, 6) if anchor_kl is not None else None

        t_spd = _effective_speed(t)
        spd_pct: float | None = None
        kl_per_pct: float | None = None
        if base_spd is not None and base_spd > 0 and t_spd is not None:
            spd_pct = round(((t_spd - base_spd) / base_spd) * 100.0, 2)
            if spd_pct > 0.05:
                kl_per_pct = round(max(0.0, d_gold) / spd_pct, 6)

        if t.mean_prefix_kl <= gold_baseline.mean_prefix_kl + 0.0002:
            verdict = "LOSSLESS"
        elif t.mean_prefix_kl <= kl_budget_nats:
            verdict = "WITHIN_BUDGET"
        elif anchor_kl is not None and d_pf8 is not None and d_pf8 <= -0.0020:
            verdict = "CULPRIT_ISOLATED"
        else:
            verdict = "HIGH_KL_DRIFT"

        raw_rows.append(
            SensitivityRow(
                trial_id=t.trial_id,
                target_flag=t.target_flag,
                target_value=t.target_value,
                mean_prefix_kl=round(t.mean_prefix_kl, 6),
                delta_kl_vs_gold=d_gold,
                delta_kl_vs_pure_fp8=d_pf8,
                token_match_rate=round(t.token_match_rate, 4),
                exact_texts=t.exact_texts,
                decode_tok_s=t.decode_tok_s,
                prefill_tok_s=t.prefill_tok_s,
                speed_delta_pct=spd_pct,
                kl_per_pct_speed=kl_per_pct,
                worst_prompt=f"{t.worst_prompt}({t.worst_prompt_kl:.4f})" if t.worst_prompt else "-",
                pareto_optimal=False,
                verdict=verdict,
            )
        )

    pareto_ids = compute_pareto_frontier(raw_rows)
    final_rows = [
        SensitivityRow(
            **{**asdict(r), "pareto_optimal": r.trial_id in pareto_ids}
        )
        for r in raw_rows
    ]
    # Rank by KL ascending (lowest drift first), tie-breaking by highest speed delta
    final_rows.sort(key=lambda r: (r.mean_prefix_kl, -(r.speed_delta_pct or 0.0)))
    return final_rows


def format_sensitivity_markdown(
    gold: TrialMeasurement,
    rows: list[SensitivityRow],
    *,
    pure_fp8_anchor: TrialMeasurement | None = None,
) -> str:
    """Render a crisp Markdown ranked sensitivity & Pareto table."""
    lines = [
        "# Wave 5 KL Sensitivity & Per-Layer MXFP4 Audit Report",
        "",
        f"- **Golden Baseline (`{gold.trial_id}`):** `mean_prefix_kl={gold.mean_prefix_kl:.6f}`, "
        f"`exact_texts={gold.exact_texts}`, `token_match={gold.token_match_rate:.4f}`"
        + (f", `decode={gold.decode_tok_s:.1f} tok/s`" if gold.decode_tok_s is not None else "")
        + (f", `prefill={gold.prefill_tok_s:.1f} tok/s`" if gold.prefill_tok_s is not None else ""),
    ]
    if pure_fp8_anchor is not None:
        lines.append(
            f"- **Wave 4 Pure-FP8 Anchor (`{pure_fp8_anchor.trial_id}`):** "
            f"`mean_prefix_kl={pure_fp8_anchor.mean_prefix_kl:.6f}` "
            f"(jump `+{pure_fp8_anchor.mean_prefix_kl - gold.mean_prefix_kl:.6f}` vs gold)"
        )
    lines.extend(
        [
            "",
            "| Rank | Trial | Flag / Layer | Value | Mean KL | ΔKL vs Gold | ΔKL vs W4-PF8 | Exact | Speed Δ% | KL / +1% Spd | Worst Prompt | Pareto | Verdict |",
            "|---:|---|---|---|---:|---:|---:|---|---:|---:|---|:---:|---|",
        ]
    )
    for idx, r in enumerate(rows, 1):
        d_pf8 = f"{r.delta_kl_vs_pure_fp8:+.6f}" if r.delta_kl_vs_pure_fp8 is not None else "-"
        spd = f"{r.speed_delta_pct:+.2f}%" if r.speed_delta_pct is not None else "-"
        ratio = f"{r.kl_per_pct_speed:.6f}" if r.kl_per_pct_speed is not None else "-"
        p_mark = "YES" if r.pareto_optimal else ""
        lines.append(
            f"| {idx} | `{r.trial_id}` | `{r.target_flag}` | `{r.target_value}` | "
            f"{r.mean_prefix_kl:.6f} | {r.delta_kl_vs_gold:+.6f} | {d_pf8} | {r.exact_texts} | "
            f"{spd} | {ratio} | {r.worst_prompt} | {p_mark} | `{r.verdict}` |"
        )
    pareto_rows = [r for r in rows if r.pareto_optimal]
    if pareto_rows:
        best = max(
            [r for r in pareto_rows if r.verdict in ("LOSSLESS", "WITHIN_BUDGET", "CULPRIT_ISOLATED")] or pareto_rows,
            key=lambda r: (r.speed_delta_pct if r.speed_delta_pct is not None else 0.0, -r.mean_prefix_kl),
        )
        lines.extend(
            [
                "",
                f"**Recommended Pareto-Optimal Candidate:** `{best.trial_id}` "
                f"(`{best.target_flag}={best.target_value}`, `mean_KL={best.mean_prefix_kl:.6f}`, "
                f"`speed_delta={best.speed_delta_pct if best.speed_delta_pct is not None else 0.0:+.2f}%`).",
            ]
        )
    return "\n".join(lines) + "\n"


# ============================================================================
# 4. Live Single-Trial Probe (Read-Only against Running Endpoint)
# ============================================================================


def _query_probe_prompt(
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 64,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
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
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = data["choices"][0]
    lp_content = (ch.get("logprobs") or {}).get("content") or []
    tokens = [
        {
            "token": item["token"],
            "logprob": float(item["logprob"]),
            "top": {t["token"]: float(t["logprob"]) for t in (item.get("top_logprobs") or [])},
        }
        for item in lp_content
    ]
    comp_toks = int((data.get("usage") or {}).get("completion_tokens", len(tokens)))
    return {
        "content": ch["message"].get("content") or "",
        "tokens": tokens,
        "completion_tokens": comp_toks,
        "wall_s": round(dt, 4),
    }


def run_live_probe(
    *,
    url: str,
    api_key: str,
    model: str,
    gold_logprobs_path: Path,
    trial_id: str,
    target_flag: str = "",
    target_value: str = "",
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Run live 8-prompt KL + decode speed probe against a running endpoint (zero restarts)."""
    gold_raw = json.loads(gold_logprobs_path.read_text(encoding="utf-8"))
    gold_prompts = gold_raw.get("prompts") or {}
    cand_prompts: dict[str, Any] = {}
    tot_toks = 0
    tot_s = 0.0
    for name, prompt in KL_AUDIT_PROMPTS:
        res = _query_probe_prompt(url, api_key, model, prompt, max_tokens=max_tokens)
        cand_prompts[name] = res
        tot_toks += res["completion_tokens"]
        tot_s += res["wall_s"]
    cmp = compare_prompts_against_gold(gold_prompts, cand_prompts)
    cmp["meta"] = {
        "trial_id": trial_id,
        "model": model,
        "target_flag": target_flag,
        "target_value": target_value,
        "decode_tok_s": round(tot_toks / max(tot_s, 1e-6), 2),
        "total_tokens": tot_toks,
        "total_wall_s": round(tot_s, 3),
    }
    return cmp


# ============================================================================
# 5. CLI
# ============================================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="wave5-kl-audit",
        description="Wave 5 KL Drift Bisect & Per-Layer MXFP4 Sensitivity Audit Tool",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pb = sub.add_parser("plan-bisect", help="Generate Wave 4->5 Pure-FP8 KL bisect plan")
    p_pb.add_argument("--mode", choices=("leave-one-out", "add-one-in"), default="leave-one-out")
    p_pb.add_argument("--no-decode", action="store_true", help="Only include prefill flags")
    p_pb.add_argument("--out", default="", help="Optional JSON output path")

    p_pl = sub.add_parser("plan-layers", help="Generate per-layer / block-wise MXFP4 sensitivity sweep plan")
    p_pl.add_argument("--num-layers", type=int, default=40)
    p_pl.add_argument("--block-size", type=int, default=4)
    p_pl.add_argument("--granularity", choices=("blocks", "single"), default="blocks")
    p_pl.add_argument("--no-hadamard", action="store_true")
    p_pl.add_argument("--out", default="", help="Optional JSON output path")

    p_bb = sub.add_parser(
        "plan-binary-bisect",
        help="5-step binary-group bisect across L=2..38 (~8-10 probes for top-4 layers) + Pareto candidate ranking",
    )
    p_bb.add_argument("--layers", default="2-38", help="Candidate layer range to bisect (default: 2-38)")
    p_bb.add_argument("--protected", default="0,1,39", help="Always-FP8 protected layers (default: 0,1,39)")
    p_bb.add_argument("--top-k", type=int, default=4, help="Number of top sensitive layers to isolate (default: 4)")
    p_bb.add_argument("--max-probes", type=int, default=10, help="Adaptive probe budget (default: 10)")
    p_bb.add_argument("--cost-per-layer-pct", type=float, default=0.45, help="Estimated speed cost % per FP8-promoted layer")
    p_bb.add_argument("--observations", default="", help="Optional JSON mapping layer_idx -> kl_reduction to run adaptive bisect immediately")
    p_bb.add_argument("--out", default="", help="Optional JSON output path")

    p_tk = sub.add_parser(
        "eval-topk-sched",
        help="Long-context (32K-128K) multi-needle / exact-copy / multi-hop validator for DSGB10_PF_IDX_TOPK_SCHED",
    )
    p_tk.add_argument("--baseline-sched", default=DEFAULT_UNIFORM_TOPK_SCHED, help="Baseline uniform schedule (default: 2-39:512)")
    p_tk.add_argument("--candidate-sched", default=DEFAULT_BALANCED_TOPK_SCHED, help="Candidate layer-balanced schedule")
    p_tk.add_argument("--context-tokens", default="32768,65536,131072", help="Comma-separated context token targets")
    p_tk.add_argument("--dry-run", action="store_true", help="Run offline schedule budget & prompt-suite self-check without hitting live endpoint")
    p_tk.add_argument("--url", default="http://127.0.0.1:8888/v1")
    p_tk.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p_tk.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_tk.add_argument("--max-tokens", type=int, default=256)
    p_tk.add_argument("--out", default="", help="Optional JSON report output path")

    p_an = sub.add_parser("analyze", help="Analyze trial KL/speed JSONs against golden baseline & emit Pareto table")
    p_an.add_argument("--gold", required=True, help="Path to golden baseline kl_vs_gold.json")
    p_an.add_argument("--pure-fp8-anchor", default="", help="Optional path to Wave 4 kl_pure_fp8_w4.json")
    p_an.add_argument("--trials", nargs="+", required=True, help="Trial KL JSON files or directories containing *.json")
    p_an.add_argument("--kl-budget", type=float, default=0.0020, help="Target mean_prefix_kl budget (default: 0.0020)")
    p_an.add_argument("--out-md", default="", help="Optional path to write Markdown sensitivity table")
    p_an.add_argument("--out-json", default="", help="Optional path to write machine-readable JSON report")

    p_pr = sub.add_parser("probe", help="Run a single read-only live KL + speed probe against a running endpoint")
    p_pr.add_argument("--url", default="http://127.0.0.1:8888/v1")
    p_pr.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p_pr.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_pr.add_argument("--gold-logprobs", required=True, help="Path to gold_logprobs.json")
    p_pr.add_argument("--trial-id", required=True)
    p_pr.add_argument("--flag", default="")
    p_pr.add_argument("--value", default="")
    p_pr.add_argument("--max-tokens", type=int, default=64)
    p_pr.add_argument("--out", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "plan-bisect":
        plan = build_bisect_plan(mode=args.mode, include_decode_flags=not args.no_decode)
        payload = [
            {**asdict(t), "setenv_cli": t.format_setenv_args()}
            for t in plan
        ]
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"# Wave 5 KL Bisect Plan ({args.mode}, {len(plan)} trials)")
        for t in plan:
            print(f"  {t.trial_id:28s} | {t.target_flag:15s} = {t.target_value:12s} | {t.format_setenv_args()}")
        return 0

    if args.cmd == "plan-layers":
        plan = build_layer_sweep_plan(
            num_layers=args.num_layers,
            block_size=args.block_size,
            granularity=args.granularity,
            with_hadamard=not args.no_hadamard,
        )
        payload = [{**asdict(t), "setenv_cli": t.format_setenv_args()} for t in plan]
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"# Wave 5 Per-Layer MXFP4 Sensitivity Plan ({args.granularity}, {len(plan)} trials)")
        for t in plan:
            print(f"  {t.trial_id:26s} | {t.target_flag:15s} | {t.target_value:20s} | {t.notes}")
        return 0

    if args.cmd == "plan-binary-bisect":
        cand_layers = parse_layer_range_spec(args.layers)
        prot_layers = tuple(parse_layer_range_spec(args.protected))
        lo = min(cand_layers) if cand_layers else 2
        hi = max(cand_layers) if cand_layers else 38
        plan_obj = build_binary_group_bisect_plan(
            start_layer=lo,
            end_layer=hi,
            protected_layers=prot_layers,
            max_steps=5,
            cost_per_layer_pct=args.cost_per_layer_pct,
        )
        if args.observations:
            obs_raw = json.loads(Path(os.path.expanduser(args.observations)).read_text(encoding="utf-8"))
            obs_map = {int(k): float(v) for k, v in obs_raw.items()}
            plan_obj["adaptive_bisect"] = run_adaptive_binary_bisect(
                lambda grp: sum(obs_map.get(L, 0.0) for L in grp),
                start_layer=lo,
                end_layer=hi,
                protected_layers=prot_layers,
                top_k=args.top_k,
                max_probes=args.max_probes,
                cost_per_layer_pct=args.cost_per_layer_pct,
            )
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(plan_obj, indent=2) + "\n", encoding="utf-8")
        print(
            f"# Wave 5 Fast 5-Step Binary-Group Bisect (L={lo}..{hi}, {plan_obj['num_candidate_layers']} layers, "
            f"expected {plan_obj['expected_adaptive_probes_top4']} adaptive probes)"
        )
        for st in plan_obj["steps"]:
            print(f"  Step {st['step']}: {st['active_groups']} groups (max size={st['max_group_size']}, {len(st['split_probes'])} split definitions)")
        if "adaptive_bisect" in plan_obj:
            ab = plan_obj["adaptive_bisect"]
            print(
                f"  Adaptive result: probes={ab['probes_used']}, top-{args.top_k}={ab['top_layers']}, "
                f"DEC_FP8={ab['recommended_dec_fp8_layers']}, PF_FP8={ab['recommended_pf_fp8_layers']}"
            )
        return 0

    if args.cmd == "eval-topk-sched":
        ctxs = [int(x.strip()) for x in args.context_tokens.split(",") if x.strip()]
        res = run_topk_sched_eval(
            context_lengths=ctxs,
            baseline_sched=args.baseline_sched,
            candidate_sched=args.candidate_sched,
            dry_run=bool(args.dry_run),
            url=args.url,
            api_key=args.api_key,
            model=args.model,
            max_tokens=args.max_tokens,
        )
        if args.out:
            outp = Path(args.out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        sc = res["schedule_comparison"]
        print(
            f"# Wave 5 TOPK_SCHED Eval ({res['mode']}) | "
            f"baseline={sc['baseline_sched']} (mean K={sc['baseline']['mean_k']}) vs "
            f"candidate={sc['candidate_sched']} (mean K={sc['candidate']['mean_k']}, "
            f"middle visibility {sc['middle_visibility_gain_pct']:+.1f}%, total KV {sc['total_kv_reads_delta_pct']:+.2f}%)"
        )
        print(
            f"  Tasks: {res['summary']['tasks_passed']}/{res['summary']['tasks_total']} passed "
            f"(mean_score={res['summary']['mean_score']:.4f}, contexts={res['summary']['context_lengths']})"
        )
        return 0

    if args.cmd == "analyze":
        gold_p = Path(os.path.expanduser(args.gold))
        gold = load_trial_measurement(gold_p, trial_id="gold_baseline", target_flag="GOLDEN", target_value="w1f")
        anchor = (
            load_trial_measurement(
                Path(os.path.expanduser(args.pure_fp8_anchor)),
                trial_id="w4_pure_fp8",
                target_flag="PURE_FP8",
                target_value="w4",
            )
            if args.pure_fp8_anchor
            else None
        )
        trial_paths: list[Path] = []
        for item in args.trials:
            p = Path(os.path.expanduser(item))
            if p.is_dir():
                trial_paths.extend(sorted(p.glob("*.json")))
            elif p.is_file():
                trial_paths.append(p)
        trials = [load_trial_measurement(p) for p in trial_paths]
        rows = analyze_sensitivity(gold, trials, pure_fp8_anchor=anchor, kl_budget_nats=args.kl_budget)
        md = format_sensitivity_markdown(gold, rows, pure_fp8_anchor=anchor)
        print(md)
        if args.out_md:
            outm = Path(args.out_md)
            outm.parent.mkdir(parents=True, exist_ok=True)
            outm.write_text(md, encoding="utf-8")
        if args.out_json:
            outj = Path(args.out_json)
            outj.parent.mkdir(parents=True, exist_ok=True)
            outj.write_text(
                json.dumps(
                    {
                        "gold": asdict(gold),
                        "pure_fp8_anchor": asdict(anchor) if anchor else None,
                        "rows": [asdict(r) for r in rows],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return 0

    # cmd == "probe"
    res = run_live_probe(
        url=args.url,
        api_key=args.api_key,
        model=args.model,
        gold_logprobs_path=Path(os.path.expanduser(args.gold_logprobs)),
        trial_id=args.trial_id,
        target_flag=args.flag,
        target_value=args.value,
        max_tokens=args.max_tokens,
    )
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"trial_id": args.trial_id, "summary": res["summary"], "meta": res["meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
