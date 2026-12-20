#!/usr/bin/env python3
"""Wave 5 Track E Pipeline Tests: 1214 Nighttime Dreaming, DSpark mtp.0..2 Self-Distill & KL Audit.

Runs full offline verification for:
  1. `dreaming/pico_dream.py`, `dreaming.toml.example`, `tier1_memory.py`, `tier2_drafter.py`,
     `tier3_lora.py` (1214 model defaults, Tier 2 lossless default, Tier 3 strictly OFF by default).
  2. `dreaming/dspark_self_distill.py` (exact `mh.bin` + `step_log.jsonl` binary format parser,
     immutable-target frozen-weights audit, MXFP4 QAT midpoint tie-breaker, canary KL + acceptance
     promotion gate, and dry-run / staged / promoted pipeline flows).
  3. `tools/wave5_kl_sensitivity_audit.py` (all 10 Wave 5 flags, leave-one-out + add-one-in bisect
     plans, 40-layer MXFP4 `DEC_FP8_LAYERS` + `DEC_HADAMARD` sweep plans, exact `approx_kl` parity,
     Pareto frontier identification, and CLI Markdown/JSON report output).
"""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import threading
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _THIS_DIR.parent
_REPO_SUBDIR = _TOOLS_DIR.parent
_DREAMING_DIR = _REPO_SUBDIR / "dreaming"
_KL_AUDIT_PATH = _TOOLS_DIR / "wave5_kl_sensitivity_audit.py"
_CFMLP_TRAINER_PATH = _TOOLS_DIR / "train_cfmlp_w5.py"
_COMPANION_SH_PATH = _TOOLS_DIR / "start-tsi-companion.sh"
_COMPANION_SVC_PATH = _TOOLS_DIR / "tsi-companion.service"

_HAS_DREAMING = (_DREAMING_DIR / "pico_dream.py").is_file() and (_DREAMING_DIR / "dspark_self_distill.py").is_file()
_HAS_KL_AUDIT = _KL_AUDIT_PATH.is_file()
_HAS_CFMLP_TRAINER = _CFMLP_TRAINER_PATH.is_file()

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if _HAS_DREAMING and str(_DREAMING_DIR) not in sys.path:
    sys.path.insert(0, str(_DREAMING_DIR))
if (_HAS_KL_AUDIT or _HAS_CFMLP_TRAINER) and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


@unittest.skipUnless(_HAS_DREAMING, "dreaming/ directory not present in standalone mirror")
class TestWave5DreamingAndDSparkDistill(unittest.TestCase):
    def test_dreaming_1214_defaults_tier2_and_tier3_strictly_off(self) -> None:
        import pico_dream  # type: ignore[import-not-found]
        import tier3_lora  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="dream_1214_") as td:
            cfg_path = Path(td) / "dreaming.toml"
            cfg = pico_dream.load_config(cfg_path)
            self.assertEqual(cfg["endpoint"]["model"], "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(int(cfg["general"]["tier"]), 2)
            self.assertFalse(bool(cfg["general"]["tier3_opt_in"]))
            self.assertFalse(bool(cfg["tier3_lora"]["enabled"]))
            self.assertIn("cfmlp_1214", cfg["paths"]["cfmlp_active"])

            # Redirect mutable dirs into temp dir and test status + dry-run + strict Tier 3 refusal
            for k in ("state_dir", "traces_dir", "memory_dir", "reports_dir", "adapters_dir", "dspark_dir"):
                cfg["paths"][k] = str(Path(td) / k)
            cfg["tier2_drafter"]["step_log_path"] = str(Path(td) / "step_log_1214.jsonl")
            cfg["tier2_drafter"]["mh_dump_dir"] = str(Path(td) / "mh_dump")

            st = pico_dream.get_status_dict(cfg)
            self.assertEqual(st["model"], "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(st["default_tier"], 2)
            self.assertFalse(st["tier3_opt_in"])
            self.assertEqual(pico_dream.cmd_status(cfg, as_json=True), 0)

            # Tier 3 MUST refuse to run without explicit opt-in!
            t3_res = tier3_lora.run_tier3(cfg, accept_downtime=False, dry_run=True)
            self.assertEqual(t3_res["status"], "blocked_opt_in_required")
            self.assertFalse(t3_res["promoted"])
            self.assertEqual(t3_res["downtime_s"], 0.0)

    def test_dspark_mh_dump_binary_parser_pairing_and_frozen_target_audit(self) -> None:
        import dspark_self_distill as dsd  # type: ignore[import-not-found]

        # 1. Frozen-target audit approves all mtp.0..2 tensors and blocks any target layer!
        ok_default, errs_default = dsd.assert_target_weights_frozen(dsd.default_trainable_dspark_tensors())
        self.assertTrue(ok_default, f"Unexpected frozen audit error: {errs_default}")
        self.assertGreaterEqual(len(dsd.default_trainable_dspark_tensors()), 40)

        bad_ok, bad_errs = dsd.assert_target_weights_frozen(["mtp.0.attn.wq_a", "model.layers.39.mlp.down_proj"])
        self.assertFalse(bad_ok)
        self.assertTrue(any("model.layers.39" in e for e in bad_errs))

        bad_lm, _ = dsd.assert_target_weights_frozen(["lm_head.weight"])
        self.assertFalse(bad_lm)

        # 2. MXFP4 QAT midpoint tie-breaker shifts tie points cleanly away from boundaries
        vals = [0.75, 1.25, 2.5, -2.5] + [6.0] * 28
        shifted = dsd.mxfp4_tie_break_midpoint(vals, group_size=32)
        self.assertEqual(len(shifted), 32)
        self.assertNotEqual(shifted[2], vals[2])

        # 3. Exact binary mh.bin (15360 BF16 / row) + step_log.jsonl roundtrip & pairing
        with tempfile.TemporaryDirectory(prefix="dspark_mh_") as td:
            mh_dir = Path(td) / "mh_dump"
            mh_bin = mh_dir / "mh.bin"
            step_log = Path(td) / "step_log_1214.jsonl"
            out_dir = Path(td) / "dspark_out"

            gen = dsd.write_synthetic_mh_dump(mh_bin, step_log, num_requests=4, steps_per_request=5, draft_rows=5)
            self.assertEqual(gen["steps"], 20)

            summ = dsd.inspect_mh_dump(mh_bin)
            self.assertEqual(summ.requests, 4)
            self.assertEqual(summ.steps, 20)
            self.assertEqual(summ.total_rows, 20 * 6)
            self.assertEqual(summ.non_finite_steps, 0)
            self.assertFalse(summ.truncated)

            pairs, pstats = dsd.pair_mh_dump_with_step_log(mh_bin, step_log)
            self.assertEqual(len(pairs), 20)
            self.assertEqual(pstats["matched_steps"], 20)
            self.assertGreater(pstats["rejected_steps"], 0)
            self.assertGreater(pstats["baseline_mean_accepted"], 0.0)

            # Dry-run pipeline check (zero mutation, zero downtime, frozen target!)
            dc = dsd.DSparkDistillConfig(
                mh_dump_dir=mh_dir,
                step_log_path=step_log,
                out_dir=out_dir,
                workers=(),
                min_pairs=10,
            )
            dry_res = dsd.run_dspark_self_distill(dc, dry_run=True)
            self.assertEqual(dry_res["status"], "dry_run_ready")
            self.assertTrue(dry_res["target_weights_frozen"])
            self.assertEqual(dry_res["target_kl_nats"], 0.0)
            self.assertEqual(dry_res["drafter_blocks"], ["mtp.0", "mtp.1", "mtp.2"])
            self.assertEqual(dry_res["drafter_size_gib_per_rank"], 1.89)
            self.assertFalse(out_dir.exists(), "Dry-run must not mutate output directory")

            # Canary gate checks: approve lossless gain, reject KL drift / regression / slowdown
            good_m = dsd.DSparkCanaryMetrics(
                target_weights_frozen=True,
                target_kl_nats=0.0,
                base_mean_accept=3.40,
                cand_mean_accept=3.68,
                domain_accept_deltas={"code": 0.32, "math": 0.25, "json": 0.18, "systems": 0.21},
                base_draft_ms=2.10,
                cand_draft_ms=2.12,
            )
            dec_ok = dsd.verify_dspark_canary_gate(good_m)
            self.assertTrue(dec_ok.passed, f"Expected pass, got: {dec_ok.reasons}")
            self.assertAlmostEqual(dec_ok.accept_gain, 0.28, places=4)

            bad_kl = dsd.DSparkCanaryMetrics(
                target_weights_frozen=True,
                target_kl_nats=0.002,
                base_mean_accept=3.40,
                cand_mean_accept=3.80,
            )
            self.assertFalse(dsd.verify_dspark_canary_gate(bad_kl).passed)

            bad_dom = dsd.DSparkCanaryMetrics(
                target_weights_frozen=True,
                target_kl_nats=0.0,
                base_mean_accept=3.40,
                cand_mean_accept=3.60,
                domain_accept_deltas={"code": 0.40, "math": -0.12},
            )
            self.assertFalse(dsd.verify_dspark_canary_gate(bad_dom).passed)

            bad_lat = dsd.DSparkCanaryMetrics(
                target_weights_frozen=True,
                target_kl_nats=0.0,
                base_mean_accept=3.40,
                cand_mean_accept=3.60,
                base_draft_ms=2.0,
                cand_draft_ms=2.25,
            )
            self.assertFalse(dsd.verify_dspark_canary_gate(bad_lat).passed)

            # Full promotion run with passing canary metrics creates active manifest cleanly
            promo_res = dsd.run_dspark_self_distill(dc, dry_run=False, canary_metrics=good_m)
            self.assertEqual(promo_res["status"], "promoted")
            self.assertTrue(promo_res["promoted"])
            self.assertTrue((out_dir / "dspark_mtp_active.json").is_file())


@unittest.skipUnless(_HAS_KL_AUDIT, "tools/wave5_kl_sensitivity_audit.py not present in standalone mirror")
class TestWave5KLSensitivityAudit(unittest.TestCase):
    def test_flag_catalog_bisect_and_per_layer_sweep_plans(self) -> None:
        import wave5_kl_sensitivity_audit as audit  # type: ignore[import-not-found]

        required_flags = {
            "PF_MOE_AT",
            "PF_DP",
            "PF_ATTN32",
            "PF_DENSE_FP4",
            "PF_MOE_FP4",
            "PF_MOE_BF16RS",
            "DEC_FP4",
            "DEC_FP8_LAYERS",
            "DEC_HADAMARD",
            "OEA",
        }
        self.assertTrue(required_flags.issubset(set(audit.FLAG_CATALOG.keys())))

        loo = audit.build_bisect_plan(mode="leave-one-out", include_decode_flags=True)
        self.assertGreaterEqual(len(loo), 14)
        ids = {t.trial_id for t in loo}
        self.assertIn("bisect_group_pf_fp4_off", ids)
        self.assertIn("bisect_group_pf_comm_off", ids)
        self.assertIn("loo_pf_attn32_fp8", ids)
        self.assertIn("dec_fp4_15_hadamard_on", ids)
        for t in loo:
            self.assertIn("--setenv", t.format_setenv_args())

        aoi = audit.build_bisect_plan(mode="add-one-in", include_decode_flags=False)
        self.assertEqual(len(aoi), 2 + len(audit.PURE_FP8_BISECT_FLAGS))

        # Layer sweep excludes protected L0, L1, L39 and covers all remaining 37 middle layers
        blk_plan = audit.build_layer_sweep_plan(num_layers=40, block_size=4, granularity="blocks", with_hadamard=True)
        self.assertGreaterEqual(len(blk_plan), 18)
        single_plan = audit.build_layer_sweep_plan(num_layers=40, granularity="single", with_hadamard=False)
        self.assertEqual(len(single_plan), 37)
        for t in single_plan:
            fp8_list = set(t.env_overrides["DSGB10_DEC_FP8_LAYERS"].split(","))
            self.assertIn("0", fp8_list)
            self.assertIn("1", fp8_list)
            self.assertIn("39", fp8_list)
            self.assertEqual(len(fp8_list), 39)

    def test_approx_kl_pareto_ranking_and_cli_analyze(self) -> None:
        import wave5_kl_sensitivity_audit as audit  # type: ignore[import-not-found]

        # Exact 0.0 KL for identical top-k logprobs, positive KL for drifted logits
        g_top = {"a": -0.05, "b": -3.1, "c": -4.5}
        self.assertAlmostEqual(audit.approx_kl(g_top, dict(g_top)), 0.0, places=9)
        self.assertGreater(audit.approx_kl(g_top, {"a": -0.8, "b": -0.7, "c": -3.0}), 0.05)

        # Simulate Wave 4 0.000556 -> 0.006181 bisect + Pareto frontier selection
        with tempfile.TemporaryDirectory(prefix="w5_kl_audit_") as td:
            root = Path(td)
            gold_p = root / "kl_gold.json"
            anchor_p = root / "kl_w4_pf8.json"
            tdir = root / "trials"
            tdir.mkdir()

            def _write_trial(path: Path, kl: float, exact: str, rate: float, flag: str, val: str, dec: float, pf: float) -> None:
                path.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "exact_texts": exact,
                                "first_token_exact": "8/8",
                                "token_match_rate": rate,
                                "mean_prefix_kl": kl,
                                "max_prefix_kl": kl * 10.0,
                                "mean_abs_lp_diff": kl * 2.0,
                            },
                            "per_prompt": {
                                "prose_physics": {"mean_kl": kl * 3.0, "exact_text": False},
                                "math_modular": {"mean_kl": kl * 0.2, "exact_text": True},
                            },
                            "meta": {
                                "trial_id": path.stem,
                                "target_flag": flag,
                                "target_value": val,
                                "decode_tok_s": dec,
                                "prefill_tok_s": pf,
                            },
                        }
                    ),
                    encoding="utf-8",
                )

            _write_trial(gold_p, 0.000556, "7/8", 0.8828, "GOLDEN", "w1f", 95.0, 9000.0)
            _write_trial(anchor_p, 0.006181, "2/8", 0.5502, "PURE_FP8", "w4", 100.0, 11000.0)
            _write_trial(tdir / "loo_pf_attn32_fp8.json", 0.000610, "7/8", 0.8800, "PF_ATTN32", "1", 100.0, 10850.0)
            _write_trial(tdir / "loo_pf_moe_fp4_off.json", 0.005950, "2/8", 0.5600, "PF_MOE_FP4", "0", 100.0, 9600.0)
            _write_trial(tdir / "dec_fp4_hadamard.json", 0.001450, "6/8", 0.8200, "DEC_HADAMARD", "1", 118.0, 10850.0)

            out_md = root / "report.md"
            out_json = root / "report.json"
            rc = audit.main(
                [
                    "analyze",
                    "--gold",
                    str(gold_p),
                    "--pure-fp8-anchor",
                    str(anchor_p),
                    "--trials",
                    str(tdir),
                    "--out-md",
                    str(out_md),
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.is_file() and out_json.is_file())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            rows = {r["trial_id"]: r for r in rep["rows"]}
            # Both loo_pf_attn32_fp8 (lowest KL!) and dec_fp4_hadamard (highest speed!) are Pareto-optimal,
            # while loo_pf_moe_fp4_off (worse KL AND slower!) is strictly dominated!
            self.assertTrue(rows["loo_pf_attn32_fp8"]["pareto_optimal"])
            self.assertTrue(rows["dec_fp4_hadamard"]["pareto_optimal"])
            self.assertFalse(rows["loo_pf_moe_fp4_off"]["pareto_optimal"])
            self.assertEqual(rows["loo_pf_attn32_fp8"]["verdict"], "LOSSLESS")
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("Recommended Pareto-Optimal Candidate", md_txt)

    def test_binary_group_bisect_top4_in_10_probes_and_pareto_ranking(self) -> None:
        import wave5_kl_sensitivity_audit as audit  # type: ignore[import-not-found]

        plan = audit.build_binary_group_bisect_plan(start_layer=2, end_layer=38, protected_layers=(0, 1, 39), max_steps=5)
        self.assertEqual(plan["num_candidate_layers"], 37)
        self.assertEqual(len(plan["steps"]), 5)
        self.assertEqual(plan["anchor_all_mxfp4"]["DSGB10_DEC_FP8_LAYERS"], "0-1,39")
        self.assertEqual(plan["anchor_all_fp8"]["DSGB10_PF_FP8_LAYERS"], "0-39")

        # Synthetic 40-layer profile where 4 boundary/mid layers dominate KL drift
        hot = {2: 0.0025, 3: 0.0019, 18: 0.0016, 19: 0.0021}
        obs = {L: hot.get(L, 0.00001) for L in range(2, 39)}
        res = audit.run_adaptive_binary_bisect(
            lambda grp: sum(obs[L] for L in grp),
            start_layer=2,
            end_layer=38,
            protected_layers=(0, 1, 39),
            top_k=4,
            max_probes=10,
            baseline_total_kl=sum(obs.values()),
        )
        self.assertLessEqual(res["probes_used"], 10)
        self.assertEqual(set(res["top_layers"]), set(hot.keys()))
        self.assertEqual(res["recommended_dec_fp8_layers"], "0-3,18-19,39")
        self.assertEqual(res["recommended_pf_fp8_layers"], "0-3,18-19,39")
        self.assertTrue(any(c["pareto_optimal"] for c in res["pareto_candidates"]))
        self.assertGreater(res["pareto_candidates"][0]["pareto_efficiency"], 0.0)

        # CLI plan-binary-bisect with --observations JSON
        with tempfile.TemporaryDirectory(prefix="w5_bisect_cli_") as td:
            obs_p = Path(td) / "obs.json"
            out_p = Path(td) / "bisect.json"
            obs_p.write_text(json.dumps({str(k): v for k, v in obs.items()}), encoding="utf-8")
            rc = audit.main(["plan-binary-bisect", "--observations", str(obs_p), "--max-probes", "10", "--out", str(out_p)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(set(loaded["adaptive_bisect"]["top_layers"]), set(hot.keys()))

    def test_eval_topk_sched_budget_and_long_context_dry_run(self) -> None:
        import wave5_kl_sensitivity_audit as audit  # type: ignore[import-not-found]

        cmp = audit.compare_topk_schedules("2-39:512", "2-11:384,12-27:768,28-39:384")
        self.assertEqual(cmp["baseline"]["per_layer_k"][0], 0)
        self.assertEqual(cmp["baseline"]["per_layer_k"][1], 0)
        self.assertEqual(cmp["baseline"]["mean_k"], 512.0)
        self.assertEqual(cmp["candidate"]["early_mean_k"], 384.0)
        self.assertEqual(cmp["candidate"]["middle_mean_k"], 768.0)
        self.assertEqual(cmp["candidate"]["late_mean_k"], 384.0)
        self.assertAlmostEqual(cmp["middle_visibility_gain_pct"], 50.0, places=2)

        # Verify scoring detects both exact recall and misses
        suite = audit.build_long_context_eval_suite(context_tokens=32_768, seed=7)
        self.assertEqual(len(suite), 3)
        for task in suite:
            self.assertGreaterEqual(task["est_prompt_tokens"], 25_000)
            ok_sc = audit.score_long_context_response(task, task["reference_answer"])
            self.assertTrue(ok_sc["passed"])
            self.assertEqual(ok_sc["score"], 1.0)
            bad_sc = audit.score_long_context_response(task, "completely wrong answer")
            self.assertFalse(bad_sc["passed"])
            self.assertLess(bad_sc["score"], 1.0)

        with tempfile.TemporaryDirectory(prefix="w5_topk_cli_") as td:
            out_p = Path(td) / "topk_dry.json"
            rc = audit.main(["eval-topk-sched", "--dry-run", "--context-tokens", "4096,32768", "--out", str(out_p)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["mode"], "dry_run")
            self.assertEqual(rep["summary"]["tasks_passed"], 6)
            self.assertEqual(rep["summary"]["mean_score"], 1.0)


class _MockCompanionUpstream(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        self.recorded: list[tuple[str, bytes, dict[str, str]]] = []
        super().__init__(("127.0.0.1", 0), _MockCompanionHandler)


class _MockCompanionHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        self.server.recorded.append((self.path, b"", hdrs))  # type: ignore[attr-defined]
        if self.path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {"id": "DeepSeek-V4.1-Flash-1214", "object": "model", "root": "DeepSeek-V4.1-Flash-1214"},
                        {"id": "DeepSeek-V4.1-Flash-1214-deepconf", "object": "model", "root": "DeepSeek-V4.1-Flash-1214"},
                        {"id": "DeepSeek-V4.1-Flash-1214-smart", "object": "model", "root": "DeepSeek-V4.1-Flash-1214"},
                        {"id": "DeepSeek-V4.1-Flash-1214-strict", "object": "model", "root": "DeepSeek-V4.1-Flash-1214"},
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        clen = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(clen) if clen > 0 else b""
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        self.server.recorded.append((self.path, raw, hdrs))  # type: ignore[attr-defined]
        obj = json.loads(raw.decode("utf-8"))
        if self.path == "/v1/messages":
            body = json.dumps({"id": "msg_1", "model": obj.get("model"), "content": [{"type": "text", "text": "ok"}]}).encode("utf-8")
        else:
            body = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": 1,
                    "model": obj.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "adaptive-ok"}, "finish_reason": "stop"}],
                }
            ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class TestWave5CompanionAndCopyRepoSeed(unittest.TestCase):
    def test_companion_health_adaptive_passthrough_and_models_no_double_suffix(self) -> None:
        import cpu_sidecar as sidecar_mod  # type: ignore[import-not-found]
        import tsi_proxy as tsi_mod  # type: ignore[import-not-found]

        # Spare-core auto-capping leaves 6 pinned cores untouched on a 20-core Grace node
        self.assertLessEqual(sidecar_mod.compute_spare_cpu_workers(20, reserved_cores=6), 12)
        self.assertGreaterEqual(sidecar_mod.compute_spare_cpu_workers(20, reserved_cores=6), 2)

        # -adaptive resolves as non-mutating pass-through preserving exact model name
        cfg_unit = tsi_mod.TSIServerConfig(cpu_workers=4)
        res_ad = tsi_mod.resolve_tsi_request(
            {"model": "DeepSeek-V4.1-Flash-1214-adaptive", "messages": [{"role": "user", "content": "hi"}]},
            {},
            cfg_unit,
        )
        self.assertFalse(res_ad.active)
        self.assertEqual(res_ad.alias_mode, "adaptive_passthrough")
        self.assertEqual(res_ad.upstream_model, "DeepSeek-V4.1-Flash-1214-adaptive")

        upstream = _MockCompanionUpstream()
        up_t = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_t.start()
        cfg = tsi_mod.TSIServerConfig(
            upstream=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
            verify_code=True,
            cpu_workers=4,
            upstream_api_key="test-key-1214",
        )
        engine = tsi_mod.TSIEngine(cfg)
        proxy = tsi_mod.TSIProxyHTTPServer(("127.0.0.1", 0), engine)
        pr_t = threading.Thread(target=proxy.serve_forever, daemon=True)
        pr_t.start()
        try:
            def _req(method: str, path: str, body: dict | None = None, headers: dict | None = None):
                conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
                try:
                    raw_b = json.dumps(body).encode("utf-8") if body is not None else b""
                    h = dict(headers or {})
                    if body is not None:
                        h["Content-Type"] = "application/json"
                        h["Content-Length"] = str(len(raw_b))
                    conn.request(method, path, body=raw_b if body is not None else None, headers=h)
                    r = conn.getresponse()
                    return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
                finally:
                    conn.close()

            # 1. /health reports companion metadata, virtual models, verify_code, cpu_workers
            st_h, _, raw_h = _req("GET", "/health")
            self.assertEqual(st_h, 200)
            h_obj = json.loads(raw_h)
            self.assertEqual(h_obj["status"], "ok")
            self.assertEqual(h_obj["service"], "tsi-companion")
            self.assertTrue(h_obj["verify_code"])
            self.assertGreaterEqual(h_obj["cpu_workers"], 1)
            for req_suffix in ("-searchevo", "-code-fast", "-r5", "-best3", "-best4", "-deepconf", "-adaptive", "-auto", "-tsi"):
                self.assertIn(req_suffix, h_obj["virtual_models"])

            # 2. /v1/models exposes all virtual models with ZERO double-suffixing
            st_m, _, raw_m = _req("GET", "/v1/models")
            self.assertEqual(st_m, 200)
            m_ids = [m["id"] for m in json.loads(raw_m)["data"]]
            self.assertIn("DeepSeek-V4.1-Flash-1214-adaptive", m_ids)
            self.assertIn("DeepSeek-V4.1-Flash-1214-searchevo", m_ids)
            self.assertEqual(len(m_ids), len(set(m_ids)), "Duplicate model IDs in /v1/models")
            self.assertFalse(any("-deepconf-" in mid or "-smart-" in mid or "-adaptive-" in mid for mid in m_ids))

            # 3. /v1/models/<base>-adaptive returns 200
            st_m1, _, raw_m1 = _req("GET", "/v1/models/DeepSeek-V4.1-Flash-1214-adaptive")
            self.assertEqual(st_m1, 200)
            self.assertEqual(json.loads(raw_m1)["root"], "DeepSeek-V4.1-Flash-1214")

            # 4. POST /v1/chat/completions -adaptive passes raw JSON verbatim & injects configured upstream key
            before = len(upstream.recorded)
            payload = {"model": "DeepSeek-V4.1-Flash-1214-adaptive", "messages": [{"role": "user", "content": "ping"}]}
            st_p, hdrs_p, raw_p = _req("POST", "/v1/chat/completions", payload)
            self.assertEqual(st_p, 200)
            self.assertEqual(hdrs_p.get("x-tsi-mode"), "adaptive-passthrough")
            self.assertEqual(json.loads(raw_p)["model"], "DeepSeek-V4.1-Flash-1214-adaptive")
            rec_path, rec_raw, rec_hdrs = upstream.recorded[before]
            self.assertEqual(rec_path, "/v1/chat/completions")
            self.assertEqual(json.loads(rec_raw), payload)
            self.assertEqual(rec_hdrs.get("authorization"), "Bearer test-key-1214")

            # 5. POST /v1/messages -adaptive passes raw JSON verbatim
            before_a = len(upstream.recorded)
            ant_payload = {"model": "DeepSeek-V4.1-Flash-1214-adaptive", "messages": [{"role": "user", "content": "ping"}]}
            st_a, hdrs_a, _ = _req("POST", "/v1/messages", ant_payload)
            self.assertEqual(st_a, 200)
            self.assertEqual(hdrs_a.get("x-tsi-mode"), "adaptive-passthrough")
            self.assertEqual(json.loads(upstream.recorded[before_a][1])["model"], "DeepSeek-V4.1-Flash-1214-adaptive")
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()
            engine.sidecar_pool.shutdown(wait=True)

    def test_export_copy_repo_seed_binary_format_and_determinism(self) -> None:
        import cpu_sidecar as sidecar_mod  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="copy_seed_") as td:
            root = Path(td)
            repo_a = root / "repo_a"
            repo_a.mkdir()
            (repo_a / "alpha.py").write_text("def add(x, y):\n    return x + y\n", encoding="utf-8")
            (repo_a / "beta.py").write_text("def mul(x, y):\n    return x * y\n", encoding="utf-8")
            # Build minimal ByteLevel BPE tokenizer.json
            b2u = sidecar_mod._gpt2_bytes_to_unicode()
            vocab = {b2u[b]: b for b in range(256)}
            vocab["def"] = 256
            vocab["Ġreturn"] = 257
            tok_p = root / "tokenizer.json"
            tok_p.write_text(
                json.dumps(
                    {
                        "decoder": {"type": "ByteLevel"},
                        "model": {
                            "type": "BPE",
                            "vocab": vocab,
                            "merges": ["d e", "de f", "Ġ r", "Ġr e", "Ġre t", "Ġret u", "Ġretu r", "Ġretur n"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out1 = root / "seed1.bin"
            out2 = root / "seed2.bin"
            r1 = sidecar_mod.export_copy_repo_seed([repo_a], tok_p, out1, prefer_hf_tokenizers=False)
            r2 = sidecar_mod.export_copy_repo_seed([repo_a], tok_p, out2, prefer_hf_tokenizers=False)

            self.assertEqual(r1["files_indexed"], 2)
            self.assertGreater(r1["token_count"], 10)
            self.assertEqual(r1["sha256"], r2["sha256"], "CopyRepoSeed export must be deterministic")

            raw = out1.read_bytes()
            self.assertEqual(raw[:8], b"DSRS\x00\x00\x00\x01")
            (cnt,) = struct.unpack_from("<I", raw, 8)
            self.assertEqual(cnt, r1["token_count"])
            self.assertEqual(len(raw), 12 + 4 * cnt)

            loaded = sidecar_mod.load_copy_repo_seed(out1)
            self.assertEqual(len(loaded), cnt)
            self.assertIn(256, loaded)  # `def` merged token ID
            self.assertTrue(all(0 <= tid < r1["vocab_size"] for tid in loaded))


@unittest.skipUnless(_HAS_CFMLP_TRAINER, "train_cfmlp_w5.py not present")
class TestWave5CFMLPTrainer(unittest.TestCase):
    def _make_synthetic_step_log(self, path: Path, *, batch_c: int, n_reqs: int, seed: int) -> None:
        rng = random.Random(seed)
        lines: list[str] = []
        for qi in range(n_reqs):
            lines.append(json.dumps({"req": qi, "batch_c": batch_c, "temperature": 0.0 if qi % 3 else 0.7}))
            prev_drafts = [100, 101, 102, 103, 104, 105, 106]
            for st in range(14):
                # Feature signal: shipped c[j] is biased/noisy, while margin[j] + logp[j] predict true acceptance!
                c = [rng.uniform(-1.5, 1.5) for _ in range(5)]
                margin = [rng.uniform(0.0, 4.0) for _ in range(5)]
                logp = [rng.uniform(-3.0, -0.05) for _ in range(5)]
                cf = c + margin + logp
                # True survival depends strongly on nonlinear combination of margin and logp (and batch regime!)
                acc = 0
                for j in range(5):
                    true_logit = 0.4 * c[j] + 1.3 * (margin[j] - 1.8) + 1.1 * (logp[j] + 1.2) - (0.35 if batch_c > 1 else 0.0)
                    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, true_logit))))
                    if rng.random() < p:
                        acc += 1
                    else:
                        break
                surv = [1.0] * 7
                for j in range(7):
                    surv[j] = round(max(0.05, 0.9 ** (j + 1)), 4)
                if st == 0:
                    rec = {"i": 0, "R": 1, "n": 1, "in": [42], "d": list(prev_drafts), "s": surv, "cf": cf, "batch_c": batch_c}
                else:
                    rec = {
                        "i": st,
                        "R": 6,
                        "n": acc + 1,
                        "in": [42] + prev_drafts[:5],
                        "d": list(prev_drafts),
                        "s": surv,
                        "cf": cf,
                        "batch_c": batch_c,
                    }
                lines.append(json.dumps(rec))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_synthetic_ingest_train_gate_and_exact_dspark_binary_roundtrip(self) -> None:
        import train_cfmlp_w5 as tr  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="cfmlp_w5_") as td:
            root = Path(td)
            solo_log = root / "solo.jsonl"
            batch_log = root / "batch64.jsonl"
            self._make_synthetic_step_log(solo_log, batch_c=1, n_reqs=24, seed=101)
            self._make_synthetic_step_log(batch_log, batch_c=64, n_reqs=24, seed=202)

            # Synthetic DSGB10_FEAT_DUMP binary matching prefill.cu (0x44465432 header + M toks + BF16 payload)
            fd_dir = root / "feat_dump"
            fd_dir.mkdir()
            m_toks = 4
            hdr = struct.pack("<8i", tr.FEAT_DUMP_MAGIC, 0, m_toks, 1, 0, 0, 0, 0)
            toks = struct.pack("<4i", 10, 20, 30, 40)
            bf16_payload = b"\x00\x3f" * (m_toks * tr.FEAT_DUMP_ROW_ELEMS)
            (fd_dir / "c0000000.a0.bin").write_bytes(hdr + toks + bf16_payload)

            ds_bin = root / "cfw5_traces.bin"
            rc_col = tr.main(
                [
                    "collect",
                    "--offline-only",
                    "--step-log",
                    str(solo_log),
                    "--batch-step-log",
                    f"C=64:{batch_log}",
                    "--ingest-feat-dump",
                    str(fd_dir),
                    "--out",
                    str(ds_bin),
                ]
            )
            self.assertEqual(rc_col, 0)
            self.assertTrue(ds_bin.is_file())
            self.assertEqual(ds_bin.read_bytes()[:8], tr.CFW5_DATASET_MAGIC)
            meta = json.loads(ds_bin.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["feat_dump"]["chunks_validated"], 1)
            self.assertEqual(meta["feat_dump"]["total_tokens"], 4)

            loaded_recs = tr.load_cfw5_dataset(ds_bin)
            self.assertGreater(len(loaded_recs), 400)
            self.assertTrue(any(r.batch_c == 1 for r in loaded_recs))
            self.assertTrue(any(r.batch_c == 64 for r in loaded_recs))

            # Identity baseline `.bin` (exact 5536 bytes, a=1, zero hidden weights -> equals shipped head)
            base_bin = root / "cfmlp_1214_w1g.bin"
            W_id = {
                "mu": [0.0] * 15,
                "sd": [1.0] * 15,
                "w1": [[0.0] * 15 for _ in range(64)],
                "b1": [0.0] * 64,
                "w2": [[0.0] * 64 for _ in range(5)],
                "b2": [0.0] * 5,
                "a": [1.0] * 5,
            }
            tr.save_cfmlp_bin(base_bin, W_id)

            # Train with pure stdlib backend -> MUST strictly beat identity baseline and pass exact binary check!
            out_bin = root / "cfmlp_1214_w5.bin"
            rpt_json = root / "train_report.json"
            rc_tr = tr.main(
                [
                    "train",
                    "--dataset",
                    str(ds_bin),
                    "--baseline",
                    str(base_bin),
                    "--out",
                    str(out_bin),
                    "--epochs",
                    "18",
                    "--backend",
                    "stdlib",
                    "--report-json",
                    str(rpt_json),
                ]
            )
            self.assertEqual(rc_tr, 0)
            self.assertTrue(out_bin.is_file())
            raw_out = out_bin.read_bytes()
            self.assertEqual(len(raw_out), 5536)
            vrep = tr.validate_cfmlp_bytes(raw_out)
            self.assertTrue(vrep["ok"], f"Binary validation failed: {vrep}")
            self.assertEqual(vrep["words"], 1384)
            self.assertGreater(vrep["min_sd"], tr.CF_SD_MIN)
            self.assertEqual(tr.main(["verify", str(out_bin)]), 0)

            rep = json.loads(rpt_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["accepted"])
            self.assertTrue(rep["strictly_improved"])
            self.assertLess(rep["cand_val_bce"], rep["baseline_val_bce"])

            # Strict gate auto-rejects when required improvement is impossible (does NOT overwrite out_reject!)
            out_reject = root / "cfmlp_rejected.bin"
            rc_rej = tr.main(
                [
                    "train",
                    "--dataset",
                    str(ds_bin),
                    "--baseline",
                    str(out_bin),
                    "--out",
                    str(out_reject),
                    "--epochs",
                    "4",
                    "--min-improvement",
                    "5.0",
                    "--backend",
                    "stdlib",
                ]
            )
            self.assertEqual(rc_rej, 2)
            self.assertFalse(out_reject.exists())


class TestWave5DreamingCheckAndOpSec(unittest.TestCase):
    @unittest.skipUnless(_HAS_DREAMING, "dreaming/ directory not present in standalone mirror")
    def test_pico_dream_check_1214_and_tier2_timer_safety(self) -> None:
        import pico_dream  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="check1214_") as td:
            cfg_p = Path(td) / "dreaming.toml"
            rc_ok = pico_dream.main(["--config", str(cfg_p), "--check-1214", "--json"])
            self.assertEqual(rc_ok, 0)

            rc_dry = pico_dream.main(["--config", str(cfg_p), "--install-tier2-timer", "--dry-run"])
            self.assertEqual(rc_dry, 0)

            # Mutating config to enable Tier 3 MUST fail --check-1214 and block --install-tier2-timer!
            bad_cfg = pico_dream.load_config(cfg_p)
            bad_cfg["general"]["tier3_opt_in"] = True
            bad_rep = pico_dream.run_check_1214(bad_cfg)
            self.assertFalse(bad_rep["ok"])
            self.assertFalse(bad_rep["checks"]["tier3_strictly_off"])

    def test_zero_opsec_leaks_across_phase_j_tools_and_dreaming(self) -> None:
        # Construct OpSec patterns dynamically so this test file itself stays 100% OpSec-clean
        opsec_patterns = [
            re.compile("192" + r"\.168\."),
            re.compile("10" + r"\.20\."),
            re.compile("10" + r"\.0\."),
            re.compile("michael" + "deblok", re.IGNORECASE),
            re.compile("sp" + r"ark[1-4]", re.IGNORECASE),
            re.compile("C:" + r"\\" + "Users" + r"\\", re.IGNORECASE),
            re.compile(r"(?<![A-Za-z])" + "D:" + r"\\"),
        ]
        scan_files: list[Path] = []
        for p in (_COMPANION_SH_PATH, _COMPANION_SVC_PATH, _CFMLP_TRAINER_PATH, _KL_AUDIT_PATH):
            if p.is_file():
                scan_files.append(p)
        scan_files.extend(sorted(_THIS_DIR.glob("*.py")))
        if _HAS_DREAMING:
            for p in sorted(_DREAMING_DIR.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md", ".example", ".service", ".timer", ".sh"):
                    scan_files.append(p)

        self.assertGreater(len(scan_files), 0)
        for fp in scan_files:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for pat in opsec_patterns:
                m = pat.search(txt)
                self.assertIsNone(m, f"OpSec match {pat.pattern!r} in {fp.name}: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main()
