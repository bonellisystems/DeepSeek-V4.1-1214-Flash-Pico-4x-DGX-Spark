# Opt-In Test-Time Superintelligence (TSI) Harness (Wave 5)

Zero-dependency (Python 3.10+ stdlib only) OpenAI- & Anthropic-compatible proxy/router sitting
cleanly in front of `dsfront` (`http://127.0.0.1:8888/v1`).

## Guarantees
- **100% Frozen Stock Weights & Zero Contamination:** Pure inference-time orchestration; zero
  benchmark-specific strings, keywords, dataset templates, or test-suite peeking.
- **Strictly Opt-In / Zero Default Regression:** Requests to the base model ID (e.g.
  `DeepSeek-V4.1-Flash-1214`) are forwarded transparently with byte-identical SSE streaming,
  tool-call pass-through, and zero overhead.

## Modules
- `tsi_proxy.py`: OpenAI/Anthropic proxy, virtual alias router, Parallel `K=3` First-Pass Verified
  Code, and Consilience DeepConf parallel consensus with temporal asymmetry & stream early-abort.
- `searchevo.py`: SearchEvo 4-Layer Frozen-Weight Agent Harness (L1 Research & Entity/State-Tracking
  Planning, L2 `<0.2 ms` Swift Adaptive Thinking Budget & Redundant Tool-Loop Control, L3 Evidence
  Memory Ledger + `>16K` Lost-in-the-Middle Boilerplate Dedup & Head/Tail Context Anchoring, L4
  Draft-07 Schema Guard + Idempotent Retrieval Cache + Idle Grace CPU Predictive Prefetcher).
- `cpu_sidecar.py`: 80-Core Grace CPU Live Sidecar Verifiers (`GraceCPUSidecarPool`, live
  `StreamingSyntaxChecker` for Python/JS/HTML, `<5 ms` sandboxed `<think>` micro-arithmetic &
  algebraic identity verifier, and `O(N)` `RepoSuffixAutomaton` for instant repo-matched drafts).
- `verifiers.py`: Isolated Python doctest/assert/IO/boundary sandbox, JS `node --check` + structural
  syntax verifier, static HTML/DOM/WebGL/GLSL verifier, programmatic constraint checker, and
  Draft-07 JSON Schema validator.
- `compaction.py`: Sticky epoch-watermark `SIM` 1M-horizon context compaction (`emergency_tokens=750_000`,
  `recompact_min_new_turns=20`, protected tail, >98% KV-cache hit rate).

## Opt-In Virtual Models
- `<model>-searchevo`: Full SearchEvo 4-Layer Agent Harness (L1–L4) + adaptive thinking budget +
  `>16K` Lost-in-the-Middle context anchoring + `<think>` micro-arithmetic check + SIM compaction.
- `<model>-r5`: Parallel `K=3` First-Pass Execution-Verified Code + bounded fallback repair
  (Python doctests/asserts/IO-pairs/boundaries + JS `node --check` + HTML/WebGL/GLSL audit).
- `<model>-code-fast`: Low-latency Parallel `K=3` First-Pass Verified Code (instant 1x-latency
  first-pass short-circuit canceling stragglers, at most 1 targeted fallback repair).
- `<model>-deepconf`: Consilience DeepConf Parallel Consensus (`K=4` with `logprobs` sliding-window
  confidence, lowest-10% floor, early-explore -> late-lock temporal convergence slope, and early
  abort of dying low-confidence streams).
- `<model>-best3` / `<model>-best4`: 1x-Latency Parallel Consensus upgraded with Consilience scoring
  whenever `logprobs` are present, instant majority short-circuit, and deterministic tie-break judge.
- `<model>-auto`: Programmatic formatting/constraint verifiers + Draft-07 tool-call schema validation
  + 1M-horizon `SIM` context compaction.
- `<model>-tsi`: Unified Smart Router (auto-dispatches code -> parallel `-r5`, math/MCQ/deduction ->
  Consilience `-best3`, constraints/tools/long-context -> `-auto` + SearchEvo L2/L3/L4, ordinary chat
  -> fast single-pass `d=1`).
- Legacy compatible aliases also exposed: `<model>-tsi-k3`, `<model>-tsi-code`, `<model>-tsi-compact`.

## CLI Launch
```bash
python3 tools/tsi_harness/tsi_proxy.py \
  --listen 127.0.0.1:8889 \
  --upstream http://127.0.0.1:8888/v1 \
  --verify-code \
  --parallel-code-k 3 \
  --emergency-tokens 750000 \
  --recompact-min-new-turns 20
```

## Tests
```bash
pytest -v tools/tsi_harness/
```
