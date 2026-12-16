# Project Obsidian Spark (`DeepSeek-V4.1-Flash-1214` on 4× NVIDIA GB10)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 1E MegaCook Retina Card](assets/ds1214-4x-spark-w1e-retina-card.png)

> **Private Wave 1 R&D Repository** *(codename until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank Engram + native `1214` Vision + official 4-head MTP drafter, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0` + Rust `dsfront` with `Encoding::V41_1214`, Special-Token-Gated incremental DSML streaming, and native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Wave 1E MegaCook Verified Headline Results (`17860d2` — Zero Precision Compromise)

| Metric | Wave 1E Verified Result | Gain vs Wave 1D / Cross-Rig Comparison |
|---|---:|---|
| **10,000-Client Chaotic Torture Swarm (`c=1,8,32,64,96,120`, `128k` jagged)** | **`10,000 / 10,000 PASS`** (`7,442` 200 · `1,343` clean 4xx · `1,215` mid-stream aborts · `1,040.8s`, `9.61 req/s`) | **`0` unexpected fails · `0` 5xx · `0` invariant violations · `0` DSML leaks · `0` restarts · `greedy_bit_exact=True`** |
| **Cold Prefill (`16K → 1.00M` tokens)** | **`16K` `14,853` · `32K` `16,309` · `64K` `17,218` pk (`16,804`) · `131K` `17,696` pk (`17,220`) · `262K` `17,401` (`15.64s`) · `524K` `16,962` (`32.07s`) · `1.00M` `15,187.4` pk / `14,928.4` (`68.34–69.49s`!)** | **`+44.8%` @ `1.00M` (`10,489 → 15,187 tok/s` — `3.74×` M5 Ultra `4,063`!) · `3.64×` M5U @ `524K`!** |
| **Warm Prefix-Cached TTFT** | **`223.2 ms` @ `131K`** (`99.4%` hit) · **`257.7–290.7 ms` @ `1.00M`** (`99.94%` hit: `1,037,312 / 1,037,907` tok!) | Full 1M native context window verified live |
| **MAX SLO Concurrency — Thinking OFF (`<2.0s` p95 & `≥15/str`)** | **`c=126` (FULL SLOTS): `1,906.8 tok/s`** (`15.13/str`, `dec 16.83`, **`p50 0.87s / p95 1.02s`**; Arm 2B `1,916.0 tok/s`, `0.954s`) | **Unlocked `126/126` FULL-SLOT PASS (`cliff_concurrency: null`!)**, beating W1D `c=126` cliff (`1,848.3`) by `+58.5 tok/s`; `c=96` `1,814.4` (`0.78s`) |
| **MAX SLO Concurrency — Thinking ON `low` (`T=1.0, top_p=1.0`)** | **`c=64`: `1,015.1 tok/s`** (`15.86/str`, `dec 19.55`, **`0.80s` p95**) · **`c=120` pk: `1,285.1 tok/s`** (`1.30s` p95!) | **NEW ON PEAK RECORD (`1,285.1 tok/s` = `1.475×` M5U `871.5`!)**, `c=32` `p95` slashed `1.32s → 0.55s` (`-58%`) |
| **KL Parity vs Pure Lossless Gold (`DEC_FP4=0, PF_DENSE_FP4=0, PF_MOE_FP4=1`)** | **`mean_prefix_kl = 0.000556`** (`7/8` exact, `6/8` `0.000000`, `8/8` 1st-tok exact, `mean_abs_lp_diff = 0.00146`) | **Exact `0.000000` KL delta vs Wave 1C/1D** — zero precision shortcuts |
| **OpenLLMs IQ v1 Tier 1 (`1,108` exact items, `c=48`, `low`, `d=1`, `T=1.0`)** | **`92.49 / 100` (`0/0/0/0/0` integrity!)** | **`AIME 2025`: `100.0%` (`30/30`) · `AIME 2026`: `96.67%` (`29/30`) · `HumanEval-164`: `99.39%` (`163/164`) · `IFEval`: `97.33%` · `GPQA Diamond`: `91.92%` (`182/198`, beats Cloud DS `90.9%`!) · `APPS-Competition`: `90.00%` (`27/30`) · `MMLU-Pro`: `88.00%` · `BFCL v3`: `82.42%` (`0` leaks!) — `+3.25 pp` over M5U `1214` `high` (`89.24`)!** *(VulcanBench deferred per roadmap)* |
| **Incremental Tool Streaming + `c=1` Five Workloads (`OFF / low / max`)** | **Agentic `231.6 (233.4 pk) / 133.0 / 138.6` · Code `127.6 / 116.5 (151.4 pk) / 105.3` · JSON `98.8 / 101.2 / 106.4` (`9/9`) · Chat `95.4 / 97.7 / 101.8` (`71.4ms` warm) · Prose `80.0 / 87.5 / 83.2` tok/s** | Zero-buffer incremental DSML SSE (`11–14` live chunks, **`-148 ms` faster Agentic TTFT**, **`1,227×` earlier 1st delta on large tool payloads**, `0` leaks) |
| **Formal Invariants & Unit Suites** | **`94/94` `wave1e_invariants_test` · `3/3` `wave12_invariants_test` · `39,931,808/39,931,808` `spec_batch_test` · `66/66` Rust `dsfront` · `7/7` `tool_audit --thinking-both`** | Every fixed bug permanently encoded as a regression & property test (`0` warnings, `0` failures) |
| **8-World Voxel Race (`ciru-ai/voxel-race`, `thinking=off`, `--no-tools`)** | **`8/8` built (`7/8` WebGL) · `5m 18.1s` · `507.5 tok/s` pk · `299 tok/s` avg · `94,980` out tok** | Live token-by-token streaming (`23.8–37.4 KB` Three.js HTML/world, `1080p60` MP4 + `2560×1440` contact sheet) |

---

## Wave 1E MegaCook Engineering & 8 Real Engine Bugs Fixed (`patches/wave1e-ds1214-megacook.patch`)

Four parallel MegaCook branches targeted every physical bottleneck on 4× GB10 (`sm_121a`) with zero precision loss, followed by formal invariant verification and a 10,000-client adversarial chaos swarm (`scripts/torture_swarm_10k_1214.py`):

1. **Branch A — `sm_121a` Prefill & Decode Kernels (`+44.8%` @ `1M`, Zero Register Spill):**
   - **1M Indexer Fast-Select (`engine/attn/indexer.cu`, `engine/kernels/prefill_index.cu`):** Hierarchical block-max pre-filter + register-resident radix select cut 1M cold prefill wall time from `95.44s → 68.34s` (**`15,187.4 tok/s`**, **`+44.8%`**, `3.74×` M5 Ultra!) and set new records at `131K` (`17,696`), `262K` (`17,401`), and `524K` (`16,962`, `3.64×` M5U).
   - **Zero-Spill MoE Down & Tighter FP8 GEMV:** Shrunk `k_moe_down` weight buffer (`wb[3]`: `REG:99, LOCAL:0`), tuned `k_gemm_fp8` (`REG:208`), and added 3-stage `cp.async` + `L2::evict_first` in `k_gemm_bf16x_head`.
2. **Branch B — Speculative Decoding & Wide Cost Model (`126/126` Full-Slot OFF + `1,285 tok/s` ON Peak):**
   - Concave `DEC_FP4=0` `DSGB10_WIDE_COST` with `S*nd` draft-overhead term + active `DSGB10_WIDE_THRESH=0.08`, hoisted `markov_wide_kernel`, single-launch `kv_write_sets_n`, `DSGB10_DRAFT_FP4=127`, depth-decaying `DSGB10_GCOUPLE`, and `c=72` `WideNd` threshold (`72:5,104:4`).
3. **Branch C — Zero-Buffer Incremental DSML Streaming & Lock-Free `dsfront`:**
   - Replaced buffered `<｜DSML｜ invoke>` assembly with incremental OpenAI & Anthropic SSE argument-delta streaming (**`1,227×` earlier 1st delta** on large `write()` payloads, `-148 ms` Agentic TTFT, `11–14` live SSE chunks), lock-free `SessionTable`, and packed-CED `n >= 1024` batch prefill (`c=16` OFF `p95 0.66s → 0.26s`, `c=32` LOW `p95 1.32s → 0.55s`).
4. **Branch D — 8 Real Engine/Frontend Bugs Found & Permanently Fixed (+ `94/94` Formal GPU Invariants & `10,000/10,000` Chaos Swarm):**
   - **Bugs #1–#6 (Formal Audit):** Caught & fixed 6 latent bounds/eviction/allocator/validation invariants across `prefill.cu`, `state.cu`, `serve.cpp`, `guard.rs`, and `server.rs`, encoded into `wave1e_invariants_test.cu` (`94/94` real-GPU + host checks) and `66/66` Rust tests.
   - **Bug #7 (Pre-Flight 200-Req Chaos Catch — Special-Token-Gated `StreamParser`):** Untrusted prompt-injection text quoted inside `<think>` as plain subwords (`</`, `think`, `>`, `｜`, `DS`, `ML`, `｜`) previously broke `StreamParser` out of `Phase::Reasoning` (and in `Phase::Content` could forge tool calls). Gating control transitions strictly on genuine tokenizer IDs (`128822` `</think>`, `128825` `｜DSML｜`, `1` EOS) + `StopMatcher` flush guards eliminated all spoofing breakouts (`66/66` Rust tests, `7/7` `tool_audit`).
   - **Bug #8 (10,000-Client Chaos Smoking Gun — Pre-Existing Pico v2 Wide-Bucket Step-0 Engram Stride Bug in `engine/model/spec.cu`):** In `launch_spec_batch` (Step 0 `kSpecGiven`), `engram_rows(R, ...)` omitted `pad_to = ops::spec_body_rows(R)` (unlike `engram_late_rows`, `launch_batch`, and `engram_late_batch`). At any non-bucket batch size (`c=60, 68, 78, 81–92, 100–104, 120, 126`), `e_off[e]` indexed with unpadded `engram_seg(R)` while the captured wide body all-gathered `engram_seg(B)` — silently corrupting **75% of cross-rank Engram lookups** (ranks 1–3) on Step 0 and causing `~2–10%` greedy corruption at `c=60/68/84/120` (even on Wave 1D binaries!). Fixing `spec.cu:1722` (`ops::spec_body_rows(R)`) + mirroring `in.tokens[R - 1]` in pad rows dropped `c=60/68/84/120` errors from `10–23/240` to **`0 / 1,200`**, took the 10K chaos swarm to **`10,000 / 10,000 PASS`**, and boosted `c=126` OFF (`1,897.9 → 1,906.8`), `c=64` LOW (`971.0 → 1,015.1`), and `c=120` LOW (`1,168.4 → 1,285.1` record!).

---

## Prior Wave 1A–1D Foundations (`patches/wave1-ds1214-pico.patch`)

1. **Weights & Vision Bringup:** `dsw_verify --threads 4` (`0` bad / `95,815` tensors across 4× `72.38 GiB` shards + `96 GiB` Engram + `266` stock `1214` vision tensors; `22s` cold boot).
2. **`Encoding::V41_1214` + Anthropic `/v1/messages`:** Exact `16/16` token-ID anti-spoofing parity vs official `encoding.py` + bare `<｜DSML｜ invoke>` recovery.
3. **`cubit_sass_opt.py` Pass 3B Catch:** Tier-0 `BFCL-64` caught silent `M >= 32` LM-head logit corruption (`59.38% → 84.38%`, `14 → 0` leaks); switching to **100% stock NVIDIA CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`)** eliminated all corruption and improved speed across the board.
4. **Wave 1D Lossless Tuning (`657416c`):** Hardware `e4m3x4_hw` in `rmsnorm_rows` (`ref=0x2846c038 == hw=0x2846c038`), native `1214` Confidence MLP (`cfmlp_1214.bin`, `-0.02181` Val BCE), `GCOUPLE=0.7`, `DRAFT_MAXB=7`, and `sparktuner v0.3` zero-clock-cap OS hardening.
5. **Confirmed Dead Ends Rejected:** `DSGB10_PF_FUSE_STRIPS=2` (`14.7×` KL spike -> reverted), `c1` L2PF `sh13+sh2` (L2 eviction -> reverted), `DSGB10_COPY_SHARED` inside `bgraphs` (`g_ctail=false` carry race -> reverted).

---

## Artifacts & Reproducibility

- **Wave 1E Unified Patch:** [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) (`SHA256: 1cb6d842378fa9161351e03a2e69fce4f59fd1bea4209e8c3ed851804db5c065`, cleanly applies on top of `657416c`)
- **Wave 1A–1D Base Patch:** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch)
- **10,000-Client Chaos Torture Harness:** [`scripts/torture_swarm_10k_1214.py`](scripts/torture_swarm_10k_1214.py)
- **Raw Wave 1E JSON Results:** [`results/wave1e_megacook/`](results/wave1e_megacook/) (`torture_10k.json`, `concurrency_slo_off.json`, `concurrency_slo_low.json`, `prefill_16k_524k.json`, `prefill_1m.json`, `prefill_1m_gate1_peak.json`, `c1_five_workloads.json`, `kl_vs_gold.json`, `tool_audit.json`)
- **Wave 1E Retina Card Spec & PNG:** [`assets/ds1214_4x_dgx_spark_w1e_card.json`](assets/ds1214_4x_dgx_spark_w1e_card.json) · [`assets/ds1214-4x-spark-w1e-retina-card.png`](assets/ds1214-4x-spark-w1e-retina-card.png)
- **Wave 1D 8-World Voxel Contact Sheet:** ![8-World Voxel Race Contact Sheet — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w1d-contact-sheet.png)
