# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 4 Post-Wave Ratchet 4K Retina Card](assets/ds1214-4x-spark-w4-retina-card.png)

> **Latest Verified & Benchmarked Release: Wave 4 Base (`79a64c4`) Below** | **⚠️ Wave 4 — Phases A–J (`2b800f4`): BETA — NOT BENCHMARK-TESTED YET** (unit/invariant/KL/smoke-checked only; full speed, concurrency, prefill, intelligence, chaos, and Voxel benchmarks have not been run yet)  
> Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **stock checkpoint weights on disk** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx; `0` abliteration, `0` fine-tuning, `0` LoRAs, `0` `1017` artifacts).

---

## ⚠️ [BETA — NOT BENCHMARK-TESTED YET] Wave 4 — Phases A–J (`2b800f4` · `patches/wave5-ds1214-iq-speed.patch`, `scripts/start-1214-w5.sh`, `scripts/start-tsi-companion.sh`)

> [!WARNING]
> **BETA — Not benchmark-tested yet.** These unbenchmarked **Wave 4 — Phases A–J (`2b800f4`)** additions have only passed compile, SASS, GPU invariant, `compute-sanitizer`, Rust/Python unit, live KL parity, and 10-way smoke checks. Full canonical speed, concurrency, cold prefill, intelligence, 10K chaos, and Voxel benchmarks have **not** been run yet (so this stays **Wave 4**, not Wave 5). Use **Wave 4 Base (`79a64c4`)** below (`scripts/start-1214-w4.sh`) for verified, benchmarked production numbers.

Built across **10 parallel non-overlapping phases (`A–E` + `F–J`, `0` merge conflicts)** on **100% stock CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`)** + **zero-new-crate Rust `dsfront`** + **Python stdlib `tsi_harness` / `dreaming`**, keeping **100% unmodified stock target weights on disk**. Full Phases A–J multi-hour benchmark suites are intentionally skipped pending the upcoming new benchmark suite; all engineering, SASS, sanitizer, GPU invariant, Rust, Python, live KL parity, and 10-way live end-to-end checks passed:

- **Merged Verification Gates (Phases A–J, 100% PASS):**
  - **SASS / Register Spills (`30` `.cu.o`, `737` kernels, `3,247` `LDGSTS`):** **`0 / 737` `LOCAL>0`**, **`0` hot `STACK>0`**, **`0 / 3,247` odd-`UR` `LDGSTS`**.
  - **10 Real-GPU Invariant Suites + `compute-sanitizer`:** `wave5a` **`41/41`** (`0` memcheck/initcheck) · `wave5b` **`34/34`** (`0` memcheck) · `wave5c` **`6/6`** (`0` memcheck) · `wave5f` **`15/15`** (`0` memcheck) · `wave5g` **`8/8`** (`0` memcheck) · `wave5h` **ALL PASS** (`0` memcheck/initcheck/synccheck) · `wave4` **`8/8`** · `wave3b` **`9/9`** · `wave3` **`14/14`** · `wave2` **`29/29`**.
  - **Native Rust `dsfront` & Python `tsi_harness` / `dreaming`:** **`109/109`** `cargo test --release` (`0` warnings, `0` new crates) + **`58/58`** `pytest` on Grace ARMv9 (`55/55` on Windows mirror) + `pico_dream.py --check-1214` **`9/9` PASS**.
  - **Live 4-Node KL Parity vs Wave 4 ([`results/wave5_iq_speed/kl_final.json`](results/wave5_iq_speed/kl_final.json)):** **`exact_texts 1/8 → 2/8` (`2×`)** · **`token_match_rate 36.19% → 38.70%` (`+2.51 pp`)** · **`mean_prefix_kl 0.013008 → 0.012772` (lower)** · **`mean_abs_lp_diff 0.02949 → 0.02713` (`-8.0%`)**.
  - **Live 10-Way Smoke Check (`:8888/v1` + `:8889/v1`, `0` restarts, `10–12 GiB` MemAvailable/rank):** `DSGB10_FP8X=1` compressed **`131` real `1214` FP8 matrices + `cert.h8` (`414.7 → 381.2 MiB`, `0` bit errors)** · Base Code OFF **`154.6 tok/s`** · Base Prose OFF **`90.6 tok/s`** · 16K Cold PF **`16,445.9 tok/s`** (`1.12s`, exact recall) · `-adaptive` EASY **`0.28s`** (`1.00×` solo compute) & HARD **`2.92s`** (`correct=True`, `32%` faster than `-deepconf`) · `-strict` (`0x05` mid-stream jump-forward) **`0.34s`** · `-smart` **`0.28s`** · Tool Call `0.70s` · `:8889` `-searchevo` **`0.68s`** & `-code-fast` (`K=3` parallel verified) **`0.53s`** (`first_pass_hits=1`).
- **What Shipped Across All 10 Phases (`A–J`):**
  1. **Phase A (`ded76a9`):** Formally sound `k_ub_chord` (`PF_IDX_PRUNE=2`, `safe_warp_norm_ru`, `f2bf_ru` + `-0.0→+0.0`, `0/32,768` diffs on `1e-22 × 1e+28` inputs), `FWHT-16/32` Walsh-Hadamard NVFP4 QK (`DSGB10_PF_ATTN_HAD=1|2`, `3.37×` lower outlier MSE), layer-balanced sparse indexer budgets (`DSGB10_PF_IDX_TOPK_SCHED` up to `K=4096`), surgical `DSGB10_PF_FP8_LAYERS` + `DSGB10_PF_MOE_DET`.
  2. **Phase B (`5e8ffb6`, `ae61acc`):** Block-32 Walsh-Hadamard decode MXFP4 (`DSGB10_DEC_HADAMARD=1`, `4.1–4.4×` lower GEMV MSE), outlier-safe 3-mode `DSGB10_FP4_MSE` (`1` = `{e0, e0-1}` default), surgical `DSGB10_DEC_FP8_LAYERS`, MTP-confidence & structured-boundary exact 6/6 MoE (`DSGB10_OEA_CONF_EXACT=1`, `DSGB10_STRUCT_EXACT=1`), GB10 24 MiB L2 persistence pinning (`DSGB10_L2_PIN=1`), opt-in `0.000 ms` `EDT`/`min_p`/contrastive sampling (default OFF).
  3. **Phase C (`57d2959`):** Hardened `DSGB10_CF_MLP_BATCH=1` + `226-TFLOPS` `k128` MXFP4 drafter batch head + `DSGB10_DRAFT_ASYNC_MH=1`, `DSGB10_WIDE_PINGPONG=1`, bit-exact lossless FP8 (`e4m3`) dense weight codec (`fp8x`, `0` bit diffs across `83.9M` weights), Zipfian S3-FIFO hot-RAM Engram (`1536 MiB/rank`), CRC32 Peer-RAM KV spill (`512 MiB/rank`), immutable `CopyRepoSeed`.
  4. **Phase D (`ecc765b`):** Native Rust `dsfront` `6,305/6,305` exact `1214` encoding parity, premature-EOS empty-reply recovery (`reopen_after_premature_eos`), 3 DSML `StreamParser` hardening fixes, Streaming Consilience DeepConf (`-deepconf`/`-best3`/`-best4`), `O(1)` `<think>` loop breaker (`-smart`), Draft-07 FSM validator + jump-forward (`-strict`), Cross-Request Burst Radix Prefix Deduplication (`--burst-dedup-ms 4`).
  5. **Phase E (`f25f134`):** [`scripts/tsi_harness/`](scripts/tsi_harness/) upgraded with **SearchEvo L1–L4** (`-searchevo`), parallel `K=3` first-pass verified code (`-code-fast`/`-r5`, Python + JS/WebGL), 80-core Grace CPU sidecars + `RepoSuffixAutomaton`, `1214` Nighttime Tier-1/2 Dreaming + lossless `mtp.0..2` self-distillation ([`scripts/dspark_self_distill.py`](scripts/dspark_self_distill.py)).
  6. **Phase F (`d72f5a2`, `2b800f4`):** Wired bit-exact lossless **`fp8x` (`DSGB10_FP8X=1`)** live into `model.cu` (`gemv_fp8x_f32` + `gemv_fp8x_bf16`/`norm`, `131` matrices + `cert.h8`, `0` bit errors); implemented CUDA-graph-safe `W5AWQ1` activation-scale collector (`DSGB10_AWQ_DUMP`, cleanly flushed on shutdown via `cudaMemcpyAsync`) + boot-time Hessian-weighted `{e0, e0-1, e0-2}` + BF16-compensated RMSNorm-folded AWQ + exact `H_32` quantizer (`DSGB10_AWQ_SCALES`, `5.56–8.26×` lower synthetic outlier RMSE, `0.000 ms` decode cost; calibrated 40-layer `1214` scales synced across all 4 nodes for 1-flag opt-in A/B).
  7. **Phase G (`5355bfc`):** **Fused Persistent `AllReduce + mHC + RMSNorm + H_32 Quant`** (`DSGB10_FUSED_AR_MHC=1`, `0` bit diffs across 40 configs, `-67%` graph nodes, `1.11–1.17×` CUDA-graph / `1.25–1.31×` eager speedup) + **`k+1` Speculative Sparse KV-Page L2 Prefetch** (`DSGB10_KV_L2_PREFETCH=1`, `0` bit diffs, `+13.5%–18.7%` faster `128K–256K` `sparse_attn` on GB10).
  8. **Phase H (`07d6b80`):** Wired end-to-end live **`EcoSpec` solo sibling execution** (`DSGB10_ECOSPEC`, opt-in default `0`, zero-extra-GEMM 4-rank top-2 + isolated `shadow_u` causal KV sync + exact leaf-to-root traversal) + C++ engine mid-stream **Speculative Jump-Forward (`fe::kJumpForward = 0x05`)** lossless multi-token draft injection (`1..64` tokens).
  9. **Phase I (`94cec2c`):** Native Rust `dsfront` **Uncertainty-Triggered Adaptive Branching DeepConf (`<model>-adaptive`)** — runs `1.00×` solo compute on easy prompts and forks `K-1` zero-copy KV-cached siblings via `base_session_id` ONLY at the exact uncertain `<think>` token (`--adaptive-fork-entropy 1.2`) + mid-stream `0x05` FSM Jump-Forward wire client for JSON Schema and strict DSML tool calls.
  10. **Phase J (`7e5ecc4`):** Packaged live **`:8889/v1` TSI Companion Service** ([`scripts/start-tsi-companion.sh`](scripts/start-tsi-companion.sh), pinned to spare Grace cores `0-4,10-14,16-19`), `CopyRepoSeed` exporter (`DSRS` v1), batch-calibrated `C=1..176` **`cfmlp_1214_w5` trainer** ([`scripts/train_cfmlp_w5.py`](scripts/train_cfmlp_w5.py), exact 5,536-byte match), 5-step binary-group 40-layer KL bisect & `TOPK_SCHED` evaluator ([`scripts/wave5_kl_sensitivity_audit.py`](scripts/wave5_kl_sensitivity_audit.py)), and sanitized `1214` Nighttime Tier-2 Dreaming (`--check-1214` `9/9 PASS`, `tier3_lora` strictly OFF).

---

> **Latest Full Canonical Benchmark Suite — Wave 4 Post-Wave Ratchet (`79a64c4`)**  
> **Runtime Precision Modes (Same `79a64c4` Binary, Benchmarked Side-by-Side Below):**
> - **Speed Mode (Default in `start-1214-w4.sh`):** Runtime MXFP4 (`DEC_FP4=15 SKIP=2`, `PF_DENSE_FP4=12`, `PF_MOE_FP4=1`, `WIDE_FP4=0` Exact-FP8 wide `c>16`) + `OEA=2,24,9` (`DSGB10_THINK_EXACT=7` & `DSGB10_DSML_EXACT=1` keep `<think>` and tool-call tokens on exact 6/6 MoE) — `KL = 0.013008` (`1/8` exact texts, `6/8` first-token, `36.2%` greedy token match), delivering **fresh Wave 4 `89.00` Frontier IQ v2 / `92.04` IQ v1 (`1,638` items, `0` leaks, `0` truncations)**.
> - **Pure-FP8 Exact-MoE Mode (`DEC_FP4=0, DEC_GATE=0, WIDE_FP4=0, PF_DENSE_FP4=0, PF_MOE_FP4=0, PF_ATTN32=1, BF16RS=0, OEA=off`):** Native FP8/BF16 target compute + exact 6/6 MoE routing — `KL = 0.006181` (`2/8` exact texts, `7/8` first-token, `55.0%` greedy token match), `c=144` OFF MAX SLO (`2,274.2 t/s`), `c=224` OFF Peak (`2,433.4 t/s`), `c=64` `low` MAX SLO (`1,050.3 t/s`), `11,682` `64K` / `10,919` `1M` cold prefill.  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, **`0 LOCAL` across `658/658` kernels & `0` hot `STACK` across `259/259` hot kernels**, `0 / 2,869` odd-`UR` `LDGSTS`, `0` TMA fence hazards, **`52/52` occupancy register-ceiling PASS**, `0/0/0` `compute-sanitizer`, **Wave 4 Post-Wave Ratchet (`79a64c4`, 18 commits above Wave 3 `2bc497e`)**: slice-pipelined `bndA -> agF` prefill overlap (`DSGB10_PF_AG_SLICES=2`) + adaptive 2-stage lazy-chord `1M` indexer + 1-barrier 3-stage `attn_p32_nvf4`, lossless `WIDE_CERT` overhaul (`k_cert_bf16x_dense64` + `R>=256` `T=1.0` fast-path) + `4B` `e2m1x8` HW dequant `attn_wide_kernel` + dead BF16 `y` skip on `32/40` layers + `512`-thr `2-CTA/SM` wide SMEM indexer + early-exit OEA, 62-gen GB10 evolved GEMVs + `226 TFLOPS` MXFP4 `k128` head + `k+1/k+2` Lookahead Engram Sensor + single-kernel `standin_argmax_rows_kernel` (`-88%` draft graph nodes) + 3-anchor `CopySam`, lockless CX-7 Thread-Domain `ibv_qp_ex` (`924 B` inline) + `2-hop` `bcast_host` + `FastDiv`, and **Bugs #15 & #16** permanently locked behind `wave4_invariants_test` `8/8` + `wave3b` `9/9` + `wave3` `14/14` + `wave2` `29/29` + `10,000/10,000` Chaos Swarm PASS with `+0.00 MiB` swap delta).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened, `211.0 W` mean / `67.5 °C` mean active load across `134` samples).

---

## Canonical Benchmark Tables — Wave 4 (`79a64c4`) vs Wave 3 (`2bc497e`) vs Baseline (Wave 1A/1D)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Verification Transparency:** Wave 4 (`79a64c4`) loads the **stock `1214` Hugging Face checkpoint** with **zero fine-tuning or abliteration** and is benchmarked below in **BOTH** **Speed Mode** (`DEC_FP4=15 SKIP=2 DEC_GATE=1`, `WIDE_FP4=0`, `PF_DENSE_FP4=12 + PF_MOE_FP4=1`, `OEA=2,24,9` with `THINK_EXACT=7 + DSML_EXACT=1`, `KL = 0.013008` [`1/8` exact texts, `6/8` 1st-tok, `36.2%` greedy match]) AND **Pure-FP8 Exact-MoE Mode** (`DEC_FP4=0, DEC_GATE=0, PF_DENSE_FP4=0, PF_MOE_FP4=0, PF_ATTN32=1, BF16RS=0, OEA=off`, `KL = 0.006181` [`2/8` exact texts, `7/8` 1st-tok, `55.0%` greedy match]). **All 10 Frontier IQ v2 pillars (`1,638` items) below were measured 100% fresh on Wave 4 (`79a64c4`, zero Wave 2 carryover).** Every number traces directly to a saved JSON receipt in [`results/wave4_ratchet/`](results/wave4_ratchet/).

### 0. Same-Commit Precision Trade-Off — Wave 4 (`79a64c4`): Pure-FP8 Exact-MoE vs. Runtime MXFP4 + OEA

| Metric (`Wave 4 · 79a64c4`, Stock 1214 Checkpoint) | Pure-FP8 Exact-MoE (`FP4=0, OEA=off, BF16RS=0`) | Speed Mode: Runtime MXFP4 + OEA (`WIDE_FP4=0, TE=7`) | Speed Mode Uplift |
|---|---:|---:|---:|
| **KL vs Gold (`exact / 1st-tok / token-match`)** | **`0.006181`** (`2/8` · `7/8` · `55.0%`) | `0.013008` (`1/8` · `6/8` · `36.2%`) | `+0.0068` KL (`0` IQ loss: `89.00` v2 / `92.04` v1 fresh!) |
| **OFF MAX Goodput SLO** | `c=144` · `2,274.2 t/s` (`0.288s` p95) | **`c=176` · `2,686.6 t/s`** (`0.280s` p95) | **`+32` users (`+18.1%`)** |
| **OFF Peak (`c=224`)** | `2,433.4 t/s` (`0.51s` p95) | **`2,769.6 t/s`** (`0.49s` p95) | **`+13.8%`** |
| **`low` `T=1.0` MAX Goodput SLO** | `c=64` · `1,050.3 t/s` (`0.668s` p95) | **`c=104` · `1,585.2 t/s`** (`0.801s` p95) | **`+40` users (`+50.9%`!)** |
| **Cold Prefill (`64K` Peak / `1.048M`)** | `11,682.0` (`5.60s`) / `10,919.3` (`96.00s`) | **`19,399.1` (`3.37s`) / `17,370.7` (`60.34s`)** | **`+66.1%` peak / `+59.1%` 1M (`-35.7s`)** |
| **Solo `C=1` (`Thinking OFF` uniform)** | Ag `156.2` · JSON `154.4` · Code `138.5` · Chat `98.6` · Prose `81.9` | **Ag `184.5` · JSON `173.8` · Code `144.1` · Chat `112.9` · Prose `88.8`** | **`+4%` to `+18%`** |
| **Solo `C=1` (`effort=low` uniform)** | Ag `139.5` · JSON `156.3` · Code `158.7` · Chat `103.6` · Prose `81.3` | **Ag `171.6` · JSON `161.3` · Code `173.5` · Chat `113.1` · Prose `94.0`** | **`+3%` to `+23%`** |
| **OpenAI API Conformance (`20` checks)** | **`20 / 20 PASS` (`0` leaks)** | **`20 / 20 PASS` (`0` leaks)** | Parity |

### 1. Solo `C=1` 5-Workload Speed (Sorted Slowest → Fastest by Wave 4 Median `tok/s`)

#### Thinking OFF (`T=0.0`)

| Rank | Workload | Baseline W1A (`tok/s` · TTFT) | Prev Wave W3 (`tok/s` · TTFT) | Current Wave W4 (`tok/s` · TTFT) | Delta (vs W3 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `76.3` · `148.2 ms` | `93.8` · `135.7 ms` | **`88.8`** (`96.5` pk) · `135.8 ms` | `-5.0` (`+0.1 ms`) · **`+12.5` (`1.16×`)** |
| 2 | **CHAT** | `95.7` · `106.6 ms` | `118.0` · `195.5 ms` | **`112.9`** (**`127.0` pk!**) · **`191.9 ms`** | `-5.1` (`+4.1` pk, `-3.6 ms`) · **`+17.2` (`1.18×`)** |
| 3 | **CODE** | `118.5` · `156.9 ms` | `157.9` · `140.0 ms` | **`144.1`** (`151.8` mean, `177.3` pk) · **`137.3 ms`** | `-13.8` (`-2.7 ms` TTFT) · **`+25.6` (`1.22×`)** |
| 4 | **JSON** (`9/9`) | `100.0` · `209.7 ms` | `173.0` · `191.2 ms` | **`173.8`** (`186.3` pk) · **`188.1 ms`** | **`+0.8`** (`-3.1 ms` TTFT) · **`+73.8` (`1.74×`)** |
| 5 | **AGENTIC** (`9/9`) | `539.6`* · `369.8 ms` | `174.3` · `270.8 ms` | **`184.5`** (**`205.3` pk!**) · `479.9 ms` | **`+10.2 (+5.9%)` & `+25.2` pk!** · *(W1A short-reply)* |

#### Thinking ON (`effort=low` & `effort=max`, Canonical `T=1.0`, `top_p=1.0`)

| Rank | Workload | Baseline W1A `low` / `max` (`tok/s` · TTFT) | Prev Wave W3 `low` / `max` (`tok/s` · TTFT) | Current Wave W4 `low` / `max` (`tok/s` · TTFT) | Delta (vs W3 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `67.7` (`176.4ms`) / `78.0` (`157.3ms`) | `99.1` (`170.7ms`) / `101.8` (`170.4ms`) | **`94.0`** (**`163.3ms`**) / **`98.0`** (`101.6` pk, **`165.0ms`**) | `-5.1` `low` / `-3.8` `max` (`-7.4/-5.4 ms` TTFT) · **`1.39×` `low` / `1.26×` `max`** |
| 2 | **CHAT** | `76.2` (`217.0ms`) / `101.4` (`201.1ms`) | `114.4` (`204.3ms`) / `118.2` (`206.5ms`) | **`113.1`** (`127.0` pk, `204.3ms`) / **`118.8`** (`122.9` pk, **`199.3ms`**) | **`+0.6` `max` (`-7.2 ms` TTFT)** / `-1.3` `low` · **`1.48×` `low` / `1.17×` `max`** |
| 3 | **JSON** (`9/9`) | `98.7` (`90.2ms`) / `88.3` (`118.8ms`) | `177.5` (`198.6ms`) / `162.3` (`203.3ms`) | **`161.3`** (`172.1` pk, **`196.0ms`**) / **`171.8`** (`180.4` pk, **`196.5ms`**) | **`+9.5 (+5.9%)` `max`** (`-6.8 ms` TTFT) · **`1.63×` `low` / `1.95×` `max`** |
| 4 | **AGENTIC** (`9/9`) | `140.9` (`102.6ms`) / `136.0` (`112.8ms`) | `138.1` (`280.7ms`) / `186.1` (`278.5ms`) | **`171.6`** (`172.0` pk, `473.2ms`) / **`191.7`** (**`205.5` pk!**, `471.8ms`) | **`+33.5 (+24.3%)` `low` / `+5.6 (+3.0%)` `max`!** · **`1.22×` `low` / `1.41×` `max`** |
| 5 | **CODE** | `137.6` (`160.0ms`) / `82.7` (`217.5ms`) | `181.1` (`172.3ms`) / `155.7` (`171.6ms`) | **`173.5`** (`181.0` mean, `197.5` pk, **`167.4ms`**) / **`156.5`** (`172.9` pk, **`166.0ms`**) | **`+0.8` `max`** (`-4.9/-5.6 ms` TTFT) · **`1.26×` `low` / `1.89×` `max`** |

### 2. Concurrency & Goodput SLO Ladders (`p95 TTFT < 2.00s`, `Per-Stream >= 15.0 tok/s`, `0` Errors)

#### Thinking OFF (`T=0.0`, `224` Slots)

| Rung | Baseline W1A (`Agg` / `/u` / `p95`) | Prev Wave W3 (`Agg` / `/u` / `p95`) | Current Wave W4 (`Agg` / `/u` / `p95`) | W4 `p50 TTFT` · `p95 ITL` | Delta (vs W3 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `C=1` | `91.6` / `91.58` / `129ms` | `170.8` / `170.80` / `80ms` | **`159.5` / `159.51` / `143ms`** | `143ms` · `32.3ms` | `-11.3` (`-1.3ms` ITL) · **`1.74×`** |
| `C=2` | *Not run* | `321.8` / `160.90` / `46ms` | **`242.0` / `121.01` / `144ms`** | `98ms` · `39.9ms` | `-79.8` *(cold-prefix sweep)* |
| `C=4` | `207.9` / `51.98` / `644ms` | `363.3` / `90.83` / `72ms` | **`327.8` / `81.95` / `228ms`** | `163ms` · `41.8ms` | `-35.5` · **`1.58×`** |
| `C=8` | `395.2` / `49.40` / `686ms` | `748.4` / `93.55` / `99ms` | **`636.2` / `79.53` / `150ms`** | `149ms` · `68.7ms` | `-112.2` · **`1.61×`** |
| `C=16` | `455.7` / `28.48` / `1.14s` *(W1A MAX)* | `996.4` / `62.28` / `166ms` | **`1,009.9` / `63.12` / `167ms`** | `162ms` · `82.9ms` | **`+13.5 (+1.4%)`** · **`2.22×`** |
| `C=32` | `570.4` / `17.83` / `2.10s` *(W1A cliff)* | `1,433.3` / `44.79` / `226ms` | **`1,481.4` / `46.29` / `216ms`** | `210ms` · `113.4ms` | **`+48.1 (+3.4%)` (`-4.4%` p95)** · **`2.60×`** |
| `C=64` | `0.0` (`64` err) | `1,924.0` / `30.06` / `421ms` | **`2,055.7` / `32.12` / `308ms`** | `295ms` · `146.1ms` | **`+131.7 (+6.8%)` (`-26.8%` p95!)** · *(W1A failed)* |
| `C=128` | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,415.1` / `18.87` / `499ms` | **`2,512.3` / `19.63` / `365ms`** | `225ms` · `234.4ms` | **`+97.2 (+4.0%)` (`-26.9%` p95!)** · **`2.48×`** |
| `C=160` | *(W1A max was `C=16`)* | `2,502.7` / `15.64` / `632ms` *(W3 MAX)* | **`2,595.9` / `16.22` / `266ms`** | `142ms` · `281.9ms` | **`+93.2 (+3.7%)` & `-57.9%` p95 (`2.38×` faster)!** |
| **🏆 MAX SLO `C=176`** | *(W1A max was `C=16` `455.7`)* | `2,538.5` / `14.42` / `687ms` *(W3 cliff)* | **`2,686.6` / `15.26` / `280ms`** | **`128ms`** · `273.1ms` | **`+16` MAX SLO users (`+183.9` vs W3 MAX, `-55.7%` p95!) · `5.90×` W1A MAX (`11×` users!)** |
| **⚠️ CLIFF `C=192`** | *(W1A cliff was `C=32`)* | *W3 cliff was `C=176`* | **`2,743.5` / `14.29` / `285ms`** | `158ms` · `281.7ms` | **Cliff pushed `+16` streams (`176 → 192`)** |
| **⚡ PEAK `C=224`** | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,702.5` / `12.06` / `928ms` | **`2,769.6` / `12.36` / `488ms`** | `444ms` · `278.2ms` | **`+67.1 (+2.5%)` & `-47.4%` p95 (`1.90×` faster)! · `2.73×` W1A!** |

#### Thinking ON (`effort=low`, `T=1.0` Canonical & `T=0.0` Greedy)

| Rung (`low T=1.0`) | Baseline W1D (`Agg` / `/u` / `p95`) | Prev Wave W3 (`Agg` / `/u` / `p95`) | Current Wave W4 (`Agg` / `/u` / `p95`) | W4 `p50 TTFT` · `p95 ITL` | Delta (vs W3 · vs W1D) |
|---|---:|---:|---:|---:|---|
| `C=1` / `C=2` | *Not run* | `153.4` (`189ms`) / `186.9` (`308ms`) | **`153.8`** (`176ms`) / **`169.5`** (`262ms`) | `176ms` · `33.3ms` | `+0.4` (`-13ms`) @ `C=1` |
| `C=4` / `C=8` | *Not run* | `290.1` (`200ms`) / `406.4` (`247ms`) | **`253.1`** (`176ms`) / **`425.4`** (`53.2`, **`204ms`**) | `203ms` · `84.3ms` | **`+19.0 (+4.7%)` & `-17%` p95 @ `C=8`** |
| `C=16` / `C=32` | `479.7` / `773.0` | `618.2` (`352ms`) / `957.0` (`550ms`) | **`632.9`** (`39.6`, **`269ms`**) / **`937.7`** (`29.3`, **`427ms`**) | `422ms` · `136.6ms` | **`+14.7` (`-24%` p95) @ `C=16` · `-22%` p95 @ `C=32`** |
| `C=64` / `C=96` | `1,038.7` *(W1D MAX)* / `1,209.9` *(fail)* | `1,045.2` (`816ms`) / `1,466.8` (`1.04s`, *W3 MAX*) | **`1,237.4`** (`19.3`, **`564ms`**) / **`1,479.8`** (`15.4`, **`766ms`**) | `744ms` · `239.2ms` | **`+192.2 (+18.4%)` & `-31%` p95 @ `C=64`! · `-26%` p95 @ `C=96`!** |
| **🏆 MAX SLO `C=104`** | *(W1D max `C=64` `1,038.7`)* | `1,420.5` / `13.66` / `1.14s` *(W3 cliff)* | **`1,585.2` / `15.24` / `801ms`** | **`783ms`** · `252.2ms` | **`+8` MAX SLO slots (`+118.4` vs W3 MAX, `-23%` p95!) · `1.53×` W1D MAX!** |
| **⚠️ CLIFF `C=112`** | *(W1D cliff `C=72`)* | *W3 cliff was `C=104`* | **`1,530.4` / `13.66` / `850ms`** | `831ms` · `270.3ms` | **Cliff pushed `+8` streams (`104 → 112`)** |
| `C=128` | `1,238.9` (`c=120`) / `10.32` / `1.62s` | `1,521.3` / `11.89` / `1.39s` | **`1,466.7` / `11.46` / `1.05s`** | `883ms` · `287.9ms` | `-54.6` (**`-24%` p95**) · **`1.18×`** |
| **⚡ PEAK `C=224`** | `1,238.9` (`c=120`) | `1,835.9` / `8.20` / `2.35s` | **`1,797.6` / `8.03` / `1.63s`** | `911ms` · `346.4ms` | `-38.3` (**`-31%` p95 TTFT!**) · **`1.45×` W1D (`1.70×` M5U W3!)** |
| **🏆 `low T=0.0` MAX `C=136`** | *Not run* | `1,924.1` (`c=128`, `15.03/u`, `1.40s`) | **`2,056.8` / `15.12` / `1.15s`** (cliff `144` `2,138.5`, **⚡ pk `2,170.5` @ `224`**) | `821ms` · `259.5ms` | **`+8` MAX SLO slots (`128 → 136`, `+132.7` & `-17%` p95) · `+34.5` peak (`-28%` p95)!** |

### 3. Cold Prefill & Context Depth Ladder (`4K → 1M` + Warm Cache + `36/36` RULER Multi-Needle)

| Depth | Baseline W1A (`tok/s` / TTFT / BPE) | Prev Wave W3 (`tok/s` / TTFT / BPE) | Current Wave W4 (`tok/s` / TTFT / BPE) | W4 Post-PF Decode · RULER | Delta (vs W3 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `4K` | *Not run* | `10,273.4` / `395.7 ms` / `4,065` | **`11,945.4`** / **`340.6 ms`** / `4,069` | **`171.98 tok/s`** · **`4/4`** | **`+1,672.0 (+16.3%)`** & `+28.6%` RULER dec! |
| `8K` | *Not run* | `12,374.6` / `662.6 ms` / `8,199` | **`15,588.4`** / **`524.4 ms`** / `8,174` | **`167.56 tok/s`** · **`4/4`** | **`+3,213.8 (+26.0%)`** & `+19.8%` RULER dec! |
| `16K` | `12,574.4` / `1.35s` / `16,940` | `15,817.3` / `1.03s` / `16,299` | **`17,687.7`** / **`0.92s`** / `16,331` | **`174.79 tok/s`** · **`4/4`** | **`+1,870.4 (+11.8%)`** · **`1.41×`** |
| `32K` | `6,840.2` / `4.97s` / `33,967` | `17,582.9` / `1.86s` / `32,696` | **`18,996.6`** / **`1.72s`** / `32,646` | **`176.99 tok/s`** · **`4/4`** | **`+1,413.7 (+8.0%)`** · **`2.78×`** |
| **`64K` ★** | `8,066.3` / `8.43s` / `68,026` | `18,567.4` / `3.52s` / `65,301` | **`19,399.1`** / **`3.37s`** / `65,323` | **`180.94 tok/s`** · **`4/4`** | **ALL-TIME PEAK (`+831.7/+4.5%` vs W3 · `2.40×` W1A · `3.43×` M5U W3!)** |
| `128K` | `6,747.0` / `20.16s` / `136,007` | `19,113.9` / `6.84s` / `130,720` | **`19,214.4`** / **`6.81s`** / `130,855` *(aligned `19,159.5`)* | **`180.55 tok/s`** · **`4/4`** | **`+100.5` vs W3 (`+148.8` al)** · **`2.85×` W1A** |
| `256K` | `5,355.0` / `50.81s` / `272,096` | `18,932.0` / `13.80s` / `261,339` | **`18,959.8`** / **`13.79s`** / `261,485` | **`173.10 tok/s`** · **`4/4`** | **`+27.8`** & **`+30.1%` RULER dec!** · **`3.54×` W1A** |
| `512K` | `5,287.9` / `102.87s` / `543,955` | `18,252.5` / `28.65s` / `522,906` | **`18,333.4`** / **`28.54s`** / `523,143` | **`167.22 tok/s`** · **`4/4`** | **`+80.9`** & **`+39.4%` RULER dec!** · **`3.47×` W1A** |
| **`1M` ★** | *W1C `10,489` / `98.9s` / `1.04M`* | `17,220.6` (`60.88s` @ `1.048M`) / `17,449.8` (`59.91s` @ `1.045M`) | **`17,370.7`** (`60.34s` @ `1,048,170`) / `17,250.6` (`60.56s` @ `1,044,647`) | **`125.02` OFF (+36.5%!) / `109.52` `low` / `162.28` RULER (+25%!) · `4/4`** | **`+150.1` (`-0.54s` @ `1.048M`), `+33.4 tok/s (+36.5%)` 1M OFF decode! · `1.66×` W1C · `4.55×` M5U W3!** |
| **128K Warm** | `568.3K` / `239.3 ms` / `136,009` | `690.5K` / `189.3 ms` / `130,722` | **`859.1K`** / **`152.2 ms`** / `130,749` (`130,554` cached) | — | **`-37.1 ms` (`-19.6%` faster vs W3 · `1.57×` vs W1A!)** |
| **1M Warm** | *W1E `4.03M` / `257.7 ms`* | `14.91M` / `70.1 ms` / `1,045,443` | **`6.99M`** / **`149.4 ms`** / `1,044,647` (`1,044,646` cached; `280.6ms` @ `1.048M`) | **`128.41` OFF (+35.8%!)** / `94.10` `low` (`297.0ms`) | **`+33.9 tok/s (+35.8%)` warm 1M OFF decode vs W3 (`94.53 → 128.41`)!** |

### 4. Intelligence, Parity, Torture & Voxel Scorecard (`Pure d=1`, `100%` Fresh Wave 4 `1,638`-Item Tier-2, `0` DSML Leaks)

| Pillar / Verification Gate | Baseline (W1D/W1E/W1F) | Prev Full T2 (W2 `b4778e0`) / W3 Fast | Current Wave W4 (`79a64c4` — **100% FRESH**) | Delta (vs W2 Full T2 · vs Baseline) |
|---|---:|---:|---:|---|
| **Frontier IQ v2 (10-Pillar · `1,638` items)** | `88.85`* *(W1F fast-mix)* | `86.88 / 100` *(W2 Full T2)* | **`89.00 / 100`** (`4.01M` tok, `0` leaks, `0` cut — **NEW ALL-TIME RECORD!**) | **`+2.12 pp` vs W2 (`+1.00 pp` ahead of M5U `88.00`!)** |
| **OpenLLMs IQ v1 (7-Pillar · `1,108` items)** | `92.49` *(W1D Pure-FP8)* | `90.30 / 100` *(W2 Full T2)* | **`92.04 / 100`** (`0` leaks, `0` cut — **beats M5U `91.96`!**) | **`+1.74 pp` vs W2 (`-0.45 pp` vs W1D Pure-FP8)** |
| **443-Item UK AISI Fast Gate (`low`, `c=64`)** | `86.62` *(W1F, `428.9 t/s`)* | `88.52 / 100` *(W3 Fast, `560.2 t/s`)* | **`88.75 / 100`** (`579.6 t/s`, `25.0m`, `0` leaks) | **`+0.23 pp` vs W3 · `+2.13 pp` vs W1F** |
| **AIME 2025 / AIME 2026 (`60` combined)** | `98.33%` (`59/60`) | `95.00%` (`57/60`, W2) | **`98.34%`** (**`30/30` `100%` AIME25 + `29/30` `96.67%` AIME26 = `59/60`!**) | **`+3.34 pp` vs W2 · Ties W1D Pure-FP8 record!** |
| **HumanEval-164 Rush (`164` items)** | `99.39%` (`344s @ 233.7 t/s`) | `98.78%` (`147s`, W2) / `98.17%` (W3) | **`99.39%`** (**`163/164` in `144.0s` @ `429.0 t/s`**, `0` leaks) | **`+0.61 pp` & `-3s` vs W2 · `2.39×` faster than W1D!** |
| **GPQA Diamond (`198` items)** | `91.92%` (`182/198`) | `89.90%` (`178/198`, W2) | **`91.92%`** (**`182/198`**, `0` empty/cut, beats Cloud DS `90.9%`) | **`+2.02 pp` vs W2 · Ties W1D Pure-FP8 record!** |
| **BFCL v3 Tools (Full `256` stratified)** | `82.42%` *(W1D 256)* | `84.38%` (`216/256`, W2) | **`87.89%`** (**`225/256`, `0` leaks — NEW ALL-TIME RECORD!**) | **`+3.51 pp` vs W2 · `+5.47 pp` vs W1D!** |
| **BBEH Extra Hard (Full `230`)** | `78.26%` *(W1F 115)* | `73.04%` (`230`, W2) / `79.13%` (W3 115) | **`82.17%`** (**Full `230` — NEW ALL-TIME RECORD!**) | **`+9.13 pp` vs W2 Full 230!** |
| **LiveBench (Full `150`)** | `88.21%` *(W1F 100)* | `91.62%` (`150`, W2) / `90.84%` (W3 100) | **`92.87%`** (**Full `150` — NEW ALL-TIME RECORD!**) | **`+1.25 pp` vs W2 Full 150!** |
| **APPS-Competition (`30` items)** | `90.00%` | `76.67%` (`23/30`, W2) | **`80.00%`** (`24/30`, `0` leaks/cut) | **`+3.33 pp` vs W2** |
| **IFEval Strict (`200` items)** | `97.30%` | `98.36%` *(W2)* | **`97.74%`** (`0` leaks, `0` cut) | `-0.62 pp` vs W2 · **`+0.44 pp` vs W1D** |
| **MMLU-Pro (`200` stratified)** | `88.00%` | `89.00%` (`178/200`, W2) | **`89.00%`** (`178/200`, `0` leaks/cut) | `0.00 pp` vs W2 · **`+1.00 pp` vs W1D** |
| **MuSR Deductive (Full `150`)** | `74.67%` *(W1F)* | `72.00%` *(W2)* | **`70.67%`** (`74%` Murder / `56%` Object / `82%` Team) | `-1.33 pp` vs W2 |
| **KL · Greedy Parity · RULER · JSON-36 · Tools** | `0.000556` (`7/8`, `88.3%`, W1F Pure-FP8) | `0.013008` (`1/8`, `36.2%`, W3) | **MXFP4+OEA: `0.013008` (`1/8` exact, `6/8` 1st, `36.2%`) · Pure-FP8: `0.006181` (`2/8`, `7/8` 1st, `55.0%`) · `36/36` RULER (`162–181 t/s`) · `36/36` JSON · `7/7` tools · `20/20` API** | Full 4-metric KL disclosed for both modes; `+25–39%` RULER decode |
| **SASS Audit · GPU Invariants · Sanitizer** | `597` kernels *(W1F)* | `0` LOC (`634`), `0` hot STK (`239`), `36/36` occ, `0/0/0` san | **`0` LOC (`658/658`), `0` hot STK (`259/259`), `0/2,869` odd-`UR`, `52/52` occ, `8/8`+`9/9`+`14/14`+`29/29` inv, `0/0/0` san** | **`+16` guarded occupancy ceilings (`36 → 52`), Bugs #15/#16 locked** |
| **10,000-Client Chaos Torture Swarm (`224` slots)** | `10,000/10,000` *(W1E `126` slots)* | `10,000/10,000` (`0` 5xx/viol, `284/497` wide think diffs, `65.5ms` budget) | **`10,000 / 10,000 PASS`** (`7,638` 200 · `1,208` 4xx · `1,154` abort · `0` 5xx/viol/restarts · `9/9` budget **`45.27ms` `-31%`!** · `0/323` DSML · `233/497` think **`-51` diffs** · `+0.00 MiB` swap!) | Unbreakable across 2h+ chaos + Fast IQ + `104W` Voxel (`0` restarts) |
| **Voxel Race — 8 Worlds (`low`+tools)** | `8/8` (`13m 11s`, `603` pk, `246` avg) | `8/8` (`7m 26.4s`, `670.1` pk / `336.0` avg, `5/8` rich GL) | **`8/8` (`6m 17.9s`, `869.4` pk / `392.1` avg, `148,211` tok, `6/8` 0-JS-err, `6/8` rich GL)** | **`-68.5s` faster, `+29.7%` peak & `+16.7%` sustained vs W3 (`2.09×` faster vs W1F)!** |
| **Voxel Race — MAX SLO (`low`+tools)** | `68/68` (`33m 40s`, `3,456` pk, `684` avg) | `96/96` (`26m 05.2s`, `2,927.2` pk / `1,222.3` avg, `62/96` rich GL) | **`104/104` (`27m 17.7s`, **`3,111.8` pk!** / **`1,283.6` avg**, `2,102,148` tok, `91/104` 0-JS-err, **`68/104` rich GL**)** | **`+8` worlds, BROKE `3K` (`+184.6` pk & `+61.3` avg vs W3 · `2.38×` M5U W3 `92W` pk!)** |
| **Power · Thermals · Memory (`134` active samples)** | `195 W` / `74 °C` / `0` swap | `191.3 W` / `67.2 °C` (`78 °C` max) / `+0.00 MiB` | **`211.0 W` mean (`322.2 W` pk) · `13.13 tok/s/W` (`14.75` @ VR pk) · `67.5 °C` mean (`86.0 °C` max) · `3003 MHz` ceiling · `0.0%` throttle · `+0.00 MiB` swap · `>=9.23 GiB` free/node** | Higher GPU utilization (+16 OFF / +8 `low` SLO) with `+0.00 MiB` swap |

---

## Wave 4 Post-Wave Ratchet Engineering (`79a64c4`, `patches/wave4-ds1214-ratchet.patch`, `scripts/start-1214-w4.sh`)

Executed across **4 parallel CUDA/systems worktrees (`w4-a..d`) + 2 chaos-caught Bug #15/#16 fixes** (18 commits above Wave 3 `2bc497e`, 100% unmodified stock weights, 100% stock NVIDIA CUDA 13.0 `nvcc`, `CUBIT_OPT_ENABLE=0`, uncapped `3003 MHz` clocks):

1. **Branch A — `19,399 tok/s` Peak Cold Prefill, `+8–26%` `4K–64K` & Zero-Bubble `agF` (`9cefd18`, `eb0e2b0`, `d472d6a`):**
   - Built an adaptive 2-stage lazy-chord `1M` prefill indexer with `512`-thread vectorized `k_build_sb_bounds` and a `4w × 4t` FP4 tensor-core direct engine (`9cefd18`), slice-pipelined `bndA -> agF` communication/compute overlap (`DSGB10_PF_AG_SLICES=2`, `eb0e2b0`, zero extra VRAM, bit-exact), and a single-pass `1`-barrier `3`-stage sparse `attn_p32_nvf4` kernel (`d472d6a`).
   - Delivered **all-time cold prefill records from `4K` to `1.048M`**: `4K` **`11,945.4`** (`+16.3%`), `8K` **`15,588.4`** (`+26.0%`), `16K` **`17,687.7`** (`+11.8%`), `32K` **`18,996.6`** (`+8.0%`), **`64K` `19,399.1` ALL-TIME PEAK (`+4.5%`)**, `128K` **`19,214.4`** (`152.2 ms` warm = `-19.6%` faster!), `1.048M` **`17,370.7`** (`60.34s`, `-0.54s` vs W3 aligned).
2. **Branch B — `c=176` OFF (`+16`), `c=104` `low` `T=1` (`+8`), `c=136` `low` `T=0` (`+8`) & `2,770` Peak (`cadf6bf`, `3278c46`, `0310938`, `52b6f40`):**
   - Overhauled `attn_wide_kernel` with `4B` `e2m1x8` hardware dequant, `L2::evict_first` KV streaming, in-place pipelining, double-buffered `ldmatrix`, and coalesced SMEM epilogue (`cadf6bf`); added `512`-thread `2-CTA/SM` wide SMEM indexer (`3278c46`) and `0`-bit-diff early-exit `k_oea_pass2_384` (`0310938`); rebuilt lossless `WIDE_CERT` with `2`-term FP8 coarse pruning, `2D`-tiled `k_cert_bf16x_dense64`, direct `R>=256` `T=1.0` fast-path (`-61..-81%` `T=1.0` head latency), and eliminated dead BF16 attention `y` stores on `32/40` layers (`52b6f40`).
   - Combined with calibrated wide cost table `H_midcost_t08` (`WIDE_COST=16.0,2.50,64.0,0.55,224,0.28,0.030`, `WIDE_THRESH=0.08`, `DRAFT_WIDE_ND=64:5,176:4,224:3`), pushed **OFF MAX SLO `c=160 → c=176` (`2,686.6 tok/s`, `0.280s` p95 = `2.26×` lower!)**, **OFF Peak `2,702.5 → 2,769.6`** (`-47.4%` p95), **`low` `T=1.0` MAX SLO `c=96 → c=104` (`1,585.2`, `-23%` p95)**, and **`low` `T=0.0` MAX SLO `c=128 → c=136` (`2,056.8`, `2,170.5` pk)**!
3. **Branch C — `+36.5%` `1M` Decode, 62-Gen Evolved GB10 Kernels & Lookahead Engram Sensor (`c47096a`, `b10d432`, `5e511d4`):**
   - 62-generation autonomous GB10 kernel evolution (`scripts/evolve_kernels_gb10.py`) + `226 TFLOPS` `k_gemm_mxf4_k128_f32_p` (`c47096a`), `k+1/k+2` lookahead Engram memory sensor + `O(1)` demand promotion + automatic `R<=8` MXFP4 `wqb` L2 prefetch (`b10d432`), single-kernel `standin_argmax_rows_kernel` (`-88%` draft CUDA graph nodes) + 3-anchor `CopySam` (`5e511d4`).
   - Boosted **`1.045M` OFF decode by `+36.5%` cold (`91.60 → 125.02 tok/s`) & `+35.8%` warm (`94.53 → 128.41 tok/s`)**, RULER `4K→1M` decode **`+25–39%`** (`162.3–180.9 tok/s`), and solo Agentic `c=1` to **`184.5` OFF (`205.3` pk) / `191.7` `max` (`205.5` pk)**!
4. **Branch D & Chaos-Caught Bugs #15 / #16 Permanently Locked (`509fd5f`, `1f3e542`, `8ba6aeb`, `79a64c4`):**
   - Switched 400G ConnectX-7 RoCEv2 to lockless Thread-Domain `ibv_alloc_td` + `ibv_create_qp_ex` (`924 B` inline payload), `64`-bit packed GPU doorbells + `FastDiv`, `2`-hop pipelined `bcast_host`, CED `Session::tail_snap`, `16` new collectives occupancy ceilings (`52/52` total PASS), and `wave4_invariants_test` (`8/8` PASS).
   - **Bug #15 (`SIGSEGV` in `W5_burst_c126`, `79a64c4`):** Lookahead Engram Sensor read stale/unbounded `SampleOut::next_stok` into `engram::hash_positions`, indexing `m.token_map[tokens[src]]` without upper-bounds checks, while `try_batch_start` cached raw `Session*` across `ended()`/`evict()`. Locked with strict bounds guards in `hash.cpp`, `model.cu`, `spec.cu`, `find()` re-lookup in `serve.cpp`, POSIX crash backtrace handler, and permanent Bug #15 test (`8/8` `wave4_invariants_test`).
   - **Bug #16 (`W7_burst_c224` starvation, `79a64c4`):** `yield_for_prefill` caused priority inversion pausing `1M` big-slot decode owners behind queued `32K` prefills. Reverted cleanly → **`10,000/10,000` chaos PASS, `0` timeouts, `0` restarts, `+0.00 MiB` swap**.

---

## Head-to-Head on Same 4× DGX Spark Cluster: `Qwen4-35B-A3B` (DP=4) vs `DeepSeek-V4.1-Flash-1214` (Wave 4 Ring)

![Qwen4-35B-A3B vs DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark 4K Retina Card](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png)

---

## Quick Start & Full Reproduction (Wave 4)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply the 7 Wave 1A–Wave 4 Patches

> **Base-commit note:** Apply all 7 incremental patches in order onto [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) at **`fa535b1`** (Wave 12).

```bash
mkdir -p ~/ds1214/{bin,engram,engram-src,logs,service,spill,weights}

# Clone this repo (patches, scripts, calibrated CF-MLP gates)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark.git ~/ds1214-recipe

# Clone base Pico v2 at fa535b1 and apply all 7 patches cleanly (zero conflicts)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git ~/ds1214/pico
git -C ~/ds1214/pico checkout fa535b1
for p in wave1-ds1214-pico.patch wave1e-ds1214-megacook.patch wave1f-ds1214-ratchet.patch wave1g-dsfront-budget.patch wave2-ds1214-ratchet.patch wave3-ds1214-ratchet.patch wave4-ds1214-ratchet.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA 13.0 `nvcc`), Run SASS + Occupancy Audit & Build Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w4
cmake --build ~/ds1214/build-w4 -j8
python3 ~/ds1214-recipe/scripts/check_sass_and_spills_w2.py --build-dir ~/ds1214/build-w4

(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && cargo test && cargo build --release -j8)

cp ~/ds1214/build-w4/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Download Stock `1214` Weights, Convert, Pack Engram & Launch Wave 4

```bash
# Download 100% official DeepSeek-V4.1-Flash-1214 checkpoint (~475 GiB)
bash ~/ds1214-recipe/scripts/download_ds1214.sh ~/ds1214/hf-official
cp ~/ds1214/hf-official/tokenizer.json ~/ds1214/tokenizer.json

for r in 0 1 2 3; do
  ~/ds1214/build-w4/weights/dsw_convert --ckpt ~/ds1214/hf-official --rank "$r" --out ~/ds1214/weights/rank${r}.dsw --threads 4 --mem-gib 8
  ~/ds1214/build-w4/engram/engram_pack ~/ds1214/hf-official ~/ds1214/engram-src "$r"
done
python3 ~/ds1214/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
  ~/ds1214/hf-official ~/ds1214/engram-src/engram_hashmap.bin

ln -sfn ~/ds1214/engram-src/engram-l1-r0of4.bin ~/ds1214/engram/engram-l1-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram-l14-r0of4.bin ~/ds1214/engram/engram-l14-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram_hashmap.bin ~/ds1214/engram/engram_hashmap.bin
cp ~/ds1214-recipe/cfmlp_1214_w1g.bin ~/ds1214/cfmlp_1214_w1g.bin

# Launch Wave 4 Post-Wave Ratchet Champion (100% unmodified stock 1214 weights)
bash ~/ds1214-recipe/scripts/start-1214-w4.sh start
# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, and `cfmlp_1214_w1g.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf`, and create your API token file (`chmod 600 ~/.ds1214_token`).

---

## Artifacts, Raw Receipts & Wave 4 Voxel Showcase

- **Wave 4 Bonelli 4K Retina Cards (`3840 × 2160`):**
  - Wave 4 Champion: [`assets/ds1214-4x-spark-w4-retina-card.png`](assets/ds1214-4x-spark-w4-retina-card.png) · [`assets/ds1214-4x-spark-w4-4k-retina.html`](assets/ds1214-4x-spark-w4-4k-retina.html) · [`scripts/render_w4_4k_retina.py`](scripts/render_w4_4k_retina.py)
  - Qwen4-35B vs DS-V4.1-1214 Wave 4 Comparison: [`assets/qwen4-vs-ds1214-4x-spark-4k-retina.png`](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png) · [`scripts/render_qwen4_vs_ds1214_4k_retina.py`](scripts/render_qwen4_vs_ds1214_4k_retina.py)
  - Prior Wave Cards: [`assets/ds1214-4x-spark-w3-retina-card.png`](assets/ds1214-4x-spark-w3-retina-card.png) · [`assets/ds1214-4x-spark-w2-retina-card.png`](assets/ds1214-4x-spark-w2-retina-card.png) · [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png)
- **Wave 4 Launch, Audit, Evolution & Sweep Scripts:** [`scripts/start-1214-w4.sh`](scripts/start-1214-w4.sh) · [`scripts/check_sass_and_spills_w2.py`](scripts/check_sass_and_spills_w2.py) · [`scripts/evolve_kernels_gb10.py`](scripts/evolve_kernels_gb10.py) · [`scripts/prefill_sweep.py`](scripts/prefill_sweep.py) · [`scripts/torture_swarm_10k_w2.py`](scripts/torture_swarm_10k_w2.py) · [`scripts/stop-1214.sh`](scripts/stop-1214.sh) · [`scripts/vision-enc-1214.sh`](scripts/vision-enc-1214.sh) · [`fleet.conf.example`](fleet.conf.example)
- **Raw Wave 4 JSON Receipts (`20` files):** [`results/wave4_ratchet/`](results/wave4_ratchet/) (`iq_tier2_base_w4.json` [100% fresh 1,638-item Full Tier-2], `iq_fast_w4.json`, `conc_off_w4_champ.json`, `conc_low_t1_w4_champ.json`, `conc_low_t0_w4_champ.json`, `decode_workloads_final.json`, `prefill_aligned_final.json`, `prefill_4k_128k_warmgpu.json`, `decode_1m_over1m_final.json`, `ruler_and_json36_final.json`, `kl_final.json`, `tool_audit_final.json`, `sass_audit_final.json`, `torture_10k_w4_final.json`, `cluster_telemetry_final.json`, plus same-commit Pure-FP8 Exact-MoE receipts: `kl_pure_fp8_w4.json`, `decode_workloads_pure_fp8_w4.json`, `prefill_pure_fp8_w4.json`, `conc_off_pure_fp8_w4.json`, `conc_low_t1_pure_fp8_w4.json`)
- **Base Patches (apply onto `fa535b1` in order):** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch) · [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch) · [`patches/wave2-ds1214-ratchet.patch`](patches/wave2-ds1214-ratchet.patch) · [`patches/wave3-ds1214-ratchet.patch`](patches/wave3-ds1214-ratchet.patch) · [`patches/wave4-ds1214-ratchet.patch`](patches/wave4-ds1214-ratchet.patch)
- **Wave 4 Voxel Contact Sheets (`8W` & `104W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Wave 4 Voxel Race Contact Sheet (low + tools, 8/8 in 6m18s, 869 pk, 6/8 rich GL) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w4-low-tools-contact-sheet.png)
  - ![104-World Wave 4 MAX SLO Mega Voxel Contact Sheet (low + tools, 104/104 in 27m18s, 3,112 pk, 2.10M tok, 91/104 0-JS-err, 68/104 rich GL) — DeepSeek-V4.1-Flash-1214](assets/voxel-104w-ds1214-w4-low-tools-contact-sheet.png)
