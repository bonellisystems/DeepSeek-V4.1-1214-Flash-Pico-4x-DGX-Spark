# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 1E MegaCook Retina Card](assets/ds1214-4x-spark-w1e-retina-card.png)

> **Private Wave 1 R&D Repository** *(private until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank Engram + native `1214` Vision + official 4-head MTP drafter, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, pure FP8/BF16 decode `DEC_FP4=0, WIDE_FP4=0` + Rust `dsfront` with `Encoding::V41_1214`, Special-Token-Gated incremental DSML streaming, and native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Canonical Benchmark Table — `1214` Wave 1E (`17860d2`) vs `1017` Wave 12 (`4cec002`)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Sampling Transparency:** `1214` Wave 1E runs **100% unmodified stock weights with Pure FP8/BF16 decode (`DEC_FP4=0, WIDE_FP4=0`, zero OEA, `KL = 0.000556` — `48.4×` lower KL)**, with `OFF` concurrency at `T=0.0` and `low` concurrency at model-card sampled `T=1.0, top_p=1.0` (`max_tokens=256`). `1017` Wave 12 ran Keys-abliterated `wo_b` L10–35 with **MXFP4 decode (`DEC_FP4=1` for `c<=16`, `OEA`, `KL = 0.02689`)** and greedy `T=0.0` concurrency (`max_tokens=512` OFF / `1024` ON).

### Speed, Concurrency & Long-Context (`16K → 1M`)

| Metric | `1214` W1E OFF (`FP8`) | `1017` W12 OFF (`FP4`) | `1214` W1E `low` (`FP8`) | `1017` W12 `low`/ON (`FP4`) | Delta / Notes |
|---|---:|---:|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | **80.0** (`132.4ms`) | 93.2 (`132.1ms`) | **87.5** (`87.8` pk, `169.3ms`) | 96.2 (`161.0ms`) | 8-bit FP8 (`1214`) vs 4-bit `DEC_FP4=1` (`1017`) |
| **`c=1` Code** (`tok/s`) | **127.6** (`132.8ms`) | 149.9 (`134.9ms`) | **116.5** (`151.4` pk, `168.9ms`) | 170.4 (`195.9` pk, `167.9ms`) | 8-bit FP8 vs 4-bit `DEC_FP4=1` |
| **`c=1` Chat** (`tok/s`) | **95.4** (`71.4ms` warm) | 108.3 (`189.9ms`) | **97.7** (`105.1` pk, `210.0ms`) | 118.0 (`200.6ms`) | `1214` `max`: `101.8 tok/s` |
| **`c=1` JSON** (`tok/s`) | **98.8** (`217.0ms`, `9/9`) | 164.8 (`191.0ms`, `9/9`) | **101.2** (`111.4` pk, `72.1ms`, `9/9`) | 165.0 (`197.2ms`, `9/9`) | `1214` `max`: `106.4` (`9/9` valid, `0` leaks) |
| **`c=1` Agentic** (`tok/s`) | **231.6** (`233.4` pk, live SSE) | 190.7 (buffered) | **133.0** (`134.5` pk, `248.9ms`) | 198.5 (`301.1ms`, buffered) | `1214` streams incrementally (`1,227×` earlier 1st delta, `-148ms` TTFT, `9/9` tools, `0` leaks) |
| **`c=1` Concurrency** (agg) | **157.5** (`157.5/u`, `0.14s`) | 131.9 (`138.4/u`, `0.17s`) | **131.4** (`131.4/u`, `0.18s`, `T=1`) | 111.4 (`113.7/u`, `0.18s`, `T=0`) | **`+19.4%`** OFF · **`+18.0%`** `low` |
| **`c=4` Concurrency** (agg) | **257.9** (`64.5/u`, `0.15s`) | 254.2 (`71.0/u`, `0.40s`) | **234.2** (`58.6/u`, `0.19s`, `T=1`) | 205.6 (`53.4/u`, `0.53s`, `T=0`) | **`+1.5%`** OFF (`2.7×` faster TTFT) · **`+13.9%`** `low` |
| **`c=8` Concurrency** (agg) | **476.5** (`59.6/u`, `0.18s`) | 392.8 (`54.2/u`, `0.24s`) | **345.8** (`43.2/u`, `0.23s`, `T=1`) | 301.1 (`40.1/u`, `0.30s`, `T=0`) | **`+21.3%`** OFF · **`+14.8%`** `low` |
| **`c=16` Concurrency** (agg) | **724.3** (`45.3/u`, `0.26s`) | 620.8 (`42.1/u`, `0.35s`) | **449.5** (`28.1/u`, `0.80s`, `T=1`) | 501.5 (`33.2/u`, `0.44s`, `T=0`) | **`+16.7%`** OFF · `T=1` vs `T=0` ON |
| **`c=32` Concurrency** (agg) | **1,110.4** (`34.7/u`, `0.40s`) | 929.9 (`32.3/u`, `0.57s`) | **630.2** (`19.7/u`, `0.55s`, `T=1`) | 759.2 (`25.2/u`, `0.65s`, `T=0`) | **`+19.4%`** OFF · `-15%` lower ON p95 TTFT |
| **`c=64` Concurrency** (agg) | **1,458.6** (`22.8/u`, `0.67s`) | 1,309.5 (`23.0/u`, `0.91s`) | **1,015.1** (`15.86/u`, `0.80s`, `T=1`) | 1,084.5 (`18.0/u`, `1.13s`, `T=0`) | **`+11.4%`** OFF · **`-29%`** lower ON p95 TTFT |
| **`c=96` Concurrency** (agg) | **1,814.4** (`18.9/u`, `0.78s`) | 1,521.7 (`17.7/u`, `1.30s`) | **1,138.3** (`11.9/u`, `1.07s`, `T=1`) | 1,279.7 (`14.5/u`, `1.62s`, `T=0`) | **`+19.2%`** OFF (`-40%` p95 TTFT!) |
| **`c=126` (Max Slots)** (agg) | **1,906.8** (`15.13/u`, `1.02s`) | 1,653.0 (`14.86/u`, `1.66s`) | **1,270.9** (`10.09/u`, `1.39s`; `c=120` **1,285.1**) | 1,410.2 (`11.89/u`, `2.25s`, `T=0`) | **`+15.4%`** OFF · **`-38%`** lower ON p95 (`1.39s` vs `2.25s`!) |
| **Peak Aggregate** (`tok/s`) | **`1,906.8`** (`c=126`; Arm 2B `1,916.0`) | `1,653.0` (`1,676.8` iso) | **`1,285.1`** (`c=120`, `T=1.0`, `1.30s`) | `1,410.2` (`1,443.1` opt-in `WideND`, `T=0`) | **`+253.8 tok/s` (`+15.4%`)** OFF · **`1.475×`** M5U ON (`871.5`) |
| **Max Goodput SLO** (`<2s` & `≥15/u`) | **`c=126` FULL SLOTS** (`1,906.8`, `15.13/u`, `1.02s`) | `c=96` (`1,521.7`, `17.7/u`, `1.30s`) | **`c=64`** (`1,015.1`, `15.86/u`, `0.80s`, `T=1.0`) | `c=80` (`1,207.4`, `16.2/u`, `1.38s`, `T=0`) | **`+30` slots (`+385.1 tok/s`, `+25.3%`)** OFF MAX SLO! |
| **Cold Prefill `16K`** (`tok/s`) | **14,853.4** (`16.9K` tok, `1.14s`) | 13,180.9 (`13.8K` tok) | *(same PF path)* | 15,110.4 ON | **`+12.7%`** OFF |
| **Cold Prefill `32K`** (`tok/s`) | **16,308.5** (`34.0K` tok, `2.09s`) | 14,344.9 (`27.7K` tok) | *(same PF path)* | 15,599.2 ON | **`+13.7%`** OFF |
| **Cold Prefill `64K`** (`tok/s`) | **17,218.1** pk (`16,804.4` ch, `67.9K`) | 14,860.3 (`55.5K` tok) | *(same PF path)* | 16,385.7 ON | **`+15.9%`** OFF |
| **Cold Prefill `128K`** (`tok/s`) | **17,696.2** pk (`17,219.7` ch, `223ms` warm) | 16,297.1 (`111K`, `204ms` warm) | *(same PF path)* | — | **`+8.6%`** (`136K` vs `111K` tok) |
| **Cold Prefill `256K`** (`tok/s`) | **17,400.7** (`272K` tok, `15.64s`) | 16,147.1 (`222K` tok) | *(same PF path)* | — | **`+7.8%`** |
| **Cold Prefill `512K`** (`tok/s`) | **16,962.1** (`544K` tok, `32.07s`) | 15,860.5 (`444K` tok) | *(same PF path)* | — | **`+6.9%`** · **`3.64×`** M5 Ultra! |
| **Cold Prefill `1M`** (`tok/s`) | **15,919.5** @ `1.007M` (`63.26s`; `15,187.4` @ `1.038M`, **`257.7ms` warm**) | 14,743.7 @ `846K` (`57.41s`, `289ms` warm) | **15,872.1** @ `1.007M` (`63.45s`) | — | **`+8.0%`** at **`+19%` deeper real context** (`1.007M` vs `846K`) · **`3.92×`** M5U! |
| **Decode @ `1M` Depth** (`tok/s`) | **78.8** (`128` out @ `1,007,029` tok) | 130.1 @ `846K` (`DEC_FP4=1`) | **82.3** (`128` out @ `1,007,055` tok) | — | **`98.5%`** of 0K prose speed (`80.0`) retained at full `1.007M` ctx! |

### Intelligence (UK AISI `inspect_ai` · VulcanBench Retired) & Voxel World Building

| Benchmark | `1214` W1E (`low`, `d=1`, `0.000556` KL) | `1017` W12 (`low`, `d=1`, `0.02689` KL) | `1017` W12 (`max`, `d=1`) | Delta (`1214 low` vs `1017 low` / `max`) |
|---|---:|---:|---:|---|
| **OpenLLMs IQ v1 Composite** (`1,108` items) | **`92.49 / 100`** (`0/0/0/0/0` err) | `88.11 / 100` | `90.02 / 100` | **`+4.38 pp`** vs `low` · **`+2.47 pp`** vs `max`! |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`100.0%` (`30/30`) / `96.67%` (`29/30`)** → **`98.34%`** | `76.7%` / `90.0%` → `83.34%` | `96.67%` (`58/60`) | **`+15.00 pp`** vs `low` · **`+1.67 pp`** vs `max`! |
| **HumanEval-164 Rush** (`164`) | **`99.39%`** (`163/164`, `344s`) | `98.78%` (`244s`) | `99.39%` (`617s`) | **`+0.61 pp`** vs `low` · ties `max` (`1.8×` faster) |
| **IFEval Strict** (`200`) | **`97.33%`** (`95.5%` p-strict) | `98.15%` (`97.0%` p-strict) | `97.74%` | `-0.82 pp` |
| **GPQA Diamond** (`198`) | **`91.92%`** (`182/198`, beats Cloud DS `90.9%`!) | `89.39%` | `90.40%` (`179/198`) | **`+2.53 pp`** vs `low` · **`+1.52 pp`** vs `max`! |
| **APPS-Competition** (`30`) | **`90.00%`** (`27/30`) | `76.67%` | `80.00%` (`24/30`) | **`+13.33 pp`** vs `low` · **`+10.00 pp`** vs `max`! |
| **MMLU-Pro** (`200` stratified) | **`88.00%`** (`176/200`) | `88.00%` | `87.00%` | ties `low` · **`+1.00 pp`** vs `max` |
| **BFCL v3 Tools** (`256` stratified) | **`82.42%`** (`211/256`, `0` leaks) | `82.42%` | `78.91%` | ties `low` · **`+3.51 pp`** vs `max` |
| **BBEH Extra Hard** (`115` fast / `230` v2) | *Pending (wired in `openllms-bench`, next phase)* | *Not run* | *Not run* | Frontier IQ v2 (VulcanBench replacement, `$0`) |
| **LiveBench** (`100` fast / `150` v2) | *Pending (wired in `openllms-bench`, next phase)* | *Not run* | *Not run* | Contamination-free 5-domain (`$0`) |
| **MuSR Deductive** (`150` v2) | *Pending (wired in `openllms-bench`, next phase)* | *Not run* | *Not run* | Long-narrative multi-step (`$0`) |
| **10,000-Client Chaos Torture Swarm** | **`10,000 / 10,000 PASS`** (`0` 5xx, `0` viol, `0` leaks) | *Not run (had latent Bug #8 until W12.1)* | — | Battle-hardened (`94/94` GPU invariants + `66/66` Rust) |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`8/8` built (`7/8` WebGL) · `5m 18.1s` · `507.5` pk / `299` avg · `94,980` tok** (`OFF`, `--no-tools`) | *Not run on `1017`* | — | `1080p60` MP4 + `2560×1440` contact sheet |
| **Voxel Race — MAX SLO Worlds** | *Pending (next phase: `c=64` low / `c=126` OFF)* | *Not run on `1017`* | — | Next phase |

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
- **Raw Wave 1E JSON Results:** [`results/wave1e_megacook/`](results/wave1e_megacook/) (`torture_10k.json`, `concurrency_slo_off.json`, `concurrency_slo_low.json`, `concurrency_1_4_8_off.json`, `concurrency_1_4_8_126_low.json`, `prefill_16k_524k.json`, `prefill_1m.json`, `prefill_1m_gate1_peak.json`, `decode_1m_depth.json`, `c1_five_workloads.json`, `kl_vs_gold.json`, `tool_audit.json`)
- **Wave 1E Retina Card Spec & PNG:** [`assets/ds1214_4x_dgx_spark_w1e_card.json`](assets/ds1214_4x_dgx_spark_w1e_card.json) · [`assets/ds1214-4x-spark-w1e-retina-card.png`](assets/ds1214-4x-spark-w1e-retina-card.png)
- **Wave 1D 8-World Voxel Contact Sheet:** ![8-World Voxel Race Contact Sheet — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w1d-contact-sheet.png)
